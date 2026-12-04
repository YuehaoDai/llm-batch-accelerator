"""Read-only batch history auditor, dirty-archive sampler, and tail-cut simulator."""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_batch_accelerator.models.events import (
    ArchiveInspectionSample,
    AuditBatchSummary,
    AuditProjection,
    AuditReport,
    RemoteBatchInfo,
)
from llm_batch_accelerator.models.policies import SyncBudget, TailCutPolicy
from llm_batch_accelerator.providers.base import ProviderBatchAdapter, ProviderError
from llm_batch_accelerator.providers.openai import DEFAULT_MAX_ARCHIVE_BYTES

_HIDDEN_503_MARKERS = ("503", "overloaded", "server_error", "service_unavailable")


def _percentile(sorted_values: list[float], q: float) -> float | None:
    """Compute linear-interpolated quantile q in [0.0, 1.0] on a pre-sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _is_hidden_503_record(record: dict[str, Any]) -> bool:
    response = record.get("response")
    if isinstance(response, dict):
        if response.get("status_code") == 503:
            return True
        body = response.get("body")
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                haystack = " ".join(
                    str(err.get(k, "")) for k in ("code", "type", "message")
                ).lower()
                if any(marker in haystack for marker in _HIDDEN_503_MARKERS):
                    return True

    err_top = record.get("error")
    if isinstance(err_top, dict):
        haystack = " ".join(
            str(err_top.get(k, "")) for k in ("code", "type", "message")
        ).lower()
        if any(marker in haystack for marker in _HIDDEN_503_MARKERS):
            return True

    return False


def _extract_model_from_output(record: dict[str, Any]) -> str | None:
    response = record.get("response")
    if isinstance(response, dict):
        body = response.get("body")
        if isinstance(body, dict):
            model = body.get("model")
            if isinstance(model, str) and model.strip():
                return model.strip()
    body = record.get("body")
    if isinstance(body, dict):
        model = body.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return None


def _drop_partial_trailing_line(text: str) -> str:
    """Drop an incomplete trailing line created when a download hit max_bytes."""
    if not text or text.endswith("\n"):
        return text
    if "\n" not in text:
        return ""
    return text.rsplit("\n", 1)[0]


def inspect_dirty_archive_text(
    batch: RemoteBatchInfo,
    *,
    error_text: str = "",
    output_text: str = "",
    output_truncated: bool = False,
    error_truncated: bool = False,
) -> ArchiveInspectionSample:
    """Inspect downloaded error/output JSONL text for dirty-archive anomalies."""
    error_lines = 0
    hidden_503_lines = 0
    malformed_json_lines = 0
    output_lines = 0
    detected_models: list[str] = []
    seen_models: set[str] = set()

    parsed_error_text = _drop_partial_trailing_line(error_text) if error_truncated else error_text
    parsed_output_text = _drop_partial_trailing_line(output_text) if output_truncated else output_text

    for raw_line in parsed_error_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        error_lines += 1
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            malformed_json_lines += 1
            continue
        if not isinstance(parsed, dict):
            malformed_json_lines += 1
            continue
        if _is_hidden_503_record(parsed):
            hidden_503_lines += 1

    for raw_line in parsed_output_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        output_lines += 1
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            malformed_json_lines += 1
            continue
        if not isinstance(parsed, dict):
            malformed_json_lines += 1
            continue
        model = _extract_model_from_output(parsed)
        if model and model not in seen_models:
            seen_models.add(model)
            detected_models.append(model)

    stale_count_mismatch = False
    if parsed_output_text.strip():
        if output_truncated:
            if output_lines > batch.request_counts.completed:
                stale_count_mismatch = True
        elif output_lines != batch.request_counts.completed:
            stale_count_mismatch = True

    if parsed_error_text.strip():
        if error_truncated:
            if error_lines > batch.request_counts.failed or (
                hidden_503_lines > 0 and batch.request_counts.failed == 0
            ):
                stale_count_mismatch = True
        elif error_lines != batch.request_counts.failed or (
            hidden_503_lines > 0 and batch.request_counts.failed == 0
        ):
            stale_count_mismatch = True

    return ArchiveInspectionSample(
        batch_id=batch.batch_id,
        status=batch.status,
        error_lines=error_lines,
        hidden_503_lines=hidden_503_lines,
        malformed_json_lines=malformed_json_lines,
        output_lines=output_lines,
        output_truncated=output_truncated,
        error_truncated=error_truncated,
        stale_count_mismatch=stale_count_mismatch,
        detected_models=detected_models,
    )


def _matches_filter(value: str | None, pattern: str | None) -> bool:
    if pattern is None:
        return True
    if not value:
        return False
    target = pattern.strip().lower()
    candidate = value.strip().lower()
    return target == candidate or target in candidate


def compute_audit_report(
    batches: Sequence[RemoteBatchInfo],
    *,
    provider: str = "openai",
    lookback_days: int = 30,
    since_ts: int | None = None,
    fetch_limit: int | None = None,
    truncated_by_limit: bool = False,
    endpoint_filter: str | None = None,
    model_filter: str | None = None,
    policy: TailCutPolicy | None = None,
    sync_budget: SyncBudget | None = None,
    archive_samples: Sequence[ArchiveInspectionSample] | None = None,
    generated_at: datetime | None = None,
) -> AuditReport:
    """Compute historical batch statistics and transparent tail-cut projections."""
    active_policy = policy or TailCutPolicy.balanced()
    active_budget = sync_budget or SyncBudget.parse("1%")
    now = generated_at or datetime.now(UTC)

    filtered = [
        b
        for b in batches
        if _matches_filter(b.endpoint, endpoint_filter)
        and _matches_filter(b.model, model_filter)
    ]

    status_counts: dict[str, int] = {}
    total_requests = 0
    completed_requests = 0
    failed_requests = 0
    unfinished_requests = 0
    turnaround_hours: list[float] = []
    expired_batches: list[RemoteBatchInfo] = []
    slow_completed_count = 0
    in_flight_batches_count = 0
    in_flight_high_completion_count = 0
    in_flight_tail_cut_candidates = 0
    cancelled_high_completion_count = 0
    small_slow_durations: list[float] = []
    small_slow_requests_count = 0
    oldest_created_at: int | None = None

    now_ts = now.timestamp()
    for batch in filtered:
        status_counts[batch.status] = status_counts.get(batch.status, 0) + 1
        total_requests += batch.request_counts.total
        completed_requests += batch.request_counts.completed
        failed_requests += batch.request_counts.failed
        unfinished_requests += batch.request_counts.unfinished

        if batch.created_at is not None and (
            oldest_created_at is None or batch.created_at < oldest_created_at
        ):
            oldest_created_at = batch.created_at

        dur_sec = batch.duration_seconds
        dur_h = dur_sec / 3600.0 if dur_sec is not None else None
        if batch.status in {"completed", "expired"} and dur_h is not None:
            turnaround_hours.append(dur_h)
        if batch.status == "completed" and dur_h is not None:
            if dur_h > 6.0:
                slow_completed_count += 1
            if 0 < batch.request_counts.total <= 25 and dur_h >= 1.0:
                small_slow_durations.append(dur_h)
                small_slow_requests_count += batch.request_counts.total
        if batch.status == "expired":
            expired_batches.append(batch)
        if batch.status == "cancelled" and (
            batch.request_counts.total > 0
            and batch.request_counts.unfinished > 0
            and batch.request_counts.completion_ratio >= 0.95
        ):
            cancelled_high_completion_count += 1
        if batch.status in {"validating", "in_progress", "finalizing", "cancelling"}:
            in_flight_batches_count += 1
            if (
                batch.status in {"in_progress", "finalizing"}
                and batch.request_counts.total > 0
                and batch.request_counts.unfinished > 0
            ):
                ratio = batch.request_counts.completion_ratio
                if ratio >= 0.95:
                    in_flight_high_completion_count += 1
                if (
                    active_policy.mode != "off"
                    and active_policy.tiers
                    and batch.created_at is not None
                ):
                    age_minutes = max((now_ts - batch.created_at) / 60.0, 0.0)
                    if any(
                        age_minutes >= tier.min_age_minutes
                        and ratio >= tier.min_completion_ratio
                        for tier in active_policy.tiers
                    ):
                        in_flight_tail_cut_candidates += 1

    actual_coverage_hours = (
        round(max((now_ts - oldest_created_at) / 3600.0, 0.0), 2)
        if oldest_created_at is not None
        else None
    )
    small_slow_avg_hours = (
        round(sum(small_slow_durations) / len(small_slow_durations), 2)
        if small_slow_durations
        else None
    )

    turnaround_hours.sort()
    p50 = _percentile(turnaround_hours, 0.50)
    p90 = _percentile(turnaround_hours, 0.90)
    p99 = _percentile(turnaround_hours, 0.99)

    total_batches = len(filtered)
    expired_count = len(expired_batches)
    expired_rate = (expired_count / total_batches) if total_batches > 0 else 0.0

    expired_ratios = [
        b.request_counts.completion_ratio
        for b in expired_batches
        if b.request_counts.total > 0
    ]
    expired_median_ratio = (
        statistics.median(expired_ratios) if expired_ratios else None
    )
    expired_high_completion = sum(1 for r in expired_ratios if r >= 0.95)

    completed_hours = sorted(
        b.duration_seconds / 3600.0
        for b in filtered
        if b.status == "completed" and b.duration_seconds is not None
    )
    completed_p50 = _percentile(completed_hours, 0.50)
    baseline_hours = completed_p50 if completed_p50 is not None else 4.0
    estimated_locked_hours = sum(
        max(((b.duration_seconds or 86400.0) / 3600.0) - baseline_hours, 0.0)
        for b in expired_batches
    )

    # Modeled Tail-Cut + Hybrid Sync projection
    if active_policy.mode == "off" or not active_policy.tiers:
        avoidable_expired: list[RemoteBatchInfo] = []
        min_tier_age_hours = 24.0
        max_tier_age_hours = 24.0
    else:
        min_tier_ratio = min(t.min_completion_ratio for t in active_policy.tiers)
        min_tier_age_hours = min(t.min_age_minutes / 60.0 for t in active_policy.tiers)
        max_tier_age_hours = max(t.min_age_minutes / 60.0 for t in active_policy.tiers)
        avoidable_expired = [
            b
            for b in expired_batches
            if b.request_counts.total > 0
            and b.request_counts.completion_ratio >= min_tier_ratio
        ]

    remaining_for_sync = 0
    if not active_budget.is_zero and active_policy.mode != "off":
        for b in avoidable_expired:
            rem = b.request_counts.unfinished
            if rem <= 0 or b.request_counts.total <= 0:
                continue
            rem_ratio = rem / b.request_counts.total
            if rem_ratio <= active_budget.max_tail_ratio and rem <= active_budget.max_tail_items:
                remaining_for_sync += rem

    extra_sync_ratio = (remaining_for_sync / total_requests) if total_requests > 0 else 0.0
    if active_budget.max_extra_cost_ratio is not None:
        within_budget = extra_sync_ratio <= active_budget.max_extra_cost_ratio
    else:
        within_budget = True

    saved_low = sum(
        max(((b.duration_seconds or 86400.0) / 3600.0) - max_tier_age_hours, 0.0)
        for b in avoidable_expired
    )
    saved_high = sum(
        max(((b.duration_seconds or 86400.0) / 3600.0) - min_tier_age_hours, 0.0)
        for b in avoidable_expired
    )
    saved_high = max(saved_high, saved_low)

    total_hist_hours = sum(turnaround_hours)
    if total_hist_hours > 0.0 and avoidable_expired:
        speedup_low = max(total_hist_hours / max(total_hist_hours - saved_low, 0.1), 1.0)
        speedup_high = max(
            total_hist_hours / max(total_hist_hours - saved_high, 0.1),
            speedup_low,
        )
    else:
        speedup_low = 1.0
        speedup_high = 1.0

    assumptions = [
        "Provider list APIs expose lifecycle timestamps and final request_counts, not minute-by-minute progress curves.",
        (
            f"Projected hours saved bound tail-cuts between {min_tier_age_hours:.1f}h and "
            f"{max_tier_age_hours:.1f}h against observed terminal durations for policy '{active_policy.preset_name}'."
        ),
        "Extra sync spend ratio assumes uniform average tokens per request (sync pricing = 2x batch pricing).",
        "Run `lba run ... --tail-cut shadow` to record local progress samples for exact trajectory replay.",
    ]

    projection = AuditProjection(
        policy_name=active_policy.preset_name,
        sync_budget_spec=active_budget.spec,
        expired_batches_avoidable=len(avoidable_expired),
        total_expired_batches=expired_count,
        estimated_straggler_hours_saved_low=round(saved_low, 2),
        estimated_straggler_hours_saved_high=round(saved_high, 2),
        estimated_speedup_low=round(speedup_low, 2),
        estimated_speedup_high=round(speedup_high, 2),
        remaining_requests_for_sync=remaining_for_sync,
        extra_sync_request_ratio=round(extra_sync_ratio, 6),
        within_sync_budget=within_budget,
        assumptions=assumptions,
    )

    worst_sorted = sorted(
        filtered,
        key=lambda b: (
            0 if b.status == "expired" else (1 if b.status == "failed" else 2),
            -(b.duration_seconds or 0.0),
            -b.request_counts.unfinished,
        ),
    )[:10]

    worst_summaries = [
        AuditBatchSummary(
            batch_id=b.batch_id,
            status=b.status,
            endpoint=b.endpoint,
            model=b.model,
            created_at=b.created_at,
            duration_hours=(
                round(b.duration_seconds / 3600.0, 2)
                if b.duration_seconds is not None
                else None
            ),
            total_requests=b.request_counts.total,
            completed_requests=b.request_counts.completed,
            failed_requests=b.request_counts.failed,
            unfinished_requests=b.request_counts.unfinished,
            completion_ratio=round(b.request_counts.completion_ratio, 4),
        )
        for b in worst_sorted
    ]

    return AuditReport(
        provider=provider,
        generated_at=now,
        lookback_days=lookback_days,
        since_ts=since_ts,
        fetch_limit=fetch_limit,
        truncated_by_limit=truncated_by_limit,
        actual_coverage_hours=actual_coverage_hours,
        endpoint_filter=endpoint_filter,
        model_filter=model_filter,
        total_batches=total_batches,
        total_requests=total_requests,
        completed_requests=completed_requests,
        failed_requests=failed_requests,
        unfinished_requests=unfinished_requests,
        status_counts=status_counts,
        turnaround_p50_hours=round(p50, 2) if p50 is not None else None,
        turnaround_p90_hours=round(p90, 2) if p90 is not None else None,
        turnaround_p99_hours=round(p99, 2) if p99 is not None else None,
        expired_batches_count=expired_count,
        expired_rate=round(expired_rate, 4),
        expired_median_completion_ratio=(
            round(expired_median_ratio, 4) if expired_median_ratio is not None else None
        ),
        expired_high_completion_count=expired_high_completion,
        estimated_locked_batch_hours=round(estimated_locked_hours, 2),
        slow_completed_batches_count=slow_completed_count,
        in_flight_batches_count=in_flight_batches_count,
        in_flight_high_completion_count=in_flight_high_completion_count,
        in_flight_tail_cut_candidates=in_flight_tail_cut_candidates,
        cancelled_high_completion_count=cancelled_high_completion_count,
        small_slow_batches_count=len(small_slow_durations),
        small_slow_requests_count=small_slow_requests_count,
        small_slow_avg_hours=small_slow_avg_hours,
        projection=projection,
        archive_samples=list(archive_samples or []),
        worst_batches=worst_summaries,
    )


class BatchAuditor:
    """High-level read-only auditor coordinating provider fetch and archive sampling."""

    def __init__(self, adapter: ProviderBatchAdapter) -> None:
        self.adapter = adapter

    async def audit(
        self,
        *,
        days: int = 30,
        since_ts: int | None = None,
        limit: int = 500,
        endpoint_filter: str | None = None,
        model_filter: str | None = None,
        policy: TailCutPolicy | None = None,
        sync_budget: SyncBudget | None = None,
        inspect_archives: int = 0,
        sample_max_bytes: int = DEFAULT_MAX_ARCHIVE_BYTES,
        now: datetime | None = None,
    ) -> AuditReport:
        """Fetch recent batches, optionally sample dirty archives, and return an AuditReport."""
        current_time = now or datetime.now(UTC)
        resolved_since = since_ts
        if resolved_since is None and days > 0:
            resolved_since = int((current_time - timedelta(days=days)).timestamp())

        batches = await self.adapter.list_batches(limit=limit, since_ts=resolved_since)
        oldest_ts = min(
            (b.created_at for b in batches if b.created_at is not None),
            default=None,
        )
        truncated_by_limit = bool(
            len(batches) >= limit
            and (resolved_since is None or (oldest_ts is not None and oldest_ts > resolved_since))
        )

        samples: list[ArchiveInspectionSample] = []
        if inspect_archives > 0 and batches:
            candidates = sorted(
                (
                    b
                    for b in batches
                    if (b.error_file_id or b.output_file_id)
                    and _matches_filter(b.endpoint, endpoint_filter)
                ),
                key=lambda b: (
                    0
                    if b.status in {"expired", "cancelled"}
                    else (1 if b.status == "failed" else 2),
                    -(b.duration_seconds or 0.0),
                ),
            )[:inspect_archives]

            for candidate in candidates:
                err_text = ""
                out_text = ""
                if candidate.error_file_id:
                    try:
                        err_text = await self.adapter.download_file_text(
                            candidate.error_file_id,
                            max_bytes=sample_max_bytes,
                        )
                    except ProviderError:
                        err_text = ""
                if candidate.output_file_id:
                    try:
                        out_text = await self.adapter.download_file_text(
                            candidate.output_file_id,
                            max_bytes=sample_max_bytes,
                        )
                    except ProviderError:
                        out_text = ""

                err_truncated = bool(err_text) and len(err_text.encode("utf-8")) >= sample_max_bytes
                out_truncated = bool(out_text) and len(out_text.encode("utf-8")) >= sample_max_bytes
                sample = inspect_dirty_archive_text(
                    candidate,
                    error_text=err_text,
                    output_text=out_text,
                    output_truncated=out_truncated,
                    error_truncated=err_truncated,
                )
                samples.append(sample)
                if sample.detected_models and candidate.model is None:
                    candidate.model = sample.detected_models[0]

        return compute_audit_report(
            batches,
            provider=self.adapter.provider_name,
            lookback_days=days,
            since_ts=resolved_since,
            fetch_limit=limit,
            truncated_by_limit=truncated_by_limit,
            endpoint_filter=endpoint_filter,
            model_filter=model_filter,
            policy=policy,
            sync_budget=sync_budget,
            archive_samples=samples,
            generated_at=current_time,
        )
