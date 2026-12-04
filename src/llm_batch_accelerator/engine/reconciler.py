"""Dirty-archive reconciler for completed, cancelled, expired, and failed batches."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from llm_batch_accelerator.models.events import EngineEvent
from llm_batch_accelerator.models.requests import ErrorDetail, ItemSource, TokenUsage
from llm_batch_accelerator.models.state import (
    CachedResultRecord,
    ItemRecord,
    RemoteBatchRecord,
)

_RETRYABLE_MARKERS = (
    "503",
    "502",
    "504",
    "500",
    "429",
    "overloaded",
    "server_error",
    "service_unavailable",
    "rate_limit",
    "batch_expired",
    "expired",
    "cancelled",
)


def _extract_usage(body: dict[str, Any] | None) -> TokenUsage | None:
    if not isinstance(body, dict):
        return None
    raw = body.get("usage")
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens")
    if not isinstance(prompt, int):
        prompt = raw.get("input_tokens") if isinstance(raw.get("input_tokens"), int) else 0
    completion = raw.get("completion_tokens")
    if not isinstance(completion, int):
        completion = raw.get("output_tokens") if isinstance(raw.get("output_tokens"), int) else 0
    total = raw.get("total_tokens")
    if not isinstance(total, int):
        total = prompt + completion
    return TokenUsage(
        prompt_tokens=max(prompt, 0),
        completion_tokens=max(completion, 0),
        total_tokens=max(total, 0),
    )


def _parse_error_record(record: dict[str, Any], *, default_status: int | None = None) -> ErrorDetail:
    response = record.get("response")
    status_code = default_status
    err_obj: dict[str, Any] | None = None

    if isinstance(response, dict):
        if isinstance(response.get("status_code"), int):
            status_code = response["status_code"]
        body = response.get("body")
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err_obj = body["error"]

    if err_obj is None and isinstance(record.get("error"), dict):
        err_obj = record["error"]

    code = str(err_obj["code"]) if err_obj and err_obj.get("code") is not None else None
    err_type = str(err_obj["type"]) if err_obj and err_obj.get("type") is not None else None
    message = (
        str(err_obj["message"])
        if err_obj and err_obj.get("message")
        else f"Batch item error (status={status_code or 'unknown'})"
    )

    haystack = f"{status_code or ''} {code or ''} {err_type or ''} {message}".lower()
    retryable = (
        (status_code is not None and (status_code == 429 or status_code >= 500))
        or any(marker in haystack for marker in _RETRYABLE_MARKERS)
    )
    return ErrorDetail(
        code=code,
        type=err_type,
        message=message,
        status_code=status_code,
        retryable=retryable,
    )


@dataclass(slots=True)
class ReconciledItemOutcome:
    """Normalized outcome for one member item after archive reconciliation."""

    run_id: str
    custom_id: str
    request_hash: str
    state: str  # "completed" | "failed"
    source: ItemSource
    status_code: int | None = None
    body: dict[str, Any] | None = None
    error: ErrorDetail | None = None
    usage: TokenUsage | None = None


@dataclass(slots=True)
class ReconciliationResult:
    """Structured result from reconciling one remote batch's output and error files."""

    outcomes: list[ReconciledItemOutcome] = field(default_factory=list)
    cache_records: list[CachedResultRecord] = field(default_factory=list)
    retry_keys: list[tuple[str, str]] = field(default_factory=list)
    malformed_lines: int = 0
    hidden_503_lines: int = 0
    output_lines: int = 0
    error_lines: int = 0
    stale_count_mismatch: bool = False
    events: list[EngineEvent] = field(default_factory=list)


class DirtyArchiveReconciler:
    """Safely reconciles unordered, truncated, or count-stale batch archives."""

    def reconcile(
        self,
        batch: RemoteBatchRecord,
        members: Sequence[ItemRecord],
        *,
        output_text: str = "",
        error_text: str = "",
        max_item_attempts: int = 4,
        now: datetime,
    ) -> ReconciliationResult:
        """Parse output + error JSONL defensively and partition winners vs retryable deltas."""
        result = ReconciliationResult()

        by_custom_id: dict[str, list[ItemRecord]] = {}
        by_hash: dict[str, list[ItemRecord]] = {}
        for item in members:
            by_custom_id.setdefault(item.custom_id, []).append(item)
            by_hash.setdefault(item.request_hash, []).append(item)

        resolved_keys: set[tuple[str, str]] = set()
        seen_hashes_cached: set[str] = set()

        # 1. Parse output lines (winners take precedence)
        for raw_line in output_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            result.output_lines += 1
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                result.malformed_lines += 1
                continue
            if not isinstance(parsed, dict):
                result.malformed_lines += 1
                continue

            cid = parsed.get("custom_id")
            if not isinstance(cid, str):
                result.malformed_lines += 1
                continue

            response = parsed.get("response")
            err_field = parsed.get("error")
            status_code = (
                response.get("status_code")
                if isinstance(response, dict) and isinstance(response.get("status_code"), int)
                else 200
            )

            matched_items = by_custom_id.get(cid, [])
            if not matched_items:
                continue

            # Expand to any adopted items sharing the same request_hash
            req_hashes = {m.request_hash for m in matched_items}
            affected: list[ItemRecord] = []
            for h in req_hashes:
                affected.extend(by_hash.get(h, []))

            if err_field is not None or status_code >= 400:
                err_detail = _parse_error_record(parsed, default_status=status_code)
                if err_detail.retryable:
                    result.hidden_503_lines += 1 if status_code == 503 else 0
                    for m in affected:
                        key = (m.run_id, m.custom_id)
                        if key not in resolved_keys and m.attempt_count >= max_item_attempts:
                            resolved_keys.add(key)
                            result.outcomes.append(
                                ReconciledItemOutcome(
                                    run_id=m.run_id,
                                    custom_id=m.custom_id,
                                    request_hash=m.request_hash,
                                    state="failed",
                                    source="batch" if m.run_id == batch.origin_run_id else "adopted_inflight",
                                    status_code=status_code,
                                    error=err_detail,
                                )
                            )
                else:
                    for m in affected:
                        key = (m.run_id, m.custom_id)
                        if key not in resolved_keys:
                            resolved_keys.add(key)
                            result.outcomes.append(
                                ReconciledItemOutcome(
                                    run_id=m.run_id,
                                    custom_id=m.custom_id,
                                    request_hash=m.request_hash,
                                    state="failed",
                                    source="batch" if m.run_id == batch.origin_run_id else "adopted_inflight",
                                    status_code=status_code,
                                    error=err_detail,
                                )
                            )
                continue

            body = response.get("body") if isinstance(response, dict) else parsed.get("body")
            if not isinstance(body, dict):
                body = {"data": body} if body is not None else {}
            usage = _extract_usage(body)

            for m in affected:
                key = (m.run_id, m.custom_id)
                if key in resolved_keys:
                    continue
                resolved_keys.add(key)
                src: ItemSource = "batch" if m.run_id == batch.origin_run_id else "adopted_inflight"
                result.outcomes.append(
                    ReconciledItemOutcome(
                        run_id=m.run_id,
                        custom_id=m.custom_id,
                        request_hash=m.request_hash,
                        state="completed",
                        source=src,
                        status_code=status_code,
                        body=body,
                        usage=usage,
                    )
                )
                if m.request_hash not in seen_hashes_cached:
                    seen_hashes_cached.add(m.request_hash)
                    result.cache_records.append(
                        CachedResultRecord(
                            provider=batch.provider,
                            request_hash=m.request_hash,
                            status_code=status_code,
                            body=body,
                            usage=usage,
                            source_batch_id=batch.provider_batch_id,
                            created_at=now,
                        )
                    )

        # 2. Parse error lines
        for raw_line in error_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            result.error_lines += 1
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                result.malformed_lines += 1
                continue
            if not isinstance(parsed, dict):
                result.malformed_lines += 1
                continue

            cid = parsed.get("custom_id")
            if not isinstance(cid, str):
                result.malformed_lines += 1
                continue

            err_detail = _parse_error_record(parsed)
            if err_detail.retryable:
                result.hidden_503_lines += 1

            matched_items = by_custom_id.get(cid, [])
            for m in matched_items:
                key = (m.run_id, m.custom_id)
                if key in resolved_keys:
                    continue
                if not err_detail.retryable or m.attempt_count >= max_item_attempts:
                    resolved_keys.add(key)
                    src = "batch" if m.run_id == batch.origin_run_id else "adopted_inflight"
                    result.outcomes.append(
                        ReconciledItemOutcome(
                            run_id=m.run_id,
                            custom_id=m.custom_id,
                            request_hash=m.request_hash,
                            state="failed",
                            source=src,
                            status_code=err_detail.status_code,
                            error=err_detail,
                        )
                    )

        # 3. Any remaining unresolved items return to pending (or fail if terminal max attempts)
        for m in members:
            if m.state in {"completed", "failed", "cancelled", "cached"}:
                continue
            key = (m.run_id, m.custom_id)
            if key in resolved_keys:
                continue
            if m.attempt_count >= max_item_attempts:
                result.outcomes.append(
                    ReconciledItemOutcome(
                        run_id=m.run_id,
                        custom_id=m.custom_id,
                        request_hash=m.request_hash,
                        state="failed",
                        source="batch" if m.run_id == batch.origin_run_id else "adopted_inflight",
                        error=ErrorDetail(
                            code="max_attempts_exceeded",
                            message=(
                                f"Item unresolved in remote batch {batch.provider_batch_id} "
                                f"({batch.remote_status}) past max attempts ({max_item_attempts})."
                            ),
                            retryable=False,
                        ),
                    )
                )
            else:
                result.retry_keys.append(key)

        if output_text.strip() and result.output_lines != batch.completed_requests:
            result.stale_count_mismatch = True
        if error_text.strip() and (
            result.error_lines != batch.failed_requests
            or (result.hidden_503_lines > 0 and batch.failed_requests == 0)
        ):
            result.stale_count_mismatch = True

        result.events.append(
            EngineEvent(
                run_id=batch.origin_run_id,
                event_type="archive_reconciled",
                provider_batch_id=batch.provider_batch_id,
                message=(
                    f"Reconciled batch {batch.provider_batch_id} ({batch.remote_status}): "
                    f"outcomes={len(result.outcomes)}, retry_delta={len(result.retry_keys)}, "
                    f"malformed={result.malformed_lines}, hidden_503={result.hidden_503_lines}."
                ),
                details={
                    "remote_status": batch.remote_status,
                    "outcomes": len(result.outcomes),
                    "retry_delta": len(result.retry_keys),
                    "malformed_lines": result.malformed_lines,
                    "hidden_503_lines": result.hidden_503_lines,
                    "stale_count_mismatch": result.stale_count_mismatch,
                },
                created_at=now,
            )
        )
        return result
