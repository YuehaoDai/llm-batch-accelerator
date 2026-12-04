"""Unit tests for audit analytics, dirty-archive sampling, and policy parsing."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

from llm_batch_accelerator.engine.auditor import (
    BatchAuditor,
    compute_audit_report,
    inspect_dirty_archive_text,
)
from llm_batch_accelerator.models.events import BatchRequestCounts, RemoteBatchInfo
from llm_batch_accelerator.models.policies import SyncBudget, TailCutPolicy


def test_sync_budget_parse_variants() -> None:
    b_pct = SyncBudget.parse("1.5%")
    assert b_pct.max_extra_cost_ratio == pytest.approx(0.015)

    b_zero = SyncBudget.parse("0")
    assert b_zero.is_zero
    assert b_zero.max_extra_cost_ratio == 0.0

    b_usd = SyncBudget.parse("$12.5")
    assert b_usd.max_extra_cost_usd == pytest.approx(12.5)
    assert b_usd.max_extra_cost_ratio is None

    b_req = SyncBudget.parse("300req")
    assert b_req.max_tail_items == 300
    assert b_req.max_extra_cost_ratio is None

    for invalid in ("", "abc", "150%", "-1%"):
        with pytest.raises(ValueError):
            SyncBudget.parse(invalid)


def test_tail_cut_policy_presets() -> None:
    balanced = TailCutPolicy.from_preset("balanced")
    assert balanced.mode == "active"
    assert len(balanced.tiers) == 3

    shadow = TailCutPolicy.shadow()
    assert shadow.mode == "shadow"

    with pytest.raises(ValueError, match="Unknown tail-cut policy"):
        TailCutPolicy.from_preset("nonexistent")


def test_compute_audit_report_empty_dataset() -> None:
    report = compute_audit_report([], generated_at=datetime(2026, 12, 4, tzinfo=UTC))
    assert report.total_batches == 0
    assert report.expired_rate == 0.0
    assert report.turnaround_p50_hours is None
    assert report.projection.estimated_speedup_low == 1.0
    assert report.projection.estimated_speedup_high == 1.0


def test_compute_audit_report_heavy_expired_tail() -> None:
    batches = [
        RemoteBatchInfo(
            batch_id="b_fast_1",
            status="completed",
            endpoint="/v1/chat/completions",
            created_at=0,
            completed_at=4 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=1000, failed=0),
            model="gpt-4o-mini",
        ),
        RemoteBatchInfo(
            batch_id="b_fast_2",
            status="completed",
            endpoint="/v1/chat/completions",
            created_at=0,
            completed_at=8 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=1000, failed=0),
            model="gpt-4o-mini",
        ),
        RemoteBatchInfo(
            batch_id="b_exp_1",
            status="expired",
            endpoint="/v1/chat/completions",
            created_at=0,
            expired_at=24 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=992, failed=0),
            model="gpt-4o-mini",
        ),
        RemoteBatchInfo(
            batch_id="b_exp_2",
            status="expired",
            endpoint="/v1/chat/completions",
            created_at=0,
            expired_at=24 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=988, failed=0),
            model="gpt-4o-mini",
        ),
    ]

    report = compute_audit_report(
        batches,
        policy=TailCutPolicy.balanced(),
        sync_budget=SyncBudget.parse("1%"),
        generated_at=datetime(2026, 12, 4, tzinfo=UTC),
    )

    assert report.total_batches == 4
    assert report.expired_batches_count == 2
    assert report.expired_rate == pytest.approx(0.5)
    assert report.expired_median_completion_ratio == pytest.approx(0.99)
    assert report.expired_high_completion_count == 2
    assert report.slow_completed_batches_count == 1
    assert report.turnaround_p50_hours == pytest.approx(16.0)
    assert report.projection.expired_batches_avoidable == 2
    assert report.projection.remaining_requests_for_sync == 20
    assert report.projection.extra_sync_request_ratio == pytest.approx(20 / 4000)
    assert report.projection.within_sync_budget is True
    assert report.projection.estimated_speedup_high >= report.projection.estimated_speedup_low > 1.0
    assert report.worst_batches[0].status == "expired"


def test_inspect_dirty_archive_text_detects_anomalies() -> None:
    batch = RemoteBatchInfo(
        batch_id="b_dirty",
        status="expired",
        endpoint="/v1/chat/completions",
        request_counts=BatchRequestCounts(total=10, completed=5, failed=0),
    )
    err_text = "\n".join(
        [
            json.dumps({"custom_id": "id-1", "response": {"status_code": 503}}),
            json.dumps({"custom_id": "id-2", "error": {"code": "server_error", "message": "Overloaded"}}),
            '{"custom_id": "id-3", "truncated":',
        ]
    )
    out_text = "\n".join(
        [
            json.dumps({"custom_id": "id-4", "response": {"body": {"model": "gpt-4o-mini-2024-07-18"}}}),
            json.dumps({"custom_id": "id-5", "response": {"body": {"model": "gpt-4o-mini-2024-07-18"}}}),
        ]
    )

    sample = inspect_dirty_archive_text(batch, error_text=err_text, output_text=out_text)
    assert sample.error_lines == 3
    assert sample.hidden_503_lines == 2
    assert sample.malformed_json_lines == 1
    assert sample.output_lines == 2
    assert sample.stale_count_mismatch is True
    assert sample.detected_models == ["gpt-4o-mini-2024-07-18"]


class _FakeAdapter:
    provider_name = "openai"

    def __init__(self, batches: list[RemoteBatchInfo], files: dict[str, str]) -> None:
        self._batches = batches
        self._files = files

    async def list_batches(self, *, limit: int = 100, since_ts: int | None = None) -> list[RemoteBatchInfo]:
        _ = (limit, since_ts)
        return list(self._batches)

    async def get_batch(self, batch_id: str) -> RemoteBatchInfo:
        raise NotImplementedError(batch_id)

    async def download_file_text(self, file_id: str, *, max_bytes: int | None = None) -> str:
        _ = max_bytes
        return self._files.get(file_id, "")

    async def aclose(self) -> None:
        return None


def test_batch_auditor_archive_sampling_enriches_model_filter() -> None:
    batches = [
        RemoteBatchInfo(
            batch_id="b_exp",
            status="expired",
            endpoint="/v1/chat/completions",
            created_at=100,
            expired_at=100 + 24 * 3600,
            output_file_id="file_out_1",
            error_file_id="file_err_1",
            request_counts=BatchRequestCounts(total=100, completed=98, failed=0),
        ),
        RemoteBatchInfo(
            batch_id="b_other",
            status="completed",
            endpoint="/v1/embeddings",
            created_at=100,
            completed_at=2000,
            output_file_id="file_out_2",
            request_counts=BatchRequestCounts(total=50, completed=50, failed=0),
        ),
    ]
    files = {
        "file_out_1": json.dumps({"custom_id": "1", "response": {"body": {"model": "gpt-4o-mini"}}}) + "\n",
        "file_err_1": json.dumps({"custom_id": "2", "response": {"status_code": 503}}) + "\n",
    }

    auditor = BatchAuditor(_FakeAdapter(batches, files))
    report = asyncio.run(
        auditor.audit(
            days=30,
            model_filter="gpt-4o-mini",
            inspect_archives=1,
            now=datetime(2026, 12, 4, tzinfo=UTC),
        )
    )

    assert report.total_batches == 1
    assert report.worst_batches[0].batch_id == "b_exp"
    assert len(report.archive_samples) == 1
    assert report.archive_samples[0].hidden_503_lines == 1


def test_inspect_dirty_archive_text_handles_sampling_truncation_cleanly() -> None:
    batch = RemoteBatchInfo(
        batch_id="b_big",
        status="cancelled",
        endpoint="/v1/responses",
        request_counts=BatchRequestCounts(total=5000, completed=4999, failed=0),
    )
    valid_line = json.dumps({"custom_id": "id-1", "response": {"body": {"model": "gpt-4o-mini"}}})
    # Simulate 5MB cap slicing mid-line on the second JSON line
    out_text = valid_line + '\n{"custom_id": "id-2", "partial": '

    sample = inspect_dirty_archive_text(
        batch,
        output_text=out_text,
        output_truncated=True,
    )
    assert sample.output_truncated is True
    assert sample.output_lines == 1
    assert sample.malformed_json_lines == 0
    assert sample.stale_count_mismatch is False

    # If error file ALSO has hidden 503 while failed==0, stale_count_mismatch MUST still trigger
    sample_with_err = inspect_dirty_archive_text(
        batch,
        output_text=out_text,
        error_text=json.dumps({"custom_id": "id-3", "response": {"status_code": 503}}) + "\n",
        output_truncated=True,
    )
    assert sample_with_err.hidden_503_lines == 1
    assert sample_with_err.stale_count_mismatch is True


def test_audit_coverage_in_flight_radar_and_small_batch_opportunity() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    now_ts = int(now.timestamp())
    batches = [
        # In-flight batch matching balanced ultra tier (>=120m old, >=98% complete)
        RemoteBatchInfo(
            batch_id="b_inflight_tail",
            status="in_progress",
            endpoint="/v1/responses",
            created_at=now_ts - 3 * 3600,
            request_counts=BatchRequestCounts(total=100, completed=99, failed=0),
        ),
        # High-completion cancelled batch
        RemoteBatchInfo(
            batch_id="b_cancelled_hi",
            status="cancelled",
            endpoint="/v1/responses",
            created_at=now_ts - 4 * 3600,
            cancelled_at=now_ts,
            request_counts=BatchRequestCounts(total=5000, completed=4999, failed=0),
        ),
        # Small slow completed batch (<=25 reqs, >=1h)
        RemoteBatchInfo(
            batch_id="b_small_slow",
            status="completed",
            endpoint="/v1/responses",
            created_at=now_ts - 4 * 3600,
            completed_at=now_ts,
            request_counts=BatchRequestCounts(total=11, completed=11, failed=0),
        ),
    ]

    auditor = BatchAuditor(_FakeAdapter(batches, {}))
    report = asyncio.run(
        auditor.audit(
            days=7,
            limit=3,
            now=now,
        )
    )
    assert report.truncated_by_limit is True
    assert report.fetch_limit == 3
    assert report.actual_coverage_hours == pytest.approx(4.0)
    assert report.in_flight_batches_count == 1
    assert report.in_flight_high_completion_count == 1
    assert report.in_flight_tail_cut_candidates == 1
    assert report.cancelled_high_completion_count == 1
    assert report.small_slow_batches_count == 1
    assert report.small_slow_requests_count == 11
    assert report.small_slow_avg_hours == pytest.approx(4.0)
