"""Unit tests for TailCutEvaluator, DirtyArchiveReconciler, DynamicPacker, and DispatchJournal."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

from llm_batch_accelerator.engine.journal import DispatchJournal
from llm_batch_accelerator.engine.packer import DynamicPacker
from llm_batch_accelerator.engine.reconciler import DirtyArchiveReconciler
from llm_batch_accelerator.engine.tail_cut import TailCutEvaluator
from llm_batch_accelerator.models.events import BatchRequestCounts, RemoteBatchInfo
from llm_batch_accelerator.models.policies import PackagingPolicy, TailCutPolicy
from llm_batch_accelerator.models.state import (
    ItemRecord,
    ProgressSample,
    RemoteBatchRecord,
    RunRecord,
)
from llm_batch_accelerator.storage.sqlite import SQLiteStateStore


def test_tail_cut_evaluator_modes_and_lineage_cap() -> None:
    t0 = datetime(2026, 12, 4, 0, 0, tzinfo=UTC)
    batch = RemoteBatchRecord(
        provider="openai",
        intent_id="intent_1",
        provider_batch_id="batch_1",
        origin_run_id="run_1",
        endpoint="/v1/chat/completions",
        local_state="in_progress",
        remote_status="in_progress",
        total_requests=100,
        completed_requests=99,
        created_at=t0,
        updated_at=t0 + timedelta(minutes=150),
    )
    samples = [
        ProgressSample(
            provider="openai",
            provider_batch_id="batch_1",
            remote_status="in_progress",
            total_requests=100,
            completed_requests=99,
            failed_requests=0,
            sampled_at=t0 + timedelta(minutes=120),
        ),
        ProgressSample(
            provider="openai",
            provider_batch_id="batch_1",
            remote_status="in_progress",
            total_requests=100,
            completed_requests=99,
            failed_requests=0,
            sampled_at=t0 + timedelta(minutes=145),
        ),
    ]

    # Active balanced ultra tier triggers at age >= 120m, completion >= 98%, stall >= 20m
    active_eval = TailCutEvaluator(TailCutPolicy.balanced(mode="active"))
    d_active = active_eval.evaluate(batch, samples, now=t0 + timedelta(minutes=145))
    assert d_active.action == "cancel"
    assert d_active.tier_name == "ultra"

    # Shadow logs once without cancelling
    shadow_eval = TailCutEvaluator(TailCutPolicy.shadow("balanced"))
    d_shadow = shadow_eval.evaluate(batch, samples, now=t0 + timedelta(minutes=145))
    assert d_shadow.action == "shadow"

    # Lineage cap stops endless tail-cuts
    capped_batch = batch.model_copy(update={"lineage_tail_cuts": 3})
    d_capped = active_eval.evaluate(capped_batch, samples, now=t0 + timedelta(minutes=145))
    assert d_capped.action == "none"
    assert d_capped.reason == "lineage_tail_cut_cap_reached"


def test_dirty_archive_reconciler_handles_503_truncated_and_stale_counts() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    batch = RemoteBatchRecord(
        provider="openai",
        intent_id="i1",
        provider_batch_id="b1",
        origin_run_id="r1",
        endpoint="/v1/chat/completions",
        local_state="reconciling",
        remote_status="cancelled",
        total_requests=4,
        completed_requests=0,  # stale count!
        failed_requests=0,
        tail_cut_triggered=True,
        created_at=now,
        updated_at=now,
    )
    members = [
        ItemRecord(
            run_id="r1",
            custom_id=f"id-{i}",
            endpoint="/v1/chat/completions",
            body={"i": i},
            request_hash=f"h-{i}",
            attempt_count=1,
            created_at=now,
            updated_at=now,
        )
        for i in range(4)
    ]
    out_text = "\n".join(
        [
            json.dumps({"custom_id": "id-0", "response": {"status_code": 200, "body": {"ok": True}}}),
            '{"custom_id": "id-1", "truncated": ',  # malformed trailing line
        ]
    )
    err_text = "\n".join(
        [
            json.dumps({"custom_id": "id-1", "response": {"status_code": 503}}),
            json.dumps({"custom_id": "id-2", "error": {"code": "invalid_request", "message": "bad param"}, "response": {"status_code": 400}}),
        ]
    )

    res = DirtyArchiveReconciler().reconcile(
        batch,
        members,
        output_text=out_text,
        error_text=err_text,
        max_item_attempts=4,
        now=now,
    )
    by_id = {o.custom_id: o for o in res.outcomes}
    assert by_id["id-0"].state == "completed"
    assert by_id["id-2"].state == "failed"
    assert set(res.retry_keys) == {("r1", "id-1"), ("r1", "id-3")}
    assert res.malformed_lines == 1
    assert res.hidden_503_lines == 1
    assert res.stale_count_mismatch is True


def test_dirty_archive_reconciler_fails_omitted_item_past_max_attempts() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    batch = RemoteBatchRecord(
        provider="openai",
        intent_id="i_max",
        provider_batch_id="b_max",
        origin_run_id="r1",
        endpoint="/v1/chat/completions",
        local_state="reconciling",
        remote_status="completed",
        total_requests=1,
        completed_requests=0,
        failed_requests=0,
        created_at=now,
        updated_at=now,
    )
    members = [
        ItemRecord(
            run_id="r1",
            custom_id="missing-1",
            endpoint="/v1/chat/completions",
            body={"i": 1},
            request_hash="h-missing",
            attempt_count=4,
            created_at=now,
            updated_at=now,
        )
    ]

    res = DirtyArchiveReconciler().reconcile(
        batch,
        members,
        output_text="",
        error_text="",
        max_item_attempts=4,
        now=now,
    )
    assert res.retry_keys == []
    assert len(res.outcomes) == 1
    assert res.outcomes[0].state == "failed"
    assert res.outcomes[0].error is not None
    assert res.outcomes[0].error.code == "max_attempts_exceeded"


def test_dynamic_packer_slices_by_endpoint_and_count() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    items = [
        ItemRecord(
            run_id="r1",
            custom_id=f"c-{i}",
            endpoint="/v1/chat/completions" if i < 3 else "/v1/embeddings",
            body={"i": i},
            request_hash=f"h-{i}",
            estimated_tokens=100,
            created_at=now,
            updated_at=now,
        )
        for i in range(4)
    ]
    packer = DynamicPacker(PackagingPolicy(max_requests_per_batch=2, max_in_flight_batches=5))
    waves = packer.pack(items)
    assert len(waves) == 3
    assert [len(w.items) for w in waves] == [2, 1, 1]


class _JournalFakeAdapter:
    provider_name = "openai"

    def __init__(self, remote_batches: list[RemoteBatchInfo]) -> None:
        self._batches = remote_batches

    async def list_batches(self, *, limit: int = 100, since_ts: int | None = None):
        _ = (limit, since_ts)
        return list(self._batches)

    async def get_batch(self, batch_id: str):
        raise NotImplementedError(batch_id)

    async def download_file_text(self, file_id: str, *, max_bytes: int | None = None) -> str:
        _ = (file_id, max_bytes)
        return ""

    async def upload_batch_file(self, content: bytes, *, filename: str = "batch_input.jsonl") -> str:
        _ = (content, filename)
        return "file_1"

    async def create_batch(self, *, input_file_id: str, endpoint: str, metadata=None, completion_window="24h"):
        raise NotImplementedError

    async def cancel_batch(self, batch_id: str):
        raise NotImplementedError(batch_id)

    async def execute_sync_request(self, *, endpoint: str, body: dict, method: str = "POST"):
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


def test_dispatch_journal_recovers_adopted_and_aborted_intents() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    store = SQLiteStateStore(":memory:")
    try:
        store.create_or_get_run(RunRecord(run_id="r1", provider="openai", created_at=now, updated_at=now))
        items = [
            ItemRecord(
                run_id="r1",
                custom_id="c1",
                endpoint="/v1/chat/completions",
                body={"x": 1},
                request_hash="h1",
                created_at=now,
                updated_at=now,
            ),
            ItemRecord(
                run_id="r1",
                custom_id="c2",
                endpoint="/v1/chat/completions",
                body={"x": 2},
                request_hash="h2",
                created_at=now,
                updated_at=now,
            ),
        ]
        store.insert_items_if_missing("r1", items)

        store.create_remote_batch_intent(
            RemoteBatchRecord(
                provider="openai",
                intent_id="intent_found",
                origin_run_id="r1",
                endpoint="/v1/chat/completions",
                local_state="intent_created",
                remote_status="intent_created",
                total_requests=1,
                created_at=now,
                updated_at=now,
            ),
            [("r1", "c1")],
            updated_at=now,
        )
        store.create_remote_batch_intent(
            RemoteBatchRecord(
                provider="openai",
                intent_id="intent_missing",
                origin_run_id="r1",
                endpoint="/v1/chat/completions",
                local_state="intent_created",
                remote_status="intent_created",
                total_requests=1,
                created_at=now,
                updated_at=now,
            ),
            [("r1", "c2")],
            updated_at=now,
        )

        adapter = _JournalFakeAdapter(
            [
                RemoteBatchInfo(
                    batch_id="batch_created_before_crash",
                    status="in_progress",
                    endpoint="/v1/chat/completions",
                    metadata={"lba_intent_id": "intent_found"},
                    request_counts=BatchRequestCounts(total=1, completed=0, failed=0),
                )
            ]
        )
        journal = DispatchJournal(store, adapter)
        events = asyncio.run(journal.recover_uncommitted_intents("r1", now=now))
        assert {e.event_type for e in events} == {
            "intent_recovered_adopted",
            "intent_recovered_aborted",
        }
        assert [i.custom_id for i in store.list_items("r1", state="pending")] == ["c2"]
        recovered = next(
            b for b in store.list_remote_batches(origin_run_id="r1") if b.intent_id == "intent_found"
        )
        assert recovered.provider_batch_id == "batch_created_before_crash"
        assert recovered.local_state == "in_progress"
    finally:
        store.close()
