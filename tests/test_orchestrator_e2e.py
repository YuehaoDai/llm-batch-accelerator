"""End-to-end orchestrator tests covering tail-cut, sync fallback, reuse, and crash recovery."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_batch_accelerator.engine.orchestrator import BatchAccelerator
from llm_batch_accelerator.models.events import BatchRequestCounts, RemoteBatchInfo
from llm_batch_accelerator.models.policies import RetryPolicy, SyncBudget, TailCutPolicy
from llm_batch_accelerator.models.requests import BatchRequest, ErrorDetail, TokenUsage
from llm_batch_accelerator.providers.base import ProviderAPIError, SyncResponse
from llm_batch_accelerator.storage.sqlite import SQLiteStateStore


@dataclass
class FakeBatchState:
    batch_id: str
    endpoint: str
    status: str
    custom_ids: list[str]
    metadata: dict[str, str]
    completed_ids: list[str] = field(default_factory=list)
    output_file_id: str | None = None
    error_file_id: str | None = None
    created_at: int = 0


class InMemoryExecutionAdapter:
    """Deterministic fake provider adapter for testing multi-wave engine behavior."""

    provider_name = "openai"

    def __init__(self, *, clock: Any) -> None:
        self._clock = clock
        self._files: dict[str, str] = {}
        self._batches: dict[str, FakeBatchState] = {}
        self._seq = 0
        self.sync_calls: list[dict[str, Any]] = []
        self.sync_429_remaining = 0
        self.fail_create_with_timeout_once = False
        self.create_calls = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    async def list_batches(self, *, limit: int = 100, since_ts: int | None = None):
        _ = (limit, since_ts)
        return [
            RemoteBatchInfo(
                batch_id=b.batch_id,
                status=b.status,
                endpoint=b.endpoint,
                created_at=b.created_at,
                output_file_id=b.output_file_id,
                error_file_id=b.error_file_id,
                request_counts=BatchRequestCounts(
                    total=len(b.custom_ids),
                    completed=len(b.completed_ids),
                    failed=0,
                ),
                metadata=b.metadata,
            )
            for b in reversed(list(self._batches.values()))
        ]

    async def get_batch(self, batch_id: str) -> RemoteBatchInfo:
        b = self._batches[batch_id]
        return RemoteBatchInfo(
            batch_id=b.batch_id,
            status=b.status,
            endpoint=b.endpoint,
            created_at=b.created_at,
            output_file_id=b.output_file_id,
            error_file_id=b.error_file_id,
            request_counts=BatchRequestCounts(
                total=len(b.custom_ids),
                completed=len(b.completed_ids),
                failed=0,
            ),
            metadata=b.metadata,
        )

    async def download_file_text(self, file_id: str, *, max_bytes: int | None = None) -> str:
        _ = max_bytes
        return self._files.get(file_id, "")

    async def upload_batch_file(self, content: bytes, *, filename: str = "batch_input.jsonl") -> str:
        _ = filename
        fid = self._next_id("file_in")
        self._files[fid] = content.decode("utf-8")
        return fid

    async def create_batch(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        metadata: dict[str, str] | None = None,
        completion_window: str = "24h",
    ) -> RemoteBatchInfo:
        _ = completion_window
        self.create_calls += 1
        lines = [json.loads(l) for l in self._files[input_file_id].splitlines() if l.strip()]
        cids = [l["custom_id"] for l in lines]
        bid = self._next_id("batch")
        state = FakeBatchState(
            batch_id=bid,
            endpoint=endpoint,
            status="in_progress",
            custom_ids=cids,
            metadata=dict(metadata or {}),
            created_at=int(self._clock().timestamp()),
        )
        self._batches[bid] = state

        if self.fail_create_with_timeout_once:
            self.fail_create_with_timeout_once = False
            raise ProviderAPIError("Simulated network timeout after server created batch")

        return await self.get_batch(bid)

    async def cancel_batch(self, batch_id: str) -> RemoteBatchInfo:
        b = self._batches[batch_id]
        b.status = "cancelled"
        if b.completed_ids and not b.output_file_id:
            out_fid = self._next_id("file_out")
            self._files[out_fid] = "\n".join(
                json.dumps(
                    {
                        "custom_id": cid,
                        "response": {
                            "status_code": 200,
                            "body": {"choices": [{"message": {"content": f"done-{cid}"}}]},
                        },
                    }
                )
                for cid in b.completed_ids
            )
            b.output_file_id = out_fid
        return await self.get_batch(batch_id)

    def complete_batch(self, batch_id: str, custom_ids: list[str] | None = None, *, extra_error_text: str = "") -> None:
        b = self._batches[batch_id]
        done = custom_ids if custom_ids is not None else list(b.custom_ids)
        b.completed_ids = done
        out_fid = self._next_id("file_out")
        self._files[out_fid] = "\n".join(
            json.dumps(
                {
                    "custom_id": cid,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [{"message": {"content": f"batch-{cid}"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                        },
                    },
                }
            )
            for cid in done
        )
        b.output_file_id = out_fid
        if extra_error_text:
            err_fid = self._next_id("file_err")
            self._files[err_fid] = extra_error_text
            b.error_file_id = err_fid
        b.status = "completed"

    async def execute_sync_request(self, *, endpoint: str, body: dict[str, Any], method: str = "POST") -> SyncResponse:
        self.sync_calls.append({"endpoint": endpoint, "body": body, "method": method})
        if self.sync_429_remaining > 0:
            self.sync_429_remaining -= 1
            return SyncResponse(
                status_code=429,
                error=ErrorDetail(code="rate_limit", message="Too many requests", status_code=429, retryable=True),
                retry_after=60.0,
            )
        return SyncResponse(
            status_code=200,
            body={"choices": [{"message": {"content": "sync-ok"}}]},
            usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )

    async def aclose(self) -> None:
        return None


def _make_requests(n: int, prefix: str = "req") -> list[BatchRequest]:
    return [
        BatchRequest(
            custom_id=f"{prefix}-{i}",
            endpoint="/v1/chat/completions",
            body={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": f"item {i}"}]},
        )
        for i in range(n)
    ]


def test_e2e_stall_tail_cut_dirty_archive_and_sync_finishing() -> None:
    now = [datetime(2026, 12, 4, 0, 0, tzinfo=UTC)]

    async def fake_sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    adapter = InMemoryExecutionAdapter(clock=lambda: now[0])
    store = SQLiteStateStore(":memory:")

    async def scenario() -> None:
        async with BatchAccelerator(
            provider=adapter,
            store=store,
            artifacts=None,
            tail_cut=TailCutPolicy.balanced(mode="active"),
            sync_budget=SyncBudget.parse("5%"),  # 1 of 20 items <= 5%
            retry=RetryPolicy(cancelling_grace_seconds=0.0, poll_interval_min_seconds=1.0),
            clock=lambda: now[0],
            sleeper=fake_sleep,
        ) as acc:
            reqs = _make_requests(20)
            await acc.enqueue(reqs, run_id="run-tail")
            t1 = await acc.tick("run-tail")
            assert t1.state == "running"
            batch_id = next(iter(adapter._batches))

            # Advance 19/20 items (95%)? Balanced ultra requires >=98%, so complete 19/20 and age 300m -> Standard tier (95% & 30m stall)
            b = adapter._batches[batch_id]
            b.completed_ids = [f"req-{i}" for i in range(19)]
            now[0] += timedelta(minutes=270)
            t2 = await acc.tick("run-tail")  # record progress sample at 270m
            assert t2.state == "running"

            now[0] += timedelta(minutes=35)
            # Tick 3 detects 35m stall at 95% completion (>= 300m age) -> tail-cut -> reconciles 19 items -> sync finishes req-19!
            t3 = await acc.tick("run-tail")
            assert t3.state == "completed"
            assert t3.counts.completed == 20
            assert t3.counts.batch_completed == 19
            assert t3.counts.sync_completed == 1
            assert len(adapter.sync_calls) == 1

            event_types = {e.event_type for e in t3.events}
            assert "tail_cut_triggered" in event_types
            assert "sync_tail_finished" in event_types

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_e2e_sync_429_falls_back_to_batch_wave_2() -> None:
    now = [datetime(2026, 12, 4, 0, 0, tzinfo=UTC)]

    async def fake_sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    adapter = InMemoryExecutionAdapter(clock=lambda: now[0])
    adapter.sync_429_remaining = 5
    store = SQLiteStateStore(":memory:")

    async def scenario() -> None:
        async with BatchAccelerator(
            provider=adapter,
            store=store,
            artifacts=None,
            tail_cut=TailCutPolicy.balanced(mode="active"),
            sync_budget=SyncBudget.parse("10%"),
            retry=RetryPolicy(cancelling_grace_seconds=0.0, poll_interval_min_seconds=1.0),
            clock=lambda: now[0],
            sleeper=fake_sleep,
        ) as acc:
            reqs = _make_requests(20)
            await acc.enqueue(reqs, run_id="run-429")
            await acc.tick("run-429")
            b1_id = next(iter(adapter._batches))
            adapter._batches[b1_id].completed_ids = [f"req-{i}" for i in range(19)]
            now[0] += timedelta(minutes=270)
            await acc.tick("run-429")
            now[0] += timedelta(minutes=35)

            # Sync hits 429 -> falls back to Batch wave 2 for req-19!
            t3 = await acc.tick("run-429")
            assert t3.state == "running"
            assert any(e.event_type == "sync_rate_limited_fallback" for e in t3.events)
            assert len(adapter._batches) == 2

            b2_id = list(adapter._batches)[1]
            adapter.complete_batch(b2_id, ["req-19"])
            t4 = await acc.tick("run-429")
            assert t4.state == "completed"
            assert t4.counts.batch_completed == 20
            assert t4.counts.sync_completed == 0

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_e2e_cross_run_cache_adoption_and_revocation_guard() -> None:
    now = [datetime(2026, 12, 4, 0, 0, tzinfo=UTC)]

    async def fake_sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    adapter = InMemoryExecutionAdapter(clock=lambda: now[0])
    store = SQLiteStateStore(":memory:")

    async def scenario() -> None:
        async with BatchAccelerator(
            provider=adapter,
            store=store,
            artifacts=None,
            sync_budget=SyncBudget.parse("0"),
            reuse="inflight",
            clock=lambda: now[0],
            sleeper=fake_sleep,
        ) as acc:
            # Run A submits req-0, req-1
            reqs_a = _make_requests(2, prefix="a")
            await acc.enqueue(reqs_a, run_id="run-A")
            await acc.tick("run-A")
            assert adapter.create_calls == 1
            b1_id = next(iter(adapter._batches))

            # Run B has identical payloads with different custom_ids -> adopts Run A's in-flight batch!
            reqs_b = [
                BatchRequest(custom_id="b-0", endpoint=reqs_a[0].endpoint, body=reqs_a[0].body),
                BatchRequest(custom_id="b-1", endpoint=reqs_a[1].endpoint, body=reqs_a[1].body),
            ]
            await acc.enqueue(reqs_b, run_id="run-B")
            t_b = await acc.tick("run-B")
            assert adapter.create_calls == 1  # zero extra batch created!
            assert t_b.counts.in_flight == 2

            # Cancel Run A's batch with only a-0 completed -> revocation guard returns b-1 to pending!
            adapter._batches[b1_id].completed_ids = ["a-0"]
            await adapter.cancel_batch(b1_id)
            t_b2 = await acc.tick("run-B")
            assert t_b2.counts.adopted_hits == 1
            assert adapter.create_calls == 2  # Run B re-dispatched only the missing item b-1!

            b2_id = list(adapter._batches)[1]
            adapter.complete_batch(b2_id, ["b-1"])
            t_b3 = await acc.tick("run-B")
            assert t_b3.state == "completed"
            assert t_b3.counts.completed == 2

            # Run C with same payloads hits completed cache immediately with 0 API calls!
            reqs_c = [
                BatchRequest(custom_id="c-0", endpoint=reqs_a[0].endpoint, body=reqs_a[0].body),
                BatchRequest(custom_id="c-1", endpoint=reqs_a[1].endpoint, body=reqs_a[1].body),
            ]
            report_c = await acc.run(reqs_c, run_id="run-C")
            assert report_c.state == "completed"
            assert report_c.counts.cached_hits == 2
            assert adapter.create_calls == 2

    try:
        asyncio.run(scenario())
    finally:
        store.close()


def test_e2e_crash_recovery_prevents_double_billing_and_stream_yields() -> None:
    now = [datetime(2026, 12, 4, 0, 0, tzinfo=UTC)]

    async def fake_sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    adapter = InMemoryExecutionAdapter(clock=lambda: now[0])
    adapter.fail_create_with_timeout_once = True
    store = SQLiteStateStore(":memory:")

    async def scenario() -> None:
        async with BatchAccelerator(
            provider=adapter,
            store=store,
            artifacts=None,
            sync_budget=SyncBudget.parse("0"),
            retry=RetryPolicy(poll_interval_min_seconds=0.0),
            clock=lambda: now[0],
            sleeper=fake_sleep,
        ) as acc:
            reqs = _make_requests(3)
            await acc.enqueue(reqs, run_id="run-crash")

            # Tick 1 times out right after remote batch was actually created
            t1 = await acc.tick("run-crash")
            assert t1.state == "running"
            assert any(e.event_type == "batch_submit_uncertain" for e in t1.events)
            assert adapter.create_calls == 1

            # Tick 2 recovers intent via lba_intent_id without creating a duplicate batch!
            t2 = await acc.tick("run-crash")
            assert adapter.create_calls == 1
            assert any(e.event_type == "intent_recovered_adopted" for e in t2.events)

            b_id = next(iter(adapter._batches))
            adapter.complete_batch(b_id)

            streamed = [item async for item in acc.stream(reqs, run_id="run-crash")]
            assert len(streamed) == 3
            assert {s.custom_id for s in streamed} == {"req-0", "req-1", "req-2"}

    try:
        asyncio.run(scenario())
    finally:
        store.close()
