"""Core BatchAccelerator orchestrator implementing Step/Pulse and Managed modes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from llm_batch_accelerator.engine.identity import (
    compute_request_hash,
    estimate_request_tokens,
)
from llm_batch_accelerator.engine.journal import (
    DispatchJournal,
    map_remote_status_to_local,
)
from llm_batch_accelerator.engine.packer import DynamicPacker
from llm_batch_accelerator.engine.reconciler import DirtyArchiveReconciler
from llm_batch_accelerator.engine.reuse import ReuseResolver
from llm_batch_accelerator.engine.sync_router import HybridSyncRouter
from llm_batch_accelerator.engine.tail_cut import TailCutEvaluator
from llm_batch_accelerator.models.events import (
    CollectPage,
    EngineEvent,
    RunReport,
    TickResult,
)
from llm_batch_accelerator.models.policies import (
    PackagingPolicy,
    RetryPolicy,
    ReuseMode,
    SyncBudget,
    TailCutPolicy,
)
from llm_batch_accelerator.models.requests import BatchItemResult, BatchRequest
from llm_batch_accelerator.models.state import (
    ItemRecord,
    ProgressSample,
    RemoteBatchRecord,
    RunRecord,
    RunState,
)
from llm_batch_accelerator.providers.base import ExecutionBatchAdapter, ProviderError
from llm_batch_accelerator.providers.openai import OpenAIAdapter
from llm_batch_accelerator.storage.base import ArtifactStore, StateStore
from llm_batch_accelerator.storage.local_fs import LocalArtifactStore
from llm_batch_accelerator.storage.sqlite import SQLiteStateStore


def _default_clock() -> datetime:
    return datetime.now(UTC)


class BatchAccelerator:
    """Production LLM Batch API acceleration engine (Managed & Step/Pulse SDK)."""

    def __init__(
        self,
        *,
        provider: str | ExecutionBatchAdapter = "openai",
        store: str | StateStore = "sqlite:///.lba/state.db",
        artifacts: str | Path | ArtifactStore | None = ".lba/artifacts",
        tail_cut: TailCutPolicy | str | None = None,
        sync_budget: SyncBudget | str | None = None,
        packaging: PackagingPolicy | None = None,
        retry: RetryPolicy | None = None,
        reuse: ReuseMode = "inflight",
        clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._owns_adapter = isinstance(provider, str)
        if isinstance(provider, str):
            norm = provider.strip().lower()
            if norm != "openai":
                raise ValueError(f"Unsupported provider {provider!r}. Supported: 'openai'.")
            self.adapter: ExecutionBatchAdapter = OpenAIAdapter()
        else:
            self.adapter = provider

        self._owns_store = isinstance(store, str)
        if isinstance(store, str):
            self.store: StateStore = SQLiteStateStore(store)
        else:
            self.store = store

        if artifacts is None:
            self.artifacts: ArtifactStore | None = None
        elif isinstance(artifacts, (str, Path)):
            self.artifacts = LocalArtifactStore(artifacts)
        else:
            self.artifacts = artifacts

        if tail_cut is None:
            self.tail_cut_policy = TailCutPolicy.balanced()
        elif isinstance(tail_cut, str):
            self.tail_cut_policy = TailCutPolicy.from_preset(tail_cut)
        else:
            self.tail_cut_policy = tail_cut

        if sync_budget is None:
            self.sync_budget = SyncBudget.parse("1%")
        elif isinstance(sync_budget, str):
            self.sync_budget = SyncBudget.parse(sync_budget)
        else:
            self.sync_budget = sync_budget

        self.packaging_policy = packaging or PackagingPolicy()
        self.retry_policy = retry or RetryPolicy()
        self.reuse_mode: ReuseMode = reuse
        self._clock = clock or _default_clock
        self._sleeper = sleeper or asyncio.sleep

        self._journal = DispatchJournal(self.store, self.adapter, self.artifacts)
        self._packer = DynamicPacker(self.packaging_policy)
        self._tail_cut_eval = TailCutEvaluator(self.tail_cut_policy)
        self._reconciler = DirtyArchiveReconciler()
        self._reuse = ReuseResolver(
            self.store,
            provider=self.adapter.provider_name,
            mode=self.reuse_mode,
        )
        self._sync_router = HybridSyncRouter(
            self.store,
            self.adapter,
            budget=self.sync_budget,
            retry_policy=self.retry_policy,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close internally created provider HTTP clients and state stores."""
        try:
            if self._owns_adapter:
                await self.adapter.aclose()
        finally:
            if self._owns_store:
                self.store.close()

    async def enqueue(
        self,
        requests: Sequence[BatchRequest],
        *,
        run_id: str | None = None,
    ) -> RunRecord:
        """Idempotently enqueue requests, immediately resolving cache and in-flight adoption."""
        now = self._clock()
        resolved_run_id = run_id or f"run-{uuid4().hex[:12]}"

        run_record, created = self.store.create_or_get_run(
            RunRecord(
                run_id=resolved_run_id,
                provider=self.adapter.provider_name,
                state="running",
                reuse_mode=self.reuse_mode,
                tail_cut_policy_json=self.tail_cut_policy.model_dump_json(),
                sync_budget_json=self.sync_budget.model_dump_json(),
                packaging_policy_json=self.packaging_policy.model_dump_json(),
                retry_policy_json=self.retry_policy.model_dump_json(),
                total_items=len(requests),
                created_at=now,
                updated_at=now,
            )
        )

        item_records = [
            ItemRecord(
                run_id=resolved_run_id,
                custom_id=req.custom_id,
                endpoint=req.endpoint,
                method=req.method,
                body=req.body,
                metadata=req.metadata,
                request_hash=compute_request_hash(
                    self.adapter.provider_name,
                    req.endpoint,
                    req.method,
                    req.body,
                ),
                estimated_tokens=estimate_request_tokens(req.body),
                state="pending",
                created_at=now,
                updated_at=now,
            )
            for req in requests
        ]
        all_items = self.store.insert_items_if_missing(resolved_run_id, item_records)
        if created:
            self.store.append_event(
                EngineEvent(
                    run_id=resolved_run_id,
                    event_type="run_enqueued",
                    message=f"Enqueued {len(all_items)} requests for run '{resolved_run_id}'.",
                    details={"total_items": len(all_items), "reuse_mode": self.reuse_mode},
                    created_at=now,
                )
            )

        pending = [i for i in all_items if i.state == "pending"]
        if pending:
            self._reuse.resolve(resolved_run_id, pending, now=now)

        counts = self.store.get_progress_counts(resolved_run_id)
        if counts.pending == 0 and counts.in_flight == 0:
            final_state: RunState = "completed"
            if counts.total > 0 and counts.completed == 0 and counts.failed > 0:
                final_state = "failed"
            self.store.update_run_state(
                resolved_run_id,
                final_state,
                updated_at=now,
                completed_at=now,
            )

        return self.store.get_run(resolved_run_id) or run_record

    async def _reconcile_batch(
        self,
        batch: RemoteBatchRecord,
        *,
        now: datetime,
    ) -> list[EngineEvent]:
        members = self.store.list_batch_members(batch.provider, batch.intent_id)
        output_text = ""
        error_text = ""

        if batch.output_file_id:
            output_text = await self.adapter.download_file_text(batch.output_file_id)
            if self.artifacts is not None and output_text:
                self.artifacts.put_text(
                    f"{batch.origin_run_id}/{batch.intent_id}_output.jsonl",
                    output_text,
                )
        if batch.error_file_id:
            error_text = await self.adapter.download_file_text(batch.error_file_id)
            if self.artifacts is not None and error_text:
                self.artifacts.put_text(
                    f"{batch.origin_run_id}/{batch.intent_id}_error.jsonl",
                    error_text,
                )

        rec_result = self._reconciler.reconcile(
            batch,
            members,
            output_text=output_text,
            error_text=error_text,
            max_item_attempts=self.retry_policy.max_item_attempts,
            now=now,
        )

        for outcome in rec_result.outcomes:
            state_val = "completed" if outcome.state == "completed" else "failed"
            self.store.apply_item_outcome(
                outcome.run_id,
                outcome.custom_id,
                state=state_val,
                source=outcome.source,
                status_code=outcome.status_code,
                result_body=outcome.body,
                error=outcome.error,
                usage=outcome.usage,
                provider_batch_id=batch.provider_batch_id,
                completed_at=now,
            )

        if rec_result.cache_records:
            self.store.put_cached_results(rec_result.cache_records)

        if rec_result.retry_keys:
            self.store.release_items_to_pending(
                rec_result.retry_keys,
                increment_tail_cut=batch.tail_cut_triggered,
                updated_at=now,
            )

        batch.local_state = "reconciled"
        batch.updated_at = now
        self.store.update_remote_batch(batch)

        persisted_events = [self.store.append_event(ev) for ev in rec_result.events]
        return persisted_events

    async def tick(self, run_id: str) -> TickResult:
        """Execute one deterministic 8-step state-machine tick for run_id."""
        now = self._clock()
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f"Run {run_id!r} does not exist.")

        if run.state in {"completed", "failed", "cancelled"}:
            counts = self.store.get_progress_counts(run_id)
            return TickResult(
                run_id=run_id,
                state=run.state,
                counts=counts,
                next_poll_after_seconds=0.0,
                events=[],
            )

        events: list[EngineEvent] = []

        # Step 1: Crash-safe intent recovery
        events.extend(await self._journal.recover_uncommitted_intents(run_id, now=now))

        # Step 2: Poll active remote batches and record ProgressSamples
        active_batches = self.store.list_active_batches_for_run(run_id)
        for batch in active_batches:
            if not batch.provider_batch_id or batch.local_state in {"intent_created", "reconciled", "aborted"}:
                continue
            if (
                batch.local_state == "reconciling"
                and (batch.output_file_id is not None or batch.error_file_id is not None)
            ):
                continue

            remote = await self.adapter.get_batch(batch.provider_batch_id)
            batch.remote_status = remote.status
            batch.completed_requests = remote.request_counts.completed
            batch.failed_requests = remote.request_counts.failed
            batch.output_file_id = remote.output_file_id or batch.output_file_id
            batch.error_file_id = remote.error_file_id or batch.error_file_id
            batch.remote_created_at = remote.created_at or batch.remote_created_at

            self.store.record_progress_sample(
                ProgressSample(
                    provider=batch.provider,
                    provider_batch_id=batch.provider_batch_id,
                    remote_status=remote.status,
                    total_requests=remote.request_counts.total or batch.total_requests,
                    completed_requests=remote.request_counts.completed,
                    failed_requests=remote.request_counts.failed,
                    sampled_at=now,
                )
            )

            if remote.status == "cancelling":
                batch.local_state = "cancelling"
                if batch.cancelling_since is None:
                    batch.cancelling_since = now
            elif remote.status in {"completed", "failed", "expired", "cancelled"}:
                in_grace = (
                    remote.status == "cancelled"
                    and batch.cancelling_since is not None
                    and not batch.output_file_id
                    and not batch.error_file_id
                    and (now - batch.cancelling_since).total_seconds()
                    < self.retry_policy.cancelling_grace_seconds
                )
                batch.local_state = "cancelling" if in_grace else "reconciling"
            else:
                batch.local_state = map_remote_status_to_local(remote.status)

            batch.updated_at = now
            self.store.update_remote_batch(batch)

        # Step 3: Reconcile any batches ready for dirty-archive drain
        for batch in self.store.list_active_batches_for_run(run_id):
            if batch.local_state == "reconciling":
                events.extend(await self._reconcile_batch(batch, now=now))

        # Step 4: Evaluate 3-tier Tail-Cut on remaining in-flight batches
        for batch in self.store.list_active_batches_for_run(run_id):
            if not batch.provider_batch_id or batch.local_state not in {"submitted", "in_progress"}:
                continue
            samples = self.store.list_progress_samples(batch.provider, batch.provider_batch_id)
            decision = self._tail_cut_eval.evaluate(batch, samples, now=now)
            if decision.action == "shadow":
                batch.tail_cut_shadow_logged = True
                batch.updated_at = now
                self.store.update_remote_batch(batch)
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="tail_cut_shadow",
                            provider_batch_id=batch.provider_batch_id,
                            message=f"[shadow] {decision.reason}",
                            details={
                                "tier": decision.tier_name,
                                "age_minutes": decision.age_minutes,
                                "completion_ratio": decision.completion_ratio,
                                "stall_minutes": decision.stall_minutes,
                            },
                            created_at=now,
                        )
                    )
                )
            elif decision.action == "cancel":
                remote_after = await self.adapter.cancel_batch(batch.provider_batch_id)
                batch.tail_cut_triggered = True
                batch.remote_status = remote_after.status
                batch.output_file_id = remote_after.output_file_id or batch.output_file_id
                batch.error_file_id = remote_after.error_file_id or batch.error_file_id
                if remote_after.status in {"cancelled", "completed", "expired", "failed"} and (
                    batch.output_file_id or batch.error_file_id
                ):
                    batch.local_state = "reconciling"
                else:
                    batch.local_state = "cancelling"
                    batch.cancelling_since = batch.cancelling_since or now
                batch.updated_at = now
                self.store.update_remote_batch(batch)
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="tail_cut_triggered",
                            provider_batch_id=batch.provider_batch_id,
                            message=f"Tail-cut triggered on {batch.provider_batch_id}: {decision.reason}",
                            details={
                                "tier": decision.tier_name,
                                "age_minutes": decision.age_minutes,
                                "completion_ratio": decision.completion_ratio,
                                "stall_minutes": decision.stall_minutes,
                            },
                            created_at=now,
                        )
                    )
                )
                if batch.local_state == "reconciling":
                    events.extend(await self._reconcile_batch(batch, now=now))

        # Step 5: Re-check reuse for newly returned pending items
        pending_items = self.store.list_items(run_id, state="pending")
        if pending_items:
            pending_items, reuse_events = self._reuse.resolve(run_id, pending_items, now=now)
            events.extend(reuse_events)

        # Step 6: Budgeted Hybrid Sync tail finishing
        counts_before_sync = self.store.get_progress_counts(run_id)
        if pending_items:
            pending_items, sync_events = await self._sync_router.route_tail(
                run_id,
                pending_items,
                counts=counts_before_sync,
                now=now,
            )
            events.extend(sync_events)

        # Step 7: Dynamic packaging + journaled Batch wave submission
        if pending_items:
            current_batches = self.store.list_active_batches_for_run(run_id)
            waves = self._packer.pack(
                pending_items,
                current_in_flight_batches=len(current_batches),
            )
            for wave in waves:
                max_lineage_cuts = max((i.tail_cut_count for i in wave.items), default=0)
                _, sub_events = await self._journal.submit_wave(
                    run_id,
                    wave.endpoint,
                    wave.items,
                    max_lineage_tail_cuts=max_lineage_cuts,
                    now=now,
                )
                events.extend(sub_events)

        # Step 8: Aggregate counts & determine run completion / adaptive poll delay
        counts = self.store.get_progress_counts(run_id)
        remaining_batches = self.store.list_active_batches_for_run(run_id)
        new_state: RunState = "running"
        next_poll = self.retry_policy.poll_interval_min_seconds

        if counts.pending == 0 and counts.in_flight == 0 and not remaining_batches:
            new_state = "completed"
            if counts.total > 0 and counts.completed == 0 and counts.failed > 0:
                new_state = "failed"
            elif counts.total > 0 and counts.cancelled == counts.total:
                new_state = "cancelled"
            self.store.update_run_state(
                run_id,
                new_state,
                updated_at=now,
                completed_at=now,
            )
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="run_finished",
                        message=(
                            f"Run '{run_id}' finished ({new_state}): "
                            f"completed={counts.completed}, failed={counts.failed}, "
                            f"sync={counts.sync_completed}, cache={counts.cached_hits}, "
                            f"adopted={counts.adopted_hits}."
                        ),
                        details=counts.model_dump(),
                        created_at=now,
                    )
                )
            )
            next_poll = 0.0
        elif any(b.local_state == "reconciling" for b in remaining_batches):
            next_poll = 0.0
        elif any(b.local_state == "cancelling" for b in remaining_batches):
            next_poll = self.retry_policy.poll_interval_min_seconds
        else:
            next_poll = min(
                max(self.retry_policy.poll_interval_min_seconds, 5.0),
                self.retry_policy.poll_interval_max_seconds,
            )

        return TickResult(
            run_id=run_id,
            state=new_state,
            counts=counts,
            next_poll_after_seconds=next_poll,
            events=events,
        )

    def collect(
        self,
        run_id: str,
        *,
        after_cursor: int | None = None,
        limit: int = 1000,
    ) -> CollectPage:
        """Return cursor-paginated completed/failed/cancelled results for run_id."""
        return self.store.collect_results(run_id, after_cursor=after_cursor, limit=limit)

    def status(self, run_id: str) -> TickResult:
        """Read current local status and counts for run_id without calling the provider."""
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f"Run {run_id!r} does not exist.")
        counts = self.store.get_progress_counts(run_id)
        events = self.store.list_events(run_id)
        return TickResult(
            run_id=run_id,
            state=run.state,
            counts=counts,
            next_poll_after_seconds=0.0 if run.state != "running" else self.retry_policy.poll_interval_min_seconds,
            events=events,
        )

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        """List recent runs from the state store."""
        return self.store.list_runs(limit=limit)

    async def cancel(self, run_id: str, *, drain: bool = True) -> TickResult:
        """Cancel active remote batches for run_id and optionally drain partial outputs."""
        now = self._clock()
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f"Run {run_id!r} does not exist.")

        events: list[EngineEvent] = []
        active_batches = self.store.list_active_batches_for_run(run_id)
        for batch in active_batches:
            if not batch.provider_batch_id or batch.local_state in {"reconciled", "aborted"}:
                continue
            try:
                remote = await self.adapter.cancel_batch(batch.provider_batch_id)
                batch.remote_status = remote.status
                batch.output_file_id = remote.output_file_id or batch.output_file_id
                batch.error_file_id = remote.error_file_id or batch.error_file_id
            except ProviderError as exc:
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="cancel_warning",
                            provider_batch_id=batch.provider_batch_id,
                            message=f"Warning cancelling {batch.provider_batch_id}: {exc}",
                            created_at=now,
                        )
                    )
                )

            if drain and (batch.output_file_id or batch.error_file_id):
                batch.local_state = "reconciling"
                batch.updated_at = now
                self.store.update_remote_batch(batch)
                events.extend(await self._reconcile_batch(batch, now=now))
            else:
                batch.local_state = "aborted"
                batch.remote_status = "cancelled"
                batch.updated_at = now
                self.store.update_remote_batch(batch)

        # Mark remaining unfinished items in this run as cancelled
        all_items = self.store.list_items(run_id)
        for item in all_items:
            if item.state not in {"completed", "failed", "cancelled", "cached"}:
                self.store.apply_item_outcome(
                    run_id,
                    item.custom_id,
                    state="cancelled",
                    source="batch",
                    completed_at=now,
                )

        self.store.update_run_state(
            run_id,
            "cancelled",
            updated_at=now,
            completed_at=now,
        )
        events.append(
            self.store.append_event(
                EngineEvent(
                    run_id=run_id,
                    event_type="run_cancelled",
                    message=f"Cancelled run '{run_id}' (drain={drain}).",
                    details={"drain": drain},
                    created_at=now,
                )
            )
        )
        counts = self.store.get_progress_counts(run_id)
        return TickResult(
            run_id=run_id,
            state="cancelled",
            counts=counts,
            next_poll_after_seconds=0.0,
            events=events,
        )

    async def stream(
        self,
        requests: Sequence[BatchRequest],
        *,
        run_id: str | None = None,
        on_tick: Callable[[TickResult], None] | None = None,
    ) -> AsyncIterator[BatchItemResult]:
        """Managed streaming execution yielding BatchItemResult items as they finish."""
        run_rec = await self.enqueue(requests, run_id=run_id)
        cursor: int | None = None

        while True:
            tick_res = await self.tick(run_rec.run_id)
            if on_tick is not None:
                on_tick(tick_res)

            while True:
                page = self.collect(run_rec.run_id, after_cursor=cursor, limit=500)
                for item in page.items:
                    yield item
                cursor = page.next_cursor
                if not page.has_more:
                    break

            if tick_res.state in {"completed", "failed", "cancelled"}:
                break
            if tick_res.next_poll_after_seconds > 0:
                await self._sleeper(tick_res.next_poll_after_seconds)

    async def resume(
        self,
        run_id: str,
        *,
        on_tick: Callable[[TickResult], None] | None = None,
    ) -> RunReport:
        """Resume an existing run_id until terminal state and return RunReport."""
        run_rec = self.store.get_run(run_id)
        if run_rec is None:
            raise ValueError(f"Run {run_id!r} does not exist.")

        started = self._clock()
        while True:
            tick_res = await self.tick(run_id)
            if on_tick is not None:
                on_tick(tick_res)
            if tick_res.state in {"completed", "failed", "cancelled"}:
                break
            if tick_res.next_poll_after_seconds > 0:
                await self._sleeper(tick_res.next_poll_after_seconds)

        ended = self._clock()
        results: list[BatchItemResult] = []
        cursor: int | None = None
        while True:
            page = self.collect(run_id, after_cursor=cursor, limit=1000)
            results.extend(page.items)
            cursor = page.next_cursor
            if not page.has_more:
                break

        all_events = self.store.list_events(run_id, limit=2000)
        batches = self.store.list_remote_batches(origin_run_id=run_id)
        tail_cuts = sum(1 for b in batches if b.tail_cut_triggered)
        counts = self.store.get_progress_counts(run_id)
        duration = max((ended - started).total_seconds(), 0.0)

        return RunReport(
            run_id=run_id,
            provider=self.adapter.provider_name,
            state=tick_res.state,
            counts=counts,
            duration_seconds=round(duration, 3),
            batch_waves=len([b for b in batches if b.local_state != "aborted"]),
            tail_cuts=tail_cuts,
            results=results,
            events=all_events,
            summary={
                "total": counts.total,
                "completed": counts.completed,
                "failed": counts.failed,
                "cancelled": counts.cancelled,
                "batch_completed": counts.batch_completed,
                "sync_completed": counts.sync_completed,
                "cached_hits": counts.cached_hits,
                "adopted_hits": counts.adopted_hits,
                "batch_waves": len([b for b in batches if b.local_state != "aborted"]),
                "tail_cuts": tail_cuts,
            },
        )

    async def run(
        self,
        requests: Sequence[BatchRequest],
        *,
        run_id: str | None = None,
        on_tick: Callable[[TickResult], None] | None = None,
    ) -> RunReport:
        """Managed execution: enqueue requests, drive tick() until done, return RunReport."""
        run_rec = await self.enqueue(requests, run_id=run_id)
        return await self.resume(run_rec.run_id, on_tick=on_tick)
