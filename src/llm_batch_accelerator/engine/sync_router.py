"""Budgeted hybrid real-time sync tail finisher with automatic 429 fallback to Batch."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime, timedelta

from llm_batch_accelerator.models.events import EngineEvent, ProgressCounts
from llm_batch_accelerator.models.policies import RetryPolicy, SyncBudget
from llm_batch_accelerator.models.state import CachedResultRecord, ItemRecord
from llm_batch_accelerator.providers.base import ExecutionBatchAdapter
from llm_batch_accelerator.storage.base import StateStore


class HybridSyncRouter:
    """Routes bounded tail remainders to real-time sync API inside SyncBudget guardrails."""

    def __init__(
        self,
        store: StateStore,
        adapter: ExecutionBatchAdapter,
        *,
        budget: SyncBudget,
        retry_policy: RetryPolicy,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.budget = budget
        self.retry_policy = retry_policy
        self._cooldown_until: datetime | None = None

    def select_eligible(
        self,
        pending_items: Sequence[ItemRecord],
        *,
        counts: ProgressCounts,
        now: datetime,
    ) -> list[ItemRecord]:
        """Return the subset of pending items admissible under SyncBudget guardrails."""
        if self.budget.is_zero or not pending_items:
            return []

        if self._cooldown_until is not None and now < self._cooldown_until:
            return []

        total_items = max(counts.total, len(pending_items))
        tail_count = len(pending_items)
        tail_ratio = tail_count / total_items

        # Only engage sync finishing for a bounded tail (or small runs within tail caps)
        if tail_count > self.budget.max_tail_items or tail_ratio > self.budget.max_tail_ratio:
            return []

        if self.budget.max_extra_cost_ratio is not None:
            max_sync_total = int(total_items * self.budget.max_extra_cost_ratio + 1e-9)
            remaining_slots = max(max_sync_total - counts.sync_completed, 0)
            if remaining_slots <= 0:
                return []
            return list(pending_items[:remaining_slots])

        if self.budget.max_extra_cost_usd is not None:
            # Conservative fallback estimate: ~$0.00001 per estimated token
            est_per_tok = 0.00001
            selected: list[ItemRecord] = []
            acc_usd = 0.0
            for item in pending_items:
                est_usd = max(item.estimated_tokens, 1) * est_per_tok
                if acc_usd + est_usd > self.budget.max_extra_cost_usd:
                    break
                selected.append(item)
                acc_usd += est_usd
            return selected

        return list(pending_items)

    async def route_tail(
        self,
        run_id: str,
        pending_items: Sequence[ItemRecord],
        *,
        counts: ProgressCounts,
        now: datetime,
    ) -> tuple[list[ItemRecord], list[EngineEvent]]:
        """Execute admissible tail items via real-time API; fallback to pending on 429."""
        eligible = self.select_eligible(pending_items, counts=counts, now=now)
        if not eligible:
            return list(pending_items), []

        eligible_ids = {i.custom_id for i in eligible}
        untouched = [i for i in pending_items if i.custom_id not in eligible_ids]

        sem = asyncio.Semaphore(self.retry_policy.sync_concurrency)
        rate_limited = False
        fallback_items: list[ItemRecord] = []
        cache_records: list[CachedResultRecord] = []
        events: list[EngineEvent] = []
        completed_count = 0
        failed_count = 0

        async def _run_one(item: ItemRecord) -> None:
            nonlocal rate_limited, completed_count, failed_count
            async with sem:
                if rate_limited:
                    fallback_items.append(item)
                    return

                self.store.set_item_sync_dispatched(run_id, item.custom_id, updated_at=now)
                resp = await self.adapter.execute_sync_request(
                    endpoint=item.endpoint,
                    body=item.body,
                    method=item.method,
                )

                if resp.status_code < 400 and resp.body is not None:
                    self.store.apply_item_outcome(
                        run_id,
                        item.custom_id,
                        state="completed",
                        source="sync_fallback",
                        status_code=resp.status_code,
                        result_body=resp.body,
                        usage=resp.usage,
                        completed_at=now,
                    )
                    cache_records.append(
                        CachedResultRecord(
                            provider=self.adapter.provider_name,
                            request_hash=item.request_hash,
                            status_code=resp.status_code,
                            body=resp.body,
                            usage=resp.usage,
                            source_batch_id=None,
                            created_at=now,
                        )
                    )
                    completed_count += 1
                    return

                is_429 = resp.status_code == 429
                is_retryable = resp.error.retryable if resp.error is not None else (resp.status_code >= 500)

                if is_429 and self.budget.fallback_to_batch_on_429:
                    rate_limited = True
                    cooldown = resp.retry_after if resp.retry_after is not None else self.retry_policy.sync_429_cooldown_seconds
                    self._cooldown_until = now + timedelta(seconds=cooldown)
                    self.store.release_items_to_pending([(run_id, item.custom_id)], updated_at=now)
                    fallback_items.append(item)
                    return

                if is_retryable and item.attempt_count + 1 < self.retry_policy.max_item_attempts:
                    self.store.release_items_to_pending([(run_id, item.custom_id)], updated_at=now)
                    fallback_items.append(item)
                    return

                self.store.apply_item_outcome(
                    run_id,
                    item.custom_id,
                    state="failed",
                    source="sync_fallback",
                    status_code=resp.status_code,
                    error=resp.error,
                    completed_at=now,
                )
                failed_count += 1

        await asyncio.gather(*(_run_one(item) for item in eligible))

        if cache_records:
            self.store.put_cached_results(cache_records)

        if completed_count > 0 or failed_count > 0:
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="sync_tail_finished",
                        message=(
                            f"Sync fallback processed {completed_count} completed, "
                            f"{failed_count} failed (remaining for batch: {len(fallback_items) + len(untouched)})."
                        ),
                        details={"completed": completed_count, "failed": failed_count},
                        created_at=now,
                    )
                )
            )

        if rate_limited:
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="sync_rate_limited_fallback",
                        message=(
                            f"Real-time API returned 429; cooling down sync router and "
                            f"returning {len(fallback_items)} items to Batch queue."
                        ),
                        details={"returned_to_batch": len(fallback_items)},
                        created_at=now,
                    )
                )
            )

        return [*fallback_items, *untouched], events
