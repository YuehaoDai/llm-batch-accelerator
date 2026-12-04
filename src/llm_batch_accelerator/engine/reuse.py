"""Cross-run deterministic wire-hash cache reuse and in-flight batch adoption."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from llm_batch_accelerator.models.events import EngineEvent
from llm_batch_accelerator.models.policies import ReuseMode
from llm_batch_accelerator.models.state import ItemRecord
from llm_batch_accelerator.storage.base import StateStore


class ReuseResolver:
    """Resolves pending items from completed wire-hash cache or adoptable in-flight batches."""

    def __init__(self, store: StateStore, *, provider: str, mode: ReuseMode) -> None:
        self.store = store
        self.provider = provider
        self.mode = mode

    def resolve(
        self,
        run_id: str,
        pending_items: Sequence[ItemRecord],
        *,
        now: datetime,
    ) -> tuple[list[ItemRecord], list[EngineEvent]]:
        """Apply cache hits and in-flight adoptions, returning remaining pending items."""
        if self.mode == "off" or not pending_items:
            return list(pending_items), []

        events: list[EngineEvent] = []
        hashes = [i.request_hash for i in pending_items]
        cached_map = self.store.get_cached_results(self.provider, hashes)

        remaining: list[ItemRecord] = []
        cache_hits = 0
        for item in pending_items:
            cached = cached_map.get(item.request_hash)
            if cached is not None:
                self.store.apply_item_outcome(
                    run_id,
                    item.custom_id,
                    state="completed",
                    source="cache_completed",
                    status_code=cached.status_code,
                    result_body=cached.body,
                    usage=cached.usage,
                    provider_batch_id=cached.source_batch_id,
                    completed_at=now,
                )
                cache_hits += 1
            else:
                remaining.append(item)

        if cache_hits > 0:
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="items_reused_cache",
                        message=f"Reused {cache_hits} completed results from wire-hash cache.",
                        details={"count": cache_hits},
                        created_at=now,
                    )
                )
            )

        if self.mode == "completed" or not remaining:
            return remaining, events

        adopt_map = self.store.find_adoptable_batches(
            self.provider,
            [i.request_hash for i in remaining],
            exclude_run_id=run_id,
        )
        if not adopt_map:
            return remaining, events

        by_intent: dict[str, tuple[str | None, list[tuple[str, str]]]] = {}
        still_pending: list[ItemRecord] = []
        for item in remaining:
            target_batch = adopt_map.get(item.request_hash)
            if target_batch is not None:
                entry = by_intent.setdefault(
                    target_batch.intent_id,
                    (target_batch.provider_batch_id, []),
                )
                entry[1].append((run_id, item.custom_id))
            else:
                still_pending.append(item)

        total_adopted = 0
        for intent_id, (provider_batch_id, keys) in by_intent.items():
            self.store.add_batch_memberships(
                self.provider,
                intent_id,
                keys,
                item_state="adopted_inflight",
                provider_batch_id=provider_batch_id,
                updated_at=now,
            )
            total_adopted += len(keys)
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="items_adopted_inflight",
                        provider_batch_id=provider_batch_id,
                        message=(
                            f"Adopted {len(keys)} requests into in-flight remote batch "
                            f"{provider_batch_id}."
                        ),
                        details={"intent_id": intent_id, "count": len(keys)},
                        created_at=now,
                    )
                )
            )

        _ = total_adopted
        return still_pending, events
