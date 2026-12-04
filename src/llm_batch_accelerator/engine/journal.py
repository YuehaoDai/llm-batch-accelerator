"""Crash-safe submission intent journal and recovery."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from uuid import uuid4

from llm_batch_accelerator.models.events import EngineEvent
from llm_batch_accelerator.models.state import (
    ItemRecord,
    RemoteBatchLocalState,
    RemoteBatchRecord,
)
from llm_batch_accelerator.providers.base import (
    ExecutionBatchAdapter,
    ProviderAPIError,
    ProviderRateLimitError,
)
from llm_batch_accelerator.storage.base import ArtifactStore, StateStore


def map_remote_status_to_local(status: str) -> RemoteBatchLocalState:
    """Map provider remote batch status into local state machine status."""
    norm = status.strip().lower()
    if norm in {"validating", "submitted"}:
        return "submitted"
    if norm == "in_progress":
        return "in_progress"
    if norm == "finalizing":
        return "finalizing"
    if norm == "cancelling":
        return "cancelling"
    if norm in {"completed", "failed", "expired", "cancelled"}:
        return "reconciling"
    return "submitted"


class DispatchJournal:
    """Writes intent_created before remote dispatch and recovers orphaned intents."""

    def __init__(
        self,
        store: StateStore,
        adapter: ExecutionBatchAdapter,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.store = store
        self.adapter = adapter
        self.artifacts = artifacts

    async def recover_uncommitted_intents(
        self,
        run_id: str,
        *,
        now: datetime,
    ) -> list[EngineEvent]:
        """Reconcile any intent_created batches left behind by a mid-submit crash."""
        pending_intents = self.store.list_remote_batches(
            provider=self.adapter.provider_name,
            origin_run_id=run_id,
            local_states=["intent_created"],
        )
        if not pending_intents:
            return []

        remote_batches = await self.adapter.list_batches(limit=100)
        by_intent = {
            b.metadata["lba_intent_id"]: b
            for b in remote_batches
            if "lba_intent_id" in b.metadata
        }

        events: list[EngineEvent] = []
        for intent in pending_intents:
            matched = by_intent.get(intent.intent_id)
            if matched is not None:
                intent.provider_batch_id = matched.batch_id
                intent.remote_status = matched.status
                intent.local_state = map_remote_status_to_local(matched.status)
                intent.input_file_id = matched.input_file_id or intent.input_file_id
                intent.output_file_id = matched.output_file_id
                intent.error_file_id = matched.error_file_id
                intent.completed_requests = matched.request_counts.completed
                intent.failed_requests = matched.request_counts.failed
                intent.remote_created_at = matched.created_at
                intent.updated_at = now
                self.store.update_remote_batch(intent)
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="intent_recovered_adopted",
                            provider_batch_id=matched.batch_id,
                            message=(
                                f"Recovered uncommitted intent {intent.intent_id} as existing "
                                f"remote batch {matched.batch_id} ({matched.status})."
                            ),
                            details={"intent_id": intent.intent_id, "status": matched.status},
                            created_at=now,
                        )
                    )
                )
            else:
                intent.local_state = "aborted"
                intent.remote_status = "aborted"
                intent.updated_at = now
                self.store.update_remote_batch(intent)
                members = self.store.list_batch_members(self.adapter.provider_name, intent.intent_id)
                self.store.release_items_to_pending(
                    [(m.run_id, m.custom_id) for m in members],
                    updated_at=now,
                )
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="intent_recovered_aborted",
                            message=(
                                f"Aborted uncommitted intent {intent.intent_id} (not found remotely); "
                                f"released {len(members)} items to pending."
                            ),
                            details={"intent_id": intent.intent_id, "released": len(members)},
                            created_at=now,
                        )
                    )
                )
        return events

    async def submit_wave(
        self,
        run_id: str,
        endpoint: str,
        items: Sequence[ItemRecord],
        *,
        max_lineage_tail_cuts: int = 0,
        now: datetime,
    ) -> tuple[RemoteBatchRecord | None, list[EngineEvent]]:
        """Persist intent, upload JSONL, and create remote batch without blind retries."""
        if not items:
            return None, []

        intent_id = f"intent_{uuid4().hex[:16]}"
        lines = [
            json.dumps(
                {
                    "custom_id": item.custom_id,
                    "method": item.method,
                    "url": item.endpoint,
                    "body": item.body,
                },
                separators=(",", ":"),
                ensure_ascii=False,
            )
            for item in items
        ]
        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        if self.artifacts is not None:
            self.artifacts.put_bytes(f"{run_id}/{intent_id}_input.jsonl", jsonl_bytes)

        record = RemoteBatchRecord(
            provider=self.adapter.provider_name,
            intent_id=intent_id,
            origin_run_id=run_id,
            endpoint=endpoint,
            local_state="intent_created",
            remote_status="intent_created",
            total_requests=len(items),
            estimated_tokens=sum(i.estimated_tokens for i in items),
            lineage_tail_cuts=max_lineage_tail_cuts,
            created_at=now,
            updated_at=now,
        )
        member_keys = [(i.run_id, i.custom_id) for i in items]
        self.store.create_remote_batch_intent(record, member_keys, updated_at=now)

        events: list[EngineEvent] = []
        try:
            file_id = await self.adapter.upload_batch_file(
                jsonl_bytes,
                filename=f"{intent_id}.jsonl",
            )
            record.input_file_id = file_id
            record.updated_at = now
            self.store.update_remote_batch(record)

            remote = await self.adapter.create_batch(
                input_file_id=file_id,
                endpoint=endpoint,
                metadata={"lba_intent_id": intent_id, "lba_run_id": run_id},
            )
        except ProviderRateLimitError as exc:
            record.local_state = "aborted"
            record.remote_status = "rate_limited"
            record.updated_at = now
            self.store.update_remote_batch(record)
            self.store.release_items_to_pending(member_keys, updated_at=now)
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="batch_submit_rate_limited",
                        message=f"Rate/token limited submitting wave ({len(items)} items): {exc}",
                        details={"intent_id": intent_id, "retry_after": exc.retry_after},
                        created_at=now,
                    )
                )
            )
            return None, events
        except ProviderAPIError as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                record.local_state = "aborted"
                record.remote_status = "rejected"
                record.updated_at = now
                self.store.update_remote_batch(record)
                self.store.release_items_to_pending(member_keys, updated_at=now)
                events.append(
                    self.store.append_event(
                        EngineEvent(
                            run_id=run_id,
                            event_type="batch_submit_rejected",
                            message=f"Provider rejected wave ({exc.status_code}): {exc}",
                            details={"intent_id": intent_id, "status_code": exc.status_code},
                            created_at=now,
                        )
                    )
                )
                return None, events
            # Transport error or 5xx on create_batch: keep intent_created for next-tick recovery!
            events.append(
                self.store.append_event(
                    EngineEvent(
                        run_id=run_id,
                        event_type="batch_submit_uncertain",
                        message=(
                            f"Uncertain outcome creating batch for {intent_id}; "
                            "leaving intent_created for crash-safe recovery."
                        ),
                        details={"intent_id": intent_id, "error": str(exc)},
                        created_at=now,
                    )
                )
            )
            return None, events

        record.provider_batch_id = remote.batch_id
        record.remote_status = remote.status
        record.local_state = map_remote_status_to_local(remote.status)
        record.output_file_id = remote.output_file_id
        record.error_file_id = remote.error_file_id
        record.remote_created_at = remote.created_at
        record.completed_requests = remote.request_counts.completed
        record.failed_requests = remote.request_counts.failed
        record.updated_at = now
        self.store.update_remote_batch(record)

        events.append(
            self.store.append_event(
                EngineEvent(
                    run_id=run_id,
                    event_type="batch_submitted",
                    provider_batch_id=remote.batch_id,
                    message=(
                        f"Submitted wave {remote.batch_id} ({len(items)} requests, "
                        f"~{record.estimated_tokens:,} est. tokens)."
                    ),
                    details={
                        "intent_id": intent_id,
                        "endpoint": endpoint,
                        "requests": len(items),
                        "estimated_tokens": record.estimated_tokens,
                    },
                    created_at=now,
                )
            )
        )
        return record, events
