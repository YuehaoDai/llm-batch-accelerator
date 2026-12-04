"""Storage protocols for state persistence and artifact blobs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from llm_batch_accelerator.models.events import CollectPage, EngineEvent, ProgressCounts
from llm_batch_accelerator.models.requests import ErrorDetail, ItemSource, TokenUsage
from llm_batch_accelerator.models.state import (
    CachedResultRecord,
    ItemRecord,
    ItemState,
    ProgressSample,
    RemoteBatchLocalState,
    RemoteBatchRecord,
    RunRecord,
    RunState,
)


@runtime_checkable
class StateStore(Protocol):
    """Transactional state backend protocol (SQLite in Phase 1, Postgres in Phase 2)."""

    def close(self) -> None:
        """Close underlying database connections."""
        ...

    def create_or_get_run(self, run: RunRecord) -> tuple[RunRecord, bool]:
        """Insert run if absent, returning (record, created)."""
        ...

    def get_run(self, run_id: str) -> RunRecord | None:
        """Fetch a run by run_id."""
        ...

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        """List recent runs ordered newest first."""
        ...

    def update_run_state(
        self,
        run_id: str,
        state: RunState,
        *,
        updated_at: datetime,
        completed_at: datetime | None = None,
    ) -> None:
        """Update a run's lifecycle state."""
        ...

    def insert_items_if_missing(
        self,
        run_id: str,
        items: Sequence[ItemRecord],
    ) -> list[ItemRecord]:
        """Idempotently insert items keyed by (run_id, custom_id) and return current records."""
        ...

    def list_items(
        self,
        run_id: str,
        *,
        state: ItemState | None = None,
    ) -> list[ItemRecord]:
        """List items belonging to a run, optionally filtered by state."""
        ...

    def create_remote_batch_intent(
        self,
        record: RemoteBatchRecord,
        member_keys: Sequence[tuple[str, str]],
        *,
        updated_at: datetime,
    ) -> None:
        """Persist intent_created record, memberships, and mark items dispatched_batch."""
        ...

    def add_batch_memberships(
        self,
        provider: str,
        intent_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        item_state: Literal["dispatched_batch", "adopted_inflight"],
        provider_batch_id: str | None,
        updated_at: datetime,
    ) -> None:
        """Attach additional items (e.g. adopted_inflight) to an existing remote batch."""
        ...

    def list_batch_members(
        self,
        provider: str,
        intent_id: str,
    ) -> list[ItemRecord]:
        """Return all ItemRecords attached to a remote batch intent."""
        ...

    def update_remote_batch(self, record: RemoteBatchRecord) -> None:
        """Persist updated remote batch metadata and local state."""
        ...

    def list_remote_batches(
        self,
        *,
        provider: str | None = None,
        origin_run_id: str | None = None,
        local_states: Sequence[RemoteBatchLocalState] | None = None,
    ) -> list[RemoteBatchRecord]:
        """Query remote batch records by optional filters."""
        ...

    def list_active_batches_for_run(self, run_id: str) -> list[RemoteBatchRecord]:
        """List non-reconciled/non-aborted batches tied to this run via origin or adoption."""
        ...

    def find_adoptable_batches(
        self,
        provider: str,
        request_hashes: Sequence[str],
        *,
        exclude_run_id: str | None = None,
    ) -> dict[str, RemoteBatchRecord]:
        """Find in-flight remote batches currently processing matching request hashes."""
        ...

    def set_item_sync_dispatched(
        self,
        run_id: str,
        custom_id: str,
        *,
        updated_at: datetime,
    ) -> None:
        """Mark an item dispatched via real-time sync fallback."""
        ...

    def release_items_to_pending(
        self,
        keys: Sequence[tuple[str, str]],
        *,
        increment_tail_cut: bool = False,
        updated_at: datetime,
    ) -> None:
        """Return unfinished items back to pending for re-dispatch or sync finishing."""
        ...

    def apply_item_outcome(
        self,
        run_id: str,
        custom_id: str,
        *,
        state: Literal["completed", "failed", "cancelled"],
        source: ItemSource,
        status_code: int | None = None,
        result_body: dict[str, Any] | None = None,
        error: ErrorDetail | None = None,
        usage: TokenUsage | None = None,
        provider_batch_id: str | None = None,
        completed_at: datetime,
    ) -> ItemRecord:
        """Persist terminal outcome for an item and assign a monotonic result_seq."""
        ...

    def collect_results(
        self,
        run_id: str,
        *,
        after_cursor: int | None = None,
        limit: int = 1000,
    ) -> CollectPage:
        """Fetch cursor-paginated terminal results for a run."""
        ...

    def get_progress_counts(self, run_id: str) -> ProgressCounts:
        """Aggregate item counts by state and source for a run."""
        ...

    def record_progress_sample(self, sample: ProgressSample) -> None:
        """Append a progress observation for a remote batch."""
        ...

    def list_progress_samples(
        self,
        provider: str,
        provider_batch_id: str,
    ) -> list[ProgressSample]:
        """Return ordered progress observations for a remote batch."""
        ...

    def get_cached_results(
        self,
        provider: str,
        request_hashes: Sequence[str],
    ) -> dict[str, CachedResultRecord]:
        """Lookup completed results by (provider, request_hash)."""
        ...

    def put_cached_results(self, records: Sequence[CachedResultRecord]) -> None:
        """Upsert completed results into the global content-addressed cache."""
        ...

    def append_event(self, event: EngineEvent) -> EngineEvent:
        """Persist a structured engine event."""
        ...

    def list_events(
        self,
        run_id: str,
        *,
        after_event_id: int | None = None,
        limit: int = 200,
    ) -> list[EngineEvent]:
        """List events for a run in chronological order."""
        ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Blob artifact store protocol (LocalFS in Phase 1, S3/GCS in Phase 2)."""

    def put_text(self, key: str, content: str) -> str:
        """Atomically store UTF-8 text under key and return its URI."""
        ...

    def put_bytes(self, key: str, content: bytes) -> str:
        """Atomically store raw bytes under key and return its URI."""
        ...

    def get_text(self, key: str) -> str | None:
        """Read UTF-8 text by key, or None if missing."""
        ...
