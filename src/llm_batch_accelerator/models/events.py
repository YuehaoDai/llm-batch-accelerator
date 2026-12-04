"""Provider batch metadata and audit report data models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from llm_batch_accelerator.models.requests import BatchItemResult
from llm_batch_accelerator.models.state import RunState


class BatchRequestCounts(BaseModel):
    """Per-batch request progress counts reported by the provider."""

    total: int = Field(default=0, ge=0)
    completed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)

    @property
    def unfinished(self) -> int:
        """Number of requests neither completed nor failed."""
        return max(self.total - self.completed - self.failed, 0)

    @property
    def completion_ratio(self) -> float:
        """Fraction of total requests finished (completed + failed), clamped to [0, 1]."""
        if self.total <= 0:
            return 0.0
        finished = min(self.completed + self.failed, self.total)
        return finished / self.total


class RemoteBatchInfo(BaseModel):
    """Normalized representation of a remote provider batch job."""

    provider: str = "openai"
    batch_id: str
    status: str
    endpoint: str = ""
    created_at: int | None = None
    in_progress_at: int | None = None
    finalizing_at: int | None = None
    completed_at: int | None = None
    failed_at: int | None = None
    expired_at: int | None = None
    cancelling_at: int | None = None
    cancelled_at: int | None = None
    input_file_id: str | None = None
    output_file_id: str | None = None
    error_file_id: str | None = None
    request_counts: BatchRequestCounts = Field(default_factory=BatchRequestCounts)
    metadata: dict[str, str] = Field(default_factory=dict)
    model: str | None = None

    @property
    def terminal_at(self) -> int | None:
        """Earliest non-null terminal timestamp associated with this batch."""
        for ts in (self.completed_at, self.expired_at, self.cancelled_at, self.failed_at):
            if ts is not None:
                return ts
        return None

    @property
    def duration_seconds(self) -> float | None:
        """Elapsed wall-clock seconds from created_at to terminal_at, if available."""
        if self.created_at is None or self.terminal_at is None:
            return None
        return float(max(self.terminal_at - self.created_at, 0))

    @property
    def is_terminal(self) -> bool:
        """True if the batch has reached a terminal provider state."""
        return self.status in {"completed", "failed", "expired", "cancelled"}


class ArchiveInspectionSample(BaseModel):
    """Diagnostics collected by inspecting a sampled batch's output/error files."""

    batch_id: str
    status: str
    error_lines: int = 0
    hidden_503_lines: int = 0
    malformed_json_lines: int = 0
    output_lines: int = 0
    output_truncated: bool = False
    error_truncated: bool = False
    stale_count_mismatch: bool = False
    detected_models: list[str] = Field(default_factory=list)


class AuditBatchSummary(BaseModel):
    """Compact per-batch row displayed in worst-offender tables and JSON reports."""

    batch_id: str
    status: str
    endpoint: str
    model: str | None = None
    created_at: int | None = None
    duration_hours: float | None = None
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    unfinished_requests: int = 0
    completion_ratio: float = 0.0


class AuditProjection(BaseModel):
    """Modeled tail-cut and hybrid sync impact derived from historical batches."""

    policy_name: str
    sync_budget_spec: str
    expired_batches_avoidable: int = 0
    total_expired_batches: int = 0
    estimated_straggler_hours_saved_low: float = 0.0
    estimated_straggler_hours_saved_high: float = 0.0
    estimated_speedup_low: float = 1.0
    estimated_speedup_high: float = 1.0
    remaining_requests_for_sync: int = 0
    extra_sync_request_ratio: float = 0.0
    within_sync_budget: bool = True
    assumptions: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Complete read-only audit report for historical provider batches."""

    provider: str
    generated_at: datetime
    lookback_days: int
    since_ts: int | None = None
    fetch_limit: int | None = None
    truncated_by_limit: bool = False
    actual_coverage_hours: float | None = None
    endpoint_filter: str | None = None
    model_filter: str | None = None

    total_batches: int = 0
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    unfinished_requests: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)

    turnaround_p50_hours: float | None = None
    turnaround_p90_hours: float | None = None
    turnaround_p99_hours: float | None = None

    expired_batches_count: int = 0
    expired_rate: float = 0.0
    expired_median_completion_ratio: float | None = None
    expired_high_completion_count: int = 0
    estimated_locked_batch_hours: float = 0.0
    slow_completed_batches_count: int = 0

    in_flight_batches_count: int = 0
    in_flight_high_completion_count: int = 0
    in_flight_tail_cut_candidates: int = 0
    cancelled_high_completion_count: int = 0

    small_slow_batches_count: int = 0
    small_slow_requests_count: int = 0
    small_slow_avg_hours: float | None = None

    projection: AuditProjection
    archive_samples: list[ArchiveInspectionSample] = Field(default_factory=list)
    worst_batches: list[AuditBatchSummary] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class EngineEvent(BaseModel):
    """Structured event emitted during enqueue, tick, tail-cut, sync, and reconciliation."""

    event_id: int | None = None
    run_id: str
    event_type: str
    message: str
    provider_batch_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ProgressCounts(BaseModel):
    """Snapshot of run-level item counts across states and result sources."""

    total: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    in_flight: int = 0
    pending: int = 0
    cached_hits: int = 0
    adopted_hits: int = 0
    sync_completed: int = 0
    batch_completed: int = 0


class TickResult(BaseModel):
    """Result of one stateless engine tick() step."""

    run_id: str
    state: RunState
    counts: ProgressCounts
    next_poll_after_seconds: float = 5.0
    events: list[EngineEvent] = Field(default_factory=list)


class CollectPage(BaseModel):
    """Cursor-paginated batch of completed/failed/cancelled item results."""

    run_id: str
    items: list[BatchItemResult] = Field(default_factory=list)
    next_cursor: int | None = None
    has_more: bool = False


class RunReport(BaseModel):
    """Final summary returned by BatchAccelerator.run()."""

    run_id: str
    provider: str
    state: RunState
    counts: ProgressCounts
    duration_seconds: float
    batch_waves: int = 0
    tail_cuts: int = 0
    results: list[BatchItemResult] = Field(default_factory=list)
    events: list[EngineEvent] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
