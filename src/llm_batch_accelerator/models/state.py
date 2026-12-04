"""Persistent dual-layer state models for runs, logical items, and remote batches."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from llm_batch_accelerator.models.requests import ErrorDetail, ItemSource, TokenUsage

RunState = Literal["running", "completed", "failed", "cancelled"]

ItemState = Literal[
    "pending",
    "cached",
    "adopted_inflight",
    "dispatched_batch",
    "dispatched_sync",
    "completed",
    "failed",
    "cancelled",
]

RemoteBatchLocalState = Literal[
    "intent_created",
    "submitted",
    "in_progress",
    "finalizing",
    "cancelling",
    "reconciling",
    "reconciled",
    "aborted",
]


class RunRecord(BaseModel):
    """Persistent run metadata and policy snapshot."""

    run_id: str
    provider: str
    state: RunState = "running"
    reuse_mode: str = "inflight"
    tail_cut_policy_json: str = "{}"
    sync_budget_json: str = "{}"
    packaging_policy_json: str = "{}"
    retry_policy_json: str = "{}"
    total_items: int = 0
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class ItemRecord(BaseModel):
    """Logical item record scoped to (run_id, custom_id)."""

    run_id: str
    custom_id: str
    endpoint: str
    method: str = "POST"
    body: dict[str, Any]
    metadata: dict[str, str] = Field(default_factory=dict)
    request_hash: str
    estimated_tokens: int = 0
    state: ItemState = "pending"
    attempt_count: int = 0
    tail_cut_count: int = 0
    active_remote_batch_id: str | None = None
    source: ItemSource | None = None
    status_code: int | None = None
    result_body: dict[str, Any] | None = None
    error: ErrorDetail | None = None
    usage: TokenUsage | None = None
    result_seq: int | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class RemoteBatchRecord(BaseModel):
    """Global remote batch record tracked across runs."""

    provider: str
    intent_id: str
    provider_batch_id: str | None = None
    origin_run_id: str
    endpoint: str
    local_state: RemoteBatchLocalState = "intent_created"
    remote_status: str = "intent_created"
    input_file_id: str | None = None
    output_file_id: str | None = None
    error_file_id: str | None = None
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    estimated_tokens: int = 0
    lineage_tail_cuts: int = 0
    tail_cut_triggered: bool = False
    tail_cut_shadow_logged: bool = False
    cancelling_since: datetime | None = None
    remote_created_at: int | None = None
    created_at: datetime
    updated_at: datetime


class ProgressSample(BaseModel):
    """Time-series progress snapshot recorded during polling for stall detection."""

    sample_id: int | None = None
    provider: str
    provider_batch_id: str
    remote_status: str
    total_requests: int
    completed_requests: int
    failed_requests: int
    sampled_at: datetime


class CachedResultRecord(BaseModel):
    """Completed item stored in global content-addressed cache by (provider, request_hash)."""

    provider: str
    request_hash: str
    status_code: int
    body: dict[str, Any]
    usage: TokenUsage | None = None
    source_batch_id: str | None = None
    created_at: datetime
