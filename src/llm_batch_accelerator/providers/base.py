"""Provider adapter protocols, sync response model, and typed error hierarchy."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from llm_batch_accelerator.models.events import RemoteBatchInfo
from llm_batch_accelerator.models.requests import ErrorDetail, TokenUsage


class ProviderError(Exception):
    """Base error for provider transport or API failures."""


class ProviderAuthError(ProviderError):
    """Raised when provider credentials are missing, expired, or rejected."""


class ProviderRateLimitError(ProviderError):
    """Raised when the provider throttles requests (HTTP 429) past retry limits."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ProviderAPIError(ProviderError):
    """Raised on unexpected HTTP status codes or malformed provider payloads."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SyncResponse(BaseModel):
    """Normalized response from a real-time synchronous fallback API call."""

    status_code: int
    body: dict[str, Any] | None = None
    error: ErrorDetail | None = None
    usage: TokenUsage | None = None
    retry_after: float | None = None


@runtime_checkable
class ProviderBatchAdapter(Protocol):
    """Minimal read-only contract shared across LLM Batch API providers."""

    provider_name: str

    async def list_batches(
        self,
        *,
        limit: int = 100,
        since_ts: int | None = None,
    ) -> list[RemoteBatchInfo]:
        """List recent batch jobs, ordered newest first."""
        ...

    async def get_batch(self, batch_id: str) -> RemoteBatchInfo:
        """Fetch a single batch job by provider batch ID."""
        ...

    async def download_file_text(
        self,
        file_id: str,
        *,
        max_bytes: int | None = None,
    ) -> str:
        """Download file content as UTF-8 text, optionally capped at max_bytes."""
        ...

    async def aclose(self) -> None:
        """Release underlying HTTP resources."""
        ...


@runtime_checkable
class ExecutionBatchAdapter(ProviderBatchAdapter, Protocol):
    """Full read/write/sync contract required by the BatchAccelerator execution engine."""

    async def upload_batch_file(
        self,
        content: bytes,
        *,
        filename: str = "batch_input.jsonl",
    ) -> str:
        """Upload a JSONL input file and return the provider file ID."""
        ...

    async def create_batch(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        metadata: dict[str, str] | None = None,
        completion_window: str = "24h",
    ) -> RemoteBatchInfo:
        """Create a remote batch job (must NOT blindly auto-retry on timeout)."""
        ...

    async def cancel_batch(self, batch_id: str) -> RemoteBatchInfo:
        """Request cancellation of an in-flight remote batch."""
        ...

    async def execute_sync_request(
        self,
        *,
        endpoint: str,
        body: dict[str, Any],
        method: str = "POST",
    ) -> SyncResponse:
        """Execute one real-time request without hidden retries."""
        ...
