"""Provider adapter protocol and typed error hierarchy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from llm_batch_accelerator.models.events import RemoteBatchInfo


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


@runtime_checkable
class ProviderBatchAdapter(Protocol):
    """Minimal read/control contract shared across LLM Batch API providers."""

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
