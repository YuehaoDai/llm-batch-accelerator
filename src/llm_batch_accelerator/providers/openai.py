"""OpenAI Batch API adapter (read-only audit & archive access in Milestone 1)."""

from __future__ import annotations

import os
from typing import Any, Self

import httpx

from llm_batch_accelerator.models.events import BatchRequestCounts, RemoteBatchInfo
from llm_batch_accelerator.providers.base import (
    ProviderAPIError,
    ProviderAuthError,
    ProviderRateLimitError,
)
from llm_batch_accelerator.providers.pacer import AsyncRequestPacer

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_ARCHIVE_BYTES = 5 * 1024 * 1024


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return max(parsed, 0.0)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_openai_batch(payload: dict[str, Any]) -> RemoteBatchInfo:
    counts_raw = payload.get("request_counts") or {}
    counts = BatchRequestCounts(
        total=max(_as_int(counts_raw.get("total")) or 0, 0),
        completed=max(_as_int(counts_raw.get("completed")) or 0, 0),
        failed=max(_as_int(counts_raw.get("failed")) or 0, 0),
    )
    raw_meta = payload.get("metadata") or {}
    metadata = {str(k): str(v) for k, v in raw_meta.items() if v is not None}
    model = payload.get("model") or metadata.get("model")

    return RemoteBatchInfo(
        provider="openai",
        batch_id=str(payload["id"]),
        status=str(payload.get("status", "unknown")),
        endpoint=str(payload.get("endpoint", "")),
        created_at=_as_int(payload.get("created_at")),
        in_progress_at=_as_int(payload.get("in_progress_at")),
        finalizing_at=_as_int(payload.get("finalizing_at")),
        completed_at=_as_int(payload.get("completed_at")),
        failed_at=_as_int(payload.get("failed_at")),
        expired_at=_as_int(payload.get("expired_at")),
        cancelling_at=_as_int(payload.get("cancelling_at")),
        cancelled_at=_as_int(payload.get("cancelled_at")),
        input_file_id=payload.get("input_file_id"),
        output_file_id=payload.get("output_file_id"),
        error_file_id=payload.get("error_file_id"),
        request_counts=counts,
        metadata=metadata,
        model=str(model) if model else None,
    )


class OpenAIAdapter:
    """Async OpenAI Batch API client with RPM pacing and transient GET retries."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
        project: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        http_client: httpx.AsyncClient | None = None,
        pacer: AsyncRequestPacer | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ProviderAuthError(
                "OPENAI_API_KEY is not set. Export OPENAI_API_KEY or pass an API key."
            )
        self._api_key = resolved_key.strip()
        resolved_base = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        ).rstrip("/")
        self.base_url = resolved_base
        self._organization = organization or os.environ.get("OPENAI_ORG_ID")
        self._project = project or os.environ.get("OPENAI_PROJECT_ID")
        self._max_retries = max(max_retries, 0)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._pacer = pacer or AsyncRequestPacer(rpm=80.0)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
        }
        if self._organization:
            headers["OpenAI-Organization"] = self._organization
        if self._project:
            headers["OpenAI-Project"] = self._project
        return headers

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client only if this adapter created it."""
        if self._owns_client:
            await self._client.aclose()

    async def _get_with_retry(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            await self._pacer.acquire()
            try:
                response = await self._client.get(
                    url,
                    headers=self._headers(),
                    params=params,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise ProviderAPIError(f"OpenAI GET {path} failed: {exc}") from exc
                delay = float(2**attempt)
                self._pacer.record_backoff(delay)
                await self._pacer.sleep(delay)
                continue

            if response.status_code in (401, 403):
                raise ProviderAuthError(
                    f"OpenAI authentication failed ({response.status_code}): {response.text[:300]}"
                )

            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                delay = retry_after if retry_after is not None else float(2**attempt)
                self._pacer.record_backoff(delay)
                if attempt >= self._max_retries:
                    raise ProviderRateLimitError(
                        f"OpenAI rate limited GET {path}: {response.text[:300]}",
                        retry_after=retry_after,
                    )
                await self._pacer.sleep(delay)
                continue

            if 500 <= response.status_code < 600:
                delay = float(2**attempt)
                self._pacer.record_backoff(delay)
                if attempt >= self._max_retries:
                    raise ProviderAPIError(
                        f"OpenAI server error ({response.status_code}) on GET {path}: "
                        f"{response.text[:300]}",
                        status_code=response.status_code,
                    )
                await self._pacer.sleep(delay)
                continue

            if response.status_code >= 400:
                raise ProviderAPIError(
                    f"OpenAI API error ({response.status_code}) on GET {path}: "
                    f"{response.text[:300]}",
                    status_code=response.status_code,
                )

            return response

        raise ProviderAPIError(f"OpenAI GET {path} failed: {last_exc}")

    async def list_batches(
        self,
        *,
        limit: int = 100,
        since_ts: int | None = None,
    ) -> list[RemoteBatchInfo]:
        """Paginate /batches newest-first, stopping early once older than since_ts."""
        if limit <= 0:
            return []

        collected: list[RemoteBatchInfo] = []
        after: str | None = None

        while len(collected) < limit:
            page_limit = min(100, limit - len(collected))
            params: dict[str, Any] = {"limit": page_limit}
            if after is not None:
                params["after"] = after

            response = await self._get_with_retry("/batches", params=params)
            payload = response.json()
            items = payload.get("data") or []
            if not items:
                break

            hit_cutoff = False
            for raw in items:
                batch = _parse_openai_batch(raw)
                if since_ts is not None and batch.created_at is not None and batch.created_at < since_ts:
                    hit_cutoff = True
                    continue
                collected.append(batch)
                if len(collected) >= limit:
                    break

            if hit_cutoff or not payload.get("has_more"):
                break

            last_id = payload.get("last_id") or items[-1].get("id")
            if not last_id or last_id == after:
                break
            after = str(last_id)

        return collected

    async def get_batch(self, batch_id: str) -> RemoteBatchInfo:
        """Retrieve a single batch by ID."""
        response = await self._get_with_retry(f"/batches/{batch_id}")
        return _parse_openai_batch(response.json())

    async def download_file_text(
        self,
        file_id: str,
        *,
        max_bytes: int | None = DEFAULT_MAX_ARCHIVE_BYTES,
    ) -> str:
        """Stream file content up to max_bytes and decode as UTF-8 text."""
        path = f"/files/{file_id}/content"
        url = f"{self.base_url}{path}"

        for attempt in range(self._max_retries + 1):
            await self._pacer.acquire()
            try:
                async with self._client.stream("GET", url, headers=self._headers()) as response:
                    if response.status_code in (401, 403):
                        body = await response.aread()
                        raise ProviderAuthError(
                            f"OpenAI authentication failed ({response.status_code}): "
                            f"{body.decode('utf-8', errors='replace')[:300]}"
                        )

                    if response.status_code == 429:
                        body = await response.aread()
                        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                        delay = retry_after if retry_after is not None else float(2**attempt)
                        self._pacer.record_backoff(delay)
                        if attempt >= self._max_retries:
                            raise ProviderRateLimitError(
                                f"OpenAI rate limited GET {path}: "
                                f"{body.decode('utf-8', errors='replace')[:300]}",
                                retry_after=retry_after,
                            )
                        await self._pacer.sleep(delay)
                        continue

                    if 500 <= response.status_code < 600:
                        body = await response.aread()
                        delay = float(2**attempt)
                        self._pacer.record_backoff(delay)
                        if attempt >= self._max_retries:
                            raise ProviderAPIError(
                                f"OpenAI server error ({response.status_code}) on GET {path}: "
                                f"{body.decode('utf-8', errors='replace')[:300]}",
                                status_code=response.status_code,
                            )
                        await self._pacer.sleep(delay)
                        continue

                    if response.status_code >= 400:
                        body = await response.aread()
                        raise ProviderAPIError(
                            f"OpenAI API error ({response.status_code}) on GET {path}: "
                            f"{body.decode('utf-8', errors='replace')[:300]}",
                            status_code=response.status_code,
                        )

                    chunks: list[bytes] = []
                    total_bytes = 0
                    async for chunk in response.aiter_bytes():
                        if max_bytes is not None and total_bytes + len(chunk) > max_bytes:
                            remaining = max_bytes - total_bytes
                            if remaining > 0:
                                chunks.append(chunk[:remaining])
                            break
                        chunks.append(chunk)
                        total_bytes += len(chunk)

                    return b"".join(chunks).decode("utf-8", errors="replace")
            except httpx.HTTPError as exc:
                if attempt >= self._max_retries:
                    raise ProviderAPIError(f"OpenAI stream GET {path} failed: {exc}") from exc
                delay = float(2**attempt)
                self._pacer.record_backoff(delay)
                await self._pacer.sleep(delay)

        raise ProviderAPIError(f"OpenAI stream GET {path} failed after retries.")
