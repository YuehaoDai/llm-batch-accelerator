"""Unit tests for OpenAIAdapter using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from llm_batch_accelerator.providers.base import ProviderAuthError, ProviderRateLimitError
from llm_batch_accelerator.providers.openai import OpenAIAdapter
from llm_batch_accelerator.providers.pacer import AsyncRequestPacer


def _instant_pacer() -> AsyncRequestPacer:
    now = [0.0]

    def clock() -> float:
        return now[0]

    async def sleeper(seconds: float) -> None:
        now[0] += seconds

    return AsyncRequestPacer(rpm=10_000.0, clock=clock, sleeper=sleeper)


def test_missing_api_key_raises_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderAuthError, match="OPENAI_API_KEY"):
        OpenAIAdapter()


def test_list_batches_paginates_and_stops_at_since_ts() -> None:
    seen_after: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        after = request.url.params.get("after")
        seen_after.append(after)
        if after is None:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "batch_3",
                            "status": "completed",
                            "endpoint": "/v1/chat/completions",
                            "created_at": 3000,
                            "completed_at": 6600,
                            "request_counts": {"total": 100, "completed": 100, "failed": 0},
                            "metadata": {"model": "gpt-4o-mini"},
                        },
                        {
                            "id": "batch_2",
                            "status": "expired",
                            "endpoint": "/v1/chat/completions",
                            "created_at": 2000,
                            "expired_at": 88400,
                            "request_counts": {"total": 100, "completed": 99, "failed": 0},
                        },
                    ],
                    "has_more": True,
                    "last_id": "batch_2",
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "batch_1",
                        "status": "completed",
                        "endpoint": "/v1/chat/completions",
                        "created_at": 1000,  # older than since_ts=1500
                        "completed_at": 4600,
                        "request_counts": {"total": 50, "completed": 50, "failed": 0},
                    }
                ],
                "has_more": True,
                "last_id": "batch_1",
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIAdapter(
                api_key="sk-test",
                http_client=client,
                pacer=_instant_pacer(),
            )
            batches = await adapter.list_batches(limit=50, since_ts=1500)
            await adapter.aclose()  # must not close caller-provided client
            assert not client.is_closed
            assert [b.batch_id for b in batches] == ["batch_3", "batch_2"]
            assert batches[0].model == "gpt-4o-mini"

    asyncio.run(scenario())
    assert seen_after == [None, "batch_2"]


def test_list_batches_retries_429_and_respects_401() -> None:
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.1"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "batch_ok",
                        "status": "completed",
                        "endpoint": "/v1/embeddings",
                        "created_at": 5000,
                        "completed_at": 5600,
                        "request_counts": {"total": 10, "completed": 10, "failed": 0},
                    }
                ],
                "has_more": False,
            },
        )

    async def scenario_retry() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
            adapter = OpenAIAdapter(
                api_key="sk-test",
                http_client=client,
                pacer=_instant_pacer(),
                max_retries=2,
            )
            batches = await adapter.list_batches(limit=10)
            assert len(batches) == 1
            assert batches[0].batch_id == "batch_ok"

    asyncio.run(scenario_retry())
    assert attempts == 2

    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    async def scenario_401() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(auth_fail_handler)) as client:
            adapter = OpenAIAdapter(
                api_key="sk-bad",
                http_client=client,
                pacer=_instant_pacer(),
            )
            with pytest.raises(ProviderAuthError):
                await adapter.get_batch("batch_1")

    asyncio.run(scenario_401())


def test_429_exhausted_raises_rate_limit_error() -> None:
    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1"}, text="too many requests")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(always_429)) as client:
            adapter = OpenAIAdapter(
                api_key="sk-test",
                http_client=client,
                pacer=_instant_pacer(),
                max_retries=1,
            )
            with pytest.raises(ProviderRateLimitError) as exc_info:
                await adapter.list_batches(limit=5)
            assert exc_info.value.retry_after == 1.0

    asyncio.run(scenario())


def test_download_file_text_respects_max_bytes() -> None:
    line = json.dumps({"custom_id": "req-1", "response": {"body": {"model": "gpt-4o-mini"}}}) + "\n"
    payload = (line * 10).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/files/file_123/content"
        return httpx.Response(200, content=payload)

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            adapter = OpenAIAdapter(
                api_key="sk-test",
                http_client=client,
                pacer=_instant_pacer(),
            )
            text = await adapter.download_file_text("file_123", max_bytes=120)
            assert len(text.encode("utf-8")) <= 120
            assert "req-1" in text

            full_text = await adapter.download_file_text("file_123")
            assert len(full_text.encode("utf-8")) == len(payload)

    asyncio.run(scenario())
