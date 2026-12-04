"""Unit tests for AsyncRequestPacer."""

from __future__ import annotations

import asyncio

import pytest

from llm_batch_accelerator.providers.pacer import AsyncRequestPacer


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_rejects_nonpositive_rpm() -> None:
    with pytest.raises(ValueError, match="positive"):
        AsyncRequestPacer(rpm=0)


def test_pacer_spaces_requests_by_rpm_interval() -> None:
    clock = FakeClock()
    pacer = AsyncRequestPacer(rpm=60.0, clock=clock, sleeper=clock.sleep)

    async def scenario() -> None:
        await pacer.acquire()
        await pacer.acquire()
        await pacer.acquire()

    asyncio.run(scenario())
    assert clock.sleeps == [pytest.approx(1.0), pytest.approx(1.0)]


def test_pacer_respects_backoff_without_shrinking() -> None:
    clock = FakeClock()
    pacer = AsyncRequestPacer(rpm=120.0, clock=clock, sleeper=clock.sleep)

    async def scenario() -> None:
        await pacer.acquire()
        pacer.record_backoff(5.0)
        pacer.record_backoff(2.0)  # must not shrink the 5s window
        await pacer.acquire()

    asyncio.run(scenario())
    assert clock.sleeps == [pytest.approx(5.0)]
