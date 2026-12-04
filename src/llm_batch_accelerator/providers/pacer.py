"""Async RPM rate pacer and shared 429 cooldown coordinator."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable


class AsyncRequestPacer:
    """Spaces management API requests to respect provider RPM limits and cooldowns."""

    def __init__(
        self,
        rpm: float = 80.0,
        *,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}")
        self.rpm = float(rpm)
        self._min_interval = 60.0 / self.rpm
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or asyncio.sleep
        self._lock = asyncio.Lock()
        self._next_allowed_at: float | None = None
        self._backoff_until: float = 0.0

    @property
    def min_interval_seconds(self) -> float:
        """Minimum elapsed seconds between consecutive requests."""
        return self._min_interval

    async def sleep(self, seconds: float) -> None:
        """Sleep using the configured async sleeper (test-injectable)."""
        if seconds > 0:
            await self._sleeper(seconds)

    async def acquire(self) -> None:
        """Wait until the next request slot and any active backoff window have elapsed."""
        async with self._lock:
            now = self._clock()
            target = now
            if self._next_allowed_at is not None:
                target = max(target, self._next_allowed_at)
            target = max(target, self._backoff_until)

            wait_seconds = target - now
            if wait_seconds > 0:
                await self._sleeper(wait_seconds)
                now = self._clock()
                slot_start = max(now, target)
            else:
                slot_start = now

            self._next_allowed_at = slot_start + self._min_interval

    def record_backoff(self, seconds: float) -> None:
        """Push the shared cooldown deadline forward without shrinking an existing window."""
        if seconds <= 0:
            return
        deadline = self._clock() + seconds
        self._backoff_until = max(self._backoff_until, deadline)
