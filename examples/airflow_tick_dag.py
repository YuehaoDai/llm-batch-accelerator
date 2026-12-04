"""Example: Airflow-compatible Step/Pulse orchestration without keeping workers alive for 24h.

Demonstrates how ``enqueue`` -> ``tick`` -> ``collect`` integrates cleanly inside external
workflow orchestrators (Airflow sensors/deferrable operators, Temporal activities, K8s CronJobs).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from llm_batch_accelerator import (
    BatchAccelerator,
    BatchItemResult,
    BatchRequest,
    SyncBudget,
    TailCutPolicy,
    TickResult,
)


async def airflow_enqueue_task(
    run_id: str,
    requests: Sequence[BatchRequest],
    *,
    store_dsn: str = "sqlite:///.lba/state.db",
) -> str:
    """Task 1: Idempotently enqueue work and immediately resolve cache/in-flight reuse."""
    async with BatchAccelerator(
        provider="openai",
        store=store_dsn,
        tail_cut=TailCutPolicy.balanced(),
        sync_budget=SyncBudget.parse("1%"),
        reuse="inflight",
    ) as acc:
        record = await acc.enqueue(requests, run_id=run_id)
        return record.run_id


async def airflow_sensor_poke(
    run_id: str,
    *,
    store_dsn: str = "sqlite:///.lba/state.db",
) -> TickResult:
    """Task 2 (Sensor poke / Cron tick): Advance one deterministic step and exit."""
    async with BatchAccelerator(
        provider="openai",
        store=store_dsn,
        tail_cut=TailCutPolicy.balanced(),
        sync_budget=SyncBudget.parse("1%"),
        reuse="inflight",
    ) as acc:
        return await acc.tick(run_id)


async def airflow_collect_task(
    run_id: str,
    *,
    store_dsn: str = "sqlite:///.lba/state.db",
) -> list[BatchItemResult]:
    """Task 3: Incrementally drain reconciled results via monotonic cursor."""
    collected: list[BatchItemResult] = []
    cursor: int | None = None
    async with BatchAccelerator(provider="openai", store=store_dsn) as acc:
        while True:
            page = acc.collect(run_id, after_cursor=cursor, limit=1000)
            collected.extend(page.items)
            cursor = page.next_cursor
            if not page.has_more:
                break
    return collected


if __name__ == "__main__":
    sample_requests = [
        BatchRequest(
            custom_id="filing-001",
            endpoint="/v1/chat/completions",
            body={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Extract key risks in 3 bullets."}],
            },
        )
    ]

    async def demo() -> None:
        rid = await airflow_enqueue_task("daily-dag-2026-12-04", sample_requests)
        tick = await airflow_sensor_poke(rid)
        print(f"Run {rid}: state={tick.state}, next_poll={tick.next_poll_after_seconds}s")

    asyncio.run(demo())
