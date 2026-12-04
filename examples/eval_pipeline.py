"""Example: Managed Async SDK for offline evaluation or synthetic data generation."""

from __future__ import annotations

import asyncio

from llm_batch_accelerator import (
    BatchAccelerator,
    BatchRequest,
    SyncBudget,
    TailCutPolicy,
)


async def main() -> None:
    prompts = [
        "Summarize the trade-offs between optimistic and pessimistic locking.",
        "Explain why straggler requests delay large LLM batch jobs.",
        "List 3 pitfalls when reconciling cancelled batch JSONL archives.",
    ]
    requests = [
        BatchRequest(
            custom_id=f"eval-{idx}",
            endpoint="/v1/chat/completions",
            body={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
        )
        for idx, prompt in enumerate(prompts)
    ]

    async with BatchAccelerator(
        provider="openai",
        store="sqlite:///.lba/state.db",
        tail_cut=TailCutPolicy.balanced(),
        sync_budget=SyncBudget.parse("1%"),
        reuse="inflight",
    ) as acc:
        # Option A: Stream completed items as waves/sync finish
        async for item in acc.stream(requests, run_id="eval-demo-stream"):
            print(f"[{item.source}] {item.custom_id} -> {item.status}")

        # Option B: Re-run with identical payloads to verify zero-cost cache hits
        cached_report = await acc.run(requests, run_id="eval-demo-cached")
        print("Cached run summary:", cached_report.summary)


if __name__ == "__main__":
    asyncio.run(main())
