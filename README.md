# llm-batch-accelerator

**Half the price. None of the 24-hour tail.**

`llm-batch-accelerator` (`lba`) is an open-source accelerator and reliability engine for LLM Batch APIs (OpenAI first, with Anthropic and Gemini adapters planned). It preserves the 50% batch discount while eliminating multi-hour straggler lock-in, broken partial-archive recovery, and duplicate billing across restarts.

## Why It Exists

Native LLM Batch APIs cut token spend by 50%, but running large workloads in production exposes three recurring bottlenecks:

1. **Straggler Tail Lock-In**: Large batches frequently complete 95%–99% of requests quickly, then stall on the remaining tail until hitting the 24-hour expiration window.
2. **Double-Billing on Retries & Restarts**: Re-submitting an input file after an interruption, timeout, or pipeline upgrade replays requests that already completed or are still in flight.
3. **Dirty Partial Archives**: Cancelled and expired batch outputs can arrive with unordered records, hidden `503` error lines, truncated payloads, or stale progress counters.

## Core Capabilities

- **Adaptive 3-Tier Tail-Cutting & Bounded Hybrid Sync**: Detect stalled batches across calibrated `Ultra / Standard / High-Age` tiers (`off` / `shadow` / `active`), cancel early to release completed results, and finish bounded tails through real-time APIs under an explicit `SyncBudget` guardrail (with automatic fallback to Batch on `429`).
- **Zero Double-Billing & In-Flight Adoption**: Deterministic SHA-256 hashing over the canonical wire payload and provider contract enables cross-run caching, adoption of still-running batches, and intent-journaled submissions (`max_retries=0` on creation).
- **Crash-Safe Dirty Archive Reconciliation**: Safely unpack and reconcile `completed`, `cancelled`, `expired`, and `failed` batch artifacts by `custom_id` before rescheduling only the verified unfinished delta.

## Quickstart CLI

```bash
# 1. Read-only audit of recent OpenAI batch history (quantify tail-cut speedup & sync impact)
lba audit --days 30
lba audit --days 30 --inspect-archives 5 --format html --out audit.html

# 2. Run a standard OpenAI Batch JSONL workload with tail-cutting, 1% sync cap, and cross-run reuse
lba run requests.jsonl -o results.jsonl --errors errors.jsonl --run-id batch-dec04

# 3. Run simplified body-only JSONL by passing --endpoint explicitly
lba run prompts.jsonl -o results.jsonl --endpoint /v1/chat/completions --model gpt-4o-mini

# 4. Inspect, resume, cancel+drain, or re-export locally
lba status
lba resume batch-dec04 -o results.jsonl
lba cancel batch-dec04 --drain
lba export batch-dec04 -o results.jsonl --output-format enriched
```

## Python Async SDK

### Managed Mode

```python
import asyncio
from llm_batch_accelerator import BatchAccelerator, BatchRequest, SyncBudget, TailCutPolicy

async def main() -> None:
    requests = [
        BatchRequest(
            custom_id="doc-1",
            endpoint="/v1/chat/completions",
            body={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Summarize."}]},
        )
    ]
    async with BatchAccelerator(
        provider="openai",
        store="sqlite:///.lba/state.db",
        tail_cut=TailCutPolicy.balanced(),
        sync_budget=SyncBudget.parse("1%"),
        reuse="inflight",
    ) as acc:
        report = await acc.run(requests, run_id="demo-run")
        print(report.summary)

asyncio.run(main())
```

### Step / Pulse Mode (Airflow, Temporal, K8s CronJobs)

```python
async with BatchAccelerator(store="sqlite:///.lba/state.db") as acc:
    run = await acc.enqueue(requests, run_id="daily-2026-12-04")
    tick = await acc.tick(run.run_id)
    page = acc.collect(run.run_id, after_cursor=None, limit=1000)
```

## Local Development

```bash
uv sync --python 3.12
uv run ruff check src tests
uv run pytest -v
```
