# llm-batch-accelerator

**Half the price. None of the 24-hour tail.**

`llm-batch-accelerator` (`lba`) is an open-source accelerator and reliability engine for LLM Batch APIs (OpenAI first, with Anthropic and Gemini adapters planned). It keeps the 50% batch discount while eliminating multi-hour straggler lock-in, broken partial-archive recovery, and duplicate billing across restarts.

## Why It Exists

Native LLM Batch APIs cut token spend by 50%, but running large workloads in production exposes three recurring bottlenecks:

1. **Straggler Tail Lock-In**: Large batches frequently complete 95%–99% of requests quickly, then stall on the remaining tail until hitting the 24-hour expiration window.
2. **Double-Billing on Retries & Restarts**: Re-submitting an input file after an interruption, timeout, or pipeline upgrade replays requests that already completed or are still in flight.
3. **Dirty Partial Archives**: Cancelled and expired batch outputs can arrive with unordered records, transient error lines, truncated payloads, or stale progress counters.

## Core Capabilities

- **Adaptive Tail-Cutting & Hybrid Real-Time Fallback**: Detect stalled batches across calibrated age/progress tiers, cancel early to release completed results, and optionally finish the bounded remainder through synchronous real-time APIs under an explicit cost budget.
- **Zero Double-Billing & In-Flight Adoption**: Deterministic SHA-256 hashing over the canonical wire payload and provider contract enables cross-run caching, adoption of still-running batches, and crash-safe submission intent journaling.
- **Crash-Safe Archive Reconciliation**: Safely unpack and reconcile `completed`, `cancelled`, and `expired` batch output/error files by `custom_id` before rescheduling only the verified unfinished delta.

## Planned CLI Workflow

```bash
# 1. Read-only audit of recent provider batch history (estimate tail-cut speedup & cost impact)
lba audit --days 30

# 2. Run a JSONL batch workload with adaptive tail-cutting and bounded real-time tail finishing
lba run requests.jsonl --tail-cut auto --sync-budget 1% --resume
```

## Provider Roadmap

- **OpenAI Batch API** (Primary focus)
- **Anthropic Message Batches API** (Planned)
- **Google Gemini Batch Mode** (Planned)

## Local Development

```bash
uv sync --python 3.12
uv run lba --version
uv run pytest
```
