# Architecture & Public Contract

`llm-batch-accelerator` (`lba`) is a clean-room, wire-level reliability and latency optimization engine for asynchronous LLM Batch APIs.

## 1. Design Principles

1. **Zero Business Coupling**: Core components operate strictly on wire-level HTTP envelopes (`method`, `endpoint`, `body`, `custom_id`) and provider responses. No prompt templates, domain schemas, or orchestrator-specific hooks exist in the core.
2. **Native Provider Wire Payloads**: Each `ProviderBatchAdapter` consumes its provider's native payload structure (`endpoint + body`) with zero lossy parameter translation.
3. **Explicit Cost Guardrails**: Every transition to real-time synchronous execution is gated by an explicit `SyncBudget` (e.g., `1%` extra spend, `0` for batch-only re-dispatch), displayed upfront in CLI runs and recorded per item.
4. **Crash-Safe & Re-entrant**: Submission intents are journaled before network dispatch, archives are reconciled defensively by `custom_id`, and managed runs share the exact same state machine as step-based orchestrator ticks.

---

## 2. Public CLI Surface (`lba`)

| Command | Status | Purpose |
|---|---|---|
| `lba audit` | Milestone 1 | Read-only analysis of historical batches, expired-tail diagnosis, and Tail-Cut + Sync projection |
| `lba run` | Milestone 2 | Managed execution of a JSONL workload with adaptive Tail-Cut, Sync finishing, and reuse |
| `lba status` | Milestone 2 | Inspect active or completed runs, in-flight batches, tail-cut events, and cost breakdown |
| `lba resume` | Milestone 2 | Resume an interrupted run by `run_id` |
| `lba cancel` | Milestone 2 | Cancel in-flight remote batches and optionally drain/reconcile partial archives (`--drain`) |
| `lba export` | Milestone 2 | Re-export cleanly reconciled `results.jsonl` / `errors.jsonl` from the state store |

### Locked `lba run` Defaults & Input Contract

- **Defaults**: `--tail-cut active`, `--policy balanced`, `--sync-budget 1%`, `--reuse inflight`, `--store sqlite:///.lba/state.db`, `--output-format openai`.
- **Standard Input**: Native OpenAI Batch JSONL (`{"custom_id", "method", "url", "body"}`) works out of the box with no extra flags.
- **Simplified Input**: When `--endpoint` (and optional `--model`) is explicitly provided, `lba run` accepts raw request-body lines and deterministically assigns `custom_id` values. Mixed formats in a single file fail fast rather than silently guessing.

---

## 3. Python Async SDK Contract

The SDK exposes two execution styles backed by the exact same engine:

- **Managed mode** (`await acc.run(requests, run_id=...)` / `async for item in acc.stream(...)`): convenience loop driving `enqueue` -> `tick` -> `collect`.
- **Step / Pulse mode** (`enqueue`, `tick`, `collect`): stateless, re-entrant primitives designed for Airflow, Temporal, Dagster, or Kubernetes CronJobs.

```python
async with BatchAccelerator(
    provider="openai",
    store="sqlite:///.lba/state.db",
    tail_cut=TailCutPolicy.balanced(),
    sync_budget=SyncBudget.parse("1%"),
    reuse="inflight",
) as acc:
    run = await acc.enqueue(run_id="daily-2026-12-04", requests=requests)
    tick = await acc.tick(run.run_id)
    page = await acc.collect(run.run_id, after_cursor=None, limit=1000)
```

---

## 4. Module Layout

```text
src/llm_batch_accelerator/
├── models/       # Pydantic v2 contracts: policies, state records, events, audit reports
├── providers/    # ProviderBatchAdapter protocol, AsyncRequestPacer, OpenAIAdapter
├── storage/      # StateStore & ArtifactStore protocols (Phase 1: SQLite + LocalFS; Phase 2: Postgres + S3)
├── engine/       # Pure protocol logic: auditor, identity, journal, packer, tail_cut, sync_router, reconciler, reuse, orchestrator
└── reporting/    # Terminal (Rich), Markdown, and self-contained HTML report renderers
```

---

## 5. Dual-Layer State Machines

Logical items and remote batches are modeled separately and linked via memberships so a single logical item can survive multi-wave tail-cuts and a single remote batch can be adopted across runs.

### Logical Item State (`(run_id, custom_id)`)

```text
pending ──▶ cached            (matched completed wire-hash artifact)
        ──▶ adopted_inflight  (attached to an existing in-flight remote batch)
        ──▶ dispatched_batch  (packed into a newly submitted remote batch wave)
        ──▶ dispatched_sync   (routed to real-time sync fallback inside SyncBudget)
        ──▶ completed | failed | cancelled
```

Items in `adopted_inflight`, `dispatched_batch`, or `dispatched_sync` return to `pending` automatically if their batch is cancelled/expired without producing that item or if real-time fallback hits rate limits.

### Global Remote Batch State (`(provider, provider_batch_id)`)

```text
intent_created ──▶ submitted ──▶ in_progress ──▶ finalizing
                                      │               │
                                      ▼               ▼
                                 cancelling ──▶ reconciling ──▶ reconciled
```

---

## 6. Deterministic 8-Step `tick(run_id)` Pipeline

1. **Intent Recovery (`DispatchJournal`)**: Reconcile any `intent_created` records by checking `metadata.lba_intent_id` against the provider before clearing or retrying (`max_retries=0` on creation).
2. **In-Flight Polling (`AsyncRequestPacer`)**: Poll remote status under the management RPM token bucket and record `ProgressSample` points for stall detection and `audit --from-store` replay.
3. **Dirty Archive Reconciliation (`DirtyArchiveReconciler`)**: Download `output_file` and `error_file` after terminal visibility grace period; tolerate malformed/truncated JSON lines, hidden `503` error lines, and stale `request_counts`; write verified outputs to the wire-hash cache and return unfinished items to `pending`.
4. **Three-Tier Tail-Cut Evaluation (`TailCutEvaluator`)**: Evaluate `Ultra`, `Standard`, and `High-Age` stall tiers and `max_tail_cuts` caps (`shadow` logs events only; `active` issues remote cancellation).
5. **Cross-Run Reuse Check (`ReuseResolver`)**: Match newly returned `pending` items against completed cache or adoptable in-flight batches.
6. **Budgeted Hybrid Sync (`HybridSyncRouter`)**: Drain bounded remainders (`max_tail_ratio`, `max_tail_items`, `SyncBudget`) via real-time API with automatic fallback to Batch on 429/transient errors.
7. **Dynamic Packaging (`DynamicPacker`)**: Pack remaining `pending` items under count/byte/token ceilings and cold/steady/backlog linger rules, write WAL intent, and submit.
8. **Result & Next Poll (`TickResult`)**: Emit updated `ProgressCounts`, structured `EngineEvent` list, and adaptive `next_poll_after_seconds`.

---

## 7. Phase 1 vs Phase 2 Storage Boundary

- **Phase 1 (Local-First MIT)**: `SQLiteStateStore` (WAL mode, transactional state transitions) + `LocalArtifactStore` (atomic temp-file + rename).
- **Phase 2 (Distributed)**: `PostgresStateStore` + `S3ArtifactStore` implementing the exact same `StateStore` (with optional `lease_owner` / optimistic version guards) and `ArtifactStore` (URI-addressed blobs) protocols, requiring zero engine changes.
