# Product Positioning & Roadmap

## Category

**Production LLM Batch Accelerator** — not a thin JSONL wrapper and not a general-purpose real-time LLM proxy.

## Core Value Proposition

> **Half the price. None of the 24-hour tail.**

Enable teams to adopt 50%-discounted asynchronous LLM Batch APIs in production without sacrificing predictable turnaround, restart safety, or archive integrity.

## Three Pillars

1. **Cut the Tail**: Adaptive multi-tier stall detection + bounded real-time fallback under an explicit extra-cost guardrail.
2. **Zero Double-Billing**: Canonical wire-payload hashing, cross-run reuse of completed results, adoption of in-flight batches, and intent-journaled submissions.
3. **Dirty-Archive Proof**: Deterministic reconciliation across `completed`, `cancelled`, and `expired` batch artifacts.

## Target Audiences

- **Open-Source Community (Adoption & Trust)**: AI engineers, data teams, and evaluation/synthetic-data practitioners running local or self-hosted workloads (`lba audit`, `lba run`, Python SDK with SQLite).
- **Commercial / Team Users (Sustained Revenue)**: Engineering teams running high-volume offline LLM pipelines who want zero-ops managed control planes (BYOK Cloud Runner), cross-project quota governance, shared result caches, and self-hosted enterprise operations.

## Explicit Non-Goals

- Competing as an online synchronous multi-model gateway.
- Replacing workflow orchestrators (Airflow, Temporal, Dagster); instead, provide both a managed `run()` mode and a step-based `enqueue` / `tick` / `collect` engine that integrates cleanly inside them.
- Coupling core transport/reconciliation logic to any domain-specific prompt or document schema.

## Phased Roadmap

1. **Phase 1 — Local-First Core (MIT Open Source)**
   - Clean-room protocol core (`engine`, `providers`, `storage`).
   - OpenAI Batch + Sync fallback adapter.
   - Local `SQLite` + filesystem artifact backend.
   - `lba audit` (read-only historical analyzer) and `lba run` CLI + Async Python SDK.
2. **Phase 2 — Multi-Provider & Distributed Storage**
   - Anthropic Message Batches & Google Gemini Batch adapters.
   - `PostgreSQL` + `S3/GCS` storage backend for multi-worker leases and conditional writes.
   - Lightweight local observability UI & optional OpenAI-compatible `/v1/batches` service wrapper.
3. **Phase 3 — Managed Control Plane & Team/Enterprise**
   - BYOK Cloud Runner (`--cloud`) with zero token markup.
   - Multi-project enqueued-token governance, shared team cache pools, RBAC/SSO, and production Helm deployment.
