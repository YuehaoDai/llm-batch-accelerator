# Changelog

All notable changes to `llm-batch-accelerator` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-04

### Added
- `lba audit --share` / `--format share` shareable terminal card renderer for sanitized audit summaries.
- `docs/assets/tail-cut-comparison.svg` visual diagram in documentation.
- Production examples: `examples/airflow_tick_dag.py` and `examples/eval_pipeline.py`.

## [0.1.0] - 2026-12-04

### Added

- **Read-Only Batch Auditor (`lba audit`)**:
  - Analyzes historical OpenAI Batch jobs (`/v1/batches`) across configurable lookback windows with `--days`, `--since`, `--limit`, `--endpoint`, and `--model` filters.
  - Reports turnaround P50/P90/P99 latencies, expired-tail completion ratios, live In-Flight & Tail Radar, Small-Batch Sync latency opportunities, and transparent `TailCutPolicy` + `SyncBudget` projections.
  - Supports `--inspect-archives N` read-only sampling (with 5 MiB byte-cap truncation handling) to surface hidden `503` error lines and stale `request_counts`.
  - Exports terminal (Rich / `--no-tui`), JSON, GitHub-flavored Markdown, and zero-dependency HTML reports.
- **Core Optimization Engine & Python Async SDK (`BatchAccelerator`)**:
  - Dual execution modes built on one deterministic 8-step state machine: Managed (`run`, `stream`, `resume`) and Step/Pulse (`enqueue`, `tick`, `collect`, `status`, `cancel`).
  - Adaptive 3-tier `TailCutPolicy` (`Ultra`, `Standard`, `High-Age`) with `off`, `shadow`, and `active` modes and lineage caps.
  - Budgeted `HybridSyncRouter` with explicit `SyncBudget` guardrails (`1%`, `0`, `$5`, `250req`) and automatic `429` cooldown fallback to Batch.
  - `DirtyArchiveReconciler` handling unordered records, hidden `503`s, malformed/truncated lines, and stale provider counts.
  - Canonical wire-payload SHA-256 `ReuseResolver` with cross-run completed caching (`completed`) and in-flight batch adoption (`inflight`) plus revocation guards.
  - Crash-safe `DispatchJournal` (`intent_created` + `metadata.lba_intent_id`) preventing duplicate billing on timeouts or restarts.
- **Local-First Persistence & Full CLI**:
  - `SQLiteStateStore` (WAL mode) and `LocalArtifactStore` (atomic temp-file + `os.replace` writes).
  - Full `lba` CLI surface: `audit`, `run`, `status`, `resume`, `cancel`, and `export` (supporting standard OpenAI Batch JSONL and explicit `--endpoint` simplified JSONL).
- **Packaging & CI**:
  - MIT License, PEP 561 `py.typed` marker, GitHub Actions CI across Python 3.11–3.13, and OIDC PyPI Trusted Publishing workflow.
