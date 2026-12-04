# Contributing to `llm-batch-accelerator`

Thank you for your interest in contributing! This repository is built as a **clean-room**, protocol-focused engine with zero business or domain coupling.

## Local Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/YuehaoDai/llm-batch-accelerator.git
cd llm-batch-accelerator
uv sync --python 3.12
```

## Running Lint, Tests, and Packaging Checks

```bash
uv run ruff check src tests
uv run pytest -v
uv build
```

All tests run deterministically offline using `httpx.MockTransport`, fake clocks/sleepers, and `:memory:` or temp-dir SQLite databases — no real API keys or network calls are required.

## Clean-Room & Code Guidelines

1. **Keep the core protocol-pure**: Do not introduce domain-specific prompt templates, schemas, or orchestrator-specific dependencies into `engine/`, `providers/`, or `storage/`.
2. **Never auto-retry non-idempotent creations blindly**: Any submission/retry logic must preserve `DispatchJournal` intent guarantees and explicit `SyncBudget` cost caps.
3. **Preserve clean-room boundaries**: All contributions must be original work or properly licensed under compatible open-source terms. Never include proprietary keys, internal IDs, or private datasets in issues, PRs, or fixtures.

## High-Impact Areas (Phase 2 Roadmap)

- **Provider Adapters**: Anthropic Message Batches API and Google Gemini Batch Mode implementing `ExecutionBatchAdapter`.
- **Distributed Storage Backends**: `PostgresStateStore` and `S3ArtifactStore` implementing `StateStore` and `ArtifactStore`.
- **Observability**: Lightweight local web dashboard (`lba ui`) reading from `StateStore`.
