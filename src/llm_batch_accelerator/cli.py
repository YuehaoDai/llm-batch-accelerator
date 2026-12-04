"""Typer-based command-line interface for llm-batch-accelerator."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from llm_batch_accelerator import __version__
from llm_batch_accelerator.engine.auditor import BatchAuditor
from llm_batch_accelerator.models.events import AuditReport
from llm_batch_accelerator.models.policies import SyncBudget, TailCutPolicy
from llm_batch_accelerator.providers.base import ProviderBatchAdapter, ProviderError
from llm_batch_accelerator.providers.openai import OpenAIAdapter
from llm_batch_accelerator.reporting import (
    render_audit_html,
    render_audit_markdown,
    render_audit_terminal,
)

app = typer.Typer(
    name="lba",
    help="Production LLM Batch API accelerator — half the price, none of the 24-hour tail.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llm-batch-accelerator {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = None,
) -> None:
    """Top-level CLI callback."""
    _ = version


def _parse_since_ts(since: str | None) -> int | None:
    if since is None:
        return None
    raw = since.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --since timestamp {since!r}. Expected ISO-8601 date or datetime."
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def _build_adapter(provider: str) -> ProviderBatchAdapter:
    normalized = provider.strip().lower()
    if normalized == "openai":
        return OpenAIAdapter()
    raise ValueError(
        f"Unsupported provider {provider!r}. Milestone 1 currently supports: openai."
    )


@app.command()
def audit(
    provider: Annotated[
        str,
        typer.Option("--provider", help="Batch API provider to inspect."),
    ] = "openai",
    days: Annotated[
        int,
        typer.Option("--days", min=1, help="Lookback window in days (ignored if --since is set)."),
    ] = 30,
    since: Annotated[
        str | None,
        typer.Option("--since", help="Explicit ISO-8601 start date/datetime (UTC if naive)."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="Maximum number of batches to fetch."),
    ] = 500,
    endpoint: Annotated[
        str | None,
        typer.Option("--endpoint", help="Filter batches by API endpoint (e.g. /v1/chat/completions)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Filter batches by model name (requires metadata or --inspect-archives)."),
    ] = None,
    policy: Annotated[
        str,
        typer.Option("--policy", help="Tail-cut preset: conservative | balanced | aggressive."),
    ] = "balanced",
    sync_budget: Annotated[
        str,
        typer.Option("--sync-budget", help="Real-time tail finishing cap (e.g. 1%, 0, $5, 250req)."),
    ] = "1%",
    inspect_archives: Annotated[
        int,
        typer.Option("--inspect-archives", min=0, help="Sample up to N error/output archives for dirty-line diagnostics."),
    ] = 0,
    output_format: Annotated[
        str,
        typer.Option("--format", help="Report format: table | json | markdown | html."),
    ] = "table",
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Write rendered report to file instead of stdout."),
    ] = None,
    no_tui: Annotated[
        bool,
        typer.Option("--no-tui", help="Disable Rich colors and box drawing in table output."),
    ] = False,
) -> None:
    """Read-only historical batch audit and Tail-Cut + Sync projection."""
    fmt = output_format.strip().lower()
    if fmt not in {"table", "json", "markdown", "html"}:
        typer.echo(
            f"Error: Unknown --format {output_format!r}. Choose table, json, markdown, or html.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        parsed_policy = TailCutPolicy.from_preset(policy)
        if parsed_policy.preset_name in {"off", "balanced:shadow"} or parsed_policy.mode == "shadow":
            raise ValueError(
                f"Policy preset {policy!r} is not valid for audit simulation; use conservative, balanced, or aggressive."
            )
        parsed_budget = SyncBudget.parse(sync_budget)
        since_ts = _parse_since_ts(since)

        adapter = _build_adapter(provider)

        async def _run() -> AuditReport:
            try:
                auditor = BatchAuditor(adapter)
                return await auditor.audit(
                    days=days,
                    since_ts=since_ts,
                    limit=limit,
                    endpoint_filter=endpoint,
                    model_filter=model,
                    policy=parsed_policy,
                    sync_budget=parsed_budget,
                    inspect_archives=inspect_archives,
                )
            finally:
                await adapter.aclose()

        report = asyncio.run(_run())
    except (ValueError, ProviderError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if fmt == "json":
        rendered = report.model_dump_json(indent=2) + "\n"
    elif fmt == "markdown":
        rendered = render_audit_markdown(report)
    elif fmt == "html":
        rendered = render_audit_html(report)
    else:
        rendered = render_audit_terminal(report, no_tui=no_tui)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        typer.echo(f"Audit report written to {out}")
        return

    if fmt == "table" and not no_tui:
        Console().print(rendered, end="", markup=False, highlight=False)
    else:
        typer.echo(rendered, nl=False)


def _milestone2_placeholder(command_name: str) -> None:
    typer.echo(
        f"`lba {command_name}` is scheduled for Milestone 2 (execution engine & SQLite store) "
        f"and is not implemented yet in {__version__}.",
        err=True,
    )
    raise typer.Exit(code=1)


@app.command()
def run() -> None:
    """Execute a batch workload with adaptive tail-cutting, sync finishing, and reuse (Milestone 2)."""
    _milestone2_placeholder("run")


@app.command()
def status() -> None:
    """Inspect active or completed runs, in-flight batches, and cost breakdown (Milestone 2)."""
    _milestone2_placeholder("status")


@app.command()
def resume() -> None:
    """Resume an interrupted run by run_id (Milestone 2)."""
    _milestone2_placeholder("resume")


@app.command()
def cancel() -> None:
    """Cancel in-flight batches and optionally drain/reconcile partial archives (Milestone 2)."""
    _milestone2_placeholder("cancel")


@app.command()
def export() -> None:
    """Re-export reconciled results/errors from the state store (Milestone 2)."""
    _milestone2_placeholder("export")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint compatible with console scripts and programmatic calls."""
    try:
        app(
            args=list(argv) if argv is not None else None,
            prog_name="lba",
            standalone_mode=False,
        )
    except typer.Exit as exc:
        return int(exc.exit_code)
    except typer.Abort:
        return 1
    except typer.exceptions.TyperException as exc:
        show = getattr(exc, "show", None)
        if callable(show):
            show()
        else:
            typer.echo(f"Error: {exc}", err=True)
        return int(getattr(exc, "exit_code", 2))
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else (0 if code is None else 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
