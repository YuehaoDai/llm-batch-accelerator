"""Typer-based command-line interface for llm-batch-accelerator."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich import box
from rich.console import Console
from rich.table import Table

from llm_batch_accelerator import __version__
from llm_batch_accelerator.engine.auditor import BatchAuditor
from llm_batch_accelerator.engine.orchestrator import BatchAccelerator
from llm_batch_accelerator.models.events import AuditReport, RunReport, TickResult
from llm_batch_accelerator.models.policies import ReuseMode, SyncBudget, TailCutPolicy
from llm_batch_accelerator.models.requests import BatchItemResult, load_requests_jsonl
from llm_batch_accelerator.providers.base import (
    ExecutionBatchAdapter,
    ProviderBatchAdapter,
    ProviderError,
)
from llm_batch_accelerator.providers.openai import OpenAIAdapter
from llm_batch_accelerator.reporting import (
    render_audit_html,
    render_audit_markdown,
    render_audit_share_card,
    render_audit_terminal,
)
from llm_batch_accelerator.storage.sqlite import SQLiteStateStore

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
        f"Unsupported provider {provider!r}. Currently supported: openai."
    )


def _build_exec_adapter(provider: str) -> ExecutionBatchAdapter:
    normalized = provider.strip().lower()
    if normalized == "openai":
        return OpenAIAdapter()
    raise ValueError(
        f"Unsupported provider {provider!r}. Currently supported: openai."
    )


def _resolve_tail_cut_policy(tail_cut_mode: str, preset: str) -> TailCutPolicy:
    mode_norm = tail_cut_mode.strip().lower()
    if mode_norm not in {"off", "shadow", "active"}:
        raise ValueError(
            f"Invalid --tail-cut {tail_cut_mode!r}. Expected off, shadow, or active."
        )
    if mode_norm == "off":
        return TailCutPolicy.off()
    base = TailCutPolicy.from_preset(preset)
    if base.mode == "off":
        raise ValueError("Cannot combine --policy off with --tail-cut active/shadow.")
    return base.model_copy(
        update={
            "mode": mode_norm,
            "preset_name": f"{base.preset_name}:{mode_norm}" if mode_norm == "shadow" else base.preset_name,
        }
    )


def _resolve_reuse_mode(reuse: str) -> ReuseMode:
    norm = reuse.strip().lower()
    if norm == "off":
        return "off"
    if norm == "completed":
        return "completed"
    if norm == "inflight":
        return "inflight"
    raise ValueError(f"Invalid --reuse {reuse!r}. Expected off, completed, or inflight.")


def _write_exported_results(
    results: Sequence[BatchItemResult],
    *,
    output_path: Path | None,
    errors_path: Path | None,
    output_format: str,
) -> tuple[int, int]:
    fmt = output_format.strip().lower()
    if fmt not in {"openai", "enriched"}:
        raise ValueError(f"Invalid --output-format {output_format!r}. Expected openai or enriched.")
    enriched = fmt == "enriched"

    completed_lines: list[str] = []
    error_lines: list[str] = []
    for item in results:
        line = json.dumps(
            item.to_openai_output_dict(enriched=enriched),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        if item.status == "completed":
            completed_lines.append(line)
        else:
            error_lines.append(line)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            ("\n".join(completed_lines) + "\n") if completed_lines else "",
            encoding="utf-8",
        )
    if errors_path is not None:
        errors_path.parent.mkdir(parents=True, exist_ok=True)
        errors_path.write_text(
            ("\n".join(error_lines) + "\n") if error_lines else "",
            encoding="utf-8",
        )
    return len(completed_lines), len(error_lines)


def _print_run_report(
    report: RunReport,
    *,
    output_path: Path | None,
    errors_path: Path | None,
    no_tui: bool,
) -> None:
    c = report.counts
    if no_tui:
        typer.echo(
            f"Run {report.run_id} [{report.state}] · total={c.total} completed={c.completed} "
            f"failed={c.failed} cancelled={c.cancelled} · batch={c.batch_completed} "
            f"sync={c.sync_completed} cache={c.cached_hits} adopted={c.adopted_hits} · "
            f"waves={report.batch_waves} tail_cuts={report.tail_cuts} duration={report.duration_seconds:.2f}s"
        )
    else:
        table = Table(title=f"Run Summary · {report.run_id}", box=box.ROUNDED)
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        table.add_row("State", report.state)
        table.add_row("Total / Completed / Failed / Cancelled", f"{c.total} / {c.completed} / {c.failed} / {c.cancelled}")
        table.add_row(
            "Breakdown",
            f"batch={c.batch_completed}, sync={c.sync_completed}, cache={c.cached_hits}, adopted={c.adopted_hits}",
        )
        table.add_row("Waves / Tail-Cuts", f"{report.batch_waves} / {report.tail_cuts}")
        table.add_row("Duration", f"{report.duration_seconds:.2f}s")
        Console().print(table)
    if output_path is not None:
        typer.echo(f"Results written to {output_path}")
    if errors_path is not None:
        typer.echo(f"Errors written to {errors_path}")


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
    share: Annotated[
        bool,
        typer.Option("--share", help="Print a redacted summary card safe for sharing (no batch IDs or endpoints)."),
    ] = False,
) -> None:
    """Read-only historical batch audit and Tail-Cut + Sync projection."""
    fmt = output_format.strip().lower()
    if fmt not in {"table", "json", "markdown", "html", "share"}:
        typer.echo(
            f"Error: Unknown --format {output_format!r}. Choose table, json, markdown, html, or share.",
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
    except (ValueError, TypeError, ProviderError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if share or fmt == "share":
        card = render_audit_share_card(report)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(card, encoding="utf-8")
            typer.echo(f"Audit share card written to {out}")
            return
        typer.echo(card, nl=False)
        return

    if out is not None:
        if fmt == "json":
            rendered = report.model_dump_json(indent=2) + "\n"
        elif fmt == "markdown":
            rendered = render_audit_markdown(report)
        elif fmt == "html":
            rendered = render_audit_html(report)
        else:
            rendered = render_audit_terminal(report, no_tui=no_tui)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        typer.echo(f"Audit report written to {out}")
        return

    if fmt == "json":
        typer.echo(report.model_dump_json(indent=2))
    elif fmt == "markdown":
        typer.echo(render_audit_markdown(report), nl=False)
    elif fmt == "html":
        typer.echo(render_audit_html(report), nl=False)
    elif no_tui:
        typer.echo(render_audit_terminal(report, no_tui=True), nl=False)
    else:
        render_audit_terminal(report, console=Console(), no_tui=False)


@app.command()
def run(
    input_file: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Input JSONL file."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Write completed results JSONL to path."),
    ] = None,
    errors: Annotated[
        Path | None,
        typer.Option("--errors", help="Write failed/cancelled items JSONL to path."),
    ] = None,
    provider: Annotated[
        str,
        typer.Option("--provider", help="Batch API provider."),
    ] = "openai",
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Explicit deterministic run ID for resume/idempotency."),
    ] = None,
    endpoint: Annotated[
        str | None,
        typer.Option("--endpoint", help="Required for simplified raw-body JSONL (e.g. /v1/chat/completions)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Default model injected when omitted in request bodies."),
    ] = None,
    tail_cut: Annotated[
        str,
        typer.Option("--tail-cut", help="Tail-cut mode: off | shadow | active."),
    ] = "active",
    policy: Annotated[
        str,
        typer.Option("--policy", help="Tail-cut preset: conservative | balanced | aggressive."),
    ] = "balanced",
    sync_budget: Annotated[
        str,
        typer.Option("--sync-budget", help="Real-time sync guardrail (e.g. 1%, 0, $5, 250req)."),
    ] = "1%",
    reuse: Annotated[
        str,
        typer.Option("--reuse", help="Reuse mode: off | completed | inflight."),
    ] = "inflight",
    store: Annotated[
        str,
        typer.Option("--store", help="State store DSN (default: sqlite:///.lba/state.db)."),
    ] = "sqlite:///.lba/state.db",
    artifacts: Annotated[
        Path,
        typer.Option("--artifacts", help="Local artifact directory."),
    ] = Path(".lba/artifacts"),
    output_format: Annotated[
        str,
        typer.Option("--output-format", help="Output JSONL schema: openai | enriched."),
    ] = "openai",
    resume_existing: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume if --run-id already exists."),
    ] = True,
    no_tui: Annotated[
        bool,
        typer.Option("--no-tui", help="Disable Rich panels/tables."),
    ] = False,
    json_events: Annotated[
        bool,
        typer.Option("--json-events", help="Emit structured JSON lines for every tick event."),
    ] = False,
) -> None:
    """Execute a batch workload with adaptive tail-cutting, sync finishing, and reuse."""
    try:
        requests = load_requests_jsonl(input_file, endpoint=endpoint, model=model)
        tc_policy = _resolve_tail_cut_policy(tail_cut, policy)
        budget = SyncBudget.parse(sync_budget)
        reuse_mode = _resolve_reuse_mode(reuse)
        if output_format.strip().lower() not in {"openai", "enriched"}:
            raise ValueError(
                f"Invalid --output-format {output_format!r}. Expected openai or enriched."
            )

        state_store = SQLiteStateStore(store)
        try:
            if run_id and not resume_existing and state_store.get_run(run_id) is not None:
                raise ValueError(
                    f"Run {run_id!r} already exists and --no-resume was specified."
                )

            adapter = _build_exec_adapter(provider)
            if not json_events:
                typer.echo(
                    f"[lba] Guardrails: provider={provider} requests={len(requests)} "
                    f"tail_cut={tc_policy.preset_name} ({tc_policy.mode}) "
                    f"sync_budget={budget.spec} reuse={reuse_mode}",
                    err=True,
                )

            emitted_event_ids: set[int] = set()

            def _on_tick(t: TickResult) -> None:
                if not json_events:
                    return
                for ev in t.events:
                    if ev.event_id is not None and ev.event_id in emitted_event_ids:
                        continue
                    if ev.event_id is not None:
                        emitted_event_ids.add(ev.event_id)
                    typer.echo(ev.model_dump_json())

            async def _exec() -> RunReport:
                async with BatchAccelerator(
                    provider=adapter,
                    store=state_store,
                    artifacts=artifacts,
                    tail_cut=tc_policy,
                    sync_budget=budget,
                    reuse=reuse_mode,
                ) as acc:
                    try:
                        return await acc.run(requests, run_id=run_id, on_tick=_on_tick)
                    finally:
                        await adapter.aclose()

            report = asyncio.run(_exec())
        finally:
            state_store.close()
    except (ValueError, TypeError, ProviderError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _write_exported_results(
        report.results,
        output_path=output,
        errors_path=errors,
        output_format=output_format,
    )
    if json_events:
        typer.echo(json.dumps({"event_type": "run_report", **report.summary}))
    else:
        _print_run_report(report, output_path=output, errors_path=errors, no_tui=no_tui)


@app.command()
def status(
    run_id: Annotated[
        str | None,
        typer.Argument(help="Optional run_id to inspect (lists recent runs if omitted)."),
    ] = None,
    store: Annotated[
        str,
        typer.Option("--store", help="State store DSN."),
    ] = "sqlite:///.lba/state.db",
    output_format: Annotated[
        str,
        typer.Option("--format", help="Output format: table | json."),
    ] = "table",
    no_tui: Annotated[
        bool,
        typer.Option("--no-tui", help="Disable Rich formatting."),
    ] = False,
) -> None:
    """Inspect active or completed runs, in-flight batches, and counts."""
    fmt = output_format.strip().lower()
    if fmt not in {"table", "json"}:
        typer.echo(f"Error: Unknown --format {output_format!r}. Choose table or json.", err=True)
        raise typer.Exit(code=1)

    state_store = SQLiteStateStore(store)
    try:
        if run_id is None:
            runs = state_store.list_runs(limit=20)
            if fmt == "json":
                payload = [
                    {
                        "run_id": r.run_id,
                        "provider": r.provider,
                        "state": r.state,
                        "counts": state_store.get_progress_counts(r.run_id).model_dump(),
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in runs
                ]
                typer.echo(json.dumps(payload, indent=2))
                return
            if not runs:
                typer.echo("No runs found.")
                return
            if no_tui:
                for r in runs:
                    c = state_store.get_progress_counts(r.run_id)
                    typer.echo(
                        f"{r.run_id}\t{r.state}\ttotal={c.total}\tcompleted={c.completed}\t"
                        f"failed={c.failed}\tin_flight={c.in_flight}\tpending={c.pending}"
                    )
                return
            tbl = Table(title="Recent Runs", box=box.SIMPLE_HEAD)
            tbl.add_column("Run ID", style="cyan")
            tbl.add_column("State")
            tbl.add_column("Total", justify="right")
            tbl.add_column("Completed", justify="right")
            tbl.add_column("In Flight", justify="right")
            tbl.add_column("Failed", justify="right")
            for r in runs:
                c = state_store.get_progress_counts(r.run_id)
                tbl.add_row(r.run_id, r.state, str(c.total), str(c.completed), str(c.in_flight), str(c.failed))
            Console().print(tbl)
            return

        run_rec = state_store.get_run(run_id)
        if run_rec is None:
            typer.echo(f"Error: Run {run_id!r} not found.", err=True)
            raise typer.Exit(code=1)

        counts = state_store.get_progress_counts(run_id)
        events = state_store.list_events(run_id, limit=50)
        if fmt == "json":
            typer.echo(
                json.dumps(
                    {
                        "run_id": run_rec.run_id,
                        "provider": run_rec.provider,
                        "state": run_rec.state,
                        "counts": counts.model_dump(),
                        "events": [e.model_dump(mode="json") for e in events],
                    },
                    indent=2,
                )
            )
            return

        typer.echo(
            f"Run {run_rec.run_id} [{run_rec.state}] · provider={run_rec.provider} · "
            f"total={counts.total} completed={counts.completed} in_flight={counts.in_flight} "
            f"pending={counts.pending} failed={counts.failed} cancelled={counts.cancelled}"
        )
        if not no_tui and events:
            for ev in events[-10:]:
                typer.echo(f"  - [{ev.event_type}] {ev.message}")
    finally:
        state_store.close()


@app.command()
def resume(
    run_id: Annotated[str, typer.Argument(help="Run ID to resume.")],
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Write completed results JSONL.")] = None,
    errors: Annotated[Path | None, typer.Option("--errors", help="Write failed/cancelled JSONL.")] = None,
    provider: Annotated[str, typer.Option("--provider", help="Batch API provider.")] = "openai",
    store: Annotated[str, typer.Option("--store", help="State store DSN.")] = "sqlite:///.lba/state.db",
    artifacts: Annotated[Path, typer.Option("--artifacts", help="Artifact directory.")] = Path(".lba/artifacts"),
    output_format: Annotated[str, typer.Option("--output-format", help="openai | enriched")] = "openai",
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
    json_events: Annotated[bool, typer.Option("--json-events")] = False,
) -> None:
    """Resume an interrupted run by run_id."""
    try:
        state_store = SQLiteStateStore(store)
        try:
            run_rec = state_store.get_run(run_id)
            if run_rec is None:
                raise ValueError(f"Run {run_id!r} does not exist.")
            tc_policy = TailCutPolicy.model_validate_json(run_rec.tail_cut_policy_json)
            budget = SyncBudget.model_validate_json(run_rec.sync_budget_json)
            reuse_mode = _resolve_reuse_mode(run_rec.reuse_mode)
            adapter = _build_exec_adapter(provider)

            def _on_tick(t: TickResult) -> None:
                if json_events:
                    for ev in t.events:
                        typer.echo(ev.model_dump_json())

            async def _exec() -> RunReport:
                async with BatchAccelerator(
                    provider=adapter,
                    store=state_store,
                    artifacts=artifacts,
                    tail_cut=tc_policy,
                    sync_budget=budget,
                    reuse=reuse_mode,
                ) as acc:
                    try:
                        return await acc.resume(run_id, on_tick=_on_tick)
                    finally:
                        await adapter.aclose()

            report = asyncio.run(_exec())
        finally:
            state_store.close()
    except (ValueError, TypeError, ProviderError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _write_exported_results(
        report.results,
        output_path=output,
        errors_path=errors,
        output_format=output_format,
    )
    if json_events:
        typer.echo(json.dumps({"event_type": "run_report", **report.summary}))
    else:
        _print_run_report(report, output_path=output, errors_path=errors, no_tui=no_tui)


@app.command()
def cancel(
    run_id: Annotated[str, typer.Argument(help="Run ID to cancel.")],
    drain: Annotated[bool, typer.Option("--drain/--no-drain", help="Reconcile available partial archives.")] = True,
    provider: Annotated[str, typer.Option("--provider", help="Batch API provider.")] = "openai",
    store: Annotated[str, typer.Option("--store", help="State store DSN.")] = "sqlite:///.lba/state.db",
    artifacts: Annotated[Path, typer.Option("--artifacts", help="Artifact directory.")] = Path(".lba/artifacts"),
) -> None:
    """Cancel in-flight batches and optionally drain/reconcile partial archives."""
    try:
        state_store = SQLiteStateStore(store)
        try:
            adapter = _build_exec_adapter(provider)

            async def _exec() -> TickResult:
                async with BatchAccelerator(
                    provider=adapter,
                    store=state_store,
                    artifacts=artifacts,
                ) as acc:
                    try:
                        return await acc.cancel(run_id, drain=drain)
                    finally:
                        await adapter.aclose()

            res = asyncio.run(_exec())
        finally:
            state_store.close()
    except (ValueError, TypeError, ProviderError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Cancelled {res.run_id}: completed={res.counts.completed}, "
        f"failed={res.counts.failed}, cancelled={res.counts.cancelled}."
    )


@app.command()
def export(
    run_id: Annotated[str, typer.Argument(help="Run ID to export.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output JSONL path.")],
    errors: Annotated[Path | None, typer.Option("--errors", help="Optional error JSONL path.")] = None,
    output_format: Annotated[str, typer.Option("--output-format", help="openai | enriched")] = "openai",
    store: Annotated[str, typer.Option("--store", help="State store DSN.")] = "sqlite:///.lba/state.db",
) -> None:
    """Re-export reconciled results/errors from the local state store."""
    try:
        state_store = SQLiteStateStore(store)
        try:
            if state_store.get_run(run_id) is None:
                raise ValueError(f"Run {run_id!r} does not exist.")
            results: list[BatchItemResult] = []
            cursor: int | None = None
            while True:
                page = state_store.collect_results(run_id, after_cursor=cursor, limit=1000)
                results.extend(page.items)
                cursor = page.next_cursor
                if not page.has_more:
                    break
        finally:
            state_store.close()

        completed_cnt, error_cnt = _write_exported_results(
            results,
            output_path=output,
            errors_path=errors,
            output_format=output_format,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Exported {completed_cnt} completed results to {output} ({error_cnt} errors).")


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
