"""Rich terminal and plain-text audit report renderer."""

from __future__ import annotations

import io

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from llm_batch_accelerator.models.events import AuditReport


def _fmt_hours(value: float | None) -> str:
    return f"{value:.1f}h" if value is not None else "n/a"


def _fmt_pct(ratio: float | None) -> str:
    return f"{ratio * 100:.1f}%" if ratio is not None else "n/a"


def render_audit_terminal(
    report: AuditReport,
    *,
    console: Console | None = None,
    no_tui: bool = False,
) -> str:
    """Render an AuditReport for terminal display and return the rendered text."""
    buf = io.StringIO()
    target_console = console or Console(
        file=buf,
        force_terminal=not no_tui,
        no_color=no_tui,
        highlight=not no_tui,
        width=100,
    )

    if no_tui:
        lines: list[str] = []
        lines.append(
            f"Batch Audit ({report.provider}) · Last {report.lookback_days} days · "
            f"{report.total_batches} batches · {report.total_requests:,} requests"
        )
        status_parts = [f"{k}: {v}" for k, v in sorted(report.status_counts.items())]
        lines.append("Status: " + (", ".join(status_parts) if status_parts else "none"))
        lines.append(
            f"Turnaround: P50={_fmt_hours(report.turnaround_p50_hours)} "
            f"P90={_fmt_hours(report.turnaround_p90_hours)} "
            f"P99={_fmt_hours(report.turnaround_p99_hours)}"
        )
        lines.append(
            f"Expired Tail: {report.expired_batches_count} expired ({_fmt_pct(report.expired_rate)}), "
            f"median completion={_fmt_pct(report.expired_median_completion_ratio)}, "
            f"high>=95%={report.expired_high_completion_count}, "
            f"locked_hours={report.estimated_locked_batch_hours:.1f}h"
        )
        proj = report.projection
        lines.append(
            f"Projection ({proj.policy_name}, sync={proj.sync_budget_spec}): "
            f"avoidable={proj.expired_batches_avoidable}/{proj.total_expired_batches}, "
            f"speedup={proj.estimated_speedup_low:.2f}x-{proj.estimated_speedup_high:.2f}x, "
            f"hours_saved={proj.estimated_straggler_hours_saved_low:.1f}h-"
            f"{proj.estimated_straggler_hours_saved_high:.1f}h, "
            f"sync_reqs={proj.remaining_requests_for_sync:,} "
            f"(+{proj.extra_sync_request_ratio * 100:.2f}%, "
            f"within_budget={proj.within_sync_budget})"
        )
        if report.archive_samples:
            lines.append("Archive Samples:")
            for s in report.archive_samples:
                lines.append(
                    f"  - {s.batch_id} [{s.status}] out={s.output_lines} err={s.error_lines} "
                    f"hidden_503={s.hidden_503_lines} malformed={s.malformed_json_lines} "
                    f"stale_mismatch={s.stale_count_mismatch}"
                )
        if report.worst_batches:
            lines.append("Worst / Slowest Batches:")
            for b in report.worst_batches:
                lines.append(
                    f"  - {b.batch_id} [{b.status}] dur={_fmt_hours(b.duration_hours)} "
                    f"done={b.completed_requests}/{b.total_requests} ({_fmt_pct(b.completion_ratio)}) "
                    f"rem={b.unfinished_requests}"
                )
        lines.append("Assumptions:")
        for assumption in proj.assumptions:
            lines.append(f"  * {assumption}")
        lines.append("Next step:")
        lines.append("  lba run requests.jsonl -o results.jsonl --tail-cut shadow")
        lines.append("  lba run requests.jsonl -o results.jsonl --tail-cut active --sync-budget 1%")
        rendered = "\n".join(lines) + "\n"
        if console is not None:
            console.print(rendered, markup=False, highlight=False, end="")
        return rendered

    header = (
        f"[bold]{report.provider.upper()} Batch Audit[/bold] · "
        f"Last {report.lookback_days} days · "
        f"[cyan]{report.total_batches}[/cyan] batches · "
        f"[cyan]{report.total_requests:,}[/cyan] requests"
    )
    target_console.print(Panel(header, box=box.ROUNDED, border_style="cyan"))

    overview = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    overview.add_column("Metric", style="bold")
    overview.add_column("Value")
    status_summary = ", ".join(
        f"{k}: {v}" for k, v in sorted(report.status_counts.items())
    ) or "none"
    overview.add_row("Status Mix", status_summary)
    overview.add_row(
        "Turnaround",
        f"P50: {_fmt_hours(report.turnaround_p50_hours)}   "
        f"P90: {_fmt_hours(report.turnaround_p90_hours)}   "
        f"P99: {_fmt_hours(report.turnaround_p99_hours)}   "
        f"(slow >6h completed: {report.slow_completed_batches_count})",
    )
    overview.add_row(
        "Expired Tail",
        f"{report.expired_batches_count} expired ({_fmt_pct(report.expired_rate)}) · "
        f"median completion: {_fmt_pct(report.expired_median_completion_ratio)} · "
        f">=95% at expiry: {report.expired_high_completion_count} · "
        f"locked wait: ~{report.estimated_locked_batch_hours:.1f}h",
    )

    proj = report.projection
    budget_tag = "[green]within cap[/green]" if proj.within_sync_budget else "[yellow]exceeds cap[/yellow]"
    overview.add_row(
        f"Projection ({proj.policy_name} · sync {proj.sync_budget_spec})",
        f"Avoidable expired: {proj.expired_batches_avoidable}/{proj.total_expired_batches} · "
        f"Est. speedup: [bold green]{proj.estimated_speedup_low:.2f}× – {proj.estimated_speedup_high:.2f}×[/bold green] · "
        f"Hours saved: {proj.estimated_straggler_hours_saved_low:.1f}h – {proj.estimated_straggler_hours_saved_high:.1f}h · "
        f"Sync tail: {proj.remaining_requests_for_sync:,} reqs (+{proj.extra_sync_request_ratio * 100:.2f}%, {budget_tag})",
    )
    target_console.print(overview)

    if report.worst_batches:
        worst_table = Table(title="Worst / Slowest Batches", box=box.SIMPLE_HEAD)
        worst_table.add_column("Batch ID", style="cyan")
        worst_table.add_column("Status")
        worst_table.add_column("Duration", justify="right")
        worst_table.add_column("Completed", justify="right")
        worst_table.add_column("Remaining", justify="right")
        worst_table.add_column("Endpoint")
        for b in report.worst_batches:
            worst_table.add_row(
                b.batch_id,
                b.status,
                _fmt_hours(b.duration_hours),
                f"{b.completed_requests}/{b.total_requests} ({_fmt_pct(b.completion_ratio)})",
                str(b.unfinished_requests),
                b.endpoint or "-",
            )
        target_console.print(worst_table)

    if report.archive_samples:
        sample_table = Table(title="Sampled Dirty-Archive Inspection", box=box.SIMPLE_HEAD)
        sample_table.add_column("Batch ID", style="cyan")
        sample_table.add_column("Status")
        sample_table.add_column("Output Lines", justify="right")
        sample_table.add_column("Error Lines", justify="right")
        sample_table.add_column("Hidden 503", justify="right")
        sample_table.add_column("Malformed JSON", justify="right")
        sample_table.add_column("Stale Mismatch")
        for s in report.archive_samples:
            sample_table.add_row(
                s.batch_id,
                s.status,
                str(s.output_lines),
                str(s.error_lines),
                str(s.hidden_503_lines),
                str(s.malformed_json_lines),
                "yes" if s.stale_count_mismatch else "no",
            )
        target_console.print(sample_table)

    target_console.print("[bold]Assumptions & API Boundaries[/bold]")
    for item in proj.assumptions:
        target_console.print(f"  • {item}")

    target_console.print("\n[bold]Next Steps[/bold]")
    target_console.print("  lba run requests.jsonl -o results.jsonl --tail-cut shadow")
    target_console.print("  lba run requests.jsonl -o results.jsonl --tail-cut active --sync-budget 1%")

    return buf.getvalue()
