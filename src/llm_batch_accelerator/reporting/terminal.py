"""Rich terminal and plain-text audit report renderer."""

from __future__ import annotations

import io

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from llm_batch_accelerator.models.events import AuditReport
from llm_batch_accelerator.reporting._formatters import (
    fmt_completion_pct,
    fmt_coverage_window,
    fmt_hours,
    fmt_in_flight_radar,
    fmt_pct,
    fmt_sample_status_tuple,
    fmt_small_batch_opportunity,
)


def render_audit_terminal(
    report: AuditReport,
    *,
    console: Console | None = None,
    no_tui: bool = False,
) -> str:
    """Render an AuditReport for terminal display and return rendered text when buffered."""
    if no_tui:
        lines: list[str] = []
        lines.append(
            f"Batch Audit ({report.provider}) · {fmt_coverage_window(report)} · "
            f"{report.total_batches} batches · {report.total_requests:,} requests"
        )
        status_parts = [f"{k}: {v}" for k, v in sorted(report.status_counts.items())]
        lines.append("Status: " + (", ".join(status_parts) if status_parts else "none"))
        lines.append(
            f"Turnaround: P50={fmt_hours(report.turnaround_p50_hours)} "
            f"P90={fmt_hours(report.turnaround_p90_hours)} "
            f"P99={fmt_hours(report.turnaround_p99_hours)}"
        )
        lines.append(
            f"Expired Tail: {report.expired_batches_count} expired ({fmt_pct(report.expired_rate)}), "
            f"median completion={fmt_pct(report.expired_median_completion_ratio)}, "
            f"high>=95%={report.expired_high_completion_count}, "
            f"locked_hours={report.estimated_locked_batch_hours:.1f}h"
        )
        lines.append(f"In-Flight Radar: {fmt_in_flight_radar(report)}")
        small_opp = fmt_small_batch_opportunity(report)
        if small_opp is not None:
            lines.append(f"Small-Batch Opportunity: {small_opp}")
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
                out_str, err_str = fmt_sample_status_tuple(s)
                lines.append(
                    f"  - {s.batch_id} [{s.status}] out={out_str} err={err_str} "
                    f"hidden_503={s.hidden_503_lines} malformed={s.malformed_json_lines} "
                    f"stale_mismatch={s.stale_count_mismatch}"
                )
        if report.worst_batches:
            lines.append("Worst / Slowest Batches:")
            for b in report.worst_batches:
                pct_str = fmt_completion_pct(b.completion_ratio, b.unfinished_requests)
                lines.append(
                    f"  - {b.batch_id} [{b.status}] dur={fmt_hours(b.duration_hours)} "
                    f"done={b.completed_requests}/{b.total_requests} ({pct_str}) "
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

    buf = io.StringIO()
    target_console = console or Console(
        file=buf,
        force_terminal=True,
        no_color=False,
        highlight=True,
        width=112,
    )

    coverage_line = fmt_coverage_window(report)
    header = (
        f"[bold]{report.provider.upper()} Batch Audit[/bold] · "
        f"{coverage_line} · "
        f"[cyan]{report.total_batches}[/cyan] batches · "
        f"[cyan]{report.total_requests:,}[/cyan] requests"
    )
    target_console.print(Panel(header, box=box.ROUNDED, border_style="cyan"))

    overview = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    overview.add_column("Metric", style="bold", no_wrap=True)
    overview.add_column("Value")
    status_summary = ", ".join(
        f"{k}: {v}" for k, v in sorted(report.status_counts.items())
    ) or "none"
    overview.add_row("Status Mix", status_summary)
    overview.add_row(
        "Turnaround",
        f"P50: {fmt_hours(report.turnaround_p50_hours)}   "
        f"P90: {fmt_hours(report.turnaround_p90_hours)}   "
        f"P99: {fmt_hours(report.turnaround_p99_hours)}   "
        f"(slow >6h completed: {report.slow_completed_batches_count})",
    )
    overview.add_row(
        "Expired Tail",
        f"{report.expired_batches_count} expired ({fmt_pct(report.expired_rate)}) · "
        f"median completion: {fmt_pct(report.expired_median_completion_ratio)} · "
        f">=95% at expiry: {report.expired_high_completion_count} · "
        f"locked wait: ~{report.estimated_locked_batch_hours:.1f}h",
    )
    overview.add_row("In-Flight Radar", fmt_in_flight_radar(report))

    small_opp = fmt_small_batch_opportunity(report)
    if small_opp is not None:
        overview.add_row("Small-Batch Sync", f"[cyan]{small_opp}[/cyan]")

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
        worst_table.add_column("Batch ID", style="cyan", overflow="ellipsis", max_width=32)
        worst_table.add_column("Status", no_wrap=True)
        worst_table.add_column("Duration", justify="right", no_wrap=True)
        worst_table.add_column("Completed", justify="right", no_wrap=True)
        worst_table.add_column("Remaining", justify="right", no_wrap=True)
        worst_table.add_column("Endpoint", no_wrap=True)
        for b in report.worst_batches:
            pct_str = fmt_completion_pct(b.completion_ratio, b.unfinished_requests)
            worst_table.add_row(
                b.batch_id,
                b.status,
                fmt_hours(b.duration_hours),
                f"{b.completed_requests}/{b.total_requests} ({pct_str})",
                str(b.unfinished_requests),
                b.endpoint or "-",
            )
        target_console.print(worst_table)

    if report.archive_samples:
        sample_table = Table(title="Sampled Dirty-Archive Inspection", box=box.SIMPLE_HEAD)
        sample_table.add_column("Batch ID", style="cyan", overflow="ellipsis")
        sample_table.add_column("Status", no_wrap=True)
        sample_table.add_column("Output", justify="right", no_wrap=True)
        sample_table.add_column("Errors", justify="right", no_wrap=True)
        sample_table.add_column("503s", justify="right", no_wrap=True)
        sample_table.add_column("Bad JSON", justify="right", no_wrap=True)
        sample_table.add_column("Stale", no_wrap=True)
        for s in report.archive_samples:
            out_str, err_str = fmt_sample_status_tuple(s)
            sample_table.add_row(
                s.batch_id,
                s.status,
                out_str,
                err_str,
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


def render_audit_share_card(report: AuditReport) -> str:
    """Render a strictly redacted, copy-pasteable summary card with zero batch IDs or endpoints."""
    proj = report.projection
    span_str = (
        f"{report.actual_coverage_hours:.1f}h"
        if report.actual_coverage_hours is not None
        else f"{report.lookback_days}d"
    )
    lines = [
        f"### {report.provider.upper()} Batch Tail Audit ({report.total_batches:,} batches · {report.total_requests:,} requests · {span_str})",
        "",
        f"- **Expired**: {report.expired_batches_count} / {report.total_batches} ({fmt_pct(report.expired_rate)})"
        + (
            f" · median completion at 24h expiry: **{fmt_pct(report.expired_median_completion_ratio)}**"
            if report.expired_median_completion_ratio is not None
            else ""
        ),
        f"- **Straggler Wait Locked**: ~{report.estimated_locked_batch_hours:,.1f} batch-hours",
    ]
    if report.in_flight_tail_cut_candidates > 0 or report.cancelled_high_completion_count > 0:
        lines.append(
            f"- **Tail Radar**: {report.in_flight_tail_cut_candidates} in-flight tail-cut candidates · "
            f"{report.cancelled_high_completion_count} cancelled at >=95%"
        )
    if report.small_slow_batches_count > 0:
        lines.append(
            f"- **Small-Batch Latency**: {report.small_slow_batches_count} batches (<=25 reqs) waited avg "
            f"{fmt_hours(report.small_slow_avg_hours)}"
        )
    lines.extend(
        [
            (
                f"- **Projected w/ Tail-Cut ({proj.policy_name})**: "
                f"**{proj.estimated_speedup_low:.2f}×–{proj.estimated_speedup_high:.2f}× faster** · "
                f"**{proj.estimated_straggler_hours_saved_low:,.1f}h–{proj.estimated_straggler_hours_saved_high:,.1f}h saved** · "
                f"extra sync cost **+{proj.extra_sync_request_ratio * 100:.2f}%** (cap: {proj.sync_budget_spec})"
            ),
            "",
            "Check your own account (read-only, zero code changes):",
            "```bash",
            "uvx llm-batch-accelerator audit --days 30 --share",
            "```",
            "https://github.com/YuehaoDai/llm-batch-accelerator",
        ]
    )
    return "\n".join(lines) + "\n"
