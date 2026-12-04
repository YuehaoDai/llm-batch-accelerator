"""GitHub-flavored Markdown audit report renderer."""

from __future__ import annotations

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


def render_audit_markdown(report: AuditReport) -> str:
    """Render an AuditReport as clean GitHub-flavored Markdown."""
    proj = report.projection
    lines: list[str] = [
        f"# Batch Audit Report ({report.provider})",
        "",
        f"- **Generated at**: `{report.generated_at.isoformat()}`",
        f"- **Coverage**: {fmt_coverage_window(report)}",
        f"- **Batches analyzed**: {report.total_batches} ({report.total_requests:,} total requests)",
    ]
    if report.endpoint_filter:
        lines.append(f"- **Endpoint filter**: `{report.endpoint_filter}`")
    if report.model_filter:
        lines.append(f"- **Model filter**: `{report.model_filter}`")

    small_opp = fmt_small_batch_opportunity(report)
    lines.extend(
        [
            "",
            "## Observed Facts",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Status Counts | {', '.join(f'`{k}`: {v}' for k, v in sorted(report.status_counts.items())) or 'none'} |",
            f"| Turnaround P50 / P90 / P99 | {fmt_hours(report.turnaround_p50_hours)} / {fmt_hours(report.turnaround_p90_hours)} / {fmt_hours(report.turnaround_p99_hours)} |",
            f"| Expired Batches | {report.expired_batches_count} ({fmt_pct(report.expired_rate)}) |",
            f"| Expired Median Completion | {fmt_pct(report.expired_median_completion_ratio)} |",
            f"| Expired >= 95% Complete | {report.expired_high_completion_count} |",
            f"| Slow Completed (>6h) | {report.slow_completed_batches_count} |",
            f"| Estimated Locked Wait | {report.estimated_locked_batch_hours:.1f} batch-hours |",
            f"| In-Flight & Tail Radar | {fmt_in_flight_radar(report)} |",
        ]
    )
    if small_opp is not None:
        lines.append(f"| Small-Batch Sync Opportunity | {small_opp} |")

    lines.extend(
        [
            "",
            f"## Modeled Projection (`{proj.policy_name}` · Sync Budget `{proj.sync_budget_spec}`)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Avoidable Expired Batches | {proj.expired_batches_avoidable} / {proj.total_expired_batches} |",
            f"| Estimated Turnaround Speedup | {proj.estimated_speedup_low:.2f}x - {proj.estimated_speedup_high:.2f}x |",
            f"| Estimated Straggler Hours Saved | {proj.estimated_straggler_hours_saved_low:.1f}h - {proj.estimated_straggler_hours_saved_high:.1f}h |",
            f"| Remaining Requests Routed to Sync | {proj.remaining_requests_for_sync:,} (+{proj.extra_sync_request_ratio * 100:.2f}% relative spend) |",
            f"| Within Sync Budget | {'Yes' if proj.within_sync_budget else 'No'} |",
        ]
    )

    if report.worst_batches:
        lines.extend(
            [
                "",
                "## Worst / Slowest Batches",
                "",
                "| Batch ID | Status | Duration | Completion | Remaining | Endpoint |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for b in report.worst_batches:
            pct_str = fmt_completion_pct(b.completion_ratio, b.unfinished_requests)
            lines.append(
                f"| `{b.batch_id}` | `{b.status}` | {fmt_hours(b.duration_hours)} | "
                f"{b.completed_requests}/{b.total_requests} ({pct_str}) | "
                f"{b.unfinished_requests} | `{b.endpoint or '-'}` |"
            )

    if report.archive_samples:
        lines.extend(
            [
                "",
                "## Sampled Archive Inspection",
                "",
                "| Batch ID | Status | Output Lines | Error Lines | Hidden 503 | Malformed JSON | Stale Count Mismatch |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for s in report.archive_samples:
            out_str, err_str = fmt_sample_status_tuple(s)
            lines.append(
                f"| `{s.batch_id}` | `{s.status}` | {out_str} | {err_str} | "
                f"{s.hidden_503_lines} | {s.malformed_json_lines} | "
                f"{'yes' if s.stale_count_mismatch else 'no'} |"
            )

    lines.extend(["", "## Assumptions & Next Steps", ""])
    for assumption in proj.assumptions:
        lines.append(f"- {assumption}")

    lines.extend(
        [
            "",
            "```bash",
            "lba run requests.jsonl -o results.jsonl --tail-cut shadow",
            "lba run requests.jsonl -o results.jsonl --tail-cut active --sync-budget 1%",
            "```",
        ]
    )

    return "\n".join(lines) + "\n"
