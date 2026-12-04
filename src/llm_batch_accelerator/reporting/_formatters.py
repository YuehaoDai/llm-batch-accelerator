"""Shared formatting helpers for audit report renderers."""

from __future__ import annotations

from llm_batch_accelerator.models.events import ArchiveInspectionSample, AuditReport


def fmt_hours(value: float | None) -> str:
    """Format hours with 1 decimal place or 'n/a'."""
    return f"{value:.1f}h" if value is not None else "n/a"


def fmt_pct(ratio: float | None) -> str:
    """Format ratio in [0, 1] as percentage with 1 decimal place or 'n/a'."""
    return f"{ratio * 100:.1f}%" if ratio is not None else "n/a"


def fmt_completion_pct(ratio: float, unfinished: int) -> str:
    """Format completion percentage without ever rounding incomplete batches to 100.0%."""
    if unfinished > 0 and ratio * 100.0 >= 99.95:
        return f"{min(ratio * 100.0, 99.99):.2f}%"
    return f"{ratio * 100.0:.1f}%"


def fmt_coverage_window(report: AuditReport) -> str:
    """Describe actual time coverage and warn when capped by --limit."""
    if report.truncated_by_limit and report.actual_coverage_hours is not None:
        limit_str = str(report.fetch_limit) if report.fetch_limit is not None else "limit"
        return (
            f"Coverage: {report.actual_coverage_hours:.1f}h "
            f"(capped by --limit {limit_str}; pass larger --limit for {report.lookback_days}d)"
        )
    if report.actual_coverage_hours is not None:
        return f"Last {report.lookback_days} days (observed span: {report.actual_coverage_hours:.1f}h)"
    return f"Last {report.lookback_days} days"


def fmt_sample_lines(count: int, truncated: bool) -> str:
    """Format sampled archive line count, noting 5MB read-only sampling cap."""
    return f"{count}+ (5MB cap)" if truncated else str(count)


def fmt_in_flight_radar(report: AuditReport) -> str:
    """Format live in-flight and high-completion cancelled radar line."""
    return (
        f"{report.in_flight_batches_count} active "
        f"({report.in_flight_high_completion_count} >=95% complete, "
        f"{report.in_flight_tail_cut_candidates} match tail-cut tiers now) · "
        f"cancelled >=95%: {report.cancelled_high_completion_count}"
    )


def fmt_small_batch_opportunity(report: AuditReport) -> str | None:
    """Format small-batch sync opportunity if slow small batches exist."""
    if report.small_slow_batches_count <= 0:
        return None
    avg_str = fmt_hours(report.small_slow_avg_hours)
    return (
        f"{report.small_slow_batches_count} batches (<=25 reqs, "
        f"{report.small_slow_requests_count:,} reqs) waited avg {avg_str} — ideal for instant Sync"
    )


def fmt_sample_status_tuple(s: ArchiveInspectionSample) -> tuple[str, str]:
    """Return formatted (output_lines, error_lines) strings for one sample."""
    return (
        fmt_sample_lines(s.output_lines, s.output_truncated),
        fmt_sample_lines(s.error_lines, s.error_truncated),
    )
