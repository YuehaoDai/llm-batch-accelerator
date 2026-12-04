"""Self-contained single-file HTML audit report renderer."""

from __future__ import annotations

import html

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


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_audit_html(report: AuditReport) -> str:
    """Render an AuditReport as a zero-dependency self-contained HTML page."""
    proj = report.projection
    status_badges = " ".join(
        f'<span class="badge">{_esc(k)}: {v}</span>'
        for k, v in sorted(report.status_counts.items())
    )

    worst_rows = "\n".join(
        (
            "<tr>"
            f"<td><code>{_esc(b.batch_id)}</code></td>"
            f"<td>{_esc(b.status)}</td>"
            f"<td class='num'>{_esc(fmt_hours(b.duration_hours))}</td>"
            f"<td class='num'>{b.completed_requests}/{b.total_requests} "
            f"({_esc(fmt_completion_pct(b.completion_ratio, b.unfinished_requests))})</td>"
            f"<td class='num'>{b.unfinished_requests}</td>"
            f"<td><code>{_esc(b.endpoint or '-')}</code></td>"
            "</tr>"
        )
        for b in report.worst_batches
    )

    sample_section = ""
    if report.archive_samples:
        rows_list: list[str] = []
        for s in report.archive_samples:
            out_str, err_str = fmt_sample_status_tuple(s)
            rows_list.append(
                "<tr>"
                f"<td><code>{_esc(s.batch_id)}</code></td>"
                f"<td>{_esc(s.status)}</td>"
                f"<td class='num'>{_esc(out_str)}</td>"
                f"<td class='num'>{_esc(err_str)}</td>"
                f"<td class='num'>{s.hidden_503_lines}</td>"
                f"<td class='num'>{s.malformed_json_lines}</td>"
                f"<td>{'Yes' if s.stale_count_mismatch else 'No'}</td>"
                "</tr>"
            )
        sample_rows = "\n".join(rows_list)
        sample_section = f"""
        <section>
          <h2>Sampled Archive Inspection</h2>
          <table>
            <thead>
              <tr>
                <th>Batch ID</th><th>Status</th><th class="num">Output Lines</th>
                <th class="num">Error Lines</th><th class="num">Hidden 503</th>
                <th class="num">Malformed JSON</th><th>Stale Mismatch</th>
              </tr>
            </thead>
            <tbody>{sample_rows}</tbody>
          </table>
        </section>
        """

    assumptions_items = "\n".join(
        f"<li>{_esc(item)}</li>" for item in proj.assumptions
    )

    filter_parts: list[str] = []
    if report.endpoint_filter:
        filter_parts.append(f"Endpoint: <code>{_esc(report.endpoint_filter)}</code>")
    if report.model_filter:
        filter_parts.append(f"Model: <code>{_esc(report.model_filter)}</code>")
    filter_html = f"<p class='meta'>{' · '.join(filter_parts)}</p>" if filter_parts else ""

    small_opp = fmt_small_batch_opportunity(report)
    small_opp_html = (
        f"<p><strong>Small-Batch Sync Opportunity:</strong> {_esc(small_opp)}</p>"
        if small_opp is not None
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LLM Batch Accelerator Audit Report</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8;
      --accent: #38bdf8; --good: #34d399; --warn: #fbbf24; --border: #334155;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); margin: 0; padding: 2rem; line-height: 1.5;
    }}
    main {{ max-width: 980px; margin: 0 auto; }}
    h1, h2 {{ margin: 0 0 0.75rem 0; font-weight: 600; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 1.25rem; }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem; margin-bottom: 1.5rem;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem;
    }}
    .label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .value {{ font-size: 1.45rem; font-weight: 700; margin-top: 0.25rem; color: var(--accent); }}
    .good {{ color: var(--good); }}
    .warn {{ color: var(--warn); }}
    .badge {{
      display: inline-block; background: #0b1220; border: 1px solid var(--border);
      border-radius: 999px; padding: 0.2rem 0.65rem; font-size: 0.82rem; margin-right: 0.4rem;
    }}
    section {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 1.2rem; margin-bottom: 1.25rem;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 0.55rem 0.6rem; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    code {{ background: #0b1220; padding: 0.12rem 0.35rem; border-radius: 4px; font-size: 0.86em; }}
    pre {{ background: #0b1220; padding: 0.9rem; border-radius: 8px; overflow-x: auto; }}
  </style>
</head>
<body>
  <main>
    <h1>Batch Audit Report · {_esc(report.provider.upper())}</h1>
    <p class="meta">
      {_esc(fmt_coverage_window(report))} · Generated {_esc(report.generated_at.isoformat())} ·
      {report.total_batches} batches · {report.total_requests:,} requests
    </p>
    {filter_html}
    <p>{status_badges}</p>

    <div class="grid">
      <div class="card">
        <div class="label">Expired Rate</div>
        <div class="value">{_esc(fmt_pct(report.expired_rate))}</div>
        <div class="meta">{report.expired_batches_count} / {report.total_batches} batches</div>
      </div>
      <div class="card">
        <div class="label">Expired Median Completion</div>
        <div class="value">{_esc(fmt_pct(report.expired_median_completion_ratio))}</div>
        <div class="meta">&gt;=95% at expiry: {report.expired_high_completion_count}</div>
      </div>
      <div class="card">
        <div class="label">Turnaround P50 / P90</div>
        <div class="value">{_esc(fmt_hours(report.turnaround_p50_hours))} / {_esc(fmt_hours(report.turnaround_p90_hours))}</div>
        <div class="meta">Locked wait: ~{report.estimated_locked_batch_hours:.1f}h</div>
      </div>
      <div class="card">
        <div class="label">Projected Speedup ({_esc(proj.policy_name)})</div>
        <div class="value good">{proj.estimated_speedup_low:.2f}× – {proj.estimated_speedup_high:.2f}×</div>
        <div class="meta">Sync +{proj.extra_sync_request_ratio * 100:.2f}% ({_esc(proj.sync_budget_spec)})</div>
      </div>
    </div>

    <section>
      <h2>In-Flight Radar &amp; Modeled Impact</h2>
      <p><strong>In-Flight &amp; Tail Radar:</strong> {_esc(fmt_in_flight_radar(report))}</p>
      {small_opp_html}
      <p>
        Avoidable expired batches: <strong>{proj.expired_batches_avoidable} / {proj.total_expired_batches}</strong> ·
        Hours saved: <strong>{proj.estimated_straggler_hours_saved_low:.1f}h – {proj.estimated_straggler_hours_saved_high:.1f}h</strong> ·
        Sync tail requests: <strong>{proj.remaining_requests_for_sync:,}</strong>
        (<span class="{'good' if proj.within_sync_budget else 'warn'}">{'Within budget' if proj.within_sync_budget else 'Exceeds budget'}</span>)
      </p>
    </section>

    <section>
      <h2>Worst / Slowest Batches</h2>
      <table>
        <thead>
          <tr>
            <th>Batch ID</th><th>Status</th><th class="num">Duration</th>
            <th class="num">Completion</th><th class="num">Remaining</th><th>Endpoint</th>
          </tr>
        </thead>
        <tbody>{worst_rows or '<tr><td colspan="6">No batches found.</td></tr>'}</tbody>
      </table>
    </section>

    {sample_section}

    <section>
      <h2>Assumptions &amp; Next Steps</h2>
      <ul>{assumptions_items}</ul>
      <pre>lba run requests.jsonl -o results.jsonl --tail-cut shadow
lba run requests.jsonl -o results.jsonl --tail-cut active --sync-budget 1%</pre>
    </section>
  </main>
</body>
</html>
"""
