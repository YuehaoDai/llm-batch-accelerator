"""Tests for audit report renderers and `lba audit` CLI execution."""

from __future__ import annotations

import html
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_batch_accelerator.cli import app
from llm_batch_accelerator.engine.auditor import compute_audit_report
from llm_batch_accelerator.models.events import (
    ArchiveInspectionSample,
    BatchRequestCounts,
    RemoteBatchInfo,
)
from llm_batch_accelerator.reporting import (
    render_audit_html,
    render_audit_markdown,
    render_audit_share_card,
    render_audit_terminal,
)


def _sample_report():
    batches = [
        RemoteBatchInfo(
            batch_id="batch_<xss>",
            status="expired",
            endpoint="/v1/chat/completions",
            created_at=1000,
            expired_at=1000 + 24 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=990, failed=0),
        ),
        RemoteBatchInfo(
            batch_id="batch_ok",
            status="completed",
            endpoint="/v1/chat/completions",
            created_at=1000,
            completed_at=1000 + 4 * 3600,
            request_counts=BatchRequestCounts(total=1000, completed=1000, failed=0),
        ),
    ]
    samples = [
        ArchiveInspectionSample(
            batch_id="batch_<xss>",
            status="expired",
            error_lines=2,
            hidden_503_lines=1,
            malformed_json_lines=1,
            output_lines=990,
            stale_count_mismatch=True,
        )
    ]
    return compute_audit_report(
        batches,
        archive_samples=samples,
        generated_at=datetime(2026, 12, 4, tzinfo=UTC),
    )


def test_renderers_produce_expected_formats_and_escape_html() -> None:
    report = _sample_report()

    plain = render_audit_terminal(report, no_tui=True)
    assert "Batch Audit (openai)" in plain
    assert "Assumptions:" in plain

    rich_out = render_audit_terminal(report, no_tui=False)
    assert "Worst / Slowest Batches" in rich_out
    assert "Sampled Dirty-Archive Inspection" in rich_out

    md = render_audit_markdown(report)
    assert "# Batch Audit Report (openai)" in md
    assert "| `batch_<xss>` |" in md

    html_out = render_audit_html(report)
    assert "<!DOCTYPE html>" in html_out
    assert "batch_&lt;xss&gt;" in html_out
    assert "<xss>" not in html_out


def test_cli_audit_missing_key_reports_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    runner = CliRunner()
    result = runner.invoke(app, ["audit"])
    assert result.exit_code == 1
    assert "OPENAI_API_KEY" in result.output


class _CLIFakeAdapter:
    provider_name = "openai"

    async def list_batches(self, *, limit: int = 100, since_ts: int | None = None):
        _ = (limit, since_ts)
        return [
            RemoteBatchInfo(
                batch_id="batch_cli_1",
                status="expired",
                endpoint="/v1/chat/completions",
                created_at=1000,
                expired_at=1000 + 24 * 3600,
                request_counts=BatchRequestCounts(total=500, completed=495, failed=0),
            )
        ]

    async def get_batch(self, batch_id: str):
        raise NotImplementedError(batch_id)

    async def download_file_text(self, file_id: str, *, max_bytes: int | None = None) -> str:
        _ = (file_id, max_bytes)
        return ""

    async def aclose(self) -> None:
        return None


def test_cli_audit_json_and_out_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "llm_batch_accelerator.cli._build_adapter",
        lambda provider: _CLIFakeAdapter(),
    )
    runner = CliRunner()

    json_res = runner.invoke(app, ["audit", "--format", "json", "--days", "7"])
    assert json_res.exit_code == 0
    parsed = json.loads(json_res.stdout)
    assert parsed["total_batches"] == 1
    assert parsed["expired_batches_count"] == 1

    out_file = tmp_path / "reports" / "audit.html"
    file_res = runner.invoke(
        app,
        ["audit", "--format", "html", "--out", str(out_file), "--since", "2026-11-01"],
    )
    assert file_res.exit_code == 0
    assert out_file.exists()
    assert "batch_cli_1" in out_file.read_text(encoding="utf-8")

    no_tui_res = runner.invoke(app, ["audit", "--no-tui"])
    assert no_tui_res.exit_code == 0
    assert "Batch Audit (openai)" in no_tui_res.stdout

    share_res = runner.invoke(app, ["audit", "--share"])
    assert share_res.exit_code == 0
    assert "OPENAI Batch Tail Audit" in share_res.stdout
    assert "batch_cli_1" not in share_res.stdout
    assert "/v1/chat/completions" not in share_res.stdout


def test_share_card_redacts_batch_ids_and_endpoints() -> None:
    report = _sample_report()
    card = render_audit_share_card(report)
    assert "OPENAI Batch Tail Audit" in card
    assert "uvx llm-batch-accelerator audit --days 30 --share" in card
    assert "batch_<xss>" not in card
    assert "/v1/chat/completions" not in card


def test_renderers_never_round_incomplete_batch_to_100_percent_and_show_radar() -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    now_ts = int(now.timestamp())
    batches = [
        RemoteBatchInfo(
            batch_id="b_4999_of_5000",
            status="cancelled",
            endpoint="/v1/responses",
            created_at=now_ts - 4 * 3600,
            cancelled_at=now_ts,
            request_counts=BatchRequestCounts(total=5000, completed=4999, failed=0),
        ),
        RemoteBatchInfo(
            batch_id="b_small_slow",
            status="completed",
            endpoint="/v1/responses",
            created_at=now_ts - 4 * 3600,
            completed_at=now_ts,
            request_counts=BatchRequestCounts(total=10, completed=10, failed=0),
        ),
    ]
    samples = [
        ArchiveInspectionSample(
            batch_id="b_4999_of_5000",
            status="cancelled",
            output_lines=351,
            output_truncated=True,
            error_lines=1,
            hidden_503_lines=1,
            malformed_json_lines=0,
            stale_count_mismatch=True,
        )
    ]
    report = compute_audit_report(
        batches,
        lookback_days=7,
        fetch_limit=200,
        truncated_by_limit=True,
        archive_samples=samples,
        generated_at=now,
    )

    plain = render_audit_terminal(report, no_tui=True)
    rich_out = render_audit_terminal(report, no_tui=False)
    md = render_audit_markdown(report)
    html_out = render_audit_html(report)

    for text in (plain, rich_out, md, html_out):
        no_ansi = re.sub(r"\x1b\[[0-9;]*m", "", text)
        normalized = " ".join(html.unescape(no_ansi).split())
        assert "4999/5000 (99.98%)" in normalized
        assert "4999/5000 (100.0%)" not in normalized
        assert "capped by --limit 200" in normalized
        assert "351+ (5MB cap)" in normalized
        assert "cancelled >=95%: 1" in normalized
        assert "waited avg 4.0h" in normalized
