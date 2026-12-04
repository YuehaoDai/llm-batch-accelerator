"""Smoke tests for llm-batch-accelerator CLI and package exports."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_batch_accelerator import __version__
from llm_batch_accelerator.cli import app, main


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--version"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "0.1.0" in captured.out


def test_cli_help_lists_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("audit", "run", "status", "resume", "cancel", "export"):
        assert cmd in result.stdout


def test_status_on_empty_store_succeeds(tmp_path: Path) -> None:
    runner = CliRunner()
    db = tmp_path / "empty.db"
    result = runner.invoke(app, ["status", "--store", f"sqlite:///{db}"])
    assert result.exit_code == 0
    assert "No runs found" in result.stdout
