"""End-to-end CLI tests for lba run, status, resume, cancel, and export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from llm_batch_accelerator.cli import app
from llm_batch_accelerator.models.events import BatchRequestCounts, RemoteBatchInfo
from llm_batch_accelerator.providers.base import SyncResponse


@dataclass
class _CLIBatch:
    batch_id: str
    endpoint: str
    custom_ids: list[str]
    metadata: dict[str, str]
    status: str = "completed"
    output_file_id: str | None = None


class _CLIMockAdapter:
    provider_name = "openai"

    def __init__(self, *, stay_in_progress: bool = False) -> None:
        self.stay_in_progress = stay_in_progress
        self.files: dict[str, str] = {}
        self.batches: dict[str, _CLIBatch] = {}
        self.seq = 0

    async def list_batches(self, *, limit: int = 100, since_ts: int | None = None):
        _ = (limit, since_ts)
        return []

    async def get_batch(self, batch_id: str) -> RemoteBatchInfo:
        b = self.batches[batch_id]
        return RemoteBatchInfo(
            batch_id=b.batch_id,
            status=b.status,
            endpoint=b.endpoint,
            output_file_id=b.output_file_id,
            request_counts=BatchRequestCounts(
                total=len(b.custom_ids),
                completed=len(b.custom_ids) if b.status == "completed" else 0,
                failed=0,
            ),
            metadata=b.metadata,
        )

    async def download_file_text(self, file_id: str, *, max_bytes: int | None = None) -> str:
        _ = max_bytes
        return self.files.get(file_id, "")

    async def upload_batch_file(self, content: bytes, *, filename: str = "batch_input.jsonl") -> str:
        _ = filename
        self.seq += 1
        fid = f"fin_{self.seq}"
        self.files[fid] = content.decode("utf-8")
        return fid

    async def create_batch(self, *, input_file_id: str, endpoint: str, metadata=None, completion_window="24h"):
        _ = completion_window
        self.seq += 1
        bid = f"batch_{self.seq}"
        rows = [json.loads(l) for l in self.files[input_file_id].splitlines() if l.strip()]
        cids = [r["custom_id"] for r in rows]
        out_fid = None
        status = "in_progress" if self.stay_in_progress else "completed"
        if status == "completed":
            out_fid = f"fout_{self.seq}"
            self.files[out_fid] = "\n".join(
                json.dumps(
                    {
                        "custom_id": cid,
                        "response": {
                            "status_code": 200,
                            "body": {"model": "gpt-4o-mini", "text": f"ok:{cid}"},
                        },
                    }
                )
                for cid in cids
            )
        self.batches[bid] = _CLIBatch(
            batch_id=bid,
            endpoint=endpoint,
            custom_ids=cids,
            metadata=dict(metadata or {}),
            status=status,
            output_file_id=out_fid,
        )
        return await self.get_batch(bid)

    async def cancel_batch(self, batch_id: str) -> RemoteBatchInfo:
        b = self.batches[batch_id]
        b.status = "cancelled"
        return await self.get_batch(batch_id)

    async def execute_sync_request(self, *, endpoint: str, body: dict[str, Any], method: str = "POST") -> SyncResponse:
        _ = (endpoint, body, method)
        return SyncResponse(status_code=200, body={"ok": True})

    async def aclose(self) -> None:
        return None


def test_cli_run_status_export_with_simplified_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake = _CLIMockAdapter()
    monkeypatch.setattr("llm_batch_accelerator.cli._build_exec_adapter", lambda provider: fake)

    inp = tmp_path / "prompts.jsonl"
    inp.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    db = tmp_path / "state.db"
    artifacts = tmp_path / "artifacts"
    out_file = tmp_path / "out.jsonl"
    err_file = tmp_path / "err.jsonl"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            str(inp),
            "-o",
            str(out_file),
            "--errors",
            str(err_file),
            "--run-id",
            "cli-run-1",
            "--endpoint",
            "/v1/chat/completions",
            "--model",
            "gpt-4o-mini",
            "--store",
            f"sqlite:///{db}",
            "--artifacts",
            str(artifacts),
            "--json-events",
        ],
    )
    assert res.exit_code == 0
    assert "run_report" in res.stdout
    out_lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_lines) == 1
    assert out_lines[0]["custom_id"] == "row-000001"
    assert out_lines[0]["response"]["body"]["text"] == "ok:row-000001"

    # Re-export enriched without any API key
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    enriched_out = tmp_path / "enriched.jsonl"
    exp_res = runner.invoke(
        app,
        [
            "export",
            "cli-run-1",
            "-o",
            str(enriched_out),
            "--output-format",
            "enriched",
            "--store",
            f"sqlite:///{db}",
        ],
    )
    assert exp_res.exit_code == 0
    enriched_row = json.loads(enriched_out.read_text(encoding="utf-8").strip())
    assert enriched_row["lba_meta"]["source"] == "batch"

    status_res = runner.invoke(
        app,
        ["status", "cli-run-1", "--store", f"sqlite:///{db}", "--format", "json"],
    )
    assert status_res.exit_code == 0
    status_json = json.loads(status_res.stdout)
    assert status_json["state"] == "completed"
    assert status_json["counts"]["completed"] == 1


def test_cli_resume_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake = _CLIMockAdapter()
    monkeypatch.setattr("llm_batch_accelerator.cli._build_exec_adapter", lambda provider: fake)

    inp = tmp_path / "req.jsonl"
    inp.write_text(
        json.dumps(
            {
                "custom_id": "item-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "gpt-4o-mini", "messages": []},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    db = tmp_path / "state.db"
    artifacts = tmp_path / "artifacts"
    out_file = tmp_path / "out.jsonl"

    runner = CliRunner()
    res1 = runner.invoke(
        app,
        [
            "run",
            str(inp),
            "-o",
            str(out_file),
            "--run-id",
            "cli-run-2",
            "--store",
            f"sqlite:///{db}",
            "--artifacts",
            str(artifacts),
            "--no-tui",
        ],
    )
    assert res1.exit_code == 0

    # --no-resume fails fast on existing run_id
    res_dup = runner.invoke(
        app,
        [
            "run",
            str(inp),
            "--run-id",
            "cli-run-2",
            "--no-resume",
            "--store",
            f"sqlite:///{db}",
        ],
    )
    assert res_dup.exit_code == 1
    assert "--no-resume" in res_dup.output

    # resume on completed run exits 0 and exports
    res_resume = runner.invoke(
        app,
        [
            "resume",
            "cli-run-2",
            "-o",
            str(out_file),
            "--store",
            f"sqlite:///{db}",
            "--artifacts",
            str(artifacts),
            "--no-tui",
        ],
    )
    assert res_resume.exit_code == 0

    res_cancel = runner.invoke(
        app,
        [
            "cancel",
            "cli-run-2",
            "--store",
            f"sqlite:///{db}",
            "--artifacts",
            str(artifacts),
        ],
    )
    assert res_cancel.exit_code == 0
    assert "Cancelled cli-run-2" in res_cancel.stdout
