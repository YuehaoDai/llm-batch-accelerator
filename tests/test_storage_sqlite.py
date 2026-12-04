"""Unit tests for SQLiteStateStore and LocalArtifactStore."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from llm_batch_accelerator.models.state import (
    CachedResultRecord,
    ItemRecord,
    RemoteBatchRecord,
    RunRecord,
)
from llm_batch_accelerator.storage.local_fs import LocalArtifactStore
from llm_batch_accelerator.storage.sqlite import SQLiteStateStore, parse_sqlite_dsn


def test_parse_sqlite_dsn() -> None:
    assert parse_sqlite_dsn(":memory:") == ":memory:"
    assert parse_sqlite_dsn("sqlite:///:memory:") == ":memory:"
    assert parse_sqlite_dsn("sqlite:///.lba/state.db") == ".lba/state.db"
    with pytest.raises(ValueError):
        parse_sqlite_dsn("sqlite://bad")


def test_sqlite_store_crud_pagination_and_adoption(tmp_path: Path) -> None:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    store = SQLiteStateStore(f"sqlite:///{tmp_path / 'state.db'}")
    try:
        run_rec, created = store.create_or_get_run(
            RunRecord(
                run_id="run-1",
                provider="openai",
                created_at=now,
                updated_at=now,
            )
        )
        assert created is True
        _, created_again = store.create_or_get_run(run_rec)
        assert created_again is False

        items = [
            ItemRecord(
                run_id="run-1",
                custom_id=f"c-{i}",
                endpoint="/v1/chat/completions",
                body={"i": i},
                request_hash=f"hash-{i}",
                estimated_tokens=10,
                created_at=now,
                updated_at=now,
            )
            for i in range(3)
        ]
        stored = store.insert_items_if_missing("run-1", items)
        assert len(stored) == 3

        batch = RemoteBatchRecord(
            provider="openai",
            intent_id="intent-1",
            provider_batch_id="batch_remote_1",
            origin_run_id="run-1",
            endpoint="/v1/chat/completions",
            local_state="in_progress",
            remote_status="in_progress",
            total_requests=2,
            created_at=now,
            updated_at=now,
        )
        store.create_remote_batch_intent(
            batch,
            [("run-1", "c-0"), ("run-1", "c-1")],
            updated_at=now,
        )

        adoptable = store.find_adoptable_batches("openai", ["hash-0", "hash-2"], exclude_run_id="run-2")
        assert "hash-0" in adoptable
        assert "hash-2" not in adoptable

        for i in range(3):
            store.apply_item_outcome(
                "run-1",
                f"c-{i}",
                state="completed",
                source="batch",
                status_code=200,
                result_body={"ok": i},
                completed_at=now,
            )

        p1 = store.collect_results("run-1", after_cursor=None, limit=2)
        assert len(p1.items) == 2
        assert p1.has_more is True
        p2 = store.collect_results("run-1", after_cursor=p1.next_cursor, limit=2)
        assert len(p2.items) == 1
        assert p2.has_more is False

        store.put_cached_results(
            [
                CachedResultRecord(
                    provider="openai",
                    request_hash="hash-0",
                    status_code=200,
                    body={"ok": 0},
                    created_at=now,
                )
            ]
        )
        cached = store.get_cached_results("openai", ["hash-0"])
        assert cached["hash-0"].body == {"ok": 0}
    finally:
        store.close()


def test_local_artifact_store_atomic_write_and_traversal_guard(tmp_path: Path) -> None:
    artifacts = LocalArtifactStore(tmp_path / "artifacts")
    uri = artifacts.put_text("run-1/input.jsonl", '{"a":1}\n')
    assert uri.startswith("file://")
    assert artifacts.get_text("run-1/input.jsonl") == '{"a":1}\n'
    assert artifacts.get_text("run-1/missing.jsonl") is None

    with pytest.raises(ValueError, match="Unsafe artifact key"):
        artifacts.put_text("../escape.txt", "bad")
