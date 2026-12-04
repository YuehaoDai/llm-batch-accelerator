"""SQLite WAL-mode state store for local-first crash-safe batch execution."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from llm_batch_accelerator.models.events import CollectPage, EngineEvent, ProgressCounts
from llm_batch_accelerator.models.requests import (
    BatchItemResult,
    ErrorDetail,
    ItemSource,
    TokenUsage,
)
from llm_batch_accelerator.models.state import (
    CachedResultRecord,
    ItemRecord,
    ItemState,
    ProgressSample,
    RemoteBatchLocalState,
    RemoteBatchRecord,
    RunRecord,
    RunState,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    state TEXT NOT NULL,
    reuse_mode TEXT NOT NULL,
    tail_cut_policy_json TEXT NOT NULL,
    sync_budget_json TEXT NOT NULL,
    packaging_policy_json TEXT NOT NULL,
    retry_policy_json TEXT NOT NULL,
    total_items INTEGER NOT NULL DEFAULT 0,
    next_result_seq INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS items (
    run_id TEXT NOT NULL,
    custom_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    method TEXT NOT NULL,
    body_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    tail_cut_count INTEGER NOT NULL DEFAULT 0,
    active_remote_batch_id TEXT,
    source TEXT,
    status_code INTEGER,
    result_body_json TEXT,
    error_json TEXT,
    usage_json TEXT,
    result_seq INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    PRIMARY KEY (run_id, custom_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_items_run_state ON items(run_id, state);
CREATE INDEX IF NOT EXISTS idx_items_run_seq ON items(run_id, result_seq);
CREATE INDEX IF NOT EXISTS idx_items_hash ON items(request_hash);

CREATE TABLE IF NOT EXISTS remote_batches (
    provider TEXT NOT NULL,
    intent_id TEXT NOT NULL,
    provider_batch_id TEXT,
    origin_run_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    local_state TEXT NOT NULL,
    remote_status TEXT NOT NULL,
    input_file_id TEXT,
    output_file_id TEXT,
    error_file_id TEXT,
    total_requests INTEGER NOT NULL DEFAULT 0,
    completed_requests INTEGER NOT NULL DEFAULT 0,
    failed_requests INTEGER NOT NULL DEFAULT 0,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    lineage_tail_cuts INTEGER NOT NULL DEFAULT 0,
    tail_cut_triggered INTEGER NOT NULL DEFAULT 0,
    tail_cut_shadow_logged INTEGER NOT NULL DEFAULT 0,
    cancelling_since TEXT,
    remote_created_at INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (provider, intent_id)
);

CREATE INDEX IF NOT EXISTS idx_remote_batches_provider_batch
    ON remote_batches(provider, provider_batch_id);
CREATE INDEX IF NOT EXISTS idx_remote_batches_state
    ON remote_batches(provider, local_state);

CREATE TABLE IF NOT EXISTS batch_memberships (
    provider TEXT NOT NULL,
    intent_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    custom_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (provider, intent_id, run_id, custom_id)
);

CREATE INDEX IF NOT EXISTS idx_memberships_item ON batch_memberships(run_id, custom_id);
CREATE INDEX IF NOT EXISTS idx_memberships_hash ON batch_memberships(provider, request_hash);

CREATE TABLE IF NOT EXISTS progress_samples (
    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    provider_batch_id TEXT NOT NULL,
    remote_status TEXT NOT NULL,
    total_requests INTEGER NOT NULL,
    completed_requests INTEGER NOT NULL,
    failed_requests INTEGER NOT NULL,
    sampled_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_samples_batch
    ON progress_samples(provider, provider_batch_id, sampled_at);

CREATE TABLE IF NOT EXISTS result_cache (
    provider TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    body_json TEXT NOT NULL,
    usage_json TEXT,
    source_batch_id TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (provider, request_hash)
);

CREATE TABLE IF NOT EXISTS engine_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    provider_batch_id TEXT,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run ON engine_events(run_id, event_id);
"""


def parse_sqlite_dsn(dsn: str) -> str:
    """Convert sqlite DSN ('sqlite:///...', ':memory:', or file path) to sqlite3 path."""
    raw = dsn.strip()
    if not raw:
        raise ValueError("Store DSN cannot be empty.")
    if raw in {":memory:", "sqlite:///:memory:"}:
        return ":memory:"
    if raw.startswith("sqlite:///"):
        return raw[len("sqlite:///"):]
    if raw.startswith("sqlite://"):
        raise ValueError(f"Invalid SQLite DSN {dsn!r}. Expected 'sqlite:///path/to/db.sqlite'.")
    return str(Path(raw))


def _dt_to_str(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.isoformat()


def _str_to_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


class SQLiteStateStore:
    """SQLite WAL-backed StateStore implementation for local single-node and CLI execution."""

    def __init__(self, dsn: str = "sqlite:///.lba/state.db") -> None:
        self.dsn = dsn
        self.db_path = parse_sqlite_dsn(dsn)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()

    def _row_to_run(self, row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=row["run_id"],
            provider=row["provider"],
            state=row["state"],
            reuse_mode=row["reuse_mode"],
            tail_cut_policy_json=row["tail_cut_policy_json"],
            sync_budget_json=row["sync_budget_json"],
            packaging_policy_json=row["packaging_policy_json"],
            retry_policy_json=row["retry_policy_json"],
            total_items=row["total_items"],
            created_at=_str_to_dt(row["created_at"]) or datetime.now(UTC),
            updated_at=_str_to_dt(row["updated_at"]) or datetime.now(UTC),
            completed_at=_str_to_dt(row["completed_at"]),
        )

    def _row_to_item(self, row: sqlite3.Row) -> ItemRecord:
        err_raw = row["error_json"]
        usage_raw = row["usage_json"]
        res_raw = row["result_body_json"]
        return ItemRecord(
            run_id=row["run_id"],
            custom_id=row["custom_id"],
            endpoint=row["endpoint"],
            method=row["method"],
            body=json.loads(row["body_json"]),
            metadata=json.loads(row["metadata_json"]),
            request_hash=row["request_hash"],
            estimated_tokens=row["estimated_tokens"],
            state=row["state"],
            attempt_count=row["attempt_count"],
            tail_cut_count=row["tail_cut_count"],
            active_remote_batch_id=row["active_remote_batch_id"],
            source=row["source"],
            status_code=row["status_code"],
            result_body=json.loads(res_raw) if res_raw else None,
            error=ErrorDetail.model_validate_json(err_raw) if err_raw else None,
            usage=TokenUsage.model_validate_json(usage_raw) if usage_raw else None,
            result_seq=row["result_seq"],
            created_at=_str_to_dt(row["created_at"]) or datetime.now(UTC),
            updated_at=_str_to_dt(row["updated_at"]) or datetime.now(UTC),
            completed_at=_str_to_dt(row["completed_at"]),
        )

    def _row_to_remote_batch(self, row: sqlite3.Row) -> RemoteBatchRecord:
        return RemoteBatchRecord(
            provider=row["provider"],
            intent_id=row["intent_id"],
            provider_batch_id=row["provider_batch_id"],
            origin_run_id=row["origin_run_id"],
            endpoint=row["endpoint"],
            local_state=row["local_state"],
            remote_status=row["remote_status"],
            input_file_id=row["input_file_id"],
            output_file_id=row["output_file_id"],
            error_file_id=row["error_file_id"],
            total_requests=row["total_requests"],
            completed_requests=row["completed_requests"],
            failed_requests=row["failed_requests"],
            estimated_tokens=row["estimated_tokens"],
            lineage_tail_cuts=row["lineage_tail_cuts"],
            tail_cut_triggered=bool(row["tail_cut_triggered"]),
            tail_cut_shadow_logged=bool(row["tail_cut_shadow_logged"]),
            cancelling_since=_str_to_dt(row["cancelling_since"]),
            remote_created_at=row["remote_created_at"],
            created_at=_str_to_dt(row["created_at"]) or datetime.now(UTC),
            updated_at=_str_to_dt(row["updated_at"]) or datetime.now(UTC),
        )

    def create_or_get_run(self, run: RunRecord) -> tuple[RunRecord, bool]:
        existing = self.get_run(run.run_id)
        if existing is not None:
            return existing, False
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, provider, state, reuse_mode,
                    tail_cut_policy_json, sync_budget_json,
                    packaging_policy_json, retry_policy_json,
                    total_items, next_result_seq, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.provider,
                    run.state,
                    run.reuse_mode,
                    run.tail_cut_policy_json,
                    run.sync_budget_json,
                    run.packaging_policy_json,
                    run.retry_policy_json,
                    run.total_items,
                    _dt_to_str(run.created_at),
                    _dt_to_str(run.updated_at),
                    _dt_to_str(run.completed_at),
                ),
            )
        return run, True

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_run_state(
        self,
        run_id: str,
        state: RunState,
        *,
        updated_at: datetime,
        completed_at: datetime | None = None,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE runs
                SET state = ?, updated_at = ?, completed_at = COALESCE(?, completed_at)
                WHERE run_id = ?
                """,
                (state, _dt_to_str(updated_at), _dt_to_str(completed_at), run_id),
            )

    def insert_items_if_missing(
        self,
        run_id: str,
        items: Sequence[ItemRecord],
    ) -> list[ItemRecord]:
        with self._conn:
            for item in items:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO items (
                        run_id, custom_id, endpoint, method, body_json, metadata_json,
                        request_hash, estimated_tokens, state, attempt_count, tail_cut_count,
                        active_remote_batch_id, source, status_code, result_body_json,
                        error_json, usage_json, result_seq, created_at, updated_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        item.custom_id,
                        item.endpoint,
                        item.method,
                        json.dumps(item.body, separators=(",", ":"), ensure_ascii=False),
                        json.dumps(item.metadata, separators=(",", ":"), ensure_ascii=False),
                        item.request_hash,
                        item.estimated_tokens,
                        item.state,
                        item.attempt_count,
                        item.tail_cut_count,
                        item.active_remote_batch_id,
                        item.source,
                        item.status_code,
                        json.dumps(item.result_body) if item.result_body is not None else None,
                        item.error.model_dump_json() if item.error is not None else None,
                        item.usage.model_dump_json() if item.usage is not None else None,
                        item.result_seq,
                        _dt_to_str(item.created_at),
                        _dt_to_str(item.updated_at),
                        _dt_to_str(item.completed_at),
                    ),
                )
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM items WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            total_cnt = int(total_row["cnt"]) if total_row else 0
            self._conn.execute(
                "UPDATE runs SET total_items = ? WHERE run_id = ?",
                (total_cnt, run_id),
            )
        return self.list_items(run_id)

    def list_items(
        self,
        run_id: str,
        *,
        state: ItemState | None = None,
    ) -> list[ItemRecord]:
        if state is not None:
            rows = self._conn.execute(
                "SELECT * FROM items WHERE run_id = ? AND state = ? ORDER BY rowid ASC",
                (run_id, state),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM items WHERE run_id = ? ORDER BY rowid ASC",
                (run_id,),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def create_remote_batch_intent(
        self,
        record: RemoteBatchRecord,
        member_keys: Sequence[tuple[str, str]],
        *,
        updated_at: datetime,
    ) -> None:
        ts = _dt_to_str(updated_at)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO remote_batches (
                    provider, intent_id, provider_batch_id, origin_run_id, endpoint,
                    local_state, remote_status, input_file_id, output_file_id, error_file_id,
                    total_requests, completed_requests, failed_requests, estimated_tokens,
                    lineage_tail_cuts, tail_cut_triggered, tail_cut_shadow_logged,
                    cancelling_since, remote_created_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.provider,
                    record.intent_id,
                    record.provider_batch_id,
                    record.origin_run_id,
                    record.endpoint,
                    record.local_state,
                    record.remote_status,
                    record.input_file_id,
                    record.output_file_id,
                    record.error_file_id,
                    record.total_requests,
                    record.completed_requests,
                    record.failed_requests,
                    record.estimated_tokens,
                    record.lineage_tail_cuts,
                    int(record.tail_cut_triggered),
                    int(record.tail_cut_shadow_logged),
                    _dt_to_str(record.cancelling_since),
                    record.remote_created_at,
                    _dt_to_str(record.created_at),
                    ts,
                ),
            )
            for run_id, custom_id in member_keys:
                row = self._conn.execute(
                    "SELECT request_hash FROM items WHERE run_id = ? AND custom_id = ?",
                    (run_id, custom_id),
                ).fetchone()
                req_hash = row["request_hash"] if row else ""
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO batch_memberships (
                        provider, intent_id, run_id, custom_id, request_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (record.provider, record.intent_id, run_id, custom_id, req_hash, ts),
                )
                self._conn.execute(
                    """
                    UPDATE items
                    SET state = 'dispatched_batch',
                        attempt_count = attempt_count + 1,
                        active_remote_batch_id = ?,
                        updated_at = ?
                    WHERE run_id = ? AND custom_id = ?
                    """,
                    (record.intent_id, ts, run_id, custom_id),
                )

    def add_batch_memberships(
        self,
        provider: str,
        intent_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        item_state: Literal["dispatched_batch", "adopted_inflight"],
        provider_batch_id: str | None,
        updated_at: datetime,
    ) -> None:
        ts = _dt_to_str(updated_at)
        with self._conn:
            for run_id, custom_id in keys:
                row = self._conn.execute(
                    "SELECT request_hash FROM items WHERE run_id = ? AND custom_id = ?",
                    (run_id, custom_id),
                ).fetchone()
                req_hash = row["request_hash"] if row else ""
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO batch_memberships (
                        provider, intent_id, run_id, custom_id, request_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (provider, intent_id, run_id, custom_id, req_hash, ts),
                )
                self._conn.execute(
                    """
                    UPDATE items
                    SET state = ?,
                        active_remote_batch_id = ?,
                        updated_at = ?
                    WHERE run_id = ? AND custom_id = ?
                    """,
                    (item_state, provider_batch_id or intent_id, ts, run_id, custom_id),
                )

    def list_batch_members(
        self,
        provider: str,
        intent_id: str,
    ) -> list[ItemRecord]:
        rows = self._conn.execute(
            """
            SELECT i.*
            FROM items i
            JOIN batch_memberships m
              ON m.run_id = i.run_id AND m.custom_id = i.custom_id
            WHERE m.provider = ? AND m.intent_id = ?
            ORDER BY i.rowid ASC
            """,
            (provider, intent_id),
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def update_remote_batch(self, record: RemoteBatchRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE remote_batches
                SET provider_batch_id = ?,
                    local_state = ?,
                    remote_status = ?,
                    input_file_id = ?,
                    output_file_id = ?,
                    error_file_id = ?,
                    total_requests = ?,
                    completed_requests = ?,
                    failed_requests = ?,
                    estimated_tokens = ?,
                    lineage_tail_cuts = ?,
                    tail_cut_triggered = ?,
                    tail_cut_shadow_logged = ?,
                    cancelling_since = ?,
                    remote_created_at = ?,
                    updated_at = ?
                WHERE provider = ? AND intent_id = ?
                """,
                (
                    record.provider_batch_id,
                    record.local_state,
                    record.remote_status,
                    record.input_file_id,
                    record.output_file_id,
                    record.error_file_id,
                    record.total_requests,
                    record.completed_requests,
                    record.failed_requests,
                    record.estimated_tokens,
                    record.lineage_tail_cuts,
                    int(record.tail_cut_triggered),
                    int(record.tail_cut_shadow_logged),
                    _dt_to_str(record.cancelling_since),
                    record.remote_created_at,
                    _dt_to_str(record.updated_at),
                    record.provider,
                    record.intent_id,
                ),
            )

    def list_remote_batches(
        self,
        *,
        provider: str | None = None,
        origin_run_id: str | None = None,
        local_states: Sequence[RemoteBatchLocalState] | None = None,
    ) -> list[RemoteBatchRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if origin_run_id is not None:
            clauses.append("origin_run_id = ?")
            params.append(origin_run_id)
        if local_states:
            placeholders = ", ".join("?" for _ in local_states)
            clauses.append(f"local_state IN ({placeholders})")
            params.extend(local_states)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM remote_batches {where_sql} ORDER BY created_at ASC",
            params,
        ).fetchall()
        return [self._row_to_remote_batch(r) for r in rows]

    def list_active_batches_for_run(self, run_id: str) -> list[RemoteBatchRecord]:
        rows = self._conn.execute(
            """
            SELECT DISTINCT rb.*
            FROM remote_batches rb
            LEFT JOIN batch_memberships m
              ON m.provider = rb.provider AND m.intent_id = rb.intent_id
            WHERE rb.local_state NOT IN ('reconciled', 'aborted')
              AND (rb.origin_run_id = ? OR m.run_id = ?)
            ORDER BY rb.created_at ASC
            """,
            (run_id, run_id),
        ).fetchall()
        return [self._row_to_remote_batch(r) for r in rows]

    def find_adoptable_batches(
        self,
        provider: str,
        request_hashes: Sequence[str],
        *,
        exclude_run_id: str | None = None,
    ) -> dict[str, RemoteBatchRecord]:
        if not request_hashes:
            return {}
        unique_hashes = list(dict.fromkeys(request_hashes))
        found: dict[str, RemoteBatchRecord] = {}
        chunk_size = 400
        for idx in range(0, len(unique_hashes), chunk_size):
            chunk = unique_hashes[idx : idx + chunk_size]
            placeholders = ", ".join("?" for _ in chunk)
            params: list[Any] = [provider, *chunk]
            exclude_clause = ""
            if exclude_run_id is not None:
                exclude_clause = "AND rb.origin_run_id != ?"
                params.append(exclude_run_id)
            rows = self._conn.execute(
                f"""
                SELECT m.request_hash, rb.*
                FROM batch_memberships m
                JOIN remote_batches rb
                  ON rb.provider = m.provider AND rb.intent_id = m.intent_id
                WHERE m.provider = ?
                  AND m.request_hash IN ({placeholders})
                  AND rb.provider_batch_id IS NOT NULL
                  AND rb.local_state IN ('submitted', 'in_progress', 'finalizing')
                  {exclude_clause}
                ORDER BY rb.created_at DESC
                """,
                params,
            ).fetchall()
            for row in rows:
                req_hash = row["request_hash"]
                if req_hash not in found:
                    found[req_hash] = self._row_to_remote_batch(row)
        return found

    def set_item_sync_dispatched(
        self,
        run_id: str,
        custom_id: str,
        *,
        updated_at: datetime,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE items
                SET state = 'dispatched_sync',
                    attempt_count = attempt_count + 1,
                    active_remote_batch_id = NULL,
                    updated_at = ?
                WHERE run_id = ? AND custom_id = ?
                """,
                (_dt_to_str(updated_at), run_id, custom_id),
            )

    def release_items_to_pending(
        self,
        keys: Sequence[tuple[str, str]],
        *,
        increment_tail_cut: bool = False,
        updated_at: datetime,
    ) -> None:
        if not keys:
            return
        ts = _dt_to_str(updated_at)
        inc_sql = "tail_cut_count = tail_cut_count + 1," if increment_tail_cut else ""
        with self._conn:
            for run_id, custom_id in keys:
                self._conn.execute(
                    f"""
                    UPDATE items
                    SET state = 'pending',
                        {inc_sql}
                        active_remote_batch_id = NULL,
                        updated_at = ?
                    WHERE run_id = ? AND custom_id = ?
                      AND state NOT IN ('completed', 'failed', 'cancelled', 'cached')
                    """,
                    (ts, run_id, custom_id),
                )

    def apply_item_outcome(
        self,
        run_id: str,
        custom_id: str,
        *,
        state: Literal["completed", "failed", "cancelled"],
        source: ItemSource,
        status_code: int | None = None,
        result_body: dict[str, Any] | None = None,
        error: ErrorDetail | None = None,
        usage: TokenUsage | None = None,
        provider_batch_id: str | None = None,
        completed_at: datetime,
    ) -> ItemRecord:
        ts = _dt_to_str(completed_at)
        with self._conn:
            existing = self._conn.execute(
                "SELECT result_seq FROM items WHERE run_id = ? AND custom_id = ?",
                (run_id, custom_id),
            ).fetchone()
            seq = existing["result_seq"] if existing else None
            if seq is None:
                run_row = self._conn.execute(
                    "SELECT next_result_seq FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                seq = int(run_row["next_result_seq"]) if run_row else 1
                self._conn.execute(
                    "UPDATE runs SET next_result_seq = ? WHERE run_id = ?",
                    (seq + 1, run_id),
                )

            self._conn.execute(
                """
                UPDATE items
                SET state = ?,
                    source = ?,
                    status_code = ?,
                    result_body_json = ?,
                    error_json = ?,
                    usage_json = ?,
                    active_remote_batch_id = COALESCE(?, active_remote_batch_id),
                    result_seq = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE run_id = ? AND custom_id = ?
                """,
                (
                    state,
                    source,
                    status_code,
                    json.dumps(result_body, separators=(",", ":"), ensure_ascii=False)
                    if result_body is not None
                    else None,
                    error.model_dump_json() if error is not None else None,
                    usage.model_dump_json() if usage is not None else None,
                    provider_batch_id,
                    seq,
                    ts,
                    ts,
                    run_id,
                    custom_id,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM items WHERE run_id = ? AND custom_id = ?",
                (run_id, custom_id),
            ).fetchone()
        assert row is not None
        return self._row_to_item(row)

    def collect_results(
        self,
        run_id: str,
        *,
        after_cursor: int | None = None,
        limit: int = 1000,
    ) -> CollectPage:
        cursor = after_cursor if after_cursor is not None else 0
        rows = self._conn.execute(
            """
            SELECT * FROM items
            WHERE run_id = ? AND result_seq IS NOT NULL AND result_seq > ?
            ORDER BY result_seq ASC
            LIMIT ?
            """,
            (run_id, cursor, limit + 1),
        ).fetchall()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        results: list[BatchItemResult] = []
        next_cursor = after_cursor
        for row in page_rows:
            item = self._row_to_item(row)
            status_val: Literal["completed", "failed", "cancelled"] = (
                item.state
                if item.state in ("completed", "failed", "cancelled")
                else "completed"
            )
            results.append(
                BatchItemResult(
                    custom_id=item.custom_id,
                    status=status_val,
                    status_code=item.status_code,
                    body=item.result_body,
                    error=item.error,
                    source=item.source or "batch",
                    request_hash=item.request_hash,
                    provider_batch_id=item.active_remote_batch_id,
                    usage=item.usage,
                    completed_at=item.completed_at,
                )
            )
            next_cursor = item.result_seq
        return CollectPage(
            run_id=run_id,
            items=results,
            next_cursor=next_cursor,
            has_more=has_more,
        )

    def get_progress_counts(self, run_id: str) -> ProgressCounts:
        rows = self._conn.execute(
            """
            SELECT state, COALESCE(source, '') AS source, COUNT(*) AS cnt
            FROM items
            WHERE run_id = ?
            GROUP BY state, source
            """,
            (run_id,),
        ).fetchall()

        counts = ProgressCounts()
        for row in rows:
            st = row["state"]
            src = row["source"]
            cnt = int(row["cnt"])
            counts.total += cnt
            if st in ("completed", "cached"):
                counts.completed += cnt
            elif st == "failed":
                counts.failed += cnt
            elif st == "cancelled":
                counts.cancelled += cnt
            elif st == "pending":
                counts.pending += cnt
            elif st in ("dispatched_batch", "adopted_inflight", "dispatched_sync"):
                counts.in_flight += cnt

            if src == "cache_completed":
                counts.cached_hits += cnt
            elif src == "adopted_inflight":
                if st in ("completed", "failed", "cancelled"):
                    counts.adopted_hits += cnt
            elif src == "sync_fallback" and st == "completed":
                counts.sync_completed += cnt
            elif src == "batch" and st == "completed":
                counts.batch_completed += cnt

        return counts

    def record_progress_sample(self, sample: ProgressSample) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO progress_samples (
                    provider, provider_batch_id, remote_status,
                    total_requests, completed_requests, failed_requests, sampled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sample.provider,
                    sample.provider_batch_id,
                    sample.remote_status,
                    sample.total_requests,
                    sample.completed_requests,
                    sample.failed_requests,
                    _dt_to_str(sample.sampled_at),
                ),
            )

    def list_progress_samples(
        self,
        provider: str,
        provider_batch_id: str,
    ) -> list[ProgressSample]:
        rows = self._conn.execute(
            """
            SELECT * FROM progress_samples
            WHERE provider = ? AND provider_batch_id = ?
            ORDER BY sampled_at ASC, sample_id ASC
            """,
            (provider, provider_batch_id),
        ).fetchall()
        return [
            ProgressSample(
                sample_id=row["sample_id"],
                provider=row["provider"],
                provider_batch_id=row["provider_batch_id"],
                remote_status=row["remote_status"],
                total_requests=row["total_requests"],
                completed_requests=row["completed_requests"],
                failed_requests=row["failed_requests"],
                sampled_at=_str_to_dt(row["sampled_at"]) or datetime.now(UTC),
            )
            for row in rows
        ]

    def get_cached_results(
        self,
        provider: str,
        request_hashes: Sequence[str],
    ) -> dict[str, CachedResultRecord]:
        if not request_hashes:
            return {}
        unique = list(dict.fromkeys(request_hashes))
        found: dict[str, CachedResultRecord] = {}
        chunk_size = 400
        for idx in range(0, len(unique), chunk_size):
            chunk = unique[idx : idx + chunk_size]
            placeholders = ", ".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""
                SELECT * FROM result_cache
                WHERE provider = ? AND request_hash IN ({placeholders})
                """,
                [provider, *chunk],
            ).fetchall()
            for row in rows:
                usage_raw = row["usage_json"]
                found[row["request_hash"]] = CachedResultRecord(
                    provider=row["provider"],
                    request_hash=row["request_hash"],
                    status_code=row["status_code"],
                    body=json.loads(row["body_json"]),
                    usage=TokenUsage.model_validate_json(usage_raw) if usage_raw else None,
                    source_batch_id=row["source_batch_id"],
                    created_at=_str_to_dt(row["created_at"]) or datetime.now(UTC),
                )
        return found

    def put_cached_results(self, records: Sequence[CachedResultRecord]) -> None:
        if not records:
            return
        with self._conn:
            for rec in records:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO result_cache (
                        provider, request_hash, status_code, body_json,
                        usage_json, source_batch_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.provider,
                        rec.request_hash,
                        rec.status_code,
                        json.dumps(rec.body, separators=(",", ":"), ensure_ascii=False),
                        rec.usage.model_dump_json() if rec.usage is not None else None,
                        rec.source_batch_id,
                        _dt_to_str(rec.created_at),
                    ),
                )

    def append_event(self, event: EngineEvent) -> EngineEvent:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO engine_events (
                    run_id, event_type, message, provider_batch_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.run_id,
                    event.event_type,
                    event.message,
                    event.provider_batch_id,
                    json.dumps(event.details, separators=(",", ":"), ensure_ascii=False),
                    _dt_to_str(event.created_at),
                ),
            )
            event_id = cur.lastrowid
        return event.model_copy(update={"event_id": event_id})

    def list_events(
        self,
        run_id: str,
        *,
        after_event_id: int | None = None,
        limit: int = 200,
    ) -> list[EngineEvent]:
        cursor = after_event_id if after_event_id is not None else 0
        rows = self._conn.execute(
            """
            SELECT * FROM engine_events
            WHERE run_id = ? AND event_id > ?
            ORDER BY event_id ASC
            LIMIT ?
            """,
            (run_id, cursor, limit),
        ).fetchall()
        return [
            EngineEvent(
                event_id=row["event_id"],
                run_id=row["run_id"],
                event_type=row["event_type"],
                message=row["message"],
                provider_batch_id=row["provider_batch_id"],
                details=json.loads(row["details_json"]),
                created_at=_str_to_dt(row["created_at"]) or datetime.now(UTC),
            )
            for row in rows
        ]
