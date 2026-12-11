"""SQLite WAL state store for captures, datasets, models, runs, evaluations, studies, and artifacts."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .workspace import get_workspace, utc_now_iso

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS captures (
    capture_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    source TEXT NOT NULL,
    format TEXT NOT NULL,
    data_path TEXT NOT NULL,
    metadata_path TEXT,
    sha256 TEXT NOT NULL,
    dtype TEXT NOT NULL,
    sample_rate_hz REAL,
    center_frequency_hz REAL,
    sample_count INTEGER NOT NULL,
    modulation TEXT,
    snr_db REAL,
    snr_source TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    parent_dataset_id TEXT,
    name TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    split_hash TEXT NOT NULL,
    data_path TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    num_classes INTEGER NOT NULL,
    window_length INTEGER NOT NULL,
    representation TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    parent_model_id TEXT,
    name TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    num_classes INTEGER NOT NULL,
    parameters INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_configs (
    experiment_config_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id),
    FOREIGN KEY (model_id) REFERENCES models(model_id)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    experiment_config_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    parent_run_id TEXT,
    parent_checkpoint_id TEXT,
    idempotency_key TEXT UNIQUE,
    status TEXT NOT NULL,
    pid INTEGER,
    current_epoch INTEGER NOT NULL DEFAULT 0,
    total_epochs INTEGER NOT NULL,
    best_val_loss REAL,
    best_val_macro_f1 REAL,
    best_checkpoint_id TEXT,
    latest_checkpoint_id TEXT,
    eta_seconds REAL,
    error_message TEXT,
    run_dir TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    heartbeat_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (experiment_config_id) REFERENCES experiment_configs(experiment_config_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id),
    FOREIGN KEY (model_id) REFERENCES models(model_id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    split TEXT NOT NULL,
    split_hash TEXT NOT NULL,
    accuracy REAL NOT NULL,
    balanced_accuracy REAL NOT NULL,
    macro_f1 REAL NOT NULL,
    results_path TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS studies (
    study_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_experiment_config_id TEXT NOT NULL,
    status TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    best_trial_json TEXT,
    study_dir TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    owner_type TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    schema_version TEXT NOT NULL DEFAULT '1.0',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    status TEXT NOT NULL,
    pid INTEGER,
    heartbeat_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class Database:
    """Thread/process-safe SQLite WAL registry scoped to a workspace."""

    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = (workspace_root or get_workspace()).resolve()
        self.db_path = self.workspace_root / "rfml_registry.sqlite3"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.transaction() as conn:
            conn.execute(sql, params)

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.read() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.read() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def register_artifact(
        self,
        *,
        artifact_id: str,
        owner_type: str,
        owner_id: str,
        artifact_type: str,
        relative_path: str,
        sha256: str,
        size_bytes: int,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        self.execute(
            """
            INSERT INTO artifacts (
                artifact_id, owner_type, owner_id, artifact_type,
                relative_path, sha256, size_bytes, schema_version, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, '1.0', ?, ?)
            """,
            (
                artifact_id,
                owner_type,
                owner_id,
                artifact_type,
                relative_path,
                sha256,
                size_bytes,
                meta_json,
                created_at,
            ),
        )
        return {
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "relative_path": relative_path,
            "sha256": sha256,
        }
