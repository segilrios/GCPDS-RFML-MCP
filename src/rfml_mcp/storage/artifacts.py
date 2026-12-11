"""Artifact registration and integrity verification helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .database import Database
from .workspace import new_id, relative_to_workspace, safe_path, sha256_file


def register_file_artifact(
    db: Database,
    *,
    owner_type: str,
    owner_id: str,
    artifact_type: str,
    file_path: Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register a workspace file artifact with its SHA-256 digest."""
    rel = relative_to_workspace(file_path, db.workspace_root)
    digest = sha256_file(file_path)
    size = file_path.stat().st_size
    return db.register_artifact(
        artifact_id=new_id("art"),
        owner_type=owner_type,
        owner_id=owner_id,
        artifact_type=artifact_type,
        relative_path=rel,
        sha256=digest,
        size_bytes=size,
        metadata=metadata,
    )


def verify_artifact(db: Database, artifact_id: str) -> tuple[Path, dict[str, Any]]:
    """Verify an artifact exists inside the workspace and matches its recorded SHA-256."""
    row = db.fetch_one("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,))
    if row is None:
        raise ValueError(f"Unknown artifact_id: {artifact_id}")
    path = safe_path(row["relative_path"], db.workspace_root, must_exist=True)
    actual_hash = sha256_file(path)
    if actual_hash != row["sha256"]:
        raise ValueError(
            f"Artifact integrity check failed for {artifact_id}: expected {row['sha256']}, got {actual_hash}"
        )
    row["metadata"] = json.loads(row.get("metadata_json") or "{}")
    return path, row
