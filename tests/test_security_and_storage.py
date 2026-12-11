"""Security boundary, workspace, SQLite WAL, and environment tests."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from rfml_mcp.core.environment import (
    environment_benchmark,
    environment_determinism,
    environment_resources,
    environment_validate,
    resolve_device,
)
from rfml_mcp.storage import (
    Database,
    WorkspaceSecurityError,
    atomic_write_json,
    register_file_artifact,
    safe_path,
    validate_npz_limits,
    verify_artifact,
)


def test_workspace_traversal_and_symlink_blocked(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(WorkspaceSecurityError):
        safe_path("../secret.txt", ws)
    with pytest.raises(WorkspaceSecurityError):
        safe_path(str(outside), ws)

    link = ws / "escape_link.txt"
    link.symlink_to(outside)
    with pytest.raises(WorkspaceSecurityError):
        safe_path("escape_link.txt", ws)


def test_npz_zip_bomb_and_object_guard(tmp_path: Path) -> None:
    p = tmp_path / "big.npz"
    arr = np.zeros((1000, 2, 128), dtype=np.float32)
    np.savez_compressed(p, iq=arr)
    with zipfile.ZipFile(p) as zf:
        total_u = sum(i.file_size for i in zf.infolist())
    with pytest.raises(ValueError, match="exceeds limit"):
        validate_npz_limits(p, max_uncompressed_bytes=max(100, total_u - 10))


def test_sqlite_artifact_sha256_integrity(tmp_path: Path) -> None:
    db = Database(tmp_path)
    art_file = tmp_path / "artifacts" / "sample.json"
    atomic_write_json(art_file, {"hello": "world"})
    ref = register_file_artifact(
        db, owner_type="test", owner_id="t1", artifact_type="json", file_path=art_file
    )
    verified_path, _ = verify_artifact(db, ref["artifact_id"])
    assert verified_path == art_file.resolve()

    # Tamper with artifact and verify integrity check fails
    art_file.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_artifact(db, ref["artifact_id"])


def test_environment_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RFML_WORKSPACE", str(tmp_path))
    ev = environment_validate()
    assert ev["workspace"] == str(tmp_path.resolve())
    assert "torch" in ev["packages"]

    res = environment_resources()
    assert res["ram_total_mb"] > 0
    assert res["disk_free_gb"] >= 0

    bench = environment_benchmark(device="cpu", repetitions=3, batch_size=8, window_length=64)
    assert bench["p50_ms"] > 0

    det = environment_determinism(seed=123, device="cpu")
    assert det["deterministic_exact"] is True

    if not ev["cuda"]:
        with pytest.raises(ValueError, match="CUDA is not available"):
            resolve_device("cuda")
