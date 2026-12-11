"""Workspace path sandboxing, atomic writes, hashing, and resource guards."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_IMPORT_BYTES = 512 * 1024 * 1024
MAX_NPZ_UNCOMPRESSED_BYTES = 512 * 1024 * 1024


class WorkspaceSecurityError(ValueError):
    """Raised when a path escapes or violates workspace boundaries."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix: str) -> str:
    """Generate an opaque identifier with the given prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_workspace(override: str | Path | None = None) -> Path:
    """Return the resolved authorized workspace root, creating it if absent."""
    raw = str(override) if override is not None else os.environ.get("RFML_WORKSPACE", "workspace")
    root = Path(raw).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_path(
    relative_or_workspace_path: str | Path,
    workspace_root: Path | None = None,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve a relative path strictly inside the authorized workspace.

    Blocks absolute paths, `..` traversal, and symlinks pointing outside the root.
    """
    root = (workspace_root or get_workspace()).resolve()
    rel = Path(relative_or_workspace_path)
    if rel.is_absolute():
        raise WorkspaceSecurityError(f"Absolute path not allowed outside workspace API: {rel}")
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root):
        raise WorkspaceSecurityError(f"Path escapes workspace root: {rel}")
    if must_exist and not candidate.exists():
        raise FileNotFoundError(f"Path not found inside workspace: {rel}")
    return candidate


def relative_to_workspace(path: Path, workspace_root: Path | None = None) -> str:
    """Return a normalized POSIX relative path inside the workspace."""
    root = (workspace_root or get_workspace()).resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise WorkspaceSecurityError(f"Path escapes workspace root: {path}")
    return resolved.relative_to(root).as_posix()


def ensure_subdir(name: str, workspace_root: Path | None = None) -> Path:
    """Ensure a managed subdirectory exists inside the workspace."""
    root = (workspace_root or get_workspace()).resolve()
    target = safe_path(name, root)
    target.mkdir(parents=True, exist_ok=True)
    return target


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hash over a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(encoded)


def atomic_write_bytes(path: Path, content: bytes) -> Path:
    """Atomically write bytes via temporary sibling file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        return path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write formatted JSON."""
    return atomic_write_text(path, json.dumps(payload, indent=indent, sort_keys=False, default=str) + "\n")


def validate_npz_limits(path: Path, max_uncompressed_bytes: int = MAX_NPZ_UNCOMPRESSED_BYTES) -> None:
    """Inspect ZIP headers of an NPZ file to prevent zip-bomb decompression."""
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError(f"NPZ file exceeds maximum size limit ({MAX_IMPORT_BYTES} bytes)")
    with zipfile.ZipFile(path) as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_uncompressed_bytes:
            raise ValueError(
                f"Uncompressed NPZ size ({total_uncompressed} bytes) exceeds limit ({max_uncompressed_bytes})"
            )
