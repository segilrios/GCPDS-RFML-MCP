"""Decoupled GNU Radio file-exchange adapter and external MCP contract validator."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from rfml_mcp.core.signals.validation import signal_import
from rfml_mcp.schemas import CaptureManifest
from rfml_mcp.storage import get_workspace, relative_to_workspace, safe_path


def check_gnuradio_runtime() -> dict[str, Any]:
    """Check whether GNU Radio system bindings are available without coupling to .venv."""
    py3 = shutil.which("python3") or "/usr/bin/python3"
    try:
        proc = subprocess.run(
            [py3, "-c", "from gnuradio import gr; print(gr.version())"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return {"available": True, "python": py3, "version": proc.stdout.strip()}
        return {
            "available": False,
            "python": py3,
            "reason": proc.stderr.strip() or f"exit code {proc.returncode}",
        }
    except Exception as exc:
        return {"available": False, "python": py3, "reason": str(exc)}


def discover_shared_captures(
    subdir: str = "captures",
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Discover SigMF and sidecar-manifest IQ captures inside the shared workspace."""
    ws = (workspace_root or get_workspace()).resolve()
    target = safe_path(subdir, ws)
    if not target.exists():
        return {"workspace": str(ws), "subdir": subdir, "sigmf": [], "manifests": [], "raw_files": []}

    sigmf_files = sorted(
        relative_to_workspace(p, ws) for p in target.rglob("*.sigmf-meta") if p.is_file()
    )
    manifests = sorted(
        relative_to_workspace(p, ws) for p in target.rglob("*.manifest.json") if p.is_file()
    )
    raw_files = sorted(
        relative_to_workspace(p, ws)
        for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in {".bin", ".iq", ".cfile", ".raw", ".fc32", ".sc16"}
    )
    return {
        "workspace": str(ws),
        "subdir": subdir,
        "sigmf": sigmf_files,
        "manifests": manifests,
        "raw_files": raw_files,
    }


def import_gnuradio_bundle(
    subdir: str = "captures",
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Import all valid SigMF captures and manifested raw GNU Radio file sinks under subdir."""
    ws = (workspace_root or get_workspace()).resolve()
    discovered = discover_shared_captures(subdir, workspace_root=ws)
    imported: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for meta_rel in discovered["sigmf"]:
        try:
            res = signal_import(meta_rel, fmt="sigmf", workspace_root=ws)
            imported.append(res)
        except Exception as exc:
            skipped.append({"path": meta_rel, "reason": str(exc)})

    for man_rel in discovered["manifests"]:
        try:
            man_path = safe_path(man_rel, ws, must_exist=True)
            manifest = CaptureManifest.model_validate(json.loads(man_path.read_text(encoding="utf-8")))
            if not manifest.data_path:
                skipped.append({"path": man_rel, "reason": "manifest missing data_path"})
                continue
            res = signal_import(manifest.data_path, manifest=manifest, workspace_root=ws)
            imported.append(res)
        except Exception as exc:
            skipped.append({"path": man_rel, "reason": str(exc)})

    return {
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "imported": imported,
        "skipped": skipped,
    }


def inspect_external_mcp_tools(tools_list_payload: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect real tools reported by an external GNU Radio MCP server without assuming APIs."""
    names = [str(t.get("name", "")) for t in tools_list_payload if isinstance(t, dict)]
    return {
        "discovered_tools": names,
        "supports_sigmf_or_file_sink": any(
            kw in name.lower() for name in names for kw in ("sigmf", "file", "flowgraph", "capture", "run")
        ),
        "note": "Only tools explicitly present in tools/list may be invoked; never assume unverified tool names.",
    }
