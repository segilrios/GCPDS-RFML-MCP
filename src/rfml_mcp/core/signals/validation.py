"""Signal import, listing, inspection, validation, statistics, and plotting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

from rfml_mcp.schemas import CaptureManifest
from rfml_mcp.storage import (
    Database,
    ensure_subdir,
    get_workspace,
    new_id,
    register_file_artifact,
    relative_to_workspace,
    safe_path,
    sha256_file,
    utc_now_iso,
)

from .dsp import compute_signal_statistics, to_stft
from .loaders import LoadedSignal, load_signal_file


def _resolve_manifest(
    manifest: dict[str, Any] | CaptureManifest | None,
    manifest_path: str | None,
    ws_root: Path,
) -> CaptureManifest | None:
    if manifest is not None and manifest_path is not None:
        raise ValueError("Provide either manifest or manifest_path, not both")
    if isinstance(manifest, CaptureManifest):
        return manifest
    if isinstance(manifest, dict):
        return CaptureManifest.model_validate(manifest)
    if manifest_path is not None:
        mp = safe_path(manifest_path, ws_root, must_exist=True)
        return CaptureManifest.model_validate(json.loads(mp.read_text(encoding="utf-8")))
    return None


def signal_import(
    relative_path: str,
    *,
    fmt: str | None = None,
    manifest: dict[str, Any] | CaptureManifest | None = None,
    manifest_path: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Import and register a signal capture inside RFML_WORKSPACE in SQLite."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    parsed_manifest = _resolve_manifest(manifest, manifest_path, ws)
    loaded = load_signal_file(relative_path, fmt=fmt, manifest=parsed_manifest, workspace_root=ws)

    data_path = loaded.data_path or safe_path(relative_path, ws, must_exist=True)
    rel_data = relative_to_workspace(data_path, ws)
    rel_meta = relative_to_workspace(loaded.metadata_path, ws) if loaded.metadata_path else None
    file_hash = sha256_file(data_path)
    stats = compute_signal_statistics(loaded.iq, loaded.sample_rate_hz)

    cap_id = new_id("cap")
    sample_count = int(stats["num_samples"])
    manifest_dump = (
        parsed_manifest.model_dump()
        if parsed_manifest
        else {
            "session_id": loaded.session_id,
            "source": loaded.source,
            "sample_rate_hz": loaded.sample_rate_hz,
            "center_frequency_hz": loaded.center_frequency_hz,
            "modulation": loaded.modulation,
            "snr_db": loaded.snr_db,
            "snr_source": loaded.snr_source,
            "dtype": loaded.dtype_str,
            "is_windowed": loaded.is_windowed,
        }
    )
    manifest_dump["is_windowed"] = loaded.is_windowed
    manifest_dump["iq_shape"] = list(loaded.iq.shape)
    manifest_dump["annotations"] = loaded.annotations

    db.execute(
        """
        INSERT INTO captures (
            capture_id, session_id, source, format, data_path, metadata_path,
            sha256, dtype, sample_rate_hz, center_frequency_hz, sample_count,
            modulation, snr_db, snr_source, manifest_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            cap_id,
            loaded.session_id,
            loaded.source,
            fmt or data_path.suffix.lstrip("."),
            rel_data,
            rel_meta,
            file_hash,
            loaded.dtype_str,
            loaded.sample_rate_hz,
            loaded.center_frequency_hz,
            sample_count,
            loaded.modulation,
            loaded.snr_db,
            loaded.snr_source,
            json.dumps(manifest_dump, default=str),
            utc_now_iso(),
        ),
    )

    return {
        "capture_id": cap_id,
        "session_id": loaded.session_id,
        "source": loaded.source,
        "data_path": rel_data,
        "metadata_path": rel_meta,
        "sha256": file_hash,
        "dtype": loaded.dtype_str,
        "is_windowed": loaded.is_windowed,
        "shape": list(loaded.iq.shape),
        "sample_count": sample_count,
        "sample_rate_hz": loaded.sample_rate_hz,
        "center_frequency_hz": loaded.center_frequency_hz,
        "modulation": loaded.modulation,
        "snr_db": loaded.snr_db,
        "snr_source": loaded.snr_source,
        "power_mean": stats["power_mean"],
        "warnings": loaded.warnings,
    }


def _load_capture_row(capture_id: str, ws: Path) -> tuple[dict[str, Any], LoadedSignal]:
    db = Database(ws)
    row = db.fetch_one("SELECT * FROM captures WHERE capture_id = ?", (capture_id,))
    if row is None:
        raise ValueError(f"Unknown capture_id: {capture_id}")
    meta = json.loads(row["manifest_json"])
    manifest = CaptureManifest(
        session_id=row["session_id"],
        source=row["source"],
        dtype=row["dtype"] if row["dtype"] in ("cf32_le", "cf32_be", "ci16_le", "ci16_be", "ci8", "cf64_le", "float32_iq") else None,
        sample_rate_hz=row["sample_rate_hz"],
        center_frequency_hz=row["center_frequency_hz"],
        modulation=row["modulation"],
        snr_db=row["snr_db"],
        snr_source=row["snr_source"],
        dataset_key=meta.get("dataset_key"),
        i_column=meta.get("i_column"),
        q_column=meta.get("q_column"),
    )
    fmt = "sigmf" if row["data_path"].endswith(".sigmf-data") else None
    loaded = load_signal_file(row["data_path"], fmt=fmt, manifest=manifest, workspace_root=ws)
    return row, loaded


def signal_list(
    *,
    modulation: str | None = None,
    session_id: str | None = None,
    source: str | None = None,
    limit: int = 50,
    offset: int = 0,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """List registered captures with optional filters and pagination."""
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    clauses, params = [], []
    if modulation is not None:
        clauses.append("modulation = ?")
        params.append(modulation)
    if session_id is not None:
        clauses.append("session_id = ?")
        params.append(session_id)
    if source is not None:
        clauses.append("source = ?")
        params.append(source)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    total_row = db.fetch_one(f"SELECT COUNT(*) AS cnt FROM captures {where}", tuple(params))
    rows = db.fetch_all(
        f"""
        SELECT capture_id, session_id, source, format, data_path, sha256, dtype,
               sample_rate_hz, sample_count, modulation, snr_db, snr_source, created_at
        FROM captures {where}
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
        """,
        tuple(params + [limit, offset]),
    )
    return {
        "total": int(total_row["cnt"]) if total_row else 0,
        "limit": limit,
        "offset": offset,
        "captures": rows,
    }


def signal_inspect(
    *,
    relative_path: str | None = None,
    capture_id: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Inspect a registered capture by capture_id or a local file by relative_path."""
    ws = (workspace_root or get_workspace()).resolve()
    if capture_id is not None:
        row, loaded = _load_capture_row(capture_id, ws)
        stats = compute_signal_statistics(loaded.iq, loaded.sample_rate_hz)
        return {
            "capture_id": capture_id,
            "path": row["data_path"],
            "session_id": row["session_id"],
            "shape": list(loaded.iq.shape),
            "dtype": row["dtype"],
            "is_windowed": loaded.is_windowed,
            "sample_rate_hz": row["sample_rate_hz"],
            "modulation": row["modulation"],
            "snr_db": row["snr_db"],
            "snr_source": row["snr_source"],
            "power_mean": stats["power_mean"],
            "classes": None if loaded.labels is None else np.unique(loaded.labels).tolist(),
            "warnings": loaded.warnings,
        }
    if relative_path is not None:
        loaded = load_signal_file(relative_path, workspace_root=ws)
        stats = compute_signal_statistics(loaded.iq, loaded.sample_rate_hz)
        return {
            "path": relative_path,
            "shape": list(loaded.iq.shape),
            "dtype": str(loaded.iq.dtype),
            "is_windowed": loaded.is_windowed,
            "sample_rate_hz": loaded.sample_rate_hz,
            "modulation": loaded.modulation,
            "snr_db": loaded.snr_db,
            "power_mean": stats["power_mean"],
            "classes": None if loaded.labels is None else np.unique(loaded.labels).tolist(),
            "warning": "Inspection only; no verification of session split or physical labels.",
        }
    raise ValueError("Provide either capture_id or relative_path")


def signal_statistics(
    capture_id: str,
    *,
    sample_start: int = 0,
    sample_limit: int | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Compute detailed physical RF statistics for a registered capture or sample slice."""
    ws = (workspace_root or get_workspace()).resolve()
    _, loaded = _load_capture_row(capture_id, ws)
    iq = loaded.iq
    if not loaded.is_windowed:
        end = None if sample_limit is None else sample_start + sample_limit
        iq = iq[:, sample_start:end]
        if iq.shape[1] == 0:
            raise ValueError("Selected sample range is empty")
    elif sample_limit is not None:
        iq = iq[sample_start : sample_start + sample_limit]
        if iq.shape[0] == 0:
            raise ValueError("Selected window range is empty")
    stats = compute_signal_statistics(iq, loaded.sample_rate_hz)
    stats["capture_id"] = capture_id
    stats["sample_rate_hz"] = loaded.sample_rate_hz
    return stats


def signal_validate(capture_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Validate capture file integrity (SHA-256), finiteness, labels, and metadata completeness."""
    ws = (workspace_root or get_workspace()).resolve()
    row, loaded = _load_capture_row(capture_id, ws)
    data_path = safe_path(row["data_path"], ws, must_exist=True)
    actual_hash = sha256_file(data_path)
    errors: list[str] = []
    warnings = list(loaded.warnings)

    if actual_hash != row["sha256"]:
        errors.append(f"SHA-256 mismatch: expected {row['sha256']}, got {actual_hash}")
    stats = compute_signal_statistics(loaded.iq, loaded.sample_rate_hz)
    if not stats["finite"]:
        errors.append("Capture contains non-finite values")
    if stats["power_mean"] <= 0.0:
        warnings.append("Capture has zero mean power (silence)")
    if stats["clipping_ratio_at_1"] > 0.01:
        warnings.append(f"High clipping ratio detected ({stats['clipping_ratio_at_1']:.4f})")
    if row["sample_rate_hz"] is None:
        warnings.append("Missing sample_rate_hz")
    if row["modulation"] is None and loaded.labels is None:
        warnings.append("Missing modulation/labels; cannot use for supervised training directly")

    return {
        "capture_id": capture_id,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "sha256_verified": actual_hash == row["sha256"],
        "power_mean": stats["power_mean"],
        "sample_count": stats["num_samples"],
    }


def signal_plot(
    capture_id: str,
    *,
    plot_type: str = "all",
    sample_limit: int = 4096,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Generate PNG visualization artifacts (time_iq, constellation, psd, spectrogram) for a capture."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    row, loaded = _load_capture_row(capture_id, ws)
    if loaded.is_windowed:
        iq_2ch = loaded.iq.transpose(1, 0, 2).reshape(2, -1)[:, :sample_limit]
    else:
        iq_2ch = loaded.iq[:, :sample_limit]
    i_vals, q_vals = iq_2ch[0], iq_2ch[1]
    fs = float(row["sample_rate_hz"] or 1.0)

    plots_dir = ensure_subdir(f"plots/signals/{capture_id}", ws)
    requested = (
        ["time_iq", "constellation", "psd", "spectrogram"] if plot_type == "all" else [plot_type]
    )
    artifact_refs: list[dict[str, Any]] = []

    for pt in requested:
        fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
        if pt == "time_iq":
            n = min(len(i_vals), 512)
            ax.plot(i_vals[:n], label="I", linewidth=1.0)
            ax.plot(q_vals[:n], label="Q", linewidth=1.0, alpha=0.85)
            ax.set_title(f"Time-Domain IQ ({capture_id})")
            ax.set_xlabel("Sample")
            ax.set_ylabel("Amplitude")
            ax.legend()
            ax.grid(True, alpha=0.3)
        elif pt == "constellation":
            ax.scatter(i_vals[:2000], q_vals[:2000], s=6, alpha=0.5)
            ax.set_title(f"IQ Constellation ({row['modulation'] or 'unknown'})")
            ax.set_xlabel("I")
            ax.set_ylabel("Q")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.3)
        elif pt == "psd":
            z = i_vals + 1j * q_vals
            nperseg = min(512, len(z))
            freqs, pxx = sp_signal.welch(z, fs=fs, nperseg=nperseg, return_onesided=False)
            freqs = np.fft.fftshift(freqs)
            pxx = np.fft.fftshift(pxx)
            ax.plot(freqs, 10.0 * np.log10(np.maximum(pxx, 1e-18)))
            ax.set_title(f"Power Spectral Density ({capture_id})")
            ax.set_xlabel("Frequency (Hz)" if row["sample_rate_hz"] else "Normalized Frequency")
            ax.set_ylabel("PSD (dB)")
            ax.grid(True, alpha=0.3)
        elif pt == "spectrogram":
            n_fft = min(64, max(16, iq_2ch.shape[1] // 4))
            spec, _ = to_stft(iq_2ch[None, :, :]) if iq_2ch.shape[1] >= 64 else (None, None)
            if spec is not None:
                ax.imshow(spec[0, 0], aspect="auto", origin="lower", cmap="viridis")
                ax.set_title(f"Log-Power Spectrogram ({capture_id})")
                ax.set_xlabel("Frame")
                ax.set_ylabel("Frequency Bin")
            else:
                ax.text(0.5, 0.5, f"Insufficient samples ({iq_2ch.shape[1]}) for STFT n_fft={n_fft}", ha="center")
        else:
            plt.close(fig)
            raise ValueError(f"Unsupported plot_type '{pt}'")

        out_path = plots_dir / f"{pt}.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        ref = register_file_artifact(
            db,
            owner_type="capture",
            owner_id=capture_id,
            artifact_type=f"signal_plot_{pt}",
            file_path=out_path,
        )
        artifact_refs.append(ref)

    return {
        "capture_id": capture_id,
        "plots_generated": len(artifact_refs),
        "artifact_refs": artifact_refs,
    }
