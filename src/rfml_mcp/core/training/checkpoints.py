"""Atomic, SHA-256 verified checkpoint and pure-weight persistence."""
from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from rfml_mcp.storage import (
    Database,
    new_id,
    relative_to_workspace,
    safe_path,
    sha256_file,
    utc_now_iso,
)


def _capture_rng_states(dataloader_gen: torch.Generator | None = None) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_gen": dataloader_gen.get_state() if dataloader_gen is not None else None,
    }


def restore_rng_states(
    rng_states: dict[str, Any],
    dataloader_gen: torch.Generator | None = None,
) -> None:
    """Restore Python, NumPy, PyTorch, CUDA, and DataLoader RNG states."""
    if rng_states.get("python") is not None:
        random.setstate(rng_states["python"])
    if rng_states.get("numpy") is not None:
        np.random.set_state(rng_states["numpy"])
    if rng_states.get("torch_cpu") is not None:
        torch.set_rng_state(rng_states["torch_cpu"])
    if torch.cuda.is_available() and rng_states.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(rng_states["torch_cuda"])
    if dataloader_gen is not None and rng_states.get("dataloader_gen") is not None:
        dataloader_gen.set_state(rng_states["dataloader_gen"])


def _atomic_torch_save(payload: Any, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_checkpoint(
    db: Database,
    *,
    run_id: str,
    run_dir: Path,
    tag: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    best_val_loss: float | None,
    best_val_macro_f1: float | None,
    history: list[dict[str, Any]],
    config_hash: str,
    dataset_hash: str,
    model_id: str,
    dataloader_gen: torch.Generator | None = None,
) -> str:
    """Atomically write a full training checkpoint and register its SHA-256 in SQLite."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}.pt"

    payload = {
        "format_version": "1.0",
        "run_id": run_id,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_loss": best_val_loss,
        "best_val_macro_f1": best_val_macro_f1,
        "history": history,
        "rng_states": _capture_rng_states(dataloader_gen),
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "model_id": model_id,
        "saved_at": utc_now_iso(),
    }
    _atomic_torch_save(payload, ckpt_path)
    art_id = new_id("ckpt")
    rel = relative_to_workspace(ckpt_path, db.workspace_root)
    db.register_artifact(
        artifact_id=art_id,
        owner_type="run",
        owner_id=run_id,
        artifact_type=f"checkpoint_{tag}",
        relative_path=rel,
        sha256=sha256_file(ckpt_path),
        size_bytes=ckpt_path.stat().st_size,
        metadata={"epoch": int(epoch), "tag": tag},
    )
    return art_id


def save_weights_only(
    db: Database,
    *,
    run_id: str,
    run_dir: Path,
    model: nn.Module,
    filename: str = "best_weights.pt",
) -> str:
    """Save pure tensor state_dict (loadable with weights_only=True) and register SHA-256."""
    weights_path = run_dir / filename
    _atomic_torch_save(model.state_dict(), weights_path)
    art_id = new_id("art")
    rel = relative_to_workspace(weights_path, db.workspace_root)
    db.register_artifact(
        artifact_id=art_id,
        owner_type="run",
        owner_id=run_id,
        artifact_type="model_weights",
        relative_path=rel,
        sha256=sha256_file(weights_path),
        size_bytes=weights_path.stat().st_size,
        metadata={"filename": filename},
    )
    return art_id


def load_verified_checkpoint(
    db: Database,
    checkpoint_id: str,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a server-created checkpoint only after verifying workspace boundary and SHA-256."""
    row = db.fetch_one("SELECT * FROM artifacts WHERE artifact_id = ?", (checkpoint_id,))
    if row is None:
        raise ValueError(f"Unknown checkpoint_id: {checkpoint_id}")
    if not str(row["artifact_type"]).startswith("checkpoint_"):
        raise ValueError(f"Artifact {checkpoint_id} is not a training checkpoint")
    path = safe_path(row["relative_path"], db.workspace_root, must_exist=True)
    actual_hash = sha256_file(path)
    if actual_hash != row["sha256"]:
        raise ValueError(
            f"Checkpoint integrity mismatch for {checkpoint_id}: expected {row['sha256']}, got {actual_hash}"
        )
    # Server-signed SHA-256 verified internal checkpoint (contains RNG tuples + state_dicts)
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != "1.0":
        raise ValueError("Invalid checkpoint payload format")
    return payload


def load_verified_weights(
    db: Database,
    run_id: str,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load pure model weights for a run with SHA-256 verification and weights_only=True."""
    row = db.fetch_one(
        """
        SELECT * FROM artifacts
        WHERE owner_type = 'run' AND owner_id = ? AND artifact_type = 'model_weights'
        ORDER BY rowid DESC LIMIT 1
        """,
        (run_id,),
    )
    if row is None:
        raise ValueError(f"No verified model_weights artifact found for run '{run_id}'")
    path = safe_path(row["relative_path"], db.workspace_root, must_exist=True)
    actual_hash = sha256_file(path)
    if actual_hash != row["sha256"]:
        raise ValueError(f"Weights SHA-256 mismatch for run '{run_id}'")
    return torch.load(path, map_location=map_location, weights_only=True)
