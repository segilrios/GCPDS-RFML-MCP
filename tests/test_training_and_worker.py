"""Training engine, overfit check, subprocess worker, stop, deterministic resume, and ablation tests."""
from __future__ import annotations

import time
from pathlib import Path

from rfml_mcp.core.datasets import dataset_create
from rfml_mcp.core.models import model_create
from rfml_mcp.core.signals import generate_synthetic_dataset_captures
from rfml_mcp.core.training import (
    training_ablation,
    training_configure,
    training_overfit_check,
    training_report,
    training_resume,
    training_run,
    training_status,
    training_stop,
)


def _setup_small_experiment(ws: Path, epochs: int = 4) -> tuple[str, str, str]:
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK"],
        snr_levels_db=[12.0],
        sessions_per_group=3,
        samples_per_session=1024,
        base_seed=77,
        workspace_root=ws,
    )
    ds = dataset_create(
        {"name": "train_ds", "capture_ids": gen["capture_ids"], "window_length": 128, "hop": 128, "seed": 42},
        workspace_root=ws,
    )
    mdl = model_create(template="CompactCNN1D", template_params={"num_classes": 2}, workspace_root=ws)
    exp = training_configure(
        ds["dataset_id"],
        mdl["model_id"],
        training_config={
            "epochs": epochs,
            "batch_size": 16,
            "seed": 42,
            "optimizer": {"type": "AdamW", "lr": 0.003},
            "scheduler": {"type": "none"},
            "early_stopping": {"enabled": False},
        },
        workspace_root=ws,
    )
    return ds["dataset_id"], mdl["model_id"], exp["experiment_config_id"]


def test_overfit_check_and_deterministic_resume_parity(tmp_path: Path) -> None:
    _, _, exp_id = _setup_small_experiment(tmp_path, epochs=4)

    ov = training_overfit_check(exp_id, steps=25, batch_size=16, workspace_root=tmp_path)
    assert ov["gradients_finite"] is True
    assert ov["loss_decreased"] is True

    # Continuous 4-epoch run
    full_run = training_run(
        exp_id, idempotency_key="cont_4ep", wait=True, workspace_root=tmp_path
    )
    assert full_run["status"] == "COMPLETED"
    assert full_run["current_epoch"] == 4
    # Idempotency returns same run
    dup_run = training_run(exp_id, idempotency_key="cont_4ep", wait=True, workspace_root=tmp_path)
    assert dup_run["run_id"] == full_run["run_id"]

    # 2-epoch run then deterministic resume for +2 epochs on CPU
    ds_id = full_run["dataset_id"]
    mdl_id = full_run["model_id"]
    exp2 = training_configure(
        ds_id,
        mdl_id,
        training_config={
            "epochs": 2,
            "batch_size": 16,
            "seed": 42,
            "optimizer": {"type": "AdamW", "lr": 0.003},
            "scheduler": {"type": "none"},
            "early_stopping": {"enabled": False},
        },
        workspace_root=tmp_path,
    )
    part1 = training_run(exp2["experiment_config_id"], wait=True, workspace_root=tmp_path)
    assert part1["status"] == "COMPLETED" and part1["current_epoch"] == 2

    part2 = training_resume(
        part1["run_id"],
        allowed_overrides={"additional_epochs": 2},
        wait=True,
        workspace_root=tmp_path,
    )
    assert part2["status"] == "COMPLETED"
    assert part2["parent_run_id"] == part1["run_id"]
    assert part2["current_epoch"] == 4

    rep_full = training_report(full_run["run_id"], workspace_root=tmp_path)
    rep_resumed = training_report(part2["run_id"], workspace_root=tmp_path)
    for ep_idx in range(4):
        assert abs(rep_full["history"][ep_idx]["val_loss"] - rep_resumed["history"][ep_idx]["val_loss"]) < 1e-5
        assert abs(rep_full["history"][ep_idx]["train_loss"] - rep_resumed["history"][ep_idx]["train_loss"]) < 1e-5


def test_async_worker_and_cooperative_stop(tmp_path: Path) -> None:
    _, _, exp_id = _setup_small_experiment(tmp_path, epochs=20)
    started = training_run(exp_id, wait=False, workspace_root=tmp_path)
    rid = started["run_id"]
    training_stop(rid, force=False, workspace_root=tmp_path)
    for _ in range(100):
        st = training_status(rid, workspace_root=tmp_path)
        if st["status"] in ("CANCELLED", "COMPLETED", "FAILED"):
            break
        time.sleep(0.05)
    assert st["status"] in ("CANCELLED", "COMPLETED")


def test_ablation_single_factor(tmp_path: Path) -> None:
    _, _, exp_id = _setup_small_experiment(tmp_path, epochs=2)
    abl = training_ablation(
        {"experiment_config_id": exp_id, "factor": "optimizer.lr", "values": [0.001, 0.003], "wait": True},
        workspace_root=tmp_path,
    )
    assert len(abl["runs"]) == 2
    assert all(r["status"] == "COMPLETED" for r in abl["runs"])
