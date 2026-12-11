"""Non-blocking training orchestration, status reconciliation, cancellation, resume, and ablation."""
from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from rfml_mcp.core.environment import resolve_device
from rfml_mcp.core.models import build
from rfml_mcp.schemas import AblationRequest, ResumeOverrides, TrainingConfig, get_profile_budget
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    canonical_hash,
    ensure_subdir,
    get_workspace,
    new_id,
    register_file_artifact,
    relative_to_workspace,
    utc_now_iso,
)

from .checkpoints import load_verified_checkpoint


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _reconcile_orphan_runs(db: Database) -> None:
    active = db.fetch_all(
        "SELECT run_id, pid, status FROM runs WHERE status IN ('RUNNING', 'CANCEL_REQUESTED')"
    )
    for r in active:
        if not _pid_alive(r["pid"]):
            new_status = "CANCELLED" if r["status"] == "CANCEL_REQUESTED" else "FAILED"
            msg = "Worker process terminated unexpectedly (orphan recovered)"
            db.execute(
                "UPDATE runs SET status = ?, error_message = COALESCE(error_message, ?), finished_at = COALESCE(finished_at, ?) WHERE run_id = ?",
                (new_status, msg, utc_now_iso(), r["run_id"]),
            )


def training_configure(
    dataset_id: str,
    model_id: str,
    *,
    training_config: dict[str, Any] | None = None,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate dataset, model, device, and budget, returning an immutable experiment_config_id."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
    if ds_row is None:
        raise ValueError(f"Unknown dataset_id: {dataset_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (model_id,))
    if mdl_row is None:
        raise ValueError(f"Unknown model_id: {model_id}")

    ds_manifest = json.loads((ws / ds_row["manifest_path"]).read_text(encoding="utf-8"))
    arch_cfg = json.loads(mdl_row["config_json"])
    if list(ds_manifest["input_shape"]) != list(arch_cfg["input_shape"]):
        raise ValueError(
            f"Incompatible shapes: dataset provides {ds_manifest['input_shape']}, model expects {arch_cfg['input_shape']}"
        )
    if int(ds_manifest["num_classes"]) != int(arch_cfg["num_classes"]):
        raise ValueError(
            f"Incompatible num_classes: dataset has {ds_manifest['num_classes']}, model has {arch_cfg['num_classes']}"
        )

    raw_cfg = copy.deepcopy(training_config or {})
    raw_cfg["dataset_id"] = dataset_id
    raw_cfg["model_id"] = model_id
    raw_cfg["profile"] = profile
    if "budget" not in raw_cfg:
        raw_cfg["budget"] = get_profile_budget("experimental" if profile == "experimental" else "course").model_dump()

    cfg = TrainingConfig.model_validate(raw_cfg)
    # Validate device availability eagerly
    resolve_device(cfg.device)
    # Re-validate model within training budget
    build(arch_cfg, max_parameters=cfg.budget.max_parameters, profile=cfg.profile)

    cfg_dump = cfg.model_dump()
    cfg_hash = canonical_hash({"training": cfg_dump, "dataset_hash": ds_row["config_hash"], "model_hash": mdl_row["config_hash"]})
    exp_id = new_id("cfg")
    created_at = utc_now_iso()

    db.execute(
        """
        INSERT INTO experiment_configs (
            experiment_config_id, dataset_id, model_id, config_hash, config_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (exp_id, dataset_id, model_id, cfg_hash, json.dumps(cfg_dump), created_at),
    )

    return {
        "experiment_config_id": exp_id,
        "dataset_id": dataset_id,
        "model_id": model_id,
        "config_hash": cfg_hash,
        "profile": cfg.profile,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "optimizer": cfg.optimizer.model_dump(),
        "scheduler": cfg.scheduler.model_dump(),
        "budget": cfg.budget.model_dump(),
    }


def training_run(
    experiment_config_id: str,
    *,
    idempotency_key: str | None = None,
    wait: bool = False,
    parent_run_id: str | None = None,
    parent_checkpoint_id: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Launch an independent worker subprocess for an experiment configuration."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    _reconcile_orphan_runs(db)

    if idempotency_key is not None:
        existing = db.fetch_one("SELECT * FROM runs WHERE idempotency_key = ?", (idempotency_key,))
        if existing is not None:
            return training_status(existing["run_id"], workspace_root=ws)

    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?", (experiment_config_id,)
    )
    if exp_row is None:
        raise ValueError(f"Unknown experiment_config_id: {experiment_config_id}")
    cfg = TrainingConfig.model_validate(json.loads(exp_row["config_json"]))

    active_rows = db.fetch_all(
        "SELECT run_id FROM runs WHERE status IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED')"
    )
    if len(active_rows) >= cfg.budget.max_concurrent_runs:
        raise ValueError(
            f"Concurrency limit reached ({len(active_rows)}/{cfg.budget.max_concurrent_runs} active runs). "
            "Wait for active runs or stop them first."
        )

    run_id = new_id("run")
    run_dir = ensure_subdir(f"runs/{run_id}", ws)
    rel_run_dir = relative_to_workspace(run_dir, ws)
    created_at = utc_now_iso()

    db.execute(
        """
        INSERT INTO runs (
            run_id, experiment_config_id, dataset_id, model_id,
            parent_run_id, parent_checkpoint_id, idempotency_key,
            status, current_epoch, total_epochs, run_dir, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', 0, ?, ?, ?)
        """,
        (
            run_id,
            experiment_config_id,
            cfg.dataset_id,
            cfg.model_id,
            parent_run_id,
            parent_checkpoint_id,
            idempotency_key,
            cfg.epochs,
            rel_run_dir,
            created_at,
        ),
    )

    log_path = run_dir / "worker.log"
    with log_path.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "rfml_mcp.core.training.worker", "--run-id", run_id, "--workspace", str(ws)],
            cwd=str(ws),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    if wait:
        proc.wait(timeout=cfg.budget.max_runtime_seconds + 30)
        return training_status(run_id, workspace_root=ws)

    # Brief yield so worker registers RUNNING if quick
    time.sleep(0.05)
    return training_status(run_id, workspace_root=ws)


def training_status(run_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Retrieve live or final status, epoch progress, metrics, and ETA for a run."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    _reconcile_orphan_runs(db)
    row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    return {
        "run_id": row["run_id"],
        "experiment_config_id": row["experiment_config_id"],
        "dataset_id": row["dataset_id"],
        "model_id": row["model_id"],
        "parent_run_id": row["parent_run_id"],
        "parent_checkpoint_id": row["parent_checkpoint_id"],
        "status": row["status"],
        "pid": row["pid"],
        "current_epoch": row["current_epoch"],
        "total_epochs": row["total_epochs"],
        "best_val_loss": row["best_val_loss"],
        "best_val_macro_f1": row["best_val_macro_f1"],
        "best_checkpoint_id": row["best_checkpoint_id"],
        "latest_checkpoint_id": row["latest_checkpoint_id"],
        "eta_seconds": row["eta_seconds"],
        "latest_metrics": json.loads(row["metrics_json"] or "{}"),
        "error_message": row["error_message"],
        "run_dir": row["run_dir"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


def training_stop(run_id: str, *, force: bool = False, workspace_root: Path | None = None) -> dict[str, Any]:
    """Request cooperative cancellation of a running training job."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    if row["status"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
        return training_status(run_id, workspace_root=ws)

    db.execute(
        "UPDATE runs SET status = 'CANCEL_REQUESTED', heartbeat_at = ? WHERE run_id = ?",
        (utc_now_iso(), run_id),
    )
    if force and _pid_alive(row["pid"]):
        try:
            os.kill(int(row["pid"]), signal.SIGTERM)
        except OSError:
            pass
    return training_status(run_id, workspace_root=ws)


def training_resume(
    run_id: str,
    *,
    checkpoint_id: str | None = None,
    allowed_overrides: dict[str, Any] | None = None,
    wait: bool = False,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Resume training from an epoch-boundary checkpoint into a new linked run_id."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    parent = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if parent is None:
        raise ValueError(f"Unknown parent run_id: {run_id}")
    ckpt_id = checkpoint_id or parent["latest_checkpoint_id"] or parent["best_checkpoint_id"]
    if not ckpt_id:
        raise ValueError(f"Run '{run_id}' has no checkpoint available to resume")

    payload = load_verified_checkpoint(db, ckpt_id)
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (parent["experiment_config_id"],),
    )
    if exp_row is None:
        raise ValueError("Parent experiment_config not found")

    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (parent["dataset_id"],))
    if ds_row is None or ds_row["config_hash"] != payload["dataset_hash"]:
        raise ValueError("Dataset mismatch against checkpoint lineage")
    if parent["model_id"] != payload["model_id"]:
        raise ValueError("Model ID mismatch against checkpoint lineage")

    cfg_dict = json.loads(exp_row["config_json"])
    if allowed_overrides:
        ov = ResumeOverrides.model_validate(allowed_overrides)
        if ov.additional_epochs is not None:
            cfg_dict["epochs"] = int(payload["epoch"]) + ov.additional_epochs
        if ov.lr is not None:
            cfg_dict["optimizer"]["lr"] = ov.lr
        if ov.early_stopping_patience is not None:
            cfg_dict["early_stopping"]["patience"] = ov.early_stopping_patience
        if ov.max_runtime_seconds is not None:
            cfg_dict["budget"]["max_runtime_seconds"] = ov.max_runtime_seconds

    new_cfg = training_configure(
        parent["dataset_id"],
        parent["model_id"],
        training_config=cfg_dict,
        profile=cfg_dict.get("profile", "course"),
        workspace_root=ws,
    )
    return training_run(
        new_cfg["experiment_config_id"],
        wait=wait,
        parent_run_id=run_id,
        parent_checkpoint_id=ckpt_id,
        workspace_root=ws,
    )


def training_report(run_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Return full run status, epoch history, and registered artifact references."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    status = training_status(run_id, workspace_root=ws)
    run_dir = ws / status["run_dir"]
    metrics_file = run_dir / "training_metrics.json"
    history: list[dict[str, Any]] = []
    if metrics_file.exists():
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        history = data.get("history", [])
    artifacts = db.fetch_all(
        "SELECT artifact_id, artifact_type, relative_path, sha256, size_bytes FROM artifacts WHERE owner_type = 'run' AND owner_id = ?",
        (run_id,),
    )
    return {
        **status,
        "history": history,
        "artifacts": artifacts,
    }


def training_ablation(
    request: dict[str, Any] | AblationRequest,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Run controlled single-factor ablations on identical frozen dataset splits."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    req = request if isinstance(request, AblationRequest) else AblationRequest.model_validate(request)
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (req.experiment_config_id,),
    )
    if exp_row is None:
        raise ValueError(f"Unknown experiment_config_id: {req.experiment_config_id}")
    base_cfg = json.loads(exp_row["config_json"])

    runs_out: list[dict[str, Any]] = []
    for val in req.values:
        cfg_i = copy.deepcopy(base_cfg)
        if req.factor == "optimizer.lr":
            cfg_i["optimizer"]["lr"] = float(val)
        elif req.factor == "optimizer.type":
            cfg_i["optimizer"]["type"] = str(val)
        elif req.factor == "batch_size":
            cfg_i["batch_size"] = int(val)
        elif req.factor == "loss.label_smoothing":
            cfg_i["loss"]["label_smoothing"] = float(val)
        elif req.factor == "gradient_clip_norm":
            cfg_i["gradient_clip_norm"] = float(val) if val is not None else None
        elif req.factor == "seed":
            cfg_i["seed"] = int(val)

        new_exp = training_configure(
            cfg_i["dataset_id"],
            cfg_i["model_id"],
            training_config=cfg_i,
            profile=cfg_i.get("profile", "course"),
            workspace_root=ws,
        )
        run_res = training_run(new_exp["experiment_config_id"], wait=req.wait, workspace_root=ws)
        runs_out.append({"factor_value": val, "experiment_config_id": new_exp["experiment_config_id"], **run_res})

    ablation_id = new_id("abl")
    abl_dir = ensure_subdir(f"reports/ablations/{ablation_id}", ws)
    rep_path = abl_dir / "ablation.json"
    atomic_write_json(rep_path, {"ablation_id": ablation_id, "factor": req.factor, "runs": runs_out})
    ref = register_file_artifact(
        db, owner_type="ablation", owner_id=ablation_id, artifact_type="ablation_report", file_path=rep_path
    )
    return {
        "ablation_id": ablation_id,
        "factor": req.factor,
        "runs": runs_out,
        "artifact_refs": [ref],
    }
