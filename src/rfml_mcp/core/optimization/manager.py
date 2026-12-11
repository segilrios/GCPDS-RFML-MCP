"""Bounded Optuna hyperparameter & architecture optimization strictly on validation metrics."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import optuna

from rfml_mcp.core.models import build, build_template_config
from rfml_mcp.core.training.engine import run_training_session
from rfml_mcp.schemas import OptimizationCreateRequest, TrainingConfig
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    atomic_write_text,
    canonical_hash,
    ensure_subdir,
    get_workspace,
    new_id,
    register_file_artifact,
    utc_now_iso,
)


def optimization_create(
    request: dict[str, Any] | OptimizationCreateRequest,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create and persist a bounded Optuna hyperparameter/architecture optimization study."""
    req = (
        request
        if isinstance(request, OptimizationCreateRequest)
        else OptimizationCreateRequest.model_validate(request)
    )
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (req.base_experiment_config_id,),
    )
    if exp_row is None:
        raise ValueError(f"Unknown base_experiment_config_id: {req.base_experiment_config_id}")

    study_id = new_id("study")
    study_dir = ensure_subdir(f"studies/{study_id}", ws)
    cfg_dump = req.model_dump()
    cfg_hash = canonical_hash(cfg_dump)
    storage_url = f"sqlite:///{study_dir / 'optuna_study.sqlite3'}"
    sampler = optuna.samplers.TPESampler(seed=req.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    optuna.create_study(
        study_name=study_id,
        storage=storage_url,
        direction=req.direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    atomic_write_json(study_dir / "study_config.json", cfg_dump)
    created_at = utc_now_iso()
    db.execute(
        """
        INSERT INTO studies (
            study_id, name, base_experiment_config_id, status, config_hash,
            config_json, study_dir, created_at
        ) VALUES (?, ?, ?, 'CREATED', ?, ?, ?, ?)
        """,
        (
            study_id,
            req.name,
            req.base_experiment_config_id,
            cfg_hash,
            json.dumps(cfg_dump),
            str(study_dir.relative_to(ws)),
            created_at,
        ),
    )
    return {
        "study_id": study_id,
        "name": req.name,
        "status": "CREATED",
        "objective": req.objective,
        "direction": req.direction,
        "n_trials": req.n_trials,
        "total_runtime_seconds": req.total_runtime_seconds,
        "search_space_keys": sorted(req.search_space.keys()),
    }


def _sample_dimension(trial: optuna.Trial, name: str, dim: dict[str, Any]) -> Any:
    dtype = dim["type"]
    if dtype == "float":
        return trial.suggest_float(
            name, float(dim["low"]), float(dim["high"]), log=bool(dim.get("log", False))
        )
    if dtype == "int":
        step = int(dim["step"]) if dim.get("step") is not None else 1
        return trial.suggest_int(name, int(dim["low"]), int(dim["high"]), step=step)
    if dtype == "categorical":
        return trial.suggest_categorical(name, list(dim["choices"]))
    raise ValueError(f"Unsupported search dimension type: {dtype}")


def optimization_run(study_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Execute a bounded Optuna study using validation metrics only (test set locked)."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    s_row = db.fetch_one("SELECT * FROM studies WHERE study_id = ?", (study_id,))
    if s_row is None:
        raise ValueError(f"Unknown study_id: {study_id}")

    req = OptimizationCreateRequest.model_validate(json.loads(s_row["config_json"]))
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (req.base_experiment_config_id,),
    )
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (exp_row["model_id"],))
    base_train_cfg = json.loads(exp_row["config_json"])
    base_arch_cfg = json.loads(mdl_row["config_json"])
    study_dir = ws / s_row["study_dir"]
    storage_url = f"sqlite:///{study_dir / 'optuna_study.sqlite3'}"

    db.execute("UPDATE studies SET status = 'RUNNING' WHERE study_id = ?", (study_id,))
    study = optuna.load_study(study_name=study_id, storage=storage_url)
    t_start = time.monotonic()
    trial_records: list[dict[str, Any]] = []

    def _objective(trial: optuna.Trial) -> float:
        stop_row = db.fetch_one("SELECT status FROM studies WHERE study_id = ?", (study_id,))
        if stop_row and stop_row["status"] == "STOP_REQUESTED":
            study.stop()
            raise optuna.TrialPruned("Study stop requested")
        if (time.monotonic() - t_start) > req.total_runtime_seconds:
            study.stop()
            raise optuna.TrialPruned("Study runtime budget exceeded")

        sampled = {k: _sample_dimension(trial, k, v.model_dump()) for k, v in req.search_space.items()}
        cfg_t = copy.deepcopy(base_train_cfg)
        arch_t = copy.deepcopy(base_arch_cfg)

        if "optimizer.lr" in sampled:
            cfg_t["optimizer"]["lr"] = float(sampled["optimizer.lr"])
        if "optimizer.type" in sampled:
            cfg_t["optimizer"]["type"] = str(sampled["optimizer.type"])
        if "training.batch_size" in sampled:
            cfg_t["batch_size"] = int(sampled["training.batch_size"])

        # Template-based architecture parameters if any template.* keys are searched
        tpl_keys = [k for k in sampled if k.startswith("template.")]
        if tpl_keys:
            tpl_name = req.template_name or "CustomCNN1D"
            arch_t = build_template_config(
                tpl_name,
                input_shape=base_arch_cfg["input_shape"],
                num_classes=base_arch_cfg["num_classes"],
                blocks=int(sampled["template.blocks"]) if "template.blocks" in sampled else None,
                filters=int(sampled["template.filters"]) if "template.filters" in sampled else None,
                kernel_size=int(sampled["template.kernel_size"]) if "template.kernel_size" in sampled else None,
                dropout=float(sampled["template.dropout"]) if "template.dropout" in sampled else 0.0,
                use_batchnorm=bool(sampled["template.use_batchnorm"]) if "template.use_batchnorm" in sampled else False,
                name=f"{tpl_name.lower()}_trial{trial.number}",
            )

        cfg_t["seed"] = req.seed + trial.number
        validated_cfg = TrainingConfig.model_validate(cfg_t)
        try:
            _, mdl_summary = build(
                arch_t,
                max_parameters=validated_cfg.budget.max_parameters,
                profile=validated_cfg.profile,
            )
        except ValueError as exc:
            trial.set_user_attr("rejected_reason", str(exc))
            raise optuna.TrialPruned(f"Pre-validation rejected trial: {exc}")

        trial_run_id = f"{study_id}_t{trial.number:03d}"
        trial_dir = ensure_subdir(f"studies/{study_id}/trials/trial_{trial.number:03d}", ws)
        summary = run_training_session(
            db=db,
            run_id=trial_run_id,
            run_dir=trial_dir,
            cfg=validated_cfg,
            arch_cfg=mdl_summary["normalized_config"],
            config_hash=canonical_hash({"trial": trial.number, "sampled": sampled}),
        )

        if req.objective == "val_macro_f1":
            val = float(summary["best_val_macro_f1"] or 0.0)
        elif req.objective == "val_accuracy":
            val = float(max(h["val_accuracy"] for h in summary["history"])) if summary["history"] else 0.0
        else:
            val = float(summary["best_val_loss"] or 999.0)

        trial.set_user_attr("parameters", mdl_summary["parameters"])
        trial.set_user_attr("training_seconds", summary["training_seconds"])
        trial_records.append(
            {
                "trial_number": trial.number,
                "params": sampled,
                "model_parameters": mdl_summary["parameters"],
                "objective_value": val,
                "training_seconds": summary["training_seconds"],
                "state": "COMPLETE",
            }
        )
        return val

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(_objective, n_trials=req.n_trials, timeout=req.total_runtime_seconds, catch=(ValueError,))

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best_payload = None
    if completed:
        best = study.best_trial
        best_payload = {
            "trial_number": best.number,
            "value": float(best.value),
            "params": best.params,
            "model_parameters": best.user_attrs.get("model_parameters"),
        }

    db.execute(
        "UPDATE studies SET status = 'COMPLETED', best_trial_json = ?, finished_at = ? WHERE study_id = ?",
        (json.dumps(best_payload) if best_payload else None, utc_now_iso(), study_id),
    )
    atomic_write_json(study_dir / "trials_summary.json", {"study_id": study_id, "best": best_payload, "trials": trial_records})
    return optimization_status(study_id, workspace_root=ws)


def optimization_status(study_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Return current status and trial counts for an Optuna study."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    s_row = db.fetch_one("SELECT * FROM studies WHERE study_id = ?", (study_id,))
    if s_row is None:
        raise ValueError(f"Unknown study_id: {study_id}")
    study_dir = ws / s_row["study_dir"]
    storage_url = f"sqlite:///{study_dir / 'optuna_study.sqlite3'}"
    study = optuna.load_study(study_name=study_id, storage=storage_url)
    counts = {
        "total": len(study.trials),
        "complete": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
        "pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "fail": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL),
    }
    return {
        "study_id": study_id,
        "name": s_row["name"],
        "status": s_row["status"],
        "trial_counts": counts,
        "best_trial": json.loads(s_row["best_trial_json"]) if s_row["best_trial_json"] else None,
        "finished_at": s_row["finished_at"],
    }


def optimization_best(study_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Return best trial parameters and validation objective from a study."""
    st = optimization_status(study_id, workspace_root=workspace_root)
    if st["best_trial"] is None:
        raise ValueError(f"Study '{study_id}' has no completed trials yet")
    return st["best_trial"]


def optimization_stop(study_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Request cooperative stop of a running optimization study."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    s_row = db.fetch_one("SELECT * FROM studies WHERE study_id = ?", (study_id,))
    if s_row is None:
        raise ValueError(f"Unknown study_id: {study_id}")
    if s_row["status"] in ("CREATED", "RUNNING"):
        db.execute("UPDATE studies SET status = 'STOP_REQUESTED' WHERE study_id = ?", (study_id,))
    return optimization_status(study_id, workspace_root=ws)


def optimization_report(study_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Generate JSON + Markdown optimization summary report."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    st = optimization_status(study_id, workspace_root=ws)
    s_row = db.fetch_one("SELECT * FROM studies WHERE study_id = ?", (study_id,))
    study_dir = ws / s_row["study_dir"]
    storage_url = f"sqlite:///{study_dir / 'optuna_study.sqlite3'}"
    study = optuna.load_study(study_name=study_id, storage=storage_url)

    trials_out = [
        {
            "number": t.number,
            "state": t.state.name,
            "value": float(t.value) if t.value is not None else None,
            "params": t.params,
            "user_attrs": t.user_attrs,
        }
        for t in study.trials
    ]
    md = [
        f"# Optimization Report: {s_row['name']} ({study_id})",
        f"- Status: `{st['status']}`",
        f"- Best trial: `{st['best_trial']}`",
        "",
        "| Trial | State | Value | Params |",
        "|---:|---|---:|---|",
    ]
    for t in trials_out:
        md.append(f"| {t['number']} | {t['state']} | {t['value']} | `{json.dumps(t['params'])}` |")
    md_path = study_dir / "optimization_report.md"
    json_path = study_dir / "optimization_report.json"
    atomic_write_text(md_path, "\n".join(md) + "\n")
    atomic_write_json(json_path, {**st, "trials": trials_out})
    refs = [
        register_file_artifact(db, owner_type="study", owner_id=study_id, artifact_type="optimization_md", file_path=md_path),
        register_file_artifact(db, owner_type="study", owner_id=study_id, artifact_type="optimization_json", file_path=json_path),
    ]
    return {**st, "trials": trials_out, "artifact_refs": refs}
