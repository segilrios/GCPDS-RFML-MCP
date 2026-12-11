"""Evaluation metrics, test-set lock, SNR breakdown, DSP baseline, latency, and Optuna tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from rfml_mcp.core.datasets import dataset_create
from rfml_mcp.core.evaluation import (
    evaluation_compare,
    evaluation_confusion_matrix,
    evaluation_diagnose,
    evaluation_errors,
    evaluation_latency,
    evaluation_run,
    evaluation_snr,
)
from rfml_mcp.core.models import model_create
from rfml_mcp.core.optimization import (
    optimization_best,
    optimization_create,
    optimization_report,
    optimization_run,
    optimization_status,
)
from rfml_mcp.core.signals import generate_synthetic_dataset_captures
from rfml_mcp.core.training import training_configure, training_run


def test_evaluation_and_optuna_study(tmp_path: Path) -> None:
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK", "QAM16"],
        snr_levels_db=[0.0, 12.0],
        sessions_per_group=3,
        samples_per_session=1024,
        base_seed=99,
        workspace_root=tmp_path,
    )
    ds = dataset_create(
        {"name": "eval_ds", "capture_ids": gen["capture_ids"], "window_length": 128, "hop": 128, "seed": 42},
        workspace_root=tmp_path,
    )
    m1 = model_create(template="CompactCNN1D", template_params={"num_classes": 3}, workspace_root=tmp_path)
    m2 = model_create(template="DepthwiseCNN1D", template_params={"num_classes": 3, "blocks": 2}, workspace_root=tmp_path)

    e1 = training_configure(
        ds["dataset_id"],
        m1["model_id"],
        training_config={"epochs": 3, "batch_size": 16, "seed": 42},
        workspace_root=tmp_path,
    )
    e2 = training_configure(
        ds["dataset_id"],
        m2["model_id"],
        training_config={"epochs": 3, "batch_size": 16, "seed": 42},
        workspace_root=tmp_path,
    )
    r1 = training_run(e1["experiment_config_id"], wait=True, workspace_root=tmp_path)
    r2 = training_run(e2["experiment_config_id"], wait=True, workspace_root=tmp_path)
    assert r1["status"] == "COMPLETED" and r2["status"] == "COMPLETED"

    # Test split is locked until authorized
    with pytest.raises(ValueError, match="Test split is locked"):
        evaluation_run(r1["run_id"], split="test", final_test_authorized=False, workspace_root=tmp_path)

    ev_val = evaluation_run(r1["run_id"], split="validation", include_dsp_baseline=True, workspace_root=tmp_path)
    assert ev_val["dsp_baseline"] is not None
    assert len(ev_val["snr_breakdown"]) == 2
    assert sum(row["n"] for row in ev_val["snr_breakdown"]) == ev_val["n_samples"]

    cm = evaluation_confusion_matrix(ev_val["evaluation_id"], workspace_root=tmp_path)
    assert len(cm["confusion_matrix"]) == 3

    snr_res = evaluation_snr(ev_val["evaluation_id"], workspace_root=tmp_path)
    assert len(snr_res["snr_breakdown"]) == 2

    errs = evaluation_errors(ev_val["evaluation_id"], page=1, page_size=5, workspace_root=tmp_path)
    assert errs["page"] == 1

    diag = evaluation_diagnose(r1["run_id"], workspace_root=tmp_path)
    assert len(diag["findings"]) >= 1

    lat = evaluation_latency(r1["run_id"], device="cpu", batch_size=1, warmup=3, repetitions=10, workspace_root=tmp_path)
    assert lat["p50_ms"] > 0

    cmp = evaluation_compare([r1["run_id"], r2["run_id"]], split="validation", workspace_root=tmp_path)
    assert cmp["identical_split_hash"] is True

    # Authorized final test
    ev_test = evaluation_run(r1["run_id"], split="test", final_test_authorized=True, workspace_root=tmp_path)
    assert ev_test["split"] == "test"

    # Bounded Optuna study (2 trials)
    study = optimization_create(
        {
            "name": "mini_opt",
            "base_experiment_config_id": e1["experiment_config_id"],
            "n_trials": 2,
            "total_runtime_seconds": 120,
            "seed": 42,
            "template_name": "CompactCNN1D",
            "search_space": {
                "optimizer.lr": {"type": "float", "low": 0.0005, "high": 0.005, "log": True},
                "template.filters": {"type": "categorical", "choices": [16, 32]},
            },
        },
        workspace_root=tmp_path,
    )
    opt_res = optimization_run(study["study_id"], workspace_root=tmp_path)
    assert opt_res["status"] == "COMPLETED"
    assert optimization_status(study["study_id"], workspace_root=tmp_path)["trial_counts"]["complete"] == 2
    best = optimization_best(study["study_id"], workspace_root=tmp_path)
    assert "value" in best
    rep = optimization_report(study["study_id"], workspace_root=tmp_path)
    assert len(rep["trials"]) == 2
