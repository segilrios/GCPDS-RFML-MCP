"""ONNX export, ORT numerical parity, standalone bundle, and notebook execution tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

from rfml_mcp.core.datasets import dataset_create
from rfml_mcp.core.export import experiment_export, model_export_onnx, model_verify_parity
from rfml_mcp.core.models import model_create
from rfml_mcp.core.signals import generate_synthetic_dataset_captures
from rfml_mcp.core.training import training_configure, training_run


def test_onnx_parity_and_standalone_bundle_execution(tmp_path: Path) -> None:
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK"],
        snr_levels_db=[10.0],
        sessions_per_group=3,
        samples_per_session=1024,
        base_seed=55,
        workspace_root=tmp_path,
    )
    ds = dataset_create(
        {"name": "exp_ds", "capture_ids": gen["capture_ids"], "window_length": 128, "hop": 128, "seed": 42},
        workspace_root=tmp_path,
    )
    mdl = model_create(template="CompactCNN1D", template_params={"num_classes": 2}, workspace_root=tmp_path)
    exp = training_configure(
        ds["dataset_id"],
        mdl["model_id"],
        training_config={"epochs": 2, "batch_size": 16, "seed": 42},
        workspace_root=tmp_path,
    )
    run = training_run(exp["experiment_config_id"], wait=True, workspace_root=tmp_path)
    assert run["status"] == "COMPLETED"

    onnx_info = model_export_onnx(run["run_id"], opset=18, dynamic_batch=True, workspace_root=tmp_path)
    assert onnx_info["parity"]["passed"] is True
    assert onnx_info["parity"]["max_abs_diff"] <= 1e-5

    parity = model_verify_parity(run["run_id"], workspace_root=tmp_path)
    assert parity["passed"] is True

    bundle = experiment_export(run["run_id"], include_dataset_npz=True, workspace_root=tmp_path)
    bundle_dir = tmp_path / bundle["export_dir"]
    for required in (
        "config.yaml",
        "model_config.json",
        "model.py",
        "train.py",
        "inference.py",
        "requirements.txt",
        "experiment.ipynb",
        "dataset_manifest.json",
        "split_indices.npz",
        "environment.json",
        "model_summary.json",
        "metrics.json",
        "history.csv",
        "preprocessing.json",
        "labels.json",
        "best_weights.pt",
        "model.onnx",
        "manifest.json",
    ):
        assert (bundle_dir / required).exists(), f"Missing {required} in bundle"

    # Execute standalone model.py, inference.py (pytorch & onnx), train.py, and notebook code cells
    p_m = subprocess.run([sys.executable, "model.py"], cwd=bundle_dir, capture_output=True, text=True, check=True)
    assert "output=(2, 2)" in p_m.stdout

    p_inf_pt = subprocess.run(
        [sys.executable, "inference.py", "--backend", "pytorch", "--input-npz", "dataset.npz", "--limit", "4"],
        cwd=bundle_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_inf_pt.stdout)["backend"] == "pytorch"

    p_inf_ort = subprocess.run(
        [sys.executable, "inference.py", "--backend", "onnx", "--input-npz", "dataset.npz", "--limit", "4"],
        cwd=bundle_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_inf_ort.stdout)["backend"] == "onnx"

    p_tr = subprocess.run(
        [sys.executable, "train.py", "--data", "dataset.npz"],
        cwd=bundle_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Finished standalone training" in p_tr.stdout

    # Execute all code cells in exported experiment.ipynb
    nb = nbf.read(bundle_dir / "experiment.ipynb", as_version=4)
    code_script = "\n\n".join(c["source"] for c in nb.cells if c.cell_type == "code")
    p_nb = subprocess.run([sys.executable, "-c", code_script], cwd=bundle_dir, capture_output=True, text=True, check=True)
    assert "Max abs diff PyTorch vs ONNX Runtime" in p_nb.stdout
