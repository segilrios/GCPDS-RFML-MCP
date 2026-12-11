#!/usr/bin/env python3
"""End-to-end RFML modulation classification demonstration (BPSK/QPSK/QAM16/QAM64).

Runs:
1. Small smoke verification first.
2. Full 16-SNR-level (-10 to +20 dB step 2) experiment with independent session splits:
   - E01: Baseline CompactCNN1D (11,044 params)
   - E02: Filter count variation
   - E03: Kernel size variation
   - E04: Extra convolutional layer (CustomCNN1D, 3 blocks)
   - E05: Dropout + BatchNorm1d
   - E06: IQ vs Spectrogram2D (STFT) on identical session splits
   - E07: Bounded Optuna hyperparameter/architecture search (validation only)
   - E08: Final authorized test evaluation, DSP baseline, ONNX parity, latency, & standalone bundle verification.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import nbformat as nbf

from rfml_mcp.core.datasets import dataset_create, dataset_validate, stft_configure
from rfml_mcp.core.environment import environment_validate
from rfml_mcp.core.evaluation import (
    evaluation_compare,
    evaluation_latency,
    evaluation_run,
    representation_compare,
)
from rfml_mcp.core.export import experiment_export, model_export_onnx, model_verify_parity
from rfml_mcp.core.gnuradio import check_gnuradio_runtime
from rfml_mcp.core.models import model_create
from rfml_mcp.core.optimization import optimization_best, optimization_create, optimization_run
from rfml_mcp.core.signals import generate_synthetic_dataset_captures
from rfml_mcp.core.training import training_configure, training_overfit_check, training_run

ROOT_DIR = Path(__file__).resolve().parents[1]


def _run_smoke(smoke_ws: Path) -> dict[str, Any]:
    if smoke_ws.exists():
        shutil.rmtree(smoke_ws)
    smoke_ws.mkdir(parents=True, exist_ok=True)
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK", "QAM16", "QAM64"],
        snr_levels_db=[0.0, 12.0],
        sessions_per_group=3,
        samples_per_session=1024,
        base_seed=100,
        workspace_root=smoke_ws,
    )
    ds = dataset_create(
        {"name": "smoke_iq", "capture_ids": gen["capture_ids"], "window_length": 128, "hop": 128, "seed": 42},
        workspace_root=smoke_ws,
    )
    mdl = model_create(template="CompactCNN1D", template_params={"num_classes": 4}, workspace_root=smoke_ws)
    exp = training_configure(
        ds["dataset_id"],
        mdl["model_id"],
        training_config={"epochs": 2, "batch_size": 32, "seed": 42},
        workspace_root=smoke_ws,
    )
    ov = training_overfit_check(exp["experiment_config_id"], steps=15, batch_size=16, workspace_root=smoke_ws)
    run = training_run(exp["experiment_config_id"], wait=True, workspace_root=smoke_ws)
    ev = evaluation_run(run["run_id"], split="validation", include_dsp_baseline=True, workspace_root=smoke_ws)
    return {
        "overfit_loss_decreased": ov["loss_decreased"],
        "smoke_status": run["status"],
        "smoke_val_macro_f1": ev["macro_f1"],
    }


def _train_and_eval(
    *,
    ws: Path,
    dataset_id: str,
    model_id: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    exp = training_configure(
        dataset_id,
        model_id,
        training_config={
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "optimizer": {"type": "AdamW", "lr": lr, "weight_decay": 1e-4},
            "scheduler": {"type": "CosineAnnealingLR", "eta_min": 1e-5},
            "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": 4},
        },
        workspace_root=ws,
    )
    run = training_run(exp["experiment_config_id"], wait=True, workspace_root=ws)
    if run["status"] != "COMPLETED":
        raise RuntimeError(f"Run {run['run_id']} failed: {run.get('error_message')}")
    ev = evaluation_run(run["run_id"], split="validation", include_dsp_baseline=False, workspace_root=ws)
    return run, ev


def main() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rfml_mplconfig")
    t0 = time.monotonic()

    gr_runtime = check_gnuradio_runtime()
    env_info = environment_validate()

    print("[demo] Running Stage 1: Smoke test...")
    smoke_res = _run_smoke(ROOT_DIR / "workspace" / "demo_smoke")
    print(f"[demo] Smoke passed: {smoke_res}")

    ws = ROOT_DIR / "workspace" / "demo_experiment"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    print("[demo] Generating 16-SNR-level BPSK/QPSK/QAM16/QAM64 SigMF dataset (synthetic_reference_rf)...")
    snrs = [float(s) for s in range(-10, 22, 2)]  # -10 to +20 step 2 (16 levels)
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK", "QAM16", "QAM64"],
        snr_levels_db=snrs,
        sessions_per_group=4,
        samples_per_session=2048,
        base_seed=42,
        workspace_root=ws,
    )
    ds_iq = dataset_create(
        {
            "name": "mod4_snr16_iq",
            "capture_ids": gen["capture_ids"],
            "window_length": 128,
            "hop": 128,
            "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "split_strategy": "session_stratified",
            "normalization": "joint_power",
            "seed": 42,
        },
        workspace_root=ws,
    )
    ds_val = dataset_validate(ds_iq["dataset_id"], workspace_root=ws)
    if not ds_val["valid"]:
        raise RuntimeError(f"Dataset validation failed: {ds_val}")
    ds_stft = stft_configure(ds_iq["dataset_id"], n_fft=64, hop_length=16, workspace_root=ws)
    print(
        f"[demo] IQ dataset={ds_iq['dataset_id']} splits={ {k: v['count'] for k, v in ds_iq['splits'].items()} } | "
        f"STFT shape={ds_stft['input_shape']}"
    )

    epochs = 8
    batch_size = 128
    lr = 0.002
    seed = 42

    experiments: list[dict[str, Any]] = []
    specs = [
        ("E01_baseline_compact", ds_iq["dataset_id"], "CompactCNN1D", {"num_classes": 4}),
        ("E02_wider_filters", ds_iq["dataset_id"], "CompactCNN1D", {"num_classes": 4, "filters": [48, 96]}),
        ("E03_kernel_k3", ds_iq["dataset_id"], "CompactCNN1D", {"num_classes": 4, "kernel_size": 3}),
        ("E04_deeper_3blocks", ds_iq["dataset_id"], "CustomCNN1D", {"num_classes": 4, "blocks": 3, "filters": 32, "kernel_size": 5}),
        ("E05_dropout_bn", ds_iq["dataset_id"], "CompactCNN1D", {"num_classes": 4, "use_batchnorm": True, "dropout": 0.25}),
        ("E06_spectrogram_2d", ds_stft["dataset_id"], "SpectrogramCNN2D", {"input_shape": ds_stft["input_shape"], "num_classes": 4, "blocks": 2, "filters": 24}),
    ]

    iq_run_ids: list[str] = []
    for label, ds_id, tpl, tparams in specs:
        mdl = model_create(template=tpl, template_params={**tparams, "name": label}, workspace_root=ws)
        run, ev = _train_and_eval(
            ws=ws,
            dataset_id=ds_id,
            model_id=mdl["model_id"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
        )
        if ds_id == ds_iq["dataset_id"]:
            iq_run_ids.append(run["run_id"])
        rec = {
            "experiment": label,
            "run_id": run["run_id"],
            "model_id": mdl["model_id"],
            "dataset_id": ds_id,
            "parameters": mdl["parameters"],
            "val_accuracy": round(ev["accuracy"], 4),
            "val_balanced_accuracy": round(ev["balanced_accuracy"], 4),
            "val_macro_f1": round(ev["macro_f1"], 4),
        }
        experiments.append(rec)
        print(f"[demo] {label}: params={mdl['parameters']} val_acc={ev['accuracy']:.4f} val_macro_f1={ev['macro_f1']:.4f}")

    cmp_iq = evaluation_compare(iq_run_ids, split="validation", workspace_root=ws)
    cmp_rep = representation_compare([iq_run_ids[0], experiments[-1]["run_id"]], split="validation", workspace_root=ws)

    # E07: Bounded Optuna optimization (6 trials on validation only)
    print("[demo] Running E07: Bounded Optuna study (6 trials, validation only)...")
    base_exp = training_configure(
        ds_iq["dataset_id"],
        experiments[0]["model_id"],
        training_config={"epochs": 6, "batch_size": 128, "seed": 42, "optimizer": {"type": "AdamW", "lr": 0.002}},
        workspace_root=ws,
    )
    study = optimization_create(
        {
            "name": "demo_optuna_iq",
            "base_experiment_config_id": base_exp["experiment_config_id"],
            "objective": "val_macro_f1",
            "direction": "maximize",
            "n_trials": 6,
            "total_runtime_seconds": 600,
            "seed": 42,
            "template_name": "CustomCNN1D",
            "search_space": {
                "optimizer.lr": {"type": "float", "low": 0.0005, "high": 0.005, "log": True},
                "template.blocks": {"type": "int", "low": 2, "high": 4},
                "template.filters": {"type": "categorical", "choices": [24, 32, 48]},
                "template.kernel_size": {"type": "categorical", "choices": [3, 5, 7]},
                "template.dropout": {"type": "float", "low": 0.0, "high": 0.3},
            },
        },
        workspace_root=ws,
    )
    optimization_run(study["study_id"], workspace_root=ws)
    opt_best = optimization_best(study["study_id"], workspace_root=ws)
    print(f"[demo] Optuna best trial #{opt_best['trial_number']}: val_macro_f1={opt_best['value']:.4f}, params={opt_best['params']}")

    # E08: Final authorized test evaluation of best validation IQ model + ONNX + bundle
    best_iq_exp = max([e for e in experiments if e["dataset_id"] == ds_iq["dataset_id"]], key=lambda x: x["val_macro_f1"])
    best_run_id = best_iq_exp["run_id"]
    print(f"[demo] Selecting best IQ model '{best_iq_exp['experiment']}' ({best_run_id}) for authorized final test evaluation...")
    final_test = evaluation_run(
        best_run_id,
        split="test",
        final_test_authorized=True,
        include_dsp_baseline=True,
        workspace_root=ws,
    )
    onnx_info = model_export_onnx(best_run_id, opset=18, dynamic_batch=True, workspace_root=ws)
    parity = model_verify_parity(best_run_id, device="cpu", atol=1e-5, rtol=1e-4, workspace_root=ws)
    latency = evaluation_latency(best_run_id, device="cpu", batch_size=1, warmup=10, repetitions=100, workspace_root=ws)
    bundle = experiment_export(best_run_id, include_dataset_npz=True, workspace_root=ws)

    # Verify exported standalone bundle works outside MCP
    bundle_dir = ws / bundle["export_dir"]
    subprocess.run([sys.executable, "model.py"], cwd=bundle_dir, check=True, capture_output=True)
    subprocess.run([sys.executable, "inference.py", "--backend", "pytorch", "--input-npz", "dataset.npz", "--limit", "4"], cwd=bundle_dir, check=True, capture_output=True)
    subprocess.run([sys.executable, "inference.py", "--backend", "onnx", "--input-npz", "dataset.npz", "--limit", "4"], cwd=bundle_dir, check=True, capture_output=True)
    nb = nbf.read(bundle_dir / "experiment.ipynb", as_version=4)
    nb_code = "\n\n".join(c["source"] for c in nb.cells if c.cell_type == "code")
    subprocess.run([sys.executable, "-c", nb_code], cwd=bundle_dir, check=True, capture_output=True)

    summary = {
        "data_source": "synthetic_reference_rf (GNU Radio not installed on host)",
        "gnuradio_runtime": gr_runtime,
        "environment": {
            "python": env_info["python"],
            "torch": env_info["torch"],
            "cuda": env_info["cuda"],
        },
        "smoke_test": smoke_res,
        "dataset": {
            "iq_dataset_id": ds_iq["dataset_id"],
            "stft_dataset_id": ds_stft["dataset_id"],
            "classes": list(ds_iq["class_map"].keys()),
            "snr_levels_db": snrs,
            "splits": {k: v["count"] for k, v in ds_iq["splits"].items()},
            "split_hash": ds_iq["split_hash"],
            "leakage_free": ds_val["valid"],
        },
        "validation_comparisons": experiments,
        "iq_comparison_best_run_id": cmp_iq["best_run_id"],
        "iq_vs_stft_identical_split": cmp_rep["identical_split_hash"],
        "optuna": {
            "study_id": study["study_id"],
            "best_trial": opt_best,
        },
        "final_authorized_test": {
            "selected_experiment": best_iq_exp["experiment"],
            "run_id": best_run_id,
            "accuracy": final_test["accuracy"],
            "balanced_accuracy": final_test["balanced_accuracy"],
            "macro_f1": final_test["macro_f1"],
            "per_class": final_test["per_class"],
            "snr_breakdown": final_test["snr_breakdown"],
            "dsp_baseline": final_test["dsp_baseline"],
        },
        "onnx": {
            "opset": onnx_info["opset"],
            "size_bytes": onnx_info["onnx_size_bytes"],
            "parity_passed": parity["passed"],
            "max_abs_diff": parity["max_abs_diff"],
            "batch1_max_abs_diff": parity["batch1_max_abs_diff"],
        },
        "latency_batch1_cpu": latency,
        "exported_bundle_dir": bundle["export_dir"],
        "total_runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_summary = ROOT_DIR / "examples" / "demo_results_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[demo] Completed in {summary['total_runtime_seconds']}s! Summary saved to {out_summary}")


if __name__ == "__main__":
    main()
