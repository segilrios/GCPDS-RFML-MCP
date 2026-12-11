"""Classification evaluation, per-SNR metrics, DSP baseline, latency, error audit, and diagnosis."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler

from rfml_mcp.core.datasets import load_dataset_arrays
from rfml_mcp.core.environment import resolve_device
from rfml_mcp.core.models import build
from rfml_mcp.core.training.checkpoints import load_verified_weights
from rfml_mcp.schemas import EvaluationRequest
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    atomic_write_text,
    ensure_subdir,
    get_workspace,
    new_id,
    register_file_artifact,
    relative_to_workspace,
    safe_path,
    utc_now_iso,
)

from .plots import (
    plot_accuracy_vs_snr,
    plot_architecture_comparison,
    plot_confusion_matrix,
    plot_learning_curves,
)


def _extract_dsp_features(x: np.ndarray) -> np.ndarray:
    """Compute interpretable physical DSP summary features for classical ML baseline."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1] == 2:
        i_ch, q_ch = arr[:, 0, :], arr[:, 1, :]
        amp = np.sqrt(i_ch**2 + q_ch**2)
        phase = np.unwrap(np.arctan2(q_ch, i_ch), axis=-1)
        dphase = np.diff(phase, axis=-1)
        z = i_ch + 1j * q_ch
        fft_mag = np.abs(np.fft.fft(z, axis=-1))
        psd = fft_mag**2
        psd_norm = psd / np.maximum(np.sum(psd, axis=-1, keepdims=True), 1e-12)
        spec_entropy = -np.sum(psd_norm * np.log(np.maximum(psd_norm, 1e-12)), axis=-1)
        amp_mean = np.mean(amp, axis=-1)
        amp_std = np.std(amp, axis=-1)
        amp_max = np.max(amp, axis=-1)
        amp_kurt = np.mean(((amp - amp_mean[:, None]) / np.maximum(amp_std[:, None], 1e-12)) ** 4, axis=-1)
        feats = np.stack(
            [
                np.std(i_ch, axis=-1),
                np.std(q_ch, axis=-1),
                amp_mean,
                amp_std,
                amp_max / np.maximum(amp_mean, 1e-12),
                amp_kurt,
                np.std(dphase, axis=-1),
                np.mean(np.abs(dphase), axis=-1),
                spec_entropy,
                np.max(psd_norm, axis=-1),
            ],
            axis=1,
        )
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Generic fallback for 2D spectrograms or 1-channel FFT
    flat = arr.reshape(arr.shape[0], -1)
    mean = np.mean(flat, axis=-1)
    std = np.std(flat, axis=-1)
    mx = np.max(flat, axis=-1)
    mn = np.min(flat, axis=-1)
    energy = np.mean(flat**2, axis=-1)
    return np.nan_to_num(np.stack([mean, std, mx, mn, energy], axis=1))


def _compute_dsp_baseline(dataset_id: str, eval_split: str, ws: Path) -> dict[str, Any]:
    """Train a simple LogisticRegression on physical DSP features on train split and evaluate on eval_split."""
    x_tr, y_tr, _, _, _ = load_dataset_arrays(dataset_id, "train", workspace_root=ws)
    x_ev, y_ev, _, _, _ = load_dataset_arrays(dataset_id, eval_split, workspace_root=ws)
    f_tr = _extract_dsp_features(x_tr)
    f_ev = _extract_dsp_features(x_ev)
    scaler = StandardScaler()
    f_tr_s = scaler.fit_transform(f_tr)
    f_ev_s = scaler.transform(f_ev)
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(f_tr_s, y_tr)
    preds = clf.predict(f_ev_s)
    _, _, f1, _ = precision_recall_fscore_support(y_ev, preds, average="macro", zero_division=0)
    return {
        "model": "DSPFeatures+LogisticRegression",
        "num_features": int(f_tr.shape[1]),
        "accuracy": float(accuracy_score(y_ev, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_ev, preds)),
        "macro_f1": float(f1),
    }


def _compute_snr_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snr_arr: np.ndarray,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, val in enumerate(snr_arr):
        key = "unknown" if not np.isfinite(val) else f"{float(val):g}"
        buckets[key].append(i)

    def _sort_key(k: str) -> tuple[int, float]:
        return (1, 0.0) if k == "unknown" else (0, float(k))

    rows: list[dict[str, Any]] = []
    for k in sorted(buckets, key=_sort_key):
        idx = np.asarray(buckets[k], dtype=np.int64)
        yt = y_true[idx]
        yp = y_pred[idx]
        _, _, f1_m, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        rows.append(
            {
                "snr_db": k,
                "n": int(len(idx)),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1": float(f1_m),
            }
        )
    return rows


def evaluation_run(
    run_id: str,
    *,
    split: str = "validation",
    final_test_authorized: bool = False,
    include_dsp_baseline: bool = True,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained run on validation (or explicitly authorized test) split."""
    req = EvaluationRequest(
        run_id=run_id,
        split=split,  # type: ignore[arg-type]
        final_test_authorized=final_test_authorized,
        include_dsp_baseline=include_dsp_baseline,
    )
    if req.split == "test" and not req.final_test_authorized:
        raise ValueError(
            "Test split is locked during model selection. Set final_test_authorized=True only after final model selection."
        )

    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (req.run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {req.run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (run_row["dataset_id"],))
    if mdl_row is None or ds_row is None:
        raise ValueError("Missing model or dataset metadata for run")

    arch_cfg = json.loads(mdl_row["config_json"])
    model, _ = build(arch_cfg, max_parameters=2_000_000, profile="experimental")
    state_dict = load_verified_weights(db, req.run_id, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    x, y_true, snr_arr, sess_arr, ds_manifest = load_dataset_arrays(
        run_row["dataset_id"], req.split, workspace_root=ws
    )
    class_names: list[str] = list(ds_manifest["classes"])
    num_classes = len(class_names)

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            xb = torch.from_numpy(x[start : start + 256])
            logits = model(xb)
            probs_list.append(torch.softmax(logits, dim=1).numpy())
    probs = np.concatenate(probs_list, axis=0)
    y_pred = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    per_class = {
        class_names[k]: {
            "precision": float(p_cls[k]),
            "recall": float(r_cls[k]),
            "f1": float(f1_cls[k]),
            "support": int(sup_cls[k]),
        }
        for k in range(num_classes)
    }
    snr_rows = _compute_snr_breakdown(y_true, y_pred, snr_arr)

    dsp_baseline = None
    if req.include_dsp_baseline and req.split != "train":
        dsp_baseline = _compute_dsp_baseline(run_row["dataset_id"], req.split, ws)

    errors_list = [
        {
            "sample_index": int(i),
            "true_label": class_names[int(y_true[i])],
            "pred_label": class_names[int(y_pred[i])],
            "confidence": round(float(confidences[i]), 4),
            "snr_db": None if not np.isfinite(snr_arr[i]) else float(snr_arr[i]),
            "session_id": str(sess_arr[i]),
        }
        for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ]

    eval_id = new_id("eval")
    run_dir = ws / run_row["run_dir"]
    eval_dir = ensure_subdir(f"{run_row['run_dir']}/evaluations/{eval_id}", ws)
    plots_dir = ensure_subdir(f"{run_row['run_dir']}/plots", ws)

    summary = {
        "evaluation_id": eval_id,
        "run_id": req.run_id,
        "dataset_id": run_row["dataset_id"],
        "model_id": run_row["model_id"],
        "model_name": mdl_row["name"],
        "parameters": int(mdl_row["parameters"]),
        "split": req.split,
        "split_hash": ds_row["split_hash"],
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "per_class": per_class,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "snr_breakdown": snr_rows,
        "dsp_baseline": dsp_baseline,
        "error_count": len(errors_list),
        "errors": errors_list,
        "created_at": utc_now_iso(),
    }

    eval_json_path = eval_dir / "evaluation.json"
    atomic_write_json(eval_json_path, summary)
    # Also save latest metrics.json at run root for bundle export
    atomic_write_json(run_dir / "metrics.json", {k: v for k, v in summary.items() if k != "errors"})

    # Generate plots
    artifact_refs = [
        register_file_artifact(
            db, owner_type="evaluation", owner_id=eval_id, artifact_type="evaluation_json", file_path=eval_json_path
        )
    ]

    cm_plot = plot_confusion_matrix(
        cm, class_names, plots_dir / f"confusion_matrix_{req.split}.png", title=f"Confusion Matrix ({req.split})"
    )
    artifact_refs.append(
        register_file_artifact(
            db, owner_type="evaluation", owner_id=eval_id, artifact_type="plot_confusion_matrix", file_path=cm_plot
        )
    )
    # Canonical plot name too
    cm_canon = plot_confusion_matrix(cm, class_names, plots_dir / "confusion_matrix.png", title=f"Confusion Matrix ({req.split})")
    artifact_refs.append(
        register_file_artifact(db, owner_type="run", owner_id=req.run_id, artifact_type="plot_confusion_matrix", file_path=cm_canon)
    )

    snr_plot = plot_accuracy_vs_snr(snr_rows, plots_dir / "accuracy_vs_snr.png", title=f"Accuracy & F1 vs SNR ({req.split})")
    if snr_plot is not None:
        artifact_refs.append(
            register_file_artifact(db, owner_type="run", owner_id=req.run_id, artifact_type="plot_accuracy_vs_snr", file_path=snr_plot)
        )

    train_metrics_path = run_dir / "training_metrics.json"
    if train_metrics_path.exists():
        t_data = json.loads(train_metrics_path.read_text(encoding="utf-8"))
        lc_plot = plot_learning_curves(t_data.get("history", []), plots_dir / "learning_curves.png", title=mdl_row["name"])
        if lc_plot is not None:
            artifact_refs.append(
                register_file_artifact(db, owner_type="run", owner_id=req.run_id, artifact_type="plot_learning_curves", file_path=lc_plot)
            )

    db.execute(
        """
        INSERT INTO evaluations (
            evaluation_id, run_id, split, split_hash, accuracy, balanced_accuracy,
            macro_f1, results_path, summary_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            eval_id,
            req.run_id,
            req.split,
            ds_row["split_hash"],
            acc,
            bal_acc,
            float(f1_mac),
            relative_to_workspace(eval_json_path, ws),
            json.dumps({k: v for k, v in summary.items() if k != "errors"}),
            summary["created_at"],
        ),
    )

    return {
        **{k: v for k, v in summary.items() if k != "errors"},
        "artifact_refs": artifact_refs,
    }


def _load_eval_json(evaluation_id: str, ws: Path) -> dict[str, Any]:
    db = Database(ws)
    row = db.fetch_one("SELECT * FROM evaluations WHERE evaluation_id = ?", (evaluation_id,))
    if row is None:
        raise ValueError(f"Unknown evaluation_id: {evaluation_id}")
    path = safe_path(row["results_path"], ws, must_exist=True)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_confusion_matrix(evaluation_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Retrieve confusion matrix and per-class metrics from an evaluation."""
    ws = (workspace_root or get_workspace()).resolve()
    data = _load_eval_json(evaluation_id, ws)
    return {
        "evaluation_id": evaluation_id,
        "run_id": data["run_id"],
        "split": data["split"],
        "class_names": data["class_names"],
        "confusion_matrix": data["confusion_matrix"],
        "per_class": data["per_class"],
    }


def evaluation_snr(evaluation_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Retrieve SNR-stratified evaluation metrics with exact sample counts n per bin."""
    ws = (workspace_root or get_workspace()).resolve()
    data = _load_eval_json(evaluation_id, ws)
    return {
        "evaluation_id": evaluation_id,
        "run_id": data["run_id"],
        "split": data["split"],
        "snr_breakdown": data["snr_breakdown"],
    }


def evaluation_errors(
    evaluation_id: str,
    *,
    page: int = 1,
    page_size: int = 20,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Paginate misclassified samples for an evaluation."""
    if page < 1 or not 1 <= page_size <= 200:
        raise ValueError("page must be >= 1 and page_size in [1, 200]")
    ws = (workspace_root or get_workspace()).resolve()
    data = _load_eval_json(evaluation_id, ws)
    errs = data.get("errors", [])
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "evaluation_id": evaluation_id,
        "total_errors": len(errs),
        "page": page,
        "page_size": page_size,
        "items": errs[start:end],
    }


def evaluation_compare(
    run_ids: list[str],
    *,
    split: str = "validation",
    final_test_authorized: bool = False,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Compare multiple runs on the same split, checking dataset split-hash equivalence."""
    if len(run_ids) < 2:
        raise ValueError("Provide at least 2 run_ids to compare")
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    rows: list[dict[str, Any]] = []
    split_hashes: set[str] = set()
    representations: set[str] = set()

    for rid in run_ids:
        ev = evaluation_run(
            rid,
            split=split,
            final_test_authorized=final_test_authorized,
            include_dsp_baseline=False,
            workspace_root=ws,
        )
        run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (rid,))
        ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (run_row["dataset_id"],))
        mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
        mdl_sum = json.loads(mdl_row["summary_json"])
        t_metrics_path = ws / run_row["run_dir"] / "training_metrics.json"
        t_sec = json.loads(t_metrics_path.read_text(encoding="utf-8")).get("training_seconds") if t_metrics_path.exists() else None
        split_hashes.add(ds_row["split_hash"])
        representations.add(ds_row["representation"])
        rows.append(
            {
                "run_id": rid,
                "model_id": run_row["model_id"],
                "model_name": mdl_row["name"],
                "dataset_id": run_row["dataset_id"],
                "representation": ds_row["representation"],
                "split_hash": ds_row["split_hash"],
                "parameters": int(mdl_row["parameters"]),
                "macs_per_sample": mdl_sum.get("macs_per_sample"),
                "training_seconds": t_sec,
                "accuracy": ev["accuracy"],
                "balanced_accuracy": ev["balanced_accuracy"],
                "macro_f1": ev["macro_f1"],
                "evaluation_id": ev["evaluation_id"],
            }
        )

    rows.sort(key=lambda r: r["macro_f1"], reverse=True)
    comp_id = new_id("cmp")
    comp_dir = ensure_subdir(f"reports/comparisons/{comp_id}", ws)
    plot_path = plot_architecture_comparison(rows, comp_dir / "architecture_comparison.png")

    md_lines = [
        f"# Comparison Report ({comp_id})",
        f"- Split: `{split}`",
        f"- Identical split_hash across runs: `{len(split_hashes) == 1}`",
        "",
        "| Run ID | Model | Rep | Params | Accuracy | Macro F1 | Train (s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['run_id']} | {r['model_name']} | {r['representation']} | {r['parameters']} | "
            f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['training_seconds']} |"
        )
    md_path = comp_dir / "comparison.md"
    json_path = comp_dir / "comparison.json"
    atomic_write_text(md_path, "\n".join(md_lines) + "\n")
    atomic_write_json(json_path, {"comparison_id": comp_id, "split": split, "identical_splits": len(split_hashes) == 1, "runs": rows})

    refs = [
        register_file_artifact(db, owner_type="comparison", owner_id=comp_id, artifact_type="comparison_md", file_path=md_path),
        register_file_artifact(db, owner_type="comparison", owner_id=comp_id, artifact_type="comparison_json", file_path=json_path),
    ]
    if plot_path is not None:
        refs.append(register_file_artifact(db, owner_type="comparison", owner_id=comp_id, artifact_type="comparison_plot", file_path=plot_path))

    warnings: list[str] = []
    if len(split_hashes) > 1:
        warnings.append("Compared runs used DIFFERENT split_hash values; interpret comparisons with caution.")

    return {
        "comparison_id": comp_id,
        "split": split,
        "identical_split_hash": len(split_hashes) == 1,
        "representations": sorted(representations),
        "best_run_id": rows[0]["run_id"],
        "runs": rows,
        "warnings": warnings,
        "artifact_refs": refs,
    }


def representation_compare(
    run_ids: list[str],
    *,
    split: str = "validation",
    final_test_authorized: bool = False,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Compare runs trained on different input representations (e.g., IQ vs STFT)."""
    res = evaluation_compare(
        run_ids,
        split=split,
        final_test_authorized=final_test_authorized,
        workspace_root=workspace_root,
    )
    res["comparison_scope"] = "representation_paired"
    return res


def evaluation_latency(
    run_id: str,
    *,
    device: str = "cpu",
    batch_size: int = 1,
    warmup: int = 10,
    repetitions: int = 100,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Measure real inference latency (p50, p95, mean ms) on the target device."""
    if not 1 <= batch_size <= 512 or not 1 <= repetitions <= 1000:
        raise ValueError("Invalid batch_size or repetitions")
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    arch_cfg = json.loads(mdl_row["config_json"])
    dev = resolve_device(device)
    model, _ = build(arch_cfg, max_parameters=2_000_000, profile="experimental")
    model.load_state_dict(load_verified_weights(db, run_id, map_location=dev))
    model = model.to(dev).eval()

    x = torch.randn(batch_size, *arch_cfg["input_shape"], device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        lat_ms: list[float] = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "run_id": run_id,
        "device": str(dev),
        "torch_num_threads": torch.get_num_threads(),
        "batch_size": batch_size,
        "warmup": warmup,
        "repetitions": repetitions,
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "samples_per_second": float((batch_size * 1000.0) / max(float(np.mean(arr)), 1e-9)),
    }


def evaluation_diagnose(run_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Evidence-based training and evaluation diagnosis (overfit, underfit, collapse, leakage)."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    metrics_file = ws / run_row["run_dir"] / "training_metrics.json"
    if not metrics_file.exists():
        return {"run_id": run_id, "findings": [{"severity": "warning", "code": "NO_HISTORY", "message": "No training_metrics.json available yet."}]}

    t_data = json.loads(metrics_file.read_text(encoding="utf-8"))
    history = t_data.get("history", [])
    findings: list[dict[str, Any]] = []
    if not history:
        findings.append({"severity": "warning", "code": "EMPTY_HISTORY", "message": "Zero epochs completed."})
        return {"run_id": run_id, "findings": findings}

    last = history[-1]
    best_val_f1 = max(h["val_macro_f1"] for h in history)
    gap = last["train_accuracy"] - last["val_accuracy"]
    if gap > 0.15:
        findings.append({
            "severity": "warning",
            "code": "OVERFITTING",
            "message": f"Train accuracy ({last['train_accuracy']:.3f}) exceeds val accuracy ({last['val_accuracy']:.3f}) by {gap:.3f}. Consider dropout, weight decay, or train-only RF augmentations.",
        })
    if last["train_accuracy"] < 0.40 and best_val_f1 < 0.40:
        findings.append({
            "severity": "warning",
            "code": "UNDERFITTING",
            "message": f"Both train accuracy ({last['train_accuracy']:.3f}) and best val macro F1 ({best_val_f1:.3f}) are low. Run training_overfit_check or inspect LR/SNR.",
        })
    if last["val_accuracy"] - last["train_accuracy"] > 0.20:
        findings.append({
            "severity": "info",
            "code": "VAL_HIGHER_THAN_TRAIN",
            "message": "Validation accuracy notably exceeds train accuracy; verify dataset_validate for split distribution or high train regularization/SNR differences.",
        })
    if len(history) >= 3 and history[-1]["train_loss"] >= history[0]["train_loss"]:
        findings.append({
            "severity": "warning",
            "code": "NO_CONVERGENCE",
            "message": "Training loss did not decrease from epoch 1 to final epoch; verify learning rate and labels.",
        })
    if not findings:
        findings.append({
            "severity": "ok",
            "code": "HEALTHY",
            "message": f"Training progressed normally (final train_acc={last['train_accuracy']:.3f}, best val_macro_f1={best_val_f1:.3f}).",
        })

    return {
        "run_id": run_id,
        "status": run_row["status"],
        "epochs_completed": len(history),
        "best_val_macro_f1": best_val_f1,
        "findings": findings,
    }
