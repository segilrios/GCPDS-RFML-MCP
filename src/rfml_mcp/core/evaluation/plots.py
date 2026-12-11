"""Evaluation plots (Matplotlib Agg) for learning curves, confusion matrices, SNR, and comparisons."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(history: list[dict[str, Any]], out_path: Path, title: str = "Learning Curves") -> Path | None:
    """Plot train/val loss and accuracy/F1 across epochs."""
    if not history:
        return None
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_accuracy"] for h in history]
    va_acc = [h["val_accuracy"] for h in history]
    va_f1 = [h["val_macro_f1"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    ax1.plot(epochs, tr_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, va_loss, marker="s", label="Val Loss")
    ax1.set_title(f"{title} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, tr_acc, marker="o", label="Train Acc")
    ax2.plot(epochs, va_acc, marker="s", label="Val Acc")
    ax2.plot(epochs, va_f1, marker="^", linestyle="--", label="Val Macro F1")
    ax2.set_title(f"{title} - Accuracy & F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Plot annotated confusion matrix."""
    mat = np.asarray(cm, dtype=np.int64)
    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    norm = mat / row_sums

    fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{mat[i, j]}\n({norm[i, j]:.1%})", ha="center", va="center", color=color, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_accuracy_vs_snr(
    snr_rows: list[dict[str, Any]],
    out_path: Path,
    title: str = "Performance vs SNR (dB)",
) -> Path | None:
    """Plot accuracy and macro-F1 versus numeric SNR bins."""
    numeric = [r for r in snr_rows if r["snr_db"] != "unknown"]
    if not numeric:
        return None
    numeric.sort(key=lambda r: float(r["snr_db"]))
    snrs = [float(r["snr_db"]) for r in numeric]
    accs = [r["accuracy"] for r in numeric]
    f1s = [r["macro_f1"] for r in numeric]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    ax.plot(snrs, accs, marker="o", label="Accuracy")
    ax.plot(snrs, f1s, marker="s", linestyle="--", label="Macro F1")
    ax.set_title(title)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_architecture_comparison(
    rows: list[dict[str, Any]],
    out_path: Path,
    title: str = "Architecture Comparison",
) -> Path | None:
    """Plot macro-F1 vs parameter count across evaluated runs."""
    if not rows:
        return None
    names = [r.get("model_name", r["run_id"]) for r in rows]
    f1s = [r["macro_f1"] for r in rows]
    params = [r["parameters"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=130)
    y_pos = np.arange(len(names))
    ax1.barh(y_pos, f1s, color="#2b6cb0")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlim(0.0, 1.05)
    ax1.set_xlabel("Macro F1")
    ax1.set_title(f"{title} - Macro F1")
    ax1.grid(True, axis="x", alpha=0.3)

    ax2.scatter(params, f1s, s=70, color="#c53030")
    for name, p, f in zip(names, params, f1s):
        ax2.annotate(name, (p, f), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("Trainable/Total Parameters")
    ax2.set_ylabel("Macro F1")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("F1 vs Parameter Count")
    ax2.grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
