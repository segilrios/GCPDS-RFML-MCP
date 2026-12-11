"""Evaluation metrics, comparison, latency, diagnostics, and plotting exports."""
from .manager import (
    evaluation_compare,
    evaluation_confusion_matrix,
    evaluation_diagnose,
    evaluation_errors,
    evaluation_latency,
    evaluation_run,
    evaluation_snr,
    representation_compare,
)
from .plots import (
    plot_accuracy_vs_snr,
    plot_architecture_comparison,
    plot_confusion_matrix,
    plot_learning_curves,
)

__all__ = [
    "evaluation_compare",
    "evaluation_confusion_matrix",
    "evaluation_diagnose",
    "evaluation_errors",
    "evaluation_latency",
    "evaluation_run",
    "evaluation_snr",
    "plot_accuracy_vs_snr",
    "plot_architecture_comparison",
    "plot_confusion_matrix",
    "plot_learning_curves",
    "representation_compare",
]
