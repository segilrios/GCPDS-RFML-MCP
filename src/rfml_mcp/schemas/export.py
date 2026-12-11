"""Schemas for evaluation, optimization, and export."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .common import StrictModel


class EvaluationRequest(StrictModel):
    """Evaluation request enforcing test-set lock by default."""

    run_id: str = Field(min_length=1, max_length=80)
    split: Literal["train", "validation", "test"] = "validation"
    final_test_authorized: bool = False
    include_dsp_baseline: bool = True


class SearchDimension(StrictModel):
    """Single Optuna search space dimension."""

    type: Literal["float", "int", "categorical"]
    low: float | int | None = None
    high: float | int | None = None
    log: bool = False
    step: float | int | None = None
    choices: list[Any] | None = None


class OptimizationCreateRequest(StrictModel):
    """Bounded Optuna hyperparameter/architecture search definition."""

    name: str = Field(default="optuna_study", min_length=1, max_length=80)
    base_experiment_config_id: str = Field(min_length=1, max_length=80)
    objective: Literal["val_macro_f1", "val_accuracy", "val_loss"] = "val_macro_f1"
    direction: Literal["maximize", "minimize"] = "maximize"
    n_trials: int = Field(default=10, ge=1, le=100)
    total_runtime_seconds: int = Field(default=1800, ge=10, le=14400)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    search_space: dict[str, SearchDimension] = Field(min_length=1, max_length=16)
    template_name: str | None = Field(default=None, max_length=64)


class OnnxExportRequest(StrictModel):
    """ONNX export parameters."""

    run_id: str = Field(min_length=1, max_length=80)
    opset: int = Field(default=18, ge=14, le=21)
    dynamic_batch: bool = True
    atol: float = Field(default=1e-5, gt=0.0, le=1e-1)
    rtol: float = Field(default=1e-4, gt=0.0, le=1e-1)
