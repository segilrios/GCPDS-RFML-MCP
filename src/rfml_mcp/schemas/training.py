"""Schemas for PyTorch training, resume, ablation, and execution."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from .common import ProfileBudget, StrictModel


class OptimizerConfig(StrictModel):
    """Optimizer configuration."""

    type: Literal["Adam", "AdamW", "SGD", "RMSprop"] = "AdamW"
    lr: float = Field(default=0.001, gt=0.0, le=10.0)
    weight_decay: float = Field(default=0.0001, ge=0.0, le=1.0)
    momentum: float = Field(default=0.9, ge=0.0, lt=1.0)
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = Field(default=1e-8, gt=0.0)


class SchedulerConfig(StrictModel):
    """Learning rate scheduler configuration."""

    type: Literal["none", "StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"] = "CosineAnnealingLR"
    step_size: int = Field(default=5, ge=1, le=500)
    gamma: float = Field(default=0.5, gt=0.0, le=1.0)
    eta_min: float = Field(default=1e-5, ge=0.0, le=1.0)
    patience: int = Field(default=3, ge=1, le=100)
    factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    monitor: Literal["val_loss", "val_macro_f1"] = "val_loss"


class LossConfig(StrictModel):
    """Loss configuration for classification."""

    type: Literal["CrossEntropyLoss"] = "CrossEntropyLoss"
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    use_class_weights: bool = False


class EarlyStoppingConfig(StrictModel):
    """Early stopping configuration."""

    enabled: bool = True
    monitor: Literal["val_loss", "val_macro_f1", "val_accuracy"] = "val_loss"
    mode: Literal["min", "max"] = "min"
    patience: int = Field(default=5, ge=1, le=100)
    min_delta: float = Field(default=1e-4, ge=0.0)


class TrainingConfig(StrictModel):
    """Complete declarative training configuration."""

    schema_version: str = "1.0"
    dataset_id: str = Field(min_length=1, max_length=80)
    model_id: str = Field(min_length=1, max_length=80)
    profile: Literal["course", "experimental"] = "course"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    epochs: int = Field(default=20, ge=1, le=500)
    batch_size: int = Field(default=128, ge=1, le=2048)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["fp32", "amp"] = "fp32"
    num_workers: int = Field(default=0, ge=0, le=8)
    shuffle: bool = True
    prefetch_factor: int | None = Field(default=None, ge=1, le=16)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    gradient_clip_norm: float | None = Field(default=1.0, gt=0.0, le=100.0)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    checkpoint_every: int = Field(default=1, ge=1, le=100)
    budget: ProfileBudget = Field(default_factory=ProfileBudget)
    deterministic: bool = True

    @model_validator(mode="after")
    def _validate_consistency(self) -> "TrainingConfig":
        if self.num_workers == 0 and self.prefetch_factor is not None:
            raise ValueError("prefetch_factor cannot be set when num_workers == 0")
        if self.profile == "course":
            if self.epochs > 20:
                raise ValueError("Course profile enforces epochs <= 20")
            if self.batch_size > 256:
                raise ValueError("Course profile enforces batch_size <= 256")
            if self.budget.max_parameters > 250_000:
                raise ValueError("Course profile enforces max_parameters <= 250000")
            if self.budget.max_runtime_seconds > 7200:
                raise ValueError("Course profile enforces max_runtime_seconds <= 7200")
        return self


class ResumeOverrides(StrictModel):
    """Allowed modifications when resuming from a saved epoch checkpoint."""

    additional_epochs: int | None = Field(default=None, ge=1, le=200)
    lr: float | None = Field(default=None, gt=0.0, le=10.0)
    early_stopping_patience: int | None = Field(default=None, ge=1, le=100)
    max_runtime_seconds: int | None = Field(default=None, ge=10, le=28_800)


class AblationRequest(StrictModel):
    """Controlled single-factor ablation request."""

    experiment_config_id: str = Field(min_length=1, max_length=80)
    factor: Literal[
        "optimizer.lr",
        "optimizer.type",
        "batch_size",
        "loss.label_smoothing",
        "gradient_clip_norm",
        "seed",
    ]
    values: list[Any] = Field(min_length=2, max_length=12)
    wait: bool = True
