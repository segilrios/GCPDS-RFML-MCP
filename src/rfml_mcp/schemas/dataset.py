"""Schemas for datasets, splitting, normalization, and representations."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .common import StrictModel
from .signal import AugmentationConfig, ResampleConfig, STFTConfig

RepresentationType = Literal["iq", "amplitude_phase", "fft", "stft"]
NormalizationMethod = Literal["joint_power", "standard_train", "none"]
BalanceMethod = Literal["none", "class_weights", "oversample_train", "undersample_train"]
TailPolicy = Literal["drop", "zero_pad"]


class SplitFractions(StrictModel):
    """Train/validation/test split fractions."""

    train: float = Field(default=0.70, gt=0.0, lt=1.0)
    validation: float = Field(default=0.15, gt=0.0, lt=1.0)
    test: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> "SplitFractions":
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.6f}")
        return self


class DatasetCreateRequest(StrictModel):
    """Request to build a versioned, leakage-free RF dataset from imported captures."""

    name: str = Field(min_length=1, max_length=80)
    capture_ids: list[str] = Field(min_length=1, max_length=2000)
    window_length: int = Field(default=128, ge=16, le=16384)
    hop: int = Field(default=128, ge=1, le=16384)
    tail_policy: TailPolicy = "drop"
    split: SplitFractions = Field(default_factory=SplitFractions)
    split_strategy: Literal["session_stratified", "session_random"] = "session_stratified"
    representation: RepresentationType = "iq"
    stft_config: STFTConfig | None = None
    fft_mode: Literal["magnitude", "complex_2ch"] = "magnitude"
    unwrap_phase: bool = False
    resample: ResampleConfig | None = None
    normalization: NormalizationMethod = "joint_power"
    normalization_eps: float = Field(default=1e-12, gt=0.0)
    balance: BalanceMethod = "none"
    augmentations: AugmentationConfig | None = None
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    max_windows: int = Field(default=500_000, ge=1, le=2_000_000)
