"""Schemas for signal ingestion, manifests, DSP, and validation."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import StrictModel

SignalFormat = Literal["sigmf", "npz", "npy", "raw", "hdf5", "csv"]
IQDtype = Literal["cf32_le", "cf32_be", "ci16_le", "ci16_be", "ci8", "cf64_le", "float32_iq"]
SNRSource = Literal["simulation", "measured", "estimated", "unknown"]


class PulseShapingSpec(StrictModel):
    """Pulse shaping metadata."""

    type: str = Field(default="RRC", max_length=64)
    rolloff: float | None = Field(default=None, ge=0.0, le=1.0)


class CaptureManifest(StrictModel):
    """Sidecar metadata contract for RF captures."""

    schema_version: str = "1.0"
    capture_id: str | None = Field(default=None, max_length=80)
    session_id: str | None = Field(default=None, max_length=120)
    source: str = Field(default="gnuradio", max_length=80)
    data_path: str | None = Field(default=None, max_length=512)
    metadata_path: str | None = Field(default=None, max_length=512)
    dtype: IQDtype | None = None
    iq_order: Literal["iq", "qi"] = "iq"
    sample_rate_hz: float | None = Field(default=None, gt=0.0)
    center_frequency_hz: float | None = None
    sample_count: int | None = Field(default=None, ge=1)
    modulation: str | None = Field(default=None, max_length=64)
    snr_db: float | None = None
    snr_source: SNRSource = "unknown"
    samples_per_symbol: int | None = Field(default=None, ge=1)
    pulse_shaping: PulseShapingSpec | None = None
    seed: int | None = Field(default=None, ge=0)
    dataset_key: str | None = Field(default=None, max_length=128)
    i_column: str | None = Field(default=None, max_length=64)
    q_column: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=1000)


class SignalImportRequest(StrictModel):
    """Request to import a signal file inside RFML_WORKSPACE."""

    relative_path: str = Field(min_length=1, max_length=512)
    format: SignalFormat | None = None
    manifest: CaptureManifest | None = None
    manifest_path: str | None = Field(default=None, max_length=512)


class ResampleConfig(StrictModel):
    """Anti-aliased rational resampling parameters."""

    up: int = Field(ge=1, le=256)
    down: int = Field(ge=1, le=256)


class STFTConfig(StrictModel):
    """STFT representation configuration."""

    n_fft: int = Field(default=64, ge=8, le=4096)
    hop_length: int = Field(default=16, ge=1, le=2048)
    window: Literal["hann", "hamming", "blackman", "boxcar"] = "hann"
    center: bool = False
    scale: Literal["log_power", "power", "magnitude"] = "log_power"
    two_sided: bool = True
    eps: float = Field(default=1e-12, gt=0.0)


class AugmentationConfig(StrictModel):
    """Train-only physical RF data augmentation parameters."""

    phase_rotation_rad: float | None = Field(default=None, ge=0.0, le=3.141592653589793)
    cfo_hz_max: float | None = Field(default=None, ge=0.0)
    sample_rate_hz: float | None = Field(default=None, gt=0.0)
    gain_db_range: tuple[float, float] | None = None
    awgn_snr_db_range: tuple[float, float] | None = None
    input_is_clean: bool = False
    iq_gain_imbalance_db: float | None = Field(default=None, ge=0.0, le=6.0)
    iq_phase_imbalance_deg: float | None = Field(default=None, ge=0.0, le=30.0)
    multipath_taps: int | None = Field(default=None, ge=1, le=16)
    multipath_max_delay: int | None = Field(default=None, ge=1, le=16)
    p: float = Field(default=0.5, ge=0.0, le=1.0)
