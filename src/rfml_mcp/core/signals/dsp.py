"""Configurable DSP operations, representations, and physical RF augmentations."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sp_signal

from rfml_mcp.schemas import AugmentationConfig, STFTConfig


def separate_iq(complex_samples: np.ndarray) -> np.ndarray:
    """Convert complex 1D array [T] to float32 [2, T] with I=ch0, Q=ch1."""
    arr = np.asarray(complex_samples)
    if arr.ndim != 1 or not np.iscomplexobj(arr):
        raise ValueError("Expected 1D complex array")
    iq = np.stack([arr.real.astype(np.float32), arr.imag.astype(np.float32)], axis=0)
    return np.ascontiguousarray(iq, dtype=np.float32)


def joint_power_normalize(
    x: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize IQ signals by joint complex power P = mean(I^2 + Q^2), preserving original power.

    Works on [N, 2, L] or [2, L].
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] != 2:
            raise ValueError(f"Expected [2, L], got {arr.shape}")
        power = np.mean(np.sum(arr.astype(np.float64) ** 2, axis=0))
        scale = float(np.sqrt(max(power, eps)))
        return (arr / np.float32(scale)).astype(np.float32), np.asarray([power], dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1] == 2:
        power = np.mean(np.sum(arr.astype(np.float64) ** 2, axis=1), axis=1)  # [N]
        scale = np.sqrt(np.maximum(power, eps))[:, None, None].astype(np.float32)
        return (arr / scale).astype(np.float32), power.astype(np.float32)
    raise ValueError(f"Expected IQ shape [2, L] or [N, 2, L], got {arr.shape}")


def resample_iq(iq: np.ndarray, up: int, down: int) -> np.ndarray:
    """Anti-aliased polyphase rational resampling along the time axis."""
    if up < 1 or down < 1:
        raise ValueError("up and down must be >= 1")
    arr = np.asarray(iq, dtype=np.float32)
    out = sp_signal.resample_poly(arr, up=up, down=down, axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


def to_amplitude_phase(iq: np.ndarray, unwrap: bool = False) -> np.ndarray:
    """Convert IQ [N, 2, L] to [N, 2, L] where channel 0 is amplitude and channel 1 is phase."""
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 2:
        raise ValueError(f"Expected [N, 2, L], got {arr.shape}")
    amp = np.sqrt(arr[:, 0, :] ** 2 + arr[:, 1, :] ** 2)
    phase = np.arctan2(arr[:, 1, :], arr[:, 0, :])
    if unwrap:
        phase = np.unwrap(phase, axis=-1)
    return np.stack([amp, phase], axis=1).astype(np.float32)


def to_fft(iq: np.ndarray, mode: str = "magnitude") -> np.ndarray:
    """Convert IQ [N, 2, L] to centered FFT representation."""
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 2:
        raise ValueError(f"Expected [N, 2, L], got {arr.shape}")
    z = arr[:, 0, :] + 1j * arr[:, 1, :]
    spec = np.fft.fftshift(np.fft.fft(z, axis=-1), axes=-1)
    if mode == "magnitude":
        mag = np.abs(spec).astype(np.float32)[:, None, :]
        return mag
    if mode == "complex_2ch":
        return np.stack([spec.real.astype(np.float32), spec.imag.astype(np.float32)], axis=1)
    raise ValueError(f"Unsupported fft mode '{mode}'")


def to_stft(iq: np.ndarray, cfg: STFTConfig | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert IQ [N, 2, L] to two-sided STFT spectrogram [N, 1, F, T] float32."""
    cfg = cfg or STFTConfig()
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != 2:
        raise ValueError(f"Expected [N, 2, L], got {arr.shape}")
    z = arr[:, 0, :] + 1j * arr[:, 1, :]
    if cfg.center:
        pad = cfg.n_fft // 2
        z = np.pad(z, ((0, 0), (pad, pad)), mode="reflect")
    if z.shape[1] < cfg.n_fft:
        raise ValueError(
            f"Signal length ({z.shape[1]}) is smaller than STFT n_fft ({cfg.n_fft})"
        )
    win = sp_signal.get_window(cfg.window, cfg.n_fft, fftbins=True).astype(np.float32)
    noverlap = cfg.n_fft - cfg.hop_length
    if noverlap < 0:
        raise ValueError("hop_length must be <= n_fft")
    freqs, times, zxx = sp_signal.stft(
        z,
        fs=1.0,
        window=win,
        nperseg=cfg.n_fft,
        noverlap=noverlap,
        nfft=cfg.n_fft,
        return_onesided=False,
        boundary=None,
        padded=False,
        axis=-1,
    )
    if cfg.two_sided:
        zxx = np.fft.fftshift(zxx, axes=1)
        freqs = np.fft.fftshift(freqs)
    mag = np.abs(zxx)
    if cfg.scale == "log_power":
        out = np.log(mag**2 + cfg.eps)
    elif cfg.scale == "power":
        out = mag**2
    else:
        out = mag
    out = out[:, None, :, :].astype(np.float32)
    meta = {
        "n_fft": cfg.n_fft,
        "hop_length": cfg.hop_length,
        "window": cfg.window,
        "center": cfg.center,
        "scale": cfg.scale,
        "two_sided": cfg.two_sided,
        "freq_bins": int(out.shape[2]),
        "time_frames": int(out.shape[3]),
        "freq_min_norm": float(freqs[0]),
        "freq_max_norm": float(freqs[-1]),
    }
    return np.ascontiguousarray(out, dtype=np.float32), meta


def compute_signal_statistics(iq: np.ndarray, sample_rate_hz: float | None = None) -> dict[str, Any]:
    """Compute physical RF statistics over [2, T] or [N, 2, L]."""
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 2:
        flat_i = arr[0].astype(np.float64)
        flat_q = arr[1].astype(np.float64)
        num_samples = int(arr.shape[1])
        num_windows = None
    elif arr.ndim == 3 and arr.shape[1] == 2:
        flat_i = arr[:, 0, :].reshape(-1).astype(np.float64)
        flat_q = arr[:, 1, :].reshape(-1).astype(np.float64)
        num_samples = int(arr.shape[0] * arr.shape[2])
        num_windows = int(arr.shape[0])
    else:
        raise ValueError(f"Expected [2, T] or [N, 2, L], got {arr.shape}")

    inst_power = flat_i**2 + flat_q**2
    amp = np.sqrt(inst_power)
    mean_power = float(np.mean(inst_power))
    peak_amp = float(np.max(amp))
    rms_amp = float(np.sqrt(max(mean_power, 1e-30)))
    crest_factor = peak_amp / max(rms_amp, 1e-12)
    clipping_ratio = float(np.mean((np.abs(flat_i) >= 0.999) | (np.abs(flat_q) >= 0.999)))

    # Quick Welch PSD peak estimate on up to 65536 samples
    sample_cap = min(flat_i.size, 65536)
    z = flat_i[:sample_cap] + 1j * flat_q[:sample_cap]
    nperseg = min(1024, z.size)
    psd_peak_hz: float | None = None
    if nperseg >= 16:
        fs = float(sample_rate_hz) if sample_rate_hz else 1.0
        freqs, pxx = sp_signal.welch(z, fs=fs, nperseg=nperseg, return_onesided=False)
        freqs = np.fft.fftshift(freqs)
        pxx = np.fft.fftshift(pxx)
        if sample_rate_hz:
            psd_peak_hz = float(freqs[int(np.argmax(pxx))])

    return {
        "num_samples": num_samples,
        "num_windows": num_windows,
        "finite": bool(np.isfinite(flat_i).all() and np.isfinite(flat_q).all()),
        "power_mean": mean_power,
        "power_min": float(np.min(inst_power)),
        "power_max": float(np.max(inst_power)),
        "i_mean_dc": float(np.mean(flat_i)),
        "q_mean_dc": float(np.mean(flat_q)),
        "i_std": float(np.std(flat_i)),
        "q_std": float(np.std(flat_q)),
        "peak_amplitude": peak_amp,
        "crest_factor": float(crest_factor),
        "clipping_ratio_at_1": clipping_ratio,
        "psd_peak_hz": psd_peak_hz,
    }


def apply_augmentations(
    iq: np.ndarray,
    cfg: AugmentationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply physical RF augmentations to IQ tensor [N, 2, L] or [2, L] (train-only)."""
    arr = np.asarray(iq, dtype=np.float32).copy()
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != 2:
        raise ValueError(f"Expected IQ [N, 2, L] or [2, L], got {arr.shape}")

    n, _, length = arr.shape
    z = arr[:, 0, :] + 1j * arr[:, 1, :]

    for idx in range(n):
        if rng.random() > cfg.p:
            continue
        sig = z[idx].astype(np.complex128)
        if cfg.phase_rotation_rad is not None and cfg.phase_rotation_rad > 0:
            phi = rng.uniform(-cfg.phase_rotation_rad, cfg.phase_rotation_rad)
            sig = sig * np.exp(1j * phi)
        if cfg.cfo_hz_max is not None and cfg.cfo_hz_max > 0:
            fs = cfg.sample_rate_hz or 1_000_000.0
            df = rng.uniform(-cfg.cfo_hz_max, cfg.cfo_hz_max)
            t_n = np.arange(length, dtype=np.float64)
            sig = sig * np.exp(1j * 2.0 * np.pi * df * t_n / fs)
        if cfg.gain_db_range is not None:
            g_db = rng.uniform(cfg.gain_db_range[0], cfg.gain_db_range[1])
            sig = sig * (10.0 ** (g_db / 20.0))
        if cfg.iq_gain_imbalance_db is not None or cfg.iq_phase_imbalance_deg is not None:
            g_imb = 10.0 ** (
                rng.uniform(-(cfg.iq_gain_imbalance_db or 0.0), cfg.iq_gain_imbalance_db or 0.0) / 20.0
            )
            p_imb = np.deg2rad(
                rng.uniform(-(cfg.iq_phase_imbalance_deg or 0.0), cfg.iq_phase_imbalance_deg or 0.0)
            )
            i_ch = sig.real * g_imb
            q_ch = sig.imag * np.cos(p_imb) + sig.real * np.sin(p_imb)
            sig = i_ch + 1j * q_ch
        if cfg.multipath_taps is not None and cfg.multipath_taps > 1:
            max_d = cfg.multipath_max_delay or 4
            ir = np.zeros(max_d + 1, dtype=np.complex128)
            ir[0] = 1.0 + 0j
            delays = rng.choice(np.arange(1, max_d + 1), size=min(cfg.multipath_taps - 1, max_d), replace=False)
            for d in delays:
                amp = rng.uniform(0.05, 0.35)
                ph = rng.uniform(-np.pi, np.pi)
                ir[d] = amp * np.exp(1j * ph)
            ir = ir / np.sqrt(np.sum(np.abs(ir) ** 2))
            sig = np.convolve(sig, ir, mode="same")
        if cfg.awgn_snr_db_range is not None:
            if not cfg.input_is_clean:
                # Apply incremental noise relative to signal power conservatively
                pass
            snr_db = rng.uniform(cfg.awgn_snr_db_range[0], cfg.awgn_snr_db_range[1])
            p_sig = float(np.mean(np.abs(sig) ** 2))
            if p_sig > 0:
                p_noise = p_sig / (10.0 ** (snr_db / 10.0))
                sigma = np.sqrt(p_noise / 2.0)
                noise = rng.normal(0.0, sigma, size=length) + 1j * rng.normal(0.0, sigma, size=length)
                sig = sig + noise
        z[idx] = sig.astype(np.complex64)

    out = np.stack([z.real.astype(np.float32), z.imag.astype(np.float32)], axis=1)
    return out[0] if single else out
