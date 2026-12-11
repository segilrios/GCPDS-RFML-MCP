"""Signal ingestion (SigMF, NPZ, raw IQ, HDF5, CSV), DSP, and synthetic RF tests."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from rfml_mcp.core.signals import (
    apply_augmentations,
    generate_synthetic_sigmf_session,
    joint_power_normalize,
    load_signal_file,
    resample_iq,
    signal_import,
    signal_inspect,
    signal_list,
    signal_plot,
    signal_statistics,
    signal_validate,
    to_amplitude_phase,
    to_fft,
    to_stft,
)
from rfml_mcp.schemas import AugmentationConfig, CaptureManifest, STFTConfig


def test_complex_tone_iq_order_and_endianness(tmp_path: Path) -> None:
    # Positive-frequency complex exponential exp(+j 2 pi f0 n / fs)
    fs = 1_000_000.0
    f0 = 100_000.0
    n = np.arange(1024, dtype=np.float64)
    z = np.exp(1j * 2.0 * np.pi * f0 * n / fs).astype(np.complex64)

    # Save as cf32_le and ci16_be raw binary files
    raw_cf32 = tmp_path / "tone_cf32.bin"
    z.astype("<c8").tofile(raw_cf32)
    man_cf32 = CaptureManifest(
        session_id="s_tone_1",
        dtype="cf32_le",
        sample_rate_hz=fs,
        modulation="CW",
        snr_source="unknown",
    )
    loaded = load_signal_file("tone_cf32.bin", fmt="raw", manifest=man_cf32, workspace_root=tmp_path)
    assert loaded.iq.shape == (2, 1024)
    # Check positive frequency dominates PSD
    z_rec = loaded.iq[0] + 1j * loaded.iq[1]
    freqs = np.fft.fftfreq(len(z_rec), d=1.0 / fs)
    peak_freq = freqs[int(np.argmax(np.abs(np.fft.fft(z_rec))))]
    assert abs(peak_freq - f0) < 2000.0

    # Big-endian ci16_be test
    interleaved = np.empty(2 * len(z), dtype=">i2")
    interleaved[0::2] = np.round(z.real * 16384).astype(">i2")
    interleaved[1::2] = np.round(z.imag * 16384).astype(">i2")
    raw_ci16 = tmp_path / "tone_ci16.bin"
    interleaved.tofile(raw_ci16)
    man_ci16 = CaptureManifest(session_id="s_tone_2", dtype="ci16_be", sample_rate_hz=fs)
    loaded_ci16 = load_signal_file("tone_ci16.bin", fmt="raw", manifest=man_ci16, workspace_root=tmp_path)
    assert loaded_ci16.iq.shape == (2, 1024)
    assert loaded_ci16.snr_db is None
    assert loaded_ci16.snr_source == "unknown"


def test_sigmf_hdf5_csv_and_plots(tmp_path: Path) -> None:
    imp = generate_synthetic_sigmf_session(
        modulation="QPSK",
        snr_db=10.0,
        session_id="sess_qpsk_0",
        num_samples=2048,
        seed=42,
        workspace_root=tmp_path,
    )
    cid = imp["capture_id"]
    val = signal_validate(cid, workspace_root=tmp_path)
    assert val["valid"] is True
    assert val["sha256_verified"] is True

    stats = signal_statistics(cid, workspace_root=tmp_path)
    assert stats["finite"] is True
    assert stats["power_mean"] > 0.0

    insp = signal_inspect(capture_id=cid, workspace_root=tmp_path)
    assert insp["modulation"] == "QPSK"

    plots = signal_plot(cid, plot_type="all", workspace_root=tmp_path)
    assert plots["plots_generated"] == 4

    lst = signal_list(modulation="QPSK", workspace_root=tmp_path)
    assert lst["total"] == 1

    # HDF5 import
    h5_path = tmp_path / "test_sig.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("iq", data=np.random.randn(2, 512).astype(np.float32))
        hf.attrs["sample_rate_hz"] = 1_000_000.0
        hf.attrs["session_id"] = "h5_sess"
    imp_h5 = signal_import("test_sig.h5", workspace_root=tmp_path)
    assert imp_h5["sample_count"] == 1024 or imp_h5["shape"] == [2, 512]

    # CSV import
    csv_path = tmp_path / "test_sig.csv"
    csv_path.write_text("i,q\n0.1,0.2\n-0.3,0.4\n", encoding="utf-8")
    imp_csv = signal_import(
        "test_sig.csv",
        manifest={"session_id": "csv_s", "sample_rate_hz": 1000.0},
        workspace_root=tmp_path,
    )
    assert imp_csv["shape"] == [2, 2]


def test_dsp_transforms_and_augmentations() -> None:
    rng = np.random.default_rng(7)
    iq = rng.normal(0.0, 2.0, size=(8, 2, 128)).astype(np.float32)
    normed, orig_p = joint_power_normalize(iq)
    assert orig_p.shape == (8,)
    assert np.all(orig_p > 1.0)
    norm_p = np.mean(np.sum(normed**2, axis=1), axis=1)
    assert np.allclose(norm_p, 1.0, atol=1e-4)

    # Silence safety check
    silence = np.zeros((2, 2, 128), dtype=np.float32)
    s_norm, s_pow = joint_power_normalize(silence)
    assert np.isfinite(s_norm).all() and np.all(s_pow == 0.0)

    resamp = resample_iq(iq, up=1, down=2)
    assert resamp.shape == (8, 2, 64)

    ap = to_amplitude_phase(normed, unwrap=True)
    assert ap.shape == (8, 2, 128) and np.all(ap[:, 0, :] >= 0.0)

    fft_mag = to_fft(normed, mode="magnitude")
    assert fft_mag.shape == (8, 1, 128)

    stft, meta = to_stft(normed, STFTConfig(n_fft=64, hop_length=16))
    assert stft.ndim == 4 and stft.shape[0] == 8 and stft.shape[1] == 1
    assert meta["freq_bins"] == 64

    aug_cfg = AugmentationConfig(
        phase_rotation_rad=0.5,
        cfo_hz_max=200.0,
        sample_rate_hz=1_000_000.0,
        gain_db_range=(-2.0, 2.0),
        awgn_snr_db_range=(5.0, 15.0),
        input_is_clean=True,
        iq_gain_imbalance_db=0.5,
        iq_phase_imbalance_deg=3.0,
        multipath_taps=3,
        multipath_max_delay=4,
        p=1.0,
    )
    aug = apply_augmentations(normed, aug_cfg, rng)
    assert aug.shape == normed.shape and np.isfinite(aug).all()
