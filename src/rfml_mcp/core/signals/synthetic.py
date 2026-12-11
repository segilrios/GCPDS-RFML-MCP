"""Reference synthetic RF modulation generator (SigMF output) for testing and fallback demos.

All generated captures are explicitly labeled `source="synthetic_reference_rf"` so they are
never confused with live GNU Radio captures.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sp_signal
from sigmf import SigMFFile

from rfml_mcp.storage import ensure_subdir, get_workspace, relative_to_workspace, utc_now_iso

from .validation import signal_import

MODULATION_CONSTELLATIONS: dict[str, np.ndarray] = {
    "BPSK": np.array([-1.0 + 0j, 1.0 + 0j], dtype=np.complex128),
    "QPSK": np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex128) / np.sqrt(2.0),
    "QAM16": np.array(
        [x + 1j * y for x in (-3, -1, 1, 3) for y in (-3, -1, 1, 3)], dtype=np.complex128
    )
    / np.sqrt(10.0),
    "QAM64": np.array(
        [
            x + 1j * y
            for x in (-7, -5, -3, -1, 1, 3, 5, 7)
            for y in (-7, -5, -3, -1, 1, 3, 5, 7)
        ],
        dtype=np.complex128,
    )
    / np.sqrt(42.0),
}


def rrc_taps(sps: int = 8, rolloff: float = 0.35, num_taps: int = 65) -> np.ndarray:
    """Design a unit-energy Root-Raised-Cosine (RRC) pulse-shaping filter."""
    if num_taps % 2 == 0:
        num_taps += 1
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    t = n / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = 1.0 - rolloff + (4.0 * rolloff / np.pi)
        elif rolloff > 0 and abs(abs(4.0 * rolloff * ti) - 1.0) < 1e-10:
            h[i] = (rolloff / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * rolloff))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * rolloff))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - rolloff)) + 4.0 * rolloff * ti * np.cos(
                np.pi * ti * (1.0 + rolloff)
            )
            den = np.pi * ti * (1.0 - (4.0 * rolloff * ti) ** 2)
            h[i] = num / den
    h = h / np.sqrt(np.sum(h**2))
    return h


def synthesize_modulated_signal(
    *,
    modulation: str,
    num_samples: int,
    snr_db: float,
    seed: int,
    sample_rate_hz: float = 1_000_000.0,
    sps: int = 8,
    rolloff: float = 0.35,
    max_cfo_hz: float = 500.0,
) -> np.ndarray:
    """Synthesize a complex64 baseband RF signal with RRC shaping, CFO, phase offset, and AWGN."""
    mod_key = modulation.upper()
    if mod_key not in MODULATION_CONSTELLATIONS:
        raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {sorted(MODULATION_CONSTELLATIONS)}")
    rng = np.random.default_rng(seed)
    constellation = MODULATION_CONSTELLATIONS[mod_key]
    num_symbols = int(np.ceil(num_samples / sps)) + 16
    sym_idx = rng.integers(0, len(constellation), size=num_symbols)
    symbols = constellation[sym_idx]

    upsampled = np.zeros(num_symbols * sps, dtype=np.complex128)
    upsampled[::sps] = symbols
    taps = rrc_taps(sps=sps, rolloff=rolloff, num_taps=8 * sps + 1)
    shaped = sp_signal.lfilter(taps, [1.0], upsampled)
    # Trim filter transient
    trim = len(taps)
    clean = shaped[trim : trim + num_samples]
    if clean.size < num_samples:
        clean = np.pad(clean, (0, num_samples - clean.size))

    # Normalize clean signal power to 1.0 before channel effects
    p_clean = float(np.mean(np.abs(clean) ** 2))
    if p_clean > 0:
        clean = clean / np.sqrt(p_clean)

    # Random carrier phase and small CFO
    phi0 = rng.uniform(-np.pi, np.pi)
    cfo_hz = rng.uniform(-max_cfo_hz, max_cfo_hz) if max_cfo_hz > 0 else 0.0
    n_vec = np.arange(num_samples, dtype=np.float64)
    clean = clean * np.exp(1j * (phi0 + 2.0 * np.pi * cfo_hz * n_vec / sample_rate_hz))

    # Add calibrated complex AWGN: P_noise = P_sig / 10^(SNR/10), var/comp = P_noise/2
    p_sig = float(np.mean(np.abs(clean) ** 2))
    p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(p_noise / 2.0)
    noise = rng.normal(0.0, sigma, size=num_samples) + 1j * rng.normal(0.0, sigma, size=num_samples)
    noisy = (clean + noise).astype(np.complex64)
    return noisy


def generate_synthetic_sigmf_session(
    *,
    modulation: str,
    snr_db: float,
    session_id: str,
    num_samples: int,
    seed: int,
    subdir: str = "captures/synthetic_rf",
    sample_rate_hz: float = 1_000_000.0,
    sps: int = 8,
    rolloff: float = 0.35,
    workspace_root: Path | None = None,
    import_into_db: bool = True,
) -> dict[str, Any]:
    """Write a complete SigMF capture pair (.sigmf-data + .sigmf-meta) and optionally register it."""
    ws = (workspace_root or get_workspace()).resolve()
    out_dir = ensure_subdir(subdir, ws)
    stem = f"{modulation.lower()}_snr{snr_db:+.0f}_{session_id}".replace("+", "p").replace("-", "m")
    data_path = out_dir / f"{stem}.sigmf-data"
    meta_path = out_dir / f"{stem}.sigmf-meta"

    samples = synthesize_modulated_signal(
        modulation=modulation,
        num_samples=num_samples,
        snr_db=snr_db,
        seed=seed,
        sample_rate_hz=sample_rate_hz,
        sps=sps,
        rolloff=rolloff,
    )
    samples.tofile(data_path)

    sig = SigMFFile(
        data_file=str(data_path),
        global_info={
            "core:datatype": "cf32_le",
            "core:sample_rate": float(sample_rate_hz),
            "core:author": "gcpds-rfml-mcp-reference-generator",
            "core:description": (
                f"Synthetic reference RF capture ({modulation}, SNR={snr_db} dB, RRC rolloff={rolloff}, sps={sps})."
            ),
            "core:extensions": [{"name": "rfml", "version": "1.0.0", "optional": True}],
            "rfml:source": "synthetic_reference_rf",
            "rfml:session_id": session_id,
            "rfml:modulation": modulation.upper(),
            "rfml:snr_db": float(snr_db),
            "rfml:snr_source": "simulation",
            "rfml:sps": sps,
            "rfml:rolloff": rolloff,
            "rfml:seed": seed,
        },
    )
    sig.add_capture(0, metadata={"core:datetime": utc_now_iso()})
    sig.add_annotation(
        0,
        num_samples,
        metadata={
            "core:label": modulation.upper(),
            "rfml:snr_db": float(snr_db),
            "rfml:snr_source": "simulation",
            "rfml:session_id": session_id,
        },
    )
    sig.tofile(str(meta_path))
    rel_meta = relative_to_workspace(meta_path, ws)

    if import_into_db:
        imported = signal_import(rel_meta, fmt="sigmf", workspace_root=ws)
        return imported

    return {
        "meta_path": rel_meta,
        "data_path": relative_to_workspace(data_path, ws),
        "session_id": session_id,
        "modulation": modulation.upper(),
        "snr_db": float(snr_db),
    }


def generate_synthetic_dataset_captures(
    *,
    modulations: list[str] | None = None,
    snr_levels_db: list[float] | None = None,
    sessions_per_group: int = 3,
    samples_per_session: int = 16384,
    base_seed: int = 42,
    subdir: str = "captures/synthetic_rf",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Generate and import multiple independent sessions per modulation and SNR level."""
    mods = modulations or ["BPSK", "QPSK", "QAM16", "QAM64"]
    snrs = snr_levels_db if snr_levels_db is not None else [float(s) for s in range(-10, 22, 2)]
    ws = (workspace_root or get_workspace()).resolve()

    capture_ids: list[str] = []
    idx = 0
    for mod in mods:
        for snr in snrs:
            for s_idx in range(sessions_per_group):
                seed = base_seed + idx * 97
                session_id = f"{mod.lower()}_snr{int(snr)}_sess{s_idx:02d}"
                res = generate_synthetic_sigmf_session(
                    modulation=mod,
                    snr_db=float(snr),
                    session_id=session_id,
                    num_samples=samples_per_session,
                    seed=seed,
                    subdir=subdir,
                    workspace_root=ws,
                    import_into_db=True,
                )
                capture_ids.append(res["capture_id"])
                idx += 1

    return {
        "source": "synthetic_reference_rf",
        "modulations": mods,
        "snr_levels_db": snrs,
        "sessions_per_group": sessions_per_group,
        "samples_per_session": samples_per_session,
        "total_captures": len(capture_ids),
        "capture_ids": capture_ids,
    }
