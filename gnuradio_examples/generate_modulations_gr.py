#!/usr/bin/env python3
"""Reproducible GNU Radio flowgraph script to generate BPSK/QPSK/QAM16/QAM64 SigMF + File Sink IQ captures.

Run with the system Python that has GNU Radio installed (outside the PyTorch .venv):
    /usr/bin/python3 gnuradio_examples/generate_modulations_gr.py --out-dir workspace/captures/gnuradio
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def run_gnuradio_capture(
    *,
    modulation: str,
    snr_db: float,
    session_id: str,
    num_samples: int,
    sample_rate: float,
    sps: int,
    rolloff: float,
    seed: int,
    out_dir: Path,
) -> Path:
    from gnuradio import analog, blocks, digital, filter, gr
    from gnuradio.filter import firdes

    constellations = {
        "BPSK": digital.constellation_bpsk().base(),
        "QPSK": digital.constellation_qpsk().base(),
        "QAM16": digital.constellation_16qam().base(),
    }
    if modulation.upper() == "QAM64":
        pts = [
            complex(x, y) / np.sqrt(42.0)
            for x in (-7, -5, -3, -1, 1, 3, 5, 7)
            for y in (-7, -5, -3, -1, 1, 3, 5, 7)
        ]
        const = digital.constellation_rect(pts, list(range(64)), 4, 8, 8, 1, 1).base()
    elif modulation.upper() in constellations:
        const = constellations[modulation.upper()]
    else:
        raise ValueError(f"Unsupported modulation: {modulation}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{modulation.lower()}_snr{snr_db:+.0f}_{session_id}".replace("+", "p").replace("-", "m")
    data_path = out_dir / f"{stem}.sigmf-data"
    meta_path = out_dir / f"{stem}.sigmf-meta"
    manifest_path = out_dir / f"{stem}.manifest.json"

    rng = np.random.default_rng(seed)
    num_bytes = max(256, int(np.ceil(num_samples / sps)) + 64)
    random_bytes = rng.integers(0, 256, size=num_bytes, dtype=np.uint8).tolist()

    tb = gr.top_block()
    src = blocks.vector_source_b(random_bytes, repeat=True)
    mod = digital.generic_mod(
        constellation=const,
        differential=False,
        samples_per_symbol=sps,
        pre_diff_code=True,
        excess_bw=rolloff,
        verbose=False,
        log=False,
    )
    # Measure/calibrate noise amplitude assuming normalized constellation power ~ 1.0
    noise_amp = float(np.sqrt(1.0 / (10.0 ** (snr_db / 10.0))))
    noise = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
    adder = blocks.add_cc()
    # Mild channel/CFO shaping via frequency-translating or identity RRC receiver filter
    rrc_taps = firdes.root_raised_cosine(1.0, sample_rate, sample_rate / sps, rolloff, 8 * sps + 1)
    rx_filt = filter.fir_filter_ccf(1, rrc_taps)
    head = blocks.head(gr.sizeof_gr_complex, num_samples)
    sink = blocks.file_sink(gr.sizeof_gr_complex, str(data_path), False)
    sink.set_unbuffered(False)

    tb.connect(src, mod, rx_filt, (adder, 0))
    tb.connect(noise, (adder, 1))
    tb.connect(adder, head, sink)
    tb.run()

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": float(sample_rate),
            "core:version": "1.0.0",
            "core:recorder": "gnuradio",
            "rfml:source": "gnuradio",
            "rfml:session_id": session_id,
            "rfml:modulation": modulation.upper(),
            "rfml:snr_db": float(snr_db),
            "rfml:snr_source": "simulation",
            "rfml:sps": int(sps),
            "rfml:rolloff": float(rolloff),
            "rfml:seed": int(seed),
        },
        "captures": [{"core:sample_start": 0, "core:datetime": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}],
        "annotations": [
            {
                "core:sample_start": 0,
                "core:sample_count": int(num_samples),
                "core:label": modulation.upper(),
                "rfml:snr_db": float(snr_db),
                "rfml:snr_source": "simulation",
                "rfml:session_id": session_id,
            }
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "session_id": session_id,
        "source": "gnuradio",
        "data_path": str(data_path.name),
        "metadata_path": str(meta_path.name),
        "dtype": "cf32_le",
        "sample_rate_hz": float(sample_rate),
        "sample_count": int(num_samples),
        "modulation": modulation.upper(),
        "snr_db": float(snr_db),
        "snr_source": "simulation",
        "samples_per_symbol": int(sps),
        "pulse_shaping": {"type": "RRC", "rolloff": float(rolloff)},
        "seed": int(seed),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GNU Radio RF captures in SigMF format.")
    parser.add_argument("--out-dir", default="workspace/captures/gnuradio")
    parser.add_argument("--samples-per-session", type=int, default=16384)
    parser.add_argument("--sample-rate", type=float, default=1_000_000.0)
    parser.add_argument("--sps", type=int, default=8)
    parser.add_argument("--rolloff", type=float, default=0.35)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    mods = ["BPSK", "QPSK", "QAM16", "QAM64"]
    snrs = [-10, -4, 0, 6, 12, 18]
    idx = 0
    for mod in mods:
        for snr in snrs:
            for s in range(args.sessions):
                session_id = f"{mod.lower()}_snr{snr}_gr_{s:02d}"
                meta_path = run_gnuradio_capture(
                    modulation=mod,
                    snr_db=float(snr),
                    session_id=session_id,
                    num_samples=args.samples_per_session,
                    sample_rate=args.sample_rate,
                    sps=args.sps,
                    rolloff=args.rolloff,
                    seed=args.seed + idx * 101,
                    out_dir=out_dir,
                )
                print(f"Generated {meta_path}")
                idx += 1


if __name__ == "__main__":
    main()
