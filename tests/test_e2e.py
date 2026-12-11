"""End-to-end RFML workflow including GNU Radio workspace discovery adapter and STFT 2D."""
from __future__ import annotations

from pathlib import Path

from rfml_mcp.core.datasets import dataset_create, stft_configure
from rfml_mcp.core.evaluation import evaluation_run, representation_compare
from rfml_mcp.core.export import experiment_export
from rfml_mcp.core.gnuradio import discover_shared_captures, import_gnuradio_bundle
from rfml_mcp.core.models import model_create
from rfml_mcp.core.signals import generate_synthetic_sigmf_session
from rfml_mcp.core.training import training_configure, training_run


def test_e2e_iq_and_stft_comparison(tmp_path: Path) -> None:
    # Populate shared captures folder with SigMF sessions
    for mod in ("BPSK", "QPSK"):
        for s_idx in range(3):
            generate_synthetic_sigmf_session(
                modulation=mod,
                snr_db=12.0,
                session_id=f"{mod.lower()}_s{s_idx}",
                num_samples=1024,
                seed=100 + s_idx + (0 if mod == "BPSK" else 50),
                subdir="captures/gr_shared",
                workspace_root=tmp_path,
                import_into_db=False,
            )

    disc = discover_shared_captures("captures/gr_shared", workspace_root=tmp_path)
    assert len(disc["sigmf"]) == 6
    imp = import_gnuradio_bundle("captures/gr_shared", workspace_root=tmp_path)
    assert imp["imported_count"] == 6
    cap_ids = [item["capture_id"] for item in imp["imported"]]

    ds_iq = dataset_create(
        {"name": "e2e_iq", "capture_ids": cap_ids, "window_length": 128, "hop": 128, "seed": 42},
        workspace_root=tmp_path,
    )
    ds_stft = stft_configure(ds_iq["dataset_id"], n_fft=64, hop_length=16, workspace_root=tmp_path)

    m_iq = model_create(template="CompactCNN1D", template_params={"num_classes": 2}, workspace_root=tmp_path)
    m_stft = model_create(
        template="SpectrogramCNN2D",
        template_params={"input_shape": ds_stft["input_shape"], "num_classes": 2},
        workspace_root=tmp_path,
    )

    cfg_iq = training_configure(
        ds_iq["dataset_id"], m_iq["model_id"], training_config={"epochs": 2, "batch_size": 16}, workspace_root=tmp_path
    )
    cfg_stft = training_configure(
        ds_stft["dataset_id"], m_stft["model_id"], training_config={"epochs": 2, "batch_size": 16}, workspace_root=tmp_path
    )

    r_iq = training_run(cfg_iq["experiment_config_id"], wait=True, workspace_root=tmp_path)
    r_stft = training_run(cfg_stft["experiment_config_id"], wait=True, workspace_root=tmp_path)
    assert r_iq["status"] == "COMPLETED" and r_stft["status"] == "COMPLETED"

    rep_cmp = representation_compare([r_iq["run_id"], r_stft["run_id"]], split="validation", workspace_root=tmp_path)
    assert rep_cmp["identical_split_hash"] is True

    # Test authorized final test evaluation and bundle export on IQ winner
    ev_final = evaluation_run(r_iq["run_id"], split="test", final_test_authorized=True, workspace_root=tmp_path)
    assert ev_final["split"] == "test"
    bundle = experiment_export(r_iq["run_id"], workspace_root=tmp_path)
    assert (tmp_path / bundle["export_dir"] / "model.onnx").exists()
