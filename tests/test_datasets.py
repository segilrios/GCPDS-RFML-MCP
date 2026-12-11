"""Dataset session splitting, leakage prevention, balancing, and representation tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rfml_mcp.core.datasets import (
    augmentation_configure,
    augmentation_verify,
    dataset_balance,
    dataset_create,
    dataset_export,
    dataset_normalize,
    dataset_summary,
    dataset_validate,
    dataset_window,
    pipeline_benchmark,
    pipeline_validate,
    stft_configure,
)
from rfml_mcp.core.signals import generate_synthetic_dataset_captures, signal_import


def test_session_split_no_leakage_and_revisions(tmp_path: Path) -> None:
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK"],
        snr_levels_db=[0.0, 10.0],
        sessions_per_group=3,
        samples_per_session=1024,
        base_seed=42,
        workspace_root=tmp_path,
    )
    ds = dataset_create(
        {
            "name": "bpsk_qpsk_iq",
            "capture_ids": gen["capture_ids"],
            "window_length": 128,
            "hop": 128,
            "seed": 42,
        },
        workspace_root=tmp_path,
    )
    ds_id = ds["dataset_id"]
    val = dataset_validate(ds_id, workspace_root=tmp_path)
    assert val["valid"] is True
    assert val["session_disjoint"] is True
    assert val["content_disjoint"] is True

    # Test immutable revisions
    ds_w = dataset_window(ds_id, window_length=128, hop=64, workspace_root=tmp_path)
    assert ds_w["dataset_id"] != ds_id
    assert ds_w["parent_dataset_id"] == ds_id

    ds_norm = dataset_normalize(ds_id, method="standard_train", workspace_root=tmp_path)
    assert ds_norm["normalization"]["method"] == "standard_train"
    assert len(ds_norm["normalization"]["train_channel_mean"]) == 2

    ds_bal = dataset_balance(ds_id, method="class_weights", workspace_root=tmp_path)
    summ_bal = dataset_summary(ds_bal["dataset_id"], workspace_root=tmp_path)
    assert summ_bal["balance"] == "class_weights"

    ds_stft = stft_configure(ds_id, n_fft=64, hop_length=16, workspace_root=tmp_path)
    assert len(ds_stft["input_shape"]) == 3
    assert ds_stft["representation"]["type"] == "stft"

    ds_aug = augmentation_configure(
        ds_id, {"phase_rotation_rad": 0.4, "p": 1.0}, workspace_root=tmp_path
    )
    aug_v = augmentation_verify(ds_aug["dataset_id"], workspace_root=tmp_path)
    assert aug_v["valid"] is True
    assert aug_v["validation_untouched"] is True

    pipe_v = pipeline_validate(ds_aug["dataset_id"], workspace_root=tmp_path)
    assert pipe_v["valid"] is True

    bench = pipeline_benchmark(ds_id, batch_size=16, num_batches=5, workspace_root=tmp_path)
    assert bench["samples_per_second"] > 0

    exp_h5 = dataset_export(ds_id, fmt="hdf5", workspace_root=tmp_path)
    assert exp_h5["format"] == "hdf5"


def test_insufficient_sessions_and_duplicate_leakage_rejected(tmp_path: Path) -> None:
    # Only 2 sessions per class -> cannot form 3 disjoint train/val/test splits
    gen = generate_synthetic_dataset_captures(
        modulations=["BPSK", "QPSK"],
        snr_levels_db=[10.0],
        sessions_per_group=2,
        samples_per_session=512,
        base_seed=11,
        workspace_root=tmp_path,
    )
    with pytest.raises(ValueError, match="At least 3 independent sessions"):
        dataset_create(
            {"name": "too_few", "capture_ids": gen["capture_ids"], "window_length": 128, "hop": 128},
            workspace_root=tmp_path,
        )

    # Inject duplicate content across distinct session_ids -> must be rejected by leakage check
    dup_iq = np.ones((12, 2, 128), dtype=np.float32) * 0.5
    dup_y = np.array([0, 1] * 6, dtype=np.int64)
    dup_sess = np.array(["s1", "s2", "s3", "s4", "s5", "s6"] * 2, dtype="U")
    np.savez(tmp_path / "dup.npz", iq=dup_iq, label=dup_y, session_id=dup_sess)
    imp = signal_import("dup.npz", workspace_root=tmp_path)
    with pytest.raises(ValueError, match="Data leakage detected"):
        dataset_create(
            {"name": "leak_test", "capture_ids": [imp["capture_id"]], "window_length": 128, "hop": 128},
            workspace_root=tmp_path,
        )
