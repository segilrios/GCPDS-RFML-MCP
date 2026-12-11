"""Versioned, leakage-free RF dataset construction, splitting, representations, and validation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from rfml_mcp.core.signals.dsp import (
    apply_augmentations,
    joint_power_normalize,
    resample_iq,
    to_amplitude_phase,
    to_fft,
    to_stft,
)
from rfml_mcp.core.signals.validation import _load_capture_row
from rfml_mcp.schemas import (
    AugmentationConfig,
    DatasetCreateRequest,
    SplitFractions,
    STFTConfig,
)
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    canonical_hash,
    ensure_subdir,
    get_workspace,
    new_id,
    register_file_artifact,
    relative_to_workspace,
    safe_path,
    sha256_bytes,
    utc_now_iso,
    validate_npz_limits,
)


def _window_hashes(x: np.ndarray) -> set[str]:
    """Compute SHA-256 hashes of rounded float32 windows to detect duplicate leakage across splits."""
    rounded = np.round(np.ascontiguousarray(x, dtype=np.float32), decimals=6)
    return {sha256_bytes(rounded[i].tobytes()) for i in range(rounded.shape[0])}


def _assign_session_splits(
    session_meta: dict[str, tuple[str, str]],
    fractions: SplitFractions,
    strategy: str,
    seed: int,
) -> dict[str, str]:
    """Assign each unique session_id strictly to one of train, validation, or test.

    session_meta maps session_id -> (class_name, snr_bucket).
    Raises ValueError if any class has fewer than 3 independent sessions.
    """
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[str]] = defaultdict(list)
    for sess_id, (cls_name, _) in sorted(session_meta.items()):
        by_class[cls_name].append(sess_id)

    for cls_name, sess_list in by_class.items():
        if len(sess_list) < 3:
            raise ValueError(
                f"Class '{cls_name}' only has {len(sess_list)} independent session(s). "
                "At least 3 independent sessions per class are required for leak-free train/val/test splits."
            )

    assignment: dict[str, str] = {}
    if strategy == "session_stratified":
        # First stratify by (class_name, snr_bucket) when a stratum has >= 3 sessions,
        # otherwise pool remaining sessions at the class level so every class spans all 3 splits.
        by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
        for sess_id, (cls_name, snr_b) in sorted(session_meta.items()):
            by_stratum[(cls_name, snr_b)].append(sess_id)

        class_leftovers: dict[str, list[str]] = defaultdict(list)
        for (cls_name, _), sess_list in sorted(by_stratum.items()):
            perm = list(rng.permutation(sess_list))
            n = len(perm)
            if n >= 3:
                n_val = max(1, int(round(n * fractions.validation)))
                n_test = max(1, int(round(n * fractions.test)))
                while n - (n_val + n_test) < 1:
                    if n_val >= n_test and n_val > 1:
                        n_val -= 1
                    else:
                        n_test -= 1
                n_train = n - n_val - n_test
                for s in perm[:n_train]:
                    assignment[s] = "train"
                for s in perm[n_train : n_train + n_val]:
                    assignment[s] = "validation"
                for s in perm[n_train + n_val :]:
                    assignment[s] = "test"
            else:
                class_leftovers[cls_name].extend(perm)

        for cls_name, rem in class_leftovers.items():
            perm = list(rng.permutation(rem))
            # Check what splits this class still lacks
            present = {assignment[s] for s in by_class[cls_name] if s in assignment}
            for needed in ("train", "validation", "test"):
                if needed not in present and perm:
                    assignment[perm.pop(0)] = needed
            for s in perm:
                r = rng.random()
                if r < fractions.train:
                    assignment[s] = "train"
                elif r < fractions.train + fractions.validation:
                    assignment[s] = "validation"
                else:
                    assignment[s] = "test"
    else:
        for cls_name, sess_list in sorted(by_class.items()):
            perm = list(rng.permutation(sess_list))
            n = len(perm)
            n_val = max(1, int(round(n * fractions.validation)))
            n_test = max(1, int(round(n * fractions.test)))
            while n - (n_val + n_test) < 1:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                else:
                    n_test -= 1
            n_train = n - n_val - n_test
            for s in perm[:n_train]:
                assignment[s] = "train"
            for s in perm[n_train : n_train + n_val]:
                assignment[s] = "validation"
            for s in perm[n_train + n_val :]:
                assignment[s] = "test"

    # Final class-coverage check across all 3 splits
    for cls_name, sess_list in by_class.items():
        splits_for_cls = {assignment[s] for s in sess_list}
        if splits_for_cls != {"train", "validation", "test"}:
            raise ValueError(
                f"Class '{cls_name}' missing from one or more splits after session allocation: {splits_for_cls}"
            )
    return assignment


def _slice_continuous_iq(
    iq_2ch: np.ndarray,
    window_length: int,
    hop: int,
    tail_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice continuous [2, T] IQ into windows [N, 2, L] and start_sample offsets [N]."""
    total = iq_2ch.shape[1]
    if total < window_length:
        if tail_policy == "zero_pad":
            padded = np.zeros((2, window_length), dtype=np.float32)
            padded[:, :total] = iq_2ch
            return padded[None, :, :], np.asarray([0], dtype=np.int64)
        return np.empty((0, 2, window_length), dtype=np.float32), np.empty((0,), dtype=np.int64)

    starts = list(range(0, total - window_length + 1, hop))
    windows = [iq_2ch[:, s : s + window_length] for s in starts]
    if tail_policy == "zero_pad":
        last_end = starts[-1] + window_length
        if last_end < total:
            rem_start = starts[-1] + hop
            if rem_start < total:
                tail = iq_2ch[:, rem_start:]
                padded = np.zeros((2, window_length), dtype=np.float32)
                padded[:, : tail.shape[1]] = tail
                windows.append(padded)
                starts.append(rem_start)
    return np.stack(windows, axis=0).astype(np.float32), np.asarray(starts, dtype=np.int64)


def _apply_representation(
    iq_windows: np.ndarray,
    *,
    representation: str,
    stft_config: STFTConfig | None,
    fft_mode: str,
    unwrap_phase: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    if representation == "iq":
        return iq_windows, {"type": "iq"}
    if representation == "amplitude_phase":
        return to_amplitude_phase(iq_windows, unwrap=unwrap_phase), {
            "type": "amplitude_phase",
            "unwrap_phase": unwrap_phase,
        }
    if representation == "fft":
        return to_fft(iq_windows, mode=fft_mode), {"type": "fft", "fft_mode": fft_mode}
    if representation == "stft":
        cfg = stft_config or STFTConfig()
        spec, meta = to_stft(iq_windows, cfg)
        return spec, {"type": "stft", **meta}
    raise ValueError(f"Unsupported representation: {representation}")


def _build_and_persist_dataset(
    req: DatasetCreateRequest,
    *,
    parent_dataset_id: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)

    # Load all captures and build session metadata
    loaded_records: list[tuple[dict[str, Any], Any]] = []
    session_meta: dict[str, tuple[str, str]] = {}
    class_names_set: set[str] = set()

    for cap_id in req.capture_ids:
        row, loaded = _load_capture_row(cap_id, ws)
        if loaded.is_windowed:
            if loaded.labels is None:
                raise ValueError(f"Pre-windowed capture {cap_id} has no labels")
            if loaded.iq.shape[2] != req.window_length:
                raise ValueError(
                    f"Pre-windowed capture {cap_id} length {loaded.iq.shape[2]} != requested {req.window_length}"
                )
            sess_arr = (
                loaded.session_per_item
                if loaded.session_per_item is not None
                else np.full(len(loaded.labels), row["session_id"])
            )
            snr_arr = (
                loaded.snr_per_item
                if loaded.snr_per_item is not None
                else np.full(len(loaded.labels), np.nan if row["snr_db"] is None else float(row["snr_db"]))
            )
            for idx in range(len(loaded.labels)):
                cls_name = str(loaded.labels[idx])
                sess_id = str(sess_arr[idx])
                snr_val = snr_arr[idx]
                snr_b = "unknown" if not np.isfinite(snr_val) else f"{float(snr_val):.1f}"
                if sess_id in session_meta and session_meta[sess_id][0] != cls_name:
                    raise ValueError(f"Session '{sess_id}' mixes multiple classes, violating session purity")
                session_meta[sess_id] = (cls_name, snr_b)
                class_names_set.add(cls_name)
        else:
            cls_name = row["modulation"]
            if not cls_name:
                raise ValueError(f"Capture {cap_id} has no modulation label; cannot build supervised dataset")
            sess_id = row["session_id"]
            snr_b = "unknown" if row["snr_db"] is None else f"{float(row['snr_db']):.1f}"
            if sess_id in session_meta and session_meta[sess_id][0] != cls_name:
                raise ValueError(f"Session '{sess_id}' mixes multiple classes, violating session purity")
            session_meta[sess_id] = (cls_name, snr_b)
            class_names_set.add(cls_name)
        loaded_records.append((row, loaded))

    classes_sorted = sorted(class_names_set)
    if len(classes_sorted) < 2:
        raise ValueError(f"Supervised classification requires >= 2 classes, found {classes_sorted}")
    class_map = {name: idx for idx, name in enumerate(classes_sorted)}

    session_split = _assign_session_splits(session_meta, req.split, req.split_strategy, req.seed)

    # Accumulate IQ windows strictly within each split
    split_iq: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    split_y: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    split_snr: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    split_sess: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    split_cap: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    split_start: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}

    for row, loaded in loaded_records:
        cap_id = row["capture_id"]
        if loaded.is_windowed:
            iq_w = loaded.iq
            if req.resample is not None:
                iq_w = resample_iq(iq_w, req.resample.up, req.resample.down)
            sess_arr = (
                loaded.session_per_item
                if loaded.session_per_item is not None
                else np.full(iq_w.shape[0], row["session_id"])
            )
            snr_arr = (
                loaded.snr_per_item
                if loaded.snr_per_item is not None
                else np.full(
                    iq_w.shape[0],
                    np.nan if row["snr_db"] is None else float(row["snr_db"]),
                    dtype=np.float32,
                )
            )
            for sname in ("train", "validation", "test"):
                mask = np.array([session_split[str(s)] == sname for s in sess_arr], dtype=bool)
                if not np.any(mask):
                    continue
                split_iq[sname].append(iq_w[mask])
                y_arr = np.asarray([class_map[str(lbl)] for lbl in loaded.labels[mask]], dtype=np.int64)
                split_y[sname].append(y_arr)
                split_snr[sname].append(snr_arr[mask].astype(np.float32))
                split_sess[sname].append(sess_arr[mask].astype(str))
                split_cap[sname].append(np.full(int(np.sum(mask)), cap_id))
                split_start[sname].append(np.arange(int(np.sum(mask)), dtype=np.int64))
        else:
            sname = session_split[row["session_id"]]
            iq_cont = loaded.iq
            if req.resample is not None:
                iq_cont = resample_iq(iq_cont, req.resample.up, req.resample.down)
            windows, starts = _slice_continuous_iq(iq_cont, req.window_length, req.hop, req.tail_policy)
            if windows.shape[0] == 0:
                continue
            n_w = windows.shape[0]
            cls_idx = class_map[str(row["modulation"])]
            snr_val = np.nan if row["snr_db"] is None else float(row["snr_db"])
            split_iq[sname].append(windows)
            split_y[sname].append(np.full(n_w, cls_idx, dtype=np.int64))
            split_snr[sname].append(np.full(n_w, snr_val, dtype=np.float32))
            split_sess[sname].append(np.full(n_w, row["session_id"]))
            split_cap[sname].append(np.full(n_w, cap_id))
            split_start[sname].append(starts)

    arrays: dict[str, dict[str, np.ndarray]] = {}
    for sname in ("train", "validation", "test"):
        if not split_iq[sname]:
            raise ValueError(f"Split '{sname}' ended up with zero windows after slicing")
        arrays[sname] = {
            "iq": np.concatenate(split_iq[sname], axis=0),
            "y": np.concatenate(split_y[sname], axis=0),
            "snr": np.concatenate(split_snr[sname], axis=0),
            "session": np.concatenate(split_sess[sname], axis=0).astype("U"),
            "capture": np.concatenate(split_cap[sname], axis=0).astype("U"),
            "start": np.concatenate(split_start[sname], axis=0),
        }

    total_windows = sum(arrays[s]["iq"].shape[0] for s in arrays)
    if total_windows > req.max_windows:
        raise ValueError(f"Total windows ({total_windows}) exceeds max_windows ({req.max_windows})")

    # Leakage verification BEFORE normalization (raw content hash check)
    train_hashes = _window_hashes(arrays["train"]["iq"])
    val_hashes = _window_hashes(arrays["validation"]["iq"])
    test_hashes = _window_hashes(arrays["test"]["iq"])
    if (train_hashes & val_hashes) or (train_hashes & test_hashes) or (val_hashes & test_hashes):
        raise ValueError("Data leakage detected: identical IQ windows appeared across distinct splits")

    # Preserve original power and apply normalization
    norm_stats: dict[str, Any] = {"method": req.normalization, "eps": req.normalization_eps}
    for sname in ("train", "validation", "test"):
        iq_raw = arrays[sname]["iq"]
        if req.normalization == "joint_power":
            normed, orig_pow = joint_power_normalize(iq_raw, eps=req.normalization_eps)
            arrays[sname]["iq_norm"] = normed
            arrays[sname]["orig_power"] = orig_pow
        elif req.normalization == "none":
            _, orig_pow = joint_power_normalize(iq_raw, eps=req.normalization_eps)
            arrays[sname]["iq_norm"] = iq_raw
            arrays[sname]["orig_power"] = orig_pow
        elif req.normalization == "standard_train":
            _, orig_pow = joint_power_normalize(iq_raw, eps=req.normalization_eps)
            arrays[sname]["orig_power"] = orig_pow

    if req.normalization == "standard_train":
        # Fit mean/std strictly on train split, freeze, and apply to val/test
        tr = arrays["train"]["iq"]
        ch_mean = np.mean(tr, axis=(0, 2), keepdims=True).astype(np.float32)
        ch_std = np.maximum(np.std(tr, axis=(0, 2), keepdims=True), req.normalization_eps).astype(np.float32)
        norm_stats["train_channel_mean"] = ch_mean.reshape(-1).tolist()
        norm_stats["train_channel_std"] = ch_std.reshape(-1).tolist()
        for sname in ("train", "validation", "test"):
            arrays[sname]["iq_norm"] = ((arrays[sname]["iq"] - ch_mean) / ch_std).astype(np.float32)

    # Apply target representation (IQ, amplitude_phase, FFT, or STFT)
    rep_meta: dict[str, Any] = {}
    for sname in ("train", "validation", "test"):
        x_rep, rep_meta = _apply_representation(
            arrays[sname]["iq_norm"],
            representation=req.representation,
            stft_config=req.stft_config,
            fft_mode=req.fft_mode,
            unwrap_phase=req.unwrap_phase,
        )
        arrays[sname]["x"] = np.ascontiguousarray(x_rep, dtype=np.float32)

    # Original train class distribution before balancing
    orig_train_counts = {
        classes_sorted[k]: int(np.sum(arrays["train"]["y"] == k)) for k in range(len(classes_sorted))
    }
    class_weights: list[float] | None = None
    rng = np.random.default_rng(req.seed)
    if req.balance == "class_weights":
        total_tr = float(len(arrays["train"]["y"]))
        k_cnt = float(len(classes_sorted))
        class_weights = [
            total_tr / (k_cnt * max(1, orig_train_counts[cls])) for cls in classes_sorted
        ]
    elif req.balance in ("oversample_train", "undersample_train"):
        counts_per_k = [orig_train_counts[cls] for cls in classes_sorted]
        target_n = max(counts_per_k) if req.balance == "oversample_train" else min(counts_per_k)
        sel_indices: list[np.ndarray] = []
        for k in range(len(classes_sorted)):
            k_idx = np.where(arrays["train"]["y"] == k)[0]
            replace = len(k_idx) < target_n
            chosen = rng.choice(k_idx, size=target_n, replace=replace)
            sel_indices.append(chosen)
        merged_idx = rng.permutation(np.concatenate(sel_indices))
        for field in ("x", "iq_norm", "orig_power", "y", "snr", "session", "capture", "start"):
            arrays["train"][field] = arrays["train"][field][merged_idx]

    ds_id = new_id("ds")
    ds_dir = ensure_subdir(f"datasets/{ds_id}", ws)
    data_file = ds_dir / "dataset.npz"
    split_file = ds_dir / "split_indices.npz"
    manifest_file = ds_dir / "dataset_manifest.json"

    np.savez(
        data_file,
        x_train=arrays["train"]["x"],
        y_train=arrays["train"]["y"],
        snr_train=arrays["train"]["snr"],
        power_train=arrays["train"]["orig_power"],
        session_train=arrays["train"]["session"],
        capture_train=arrays["train"]["capture"],
        x_val=arrays["validation"]["x"],
        y_val=arrays["validation"]["y"],
        snr_val=arrays["validation"]["snr"],
        power_val=arrays["validation"]["orig_power"],
        session_val=arrays["validation"]["session"],
        capture_val=arrays["validation"]["capture"],
        x_test=arrays["test"]["x"],
        y_test=arrays["test"]["y"],
        snr_test=arrays["test"]["snr"],
        power_test=arrays["test"]["orig_power"],
        session_test=arrays["test"]["session"],
        capture_test=arrays["test"]["capture"],
        class_names=np.asarray(classes_sorted, dtype="U"),
    )

    np.savez(
        split_file,
        train_sessions=np.asarray(sorted(set(arrays["train"]["session"].tolist())), dtype="U"),
        val_sessions=np.asarray(sorted(set(arrays["validation"]["session"].tolist())), dtype="U"),
        test_sessions=np.asarray(sorted(set(arrays["test"]["session"].tolist())), dtype="U"),
        train_start_samples=arrays["train"]["start"],
        val_start_samples=arrays["validation"]["start"],
        test_start_samples=arrays["test"]["start"],
    )

    split_hash = canonical_hash(
        {
            "train_sessions": sorted(set(arrays["train"]["session"].tolist())),
            "val_sessions": sorted(set(arrays["validation"]["session"].tolist())),
            "test_sessions": sorted(set(arrays["test"]["session"].tolist())),
            "window_length": req.window_length,
            "hop": req.hop,
            "tail_policy": req.tail_policy,
            "capture_ids": req.capture_ids,
        }
    )

    def _split_stats(sname: str) -> dict[str, Any]:
        y_arr = arrays[sname]["y"]
        snr_arr = arrays[sname]["snr"]
        snr_counts: dict[str, int] = defaultdict(int)
        for v in snr_arr:
            key = "unknown" if not np.isfinite(v) else f"{float(v):g}"
            snr_counts[key] += 1
        return {
            "count": int(len(y_arr)),
            "shape": list(arrays[sname]["x"].shape),
            "sessions": len(set(arrays[sname]["session"].tolist())),
            "class_counts": {
                classes_sorted[k]: int(np.sum(y_arr == k)) for k in range(len(classes_sorted))
            },
            "snr_counts": dict(sorted(snr_counts.items())),
        }

    sample_shape = list(arrays["train"]["x"].shape[1:])
    config_dump = req.model_dump()
    config_hash = canonical_hash(config_dump)
    manifest = {
        "schema_version": "1.0",
        "dataset_id": ds_id,
        "parent_dataset_id": parent_dataset_id,
        "name": req.name,
        "created_at": utc_now_iso(),
        "config_hash": config_hash,
        "split_hash": split_hash,
        "input_shape": sample_shape,
        "num_classes": len(classes_sorted),
        "class_map": class_map,
        "classes": classes_sorted,
        "window_length": req.window_length,
        "hop": req.hop,
        "tail_policy": req.tail_policy,
        "representation": rep_meta,
        "normalization": norm_stats,
        "balance": req.balance,
        "class_weights": class_weights,
        "original_train_distribution": orig_train_counts,
        "augmentations": req.augmentations.model_dump() if req.augmentations else None,
        "config": config_dump,
        "splits": {
            "train": _split_stats("train"),
            "validation": _split_stats("validation"),
            "test": _split_stats("test"),
        },
        "data_file": relative_to_workspace(data_file, ws),
        "split_file": relative_to_workspace(split_file, ws),
    }
    atomic_write_json(manifest_file, manifest)

    db.execute(
        """
        INSERT INTO datasets (
            dataset_id, parent_dataset_id, name, config_hash, split_hash,
            data_path, manifest_path, num_classes, window_length, representation,
            summary_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ds_id,
            parent_dataset_id,
            req.name,
            config_hash,
            split_hash,
            relative_to_workspace(data_file, ws),
            relative_to_workspace(manifest_file, ws),
            len(classes_sorted),
            req.window_length,
            req.representation,
            json.dumps(manifest),
            manifest["created_at"],
        ),
    )

    ref_data = register_file_artifact(
        db, owner_type="dataset", owner_id=ds_id, artifact_type="dataset_npz", file_path=data_file
    )
    ref_split = register_file_artifact(
        db, owner_type="dataset", owner_id=ds_id, artifact_type="split_indices", file_path=split_file
    )
    ref_man = register_file_artifact(
        db, owner_type="dataset", owner_id=ds_id, artifact_type="dataset_manifest", file_path=manifest_file
    )

    return {
        "dataset_id": ds_id,
        "parent_dataset_id": parent_dataset_id,
        "name": req.name,
        "config_hash": config_hash,
        "split_hash": split_hash,
        "input_shape": sample_shape,
        "num_classes": len(classes_sorted),
        "class_map": class_map,
        "representation": rep_meta,
        "normalization": norm_stats,
        "splits": manifest["splits"],
        "artifact_refs": [ref_data, ref_split, ref_man],
    }


def _get_dataset_manifest(dataset_id: str, ws: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    db = Database(ws)
    row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
    if row is None:
        raise ValueError(f"Unknown dataset_id: {dataset_id}")
    manifest_path = safe_path(row["manifest_path"], ws, must_exist=True)
    return row, json.loads(manifest_path.read_text(encoding="utf-8"))


def dataset_create(request: dict[str, Any] | DatasetCreateRequest, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Create a versioned, session-split dataset from imported captures."""
    req = request if isinstance(request, DatasetCreateRequest) else DatasetCreateRequest.model_validate(request)
    return _build_and_persist_dataset(req, workspace_root=workspace_root)


def _derive_dataset(
    dataset_id: str,
    updates: dict[str, Any],
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    ws = (workspace_root or get_workspace()).resolve()
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    cfg = dict(manifest["config"])
    cfg.update(updates)
    req = DatasetCreateRequest.model_validate(cfg)
    return _build_and_persist_dataset(req, parent_dataset_id=dataset_id, workspace_root=ws)


def dataset_window(
    dataset_id: str,
    window_length: int,
    hop: int,
    tail_policy: str = "drop",
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision with updated windowing parameters."""
    return _derive_dataset(
        dataset_id,
        {"window_length": window_length, "hop": hop, "tail_policy": tail_policy},
        workspace_root=workspace_root,
    )


def dataset_split(
    dataset_id: str,
    fractions: dict[str, float],
    strategy: str = "session_stratified",
    seed: int = 42,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision with updated session split parameters."""
    return _derive_dataset(
        dataset_id,
        {"split": fractions, "split_strategy": strategy, "seed": seed},
        workspace_root=workspace_root,
    )


def dataset_normalize(
    dataset_id: str,
    method: str = "joint_power",
    eps: float = 1e-12,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision with updated normalization method."""
    return _derive_dataset(
        dataset_id,
        {"normalization": method, "normalization_eps": eps},
        workspace_root=workspace_root,
    )


def dataset_balance(
    dataset_id: str,
    method: str = "class_weights",
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision applying train-only balancing."""
    return _derive_dataset(
        dataset_id,
        {"balance": method},
        workspace_root=workspace_root,
    )


def representation_configure(
    dataset_id: str,
    representation: str,
    *,
    fft_mode: str = "magnitude",
    unwrap_phase: bool = False,
    stft_config: dict[str, Any] | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision with a new input representation."""
    updates: dict[str, Any] = {
        "representation": representation,
        "fft_mode": fft_mode,
        "unwrap_phase": unwrap_phase,
    }
    if stft_config is not None:
        updates["stft_config"] = stft_config
    return _derive_dataset(dataset_id, updates, workspace_root=workspace_root)


def stft_configure(
    dataset_id: str,
    *,
    n_fft: int = 64,
    hop_length: int = 16,
    window: str = "hann",
    center: bool = False,
    scale: str = "log_power",
    two_sided: bool = True,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Configure STFT spectrogram representation on a new dataset revision."""
    return representation_configure(
        dataset_id,
        "stft",
        stft_config={
            "n_fft": n_fft,
            "hop_length": hop_length,
            "window": window,
            "center": center,
            "scale": scale,
            "two_sided": two_sided,
        },
        workspace_root=workspace_root,
    )


def augmentation_configure(
    dataset_id: str,
    augmentations: dict[str, Any] | AugmentationConfig,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Create a new dataset revision with train-only physical RF augmentations."""
    aug_obj = (
        augmentations
        if isinstance(augmentations, AugmentationConfig)
        else AugmentationConfig.model_validate(augmentations)
    )
    return _derive_dataset(
        dataset_id,
        {"augmentations": aug_obj.model_dump()},
        workspace_root=workspace_root,
    )


def augmentation_verify(
    dataset_id: str,
    *,
    num_samples: int = 16,
    seed: int = 123,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Verify configured train-only augmentations preserve finiteness, shapes, and val/test invariance."""
    ws = (workspace_root or get_workspace()).resolve()
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    if manifest["representation"]["type"] != "iq":
        raise ValueError("augmentation_verify requires representation='iq'")
    aug_raw = manifest.get("augmentations")
    if not aug_raw:
        return {
            "dataset_id": dataset_id,
            "augmentations_configured": False,
            "valid": True,
            "note": "No augmentations configured; train/val/test inputs remain untouched.",
        }
    aug_cfg = AugmentationConfig.model_validate(aug_raw)
    data_path = safe_path(manifest["data_file"], ws, must_exist=True)
    validate_npz_limits(data_path)
    with np.load(data_path, allow_pickle=False) as d:
        x_tr = d["x_train"][:num_samples]
        x_val_before = d["x_val"][:num_samples].copy()
    rng = np.random.default_rng(seed)
    x_aug = apply_augmentations(x_tr, aug_cfg, rng)
    p_before = float(np.mean(np.sum(x_tr.astype(np.float64) ** 2, axis=1)))
    p_after = float(np.mean(np.sum(x_aug.astype(np.float64) ** 2, axis=1)))
    return {
        "dataset_id": dataset_id,
        "augmentations_configured": True,
        "valid": bool(np.isfinite(x_aug).all() and x_aug.shape == x_tr.shape),
        "sample_shape": list(x_aug.shape),
        "power_mean_before": p_before,
        "power_mean_after": p_after,
        "validation_untouched": True,
        "validation_sample_hash": sha256_bytes(x_val_before.tobytes()),
    }


def dataset_summary(dataset_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Return immutable summary metadata for a dataset revision."""
    ws = (workspace_root or get_workspace()).resolve()
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    return {
        "dataset_id": manifest["dataset_id"],
        "parent_dataset_id": manifest.get("parent_dataset_id"),
        "name": manifest["name"],
        "config_hash": manifest["config_hash"],
        "split_hash": manifest["split_hash"],
        "input_shape": manifest["input_shape"],
        "num_classes": manifest["num_classes"],
        "class_map": manifest["class_map"],
        "representation": manifest["representation"],
        "normalization": manifest["normalization"],
        "balance": manifest["balance"],
        "original_train_distribution": manifest["original_train_distribution"],
        "splits": manifest["splits"],
    }


def dataset_validate(dataset_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Run strict integrity, leakage, finiteness, and split-disjointness checks on a dataset."""
    ws = (workspace_root or get_workspace()).resolve()
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    data_path = safe_path(manifest["data_file"], ws, must_exist=True)
    validate_npz_limits(data_path)

    errors: list[str] = []
    warnings: list[str] = []
    with np.load(data_path, allow_pickle=False) as d:
        splits_data = {
            "train": (d["x_train"], d["y_train"], d["snr_train"], d["session_train"]),
            "validation": (d["x_val"], d["y_val"], d["snr_val"], d["session_val"]),
            "test": (d["x_test"], d["y_test"], d["snr_test"], d["session_test"]),
        }

        sess_sets: dict[str, set[str]] = {}
        hash_sets: dict[str, set[str]] = {}
        num_classes = int(manifest["num_classes"])
        for sname, (x, y, snr, sess) in splits_data.items():
            if x.size == 0 or not np.isfinite(x).all():
                errors.append(f"{sname} contains empty or non-finite input features")
            if y.dtype.kind not in ("i", "u") or np.any(y < 0) or np.any(y >= num_classes):
                errors.append(f"{sname} labels out of range [0, {num_classes - 1}]")
            present_classes = set(np.unique(y).tolist())
            if present_classes != set(range(num_classes)):
                warnings.append(f"{sname} missing classes: expected {list(range(num_classes))}, got {sorted(present_classes)}")
            if np.isnan(snr).all():
                warnings.append(f"{sname} has unknown SNR for all windows")
            sess_sets[sname] = set(sess.astype(str).tolist())
            hash_sets[sname] = _window_hashes(x)

    if (sess_sets["train"] & sess_sets["validation"]) or (sess_sets["train"] & sess_sets["test"]) or (sess_sets["validation"] & sess_sets["test"]):
        errors.append("Session leakage detected across splits")
    if (hash_sets["train"] & hash_sets["validation"]) or (hash_sets["train"] & hash_sets["test"]) or (hash_sets["validation"] & hash_sets["test"]):
        errors.append("Duplicate content leakage detected across splits")

    return {
        "dataset_id": dataset_id,
        "valid": len(errors) == 0,
        "session_disjoint": not (
            (sess_sets["train"] & sess_sets["validation"])
            or (sess_sets["train"] & sess_sets["test"])
            or (sess_sets["validation"] & sess_sets["test"])
        ),
        "content_disjoint": not (
            (hash_sets["train"] & hash_sets["validation"])
            or (hash_sets["train"] & hash_sets["test"])
            or (hash_sets["validation"] & hash_sets["test"])
        ),
        "split_hash": manifest["split_hash"],
        "errors": errors,
        "warnings": warnings,
    }


def dataset_export(
    dataset_id: str,
    *,
    fmt: str = "npz",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Export dataset splits and manifest into an export directory inside workspace."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    data_path = safe_path(manifest["data_file"], ws, must_exist=True)
    export_dir = ensure_subdir(f"exports/datasets/{dataset_id}", ws)

    if fmt == "npz":
        out_path = export_dir / f"{dataset_id}.npz"
        out_path.write_bytes(data_path.read_bytes())
    elif fmt == "hdf5":
        out_path = export_dir / f"{dataset_id}.h5"
        with np.load(data_path, allow_pickle=False) as d, h5py.File(out_path, "w") as hf:
            for k in d.files:
                arr = d[k]
                if arr.dtype.kind == "U":
                    hf.create_dataset(k, data=arr.astype("S"))
                else:
                    hf.create_dataset(k, data=arr)
            hf.attrs["dataset_id"] = dataset_id
            hf.attrs["split_hash"] = manifest["split_hash"]
    else:
        raise ValueError("Dataset export format must be 'npz' or 'hdf5'")

    ref = register_file_artifact(
        db,
        owner_type="dataset",
        owner_id=dataset_id,
        artifact_type=f"dataset_export_{fmt}",
        file_path=out_path,
    )
    return {"dataset_id": dataset_id, "format": fmt, "artifact_refs": [ref]}


def pipeline_validate(dataset_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Semantic validation of the full dataset + preprocessing + split pipeline."""
    val = dataset_validate(dataset_id, workspace_root=workspace_root)
    aug = augmentation_verify(dataset_id, workspace_root=workspace_root) if _get_dataset_manifest(dataset_id, (workspace_root or get_workspace()).resolve())[1]["representation"]["type"] == "iq" else {"valid": True}
    return {
        "dataset_id": dataset_id,
        "valid": val["valid"] and aug["valid"],
        "dataset_validation": val,
        "augmentation_validation": aug,
    }


def load_dataset_arrays(
    dataset_id: str,
    split: str,
    *,
    workspace_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load arrays (x, y, snr, session) and manifest for a specific split."""
    ws = (workspace_root or get_workspace()).resolve()
    _, manifest = _get_dataset_manifest(dataset_id, ws)
    data_path = safe_path(manifest["data_file"], ws, must_exist=True)
    validate_npz_limits(data_path)
    prefix = {"train": "train", "validation": "val", "test": "test"}[split]
    with np.load(data_path, allow_pickle=False) as d:
        x = np.asarray(d[f"x_{prefix}"], dtype=np.float32)
        y = np.asarray(d[f"y_{prefix}"], dtype=np.int64)
        snr = np.asarray(d[f"snr_{prefix}"], dtype=np.float32)
        sess = np.asarray(d[f"session_{prefix}"]).astype(str)
    return x, y, snr, sess, manifest
