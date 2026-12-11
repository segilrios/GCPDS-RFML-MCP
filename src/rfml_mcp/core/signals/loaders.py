"""Signal file loaders (SigMF, NPZ, NPY, raw binary IQ, HDF5, CSV) with strict validation."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from sigmf import sigmffile

from rfml_mcp.schemas import CaptureManifest
from rfml_mcp.storage import MAX_IMPORT_BYTES, safe_path, validate_npz_limits

DTYPE_MAP: dict[str, tuple[np.dtype, bool]] = {
    # mapping: dtype_str -> (numpy scalar/complex dtype, is_complex)
    "cf32_le": (np.dtype("<c8"), True),
    "cf32_be": (np.dtype(">c8"), True),
    "cf64_le": (np.dtype("<c16"), True),
    "ci16_le": (np.dtype("<i2"), False),
    "ci16_be": (np.dtype(">i2"), False),
    "ci8": (np.dtype("i1"), False),
    "float32_iq": (np.dtype("<f4"), False),
}


@dataclass
class LoadedSignal:
    """Validated in-memory signal payload ready for inspection or dataset construction."""

    iq: np.ndarray  # float32 [2, T] if continuous, or [N, 2, L] if pre-windowed
    is_windowed: bool
    dtype_str: str
    sample_rate_hz: float | None
    center_frequency_hz: float | None
    session_id: str
    source: str
    modulation: str | None
    snr_db: float | None
    snr_source: str
    labels: np.ndarray | None = None
    snr_per_item: np.ndarray | None = None
    session_per_item: np.ndarray | None = None
    annotations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    data_path: Path | None = None
    metadata_path: Path | None = None


def _complex_or_interleaved_to_2ch(arr: np.ndarray, dtype_str: str, iq_order: str = "iq") -> np.ndarray:
    """Convert 1D complex or interleaved real I/Q samples into float32 [2, T]."""
    if np.iscomplexobj(arr):
        real = arr.real.astype(np.float32)
        imag = arr.imag.astype(np.float32)
    else:
        if arr.ndim != 1 or arr.size % 2 != 0:
            raise ValueError(f"Interleaved IQ buffer must be 1D with even length, got shape {arr.shape}")
        pairs = arr.reshape(-1, 2).astype(np.float32)
        if dtype_str.startswith("ci16"):
            pairs = pairs / 32768.0
        elif dtype_str == "ci8":
            pairs = pairs / 128.0
        real, imag = pairs[:, 0], pairs[:, 1]

    if iq_order == "qi":
        out = np.stack([imag, real], axis=0)
    else:
        out = np.stack([real, imag], axis=0)

    if out.size == 0 or not np.isfinite(out).all():
        raise ValueError("Signal contains empty data or non-finite (NaN/Inf) values")
    return np.ascontiguousarray(out, dtype=np.float32)


def detect_format(path: Path, explicit_format: str | None = None) -> str:
    """Detect signal container format from explicit argument or extension."""
    if explicit_format is not None:
        return explicit_format
    name = path.name.lower()
    if name.endswith(".sigmf-meta") or name.endswith(".sigmf-data"):
        return "sigmf"
    if name.endswith(".npz"):
        return "npz"
    if name.endswith(".npy"):
        return "npy"
    if name.endswith(".h5") or name.endswith(".hdf5"):
        return "hdf5"
    if name.endswith(".csv"):
        return "csv"
    if name.endswith((".bin", ".iq", ".cfile", ".raw", ".fc32", ".sc16")):
        return "raw"
    raise ValueError(f"Cannot infer signal format for '{path.name}'. Specify format explicitly.")


def _load_sigmf(path: Path, manifest: CaptureManifest | None, ws_root: Path) -> LoadedSignal:
    if path.name.endswith(".sigmf-meta"):
        meta_path = path
        data_path = path.with_suffix(".sigmf-data")
    elif path.name.endswith(".sigmf-data"):
        data_path = path
        meta_path = path.with_suffix(".sigmf-meta")
    else:
        raise ValueError("SigMF file must end with .sigmf-meta or .sigmf-data")

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing SigMF metadata file: {meta_path.name}")
    if not data_path.exists():
        raise FileNotFoundError(f"Missing SigMF data file: {data_path.name}")
    if data_path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError(f"SigMF data exceeds size limit ({MAX_IMPORT_BYTES} bytes)")

    # Verify resolved paths remain inside workspace
    safe_path(meta_path.relative_to(ws_root), ws_root, must_exist=True)
    safe_path(data_path.relative_to(ws_root), ws_root, must_exist=True)

    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    global_meta = meta_obj.get("global", {})
    datatype = global_meta.get("core:datatype")
    if datatype not in DTYPE_MAP:
        raise ValueError(
            f"Unsupported or missing SigMF core:datatype '{datatype}'. "
            f"Supported: {sorted(DTYPE_MAP)}"
        )

    # Validate SigMF structure using sigmf library
    sig = sigmffile.fromfile(str(meta_path), skip_checksum=False)
    sample_rate = global_meta.get("core:sample_rate")
    if sample_rate is None and manifest is not None:
        sample_rate = manifest.sample_rate_hz

    captures = meta_obj.get("captures", [])
    center_freq = captures[0].get("core:frequency") if captures else None
    if center_freq is None and manifest is not None:
        center_freq = manifest.center_frequency_hz

    np_dtype, is_complex = DTYPE_MAP[datatype]
    raw = np.fromfile(data_path, dtype=np_dtype)
    iq_order = manifest.iq_order if manifest is not None else "iq"
    iq = _complex_or_interleaved_to_2ch(raw, datatype, iq_order=iq_order)

    annotations_raw = meta_obj.get("annotations", [])
    annotations: list[dict[str, Any]] = []
    for ann in annotations_raw:
        annotations.append(
            {
                "sample_start": int(ann.get("core:sample_start", 0)),
                "sample_count": int(ann.get("core:sample_count", iq.shape[1])),
                "label": ann.get("core:label") or ann.get("rfml:modulation"),
                "snr_db": ann.get("rfml:snr_db"),
                "snr_source": ann.get("rfml:snr_source"),
                "session_id": ann.get("rfml:session_id"),
            }
        )

    session_id = (
        (manifest.session_id if manifest else None)
        or global_meta.get("rfml:session_id")
        or (annotations[0].get("session_id") if annotations else None)
        or meta_path.stem
    )
    modulation = (
        (manifest.modulation if manifest else None)
        or global_meta.get("rfml:modulation")
        or (annotations[0].get("label") if annotations else None)
    )
    snr_db = (
        (manifest.snr_db if manifest else None)
        if manifest and manifest.snr_db is not None
        else global_meta.get("rfml:snr_db")
        or (annotations[0].get("snr_db") if annotations else None)
    )
    snr_source = (
        manifest.snr_source
        if manifest and manifest.snr_source != "unknown"
        else global_meta.get("rfml:snr_source")
        or (annotations[0].get("snr_source") if annotations else None)
        or ("unknown" if snr_db is None else "measured")
    )
    source = (
        (manifest.source if manifest else None)
        or global_meta.get("core:recorder")
        or global_meta.get("rfml:source")
        or "sigmf"
    )
    warnings: list[str] = []
    if sample_rate is None:
        warnings.append("SigMF metadata does not specify core:sample_rate.")
    if modulation is None and not annotations:
        warnings.append("No modulation label found; capture is usable for inspection/inference only.")

    return LoadedSignal(
        iq=iq,
        is_windowed=False,
        dtype_str=datatype,
        sample_rate_hz=float(sample_rate) if sample_rate is not None else None,
        center_frequency_hz=float(center_freq) if center_freq is not None else None,
        session_id=str(session_id),
        source=str(source),
        modulation=str(modulation) if modulation is not None else None,
        snr_db=float(snr_db) if snr_db is not None else None,
        snr_source=str(snr_source),
        annotations=annotations,
        warnings=warnings,
        metadata={"sigmf_version": sig.get_global_info().get("core:version"), "global": global_meta},
        data_path=data_path,
        metadata_path=meta_path,
    )


def _load_npz(path: Path, manifest: CaptureManifest | None) -> LoadedSignal:
    validate_npz_limits(path)
    with np.load(path, allow_pickle=False) as data:
        if "iq" not in data:
            raise ValueError("NPZ file must contain array key 'iq'")
        arr = data["iq"]
        if arr.dtype == object or any(data[k].dtype == object for k in data.files):
            raise ValueError("NPZ contains object arrays, which are forbidden for safety")

        warnings: list[str] = []
        if arr.ndim == 3 and arr.shape[1] == 2 and arr.dtype.kind == "f":
            iq = np.ascontiguousarray(arr, dtype=np.float32)
            is_windowed = True
        elif arr.ndim == 1 and np.iscomplexobj(arr):
            iq = _complex_or_interleaved_to_2ch(arr, "cf32_le")
            is_windowed = False
        elif arr.ndim == 2 and arr.shape[0] == 2 and arr.dtype.kind == "f":
            iq_order = manifest.iq_order if manifest else "iq"
            iq = np.ascontiguousarray(arr if iq_order == "iq" else arr[[1, 0], :], dtype=np.float32)
            is_windowed = False
        else:
            raise ValueError(
                f"Unsupported NPZ 'iq' shape/dtype {arr.shape} ({arr.dtype}). "
                "Expected float [N, 2, L], float [2, T], or 1D complex."
            )

        if iq.size == 0 or not np.isfinite(iq).all():
            raise ValueError("NPZ 'iq' array must be non-empty and finite")

        labels = None
        if "label" in data:
            labels = data["label"]
            if is_windowed and labels.shape != (iq.shape[0],):
                raise ValueError("NPZ 'label' shape does not match number of windows N")
            if labels.dtype.kind not in ("i", "u", "U"):
                raise ValueError("NPZ 'label' must be integer or unicode string array")

        snr_per_item = None
        snr_db: float | None = manifest.snr_db if manifest else None
        if "snr_db" in data:
            snr_arr = np.asarray(data["snr_db"], dtype=np.float32)
            if is_windowed and snr_arr.shape == (iq.shape[0],):
                snr_per_item = snr_arr
                finite = snr_arr[np.isfinite(snr_arr)]
                if finite.size > 0 and np.allclose(finite, finite[0]):
                    snr_db = float(finite[0])
            elif snr_arr.size == 1 and np.isfinite(snr_arr).all():
                snr_db = float(snr_arr.reshape(-1)[0])

        session_per_item = None
        session_id = (manifest.session_id if manifest and manifest.session_id else path.stem)
        if "session_id" in data:
            sess_arr = data["session_id"]
            if sess_arr.dtype.kind not in ("U", "i", "u"):
                raise ValueError("NPZ 'session_id' must use unicode strings or integers, not object")
            if is_windowed and sess_arr.shape == (iq.shape[0],):
                session_per_item = sess_arr.astype(str)
            elif sess_arr.size == 1:
                session_id = str(sess_arr.reshape(-1)[0])

        sample_rate = manifest.sample_rate_hz if manifest else None
        if "sample_rate_hz" in data and sample_rate is None:
            sample_rate = float(np.asarray(data["sample_rate_hz"]).reshape(-1)[0])

        if sample_rate is None:
            warnings.append("No sample_rate_hz provided for NPZ capture.")

        return LoadedSignal(
            iq=iq,
            is_windowed=is_windowed,
            dtype_str="float32_iq",
            sample_rate_hz=sample_rate,
            center_frequency_hz=manifest.center_frequency_hz if manifest else None,
            session_id=session_id,
            source=manifest.source if manifest else "npz",
            modulation=manifest.modulation if manifest else None,
            snr_db=snr_db,
            snr_source=(manifest.snr_source if manifest else ("unknown" if snr_db is None else "estimated")),
            labels=labels,
            snr_per_item=snr_per_item,
            session_per_item=session_per_item,
            warnings=warnings,
            data_path=path,
        )


def _load_raw_or_npy(path: Path, fmt: str, manifest: CaptureManifest | None) -> LoadedSignal:
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError(f"File exceeds size limit ({MAX_IMPORT_BYTES} bytes)")
    if manifest is None or manifest.sample_rate_hz is None or manifest.session_id is None:
        raise ValueError(
            f"Format '{fmt}' lacks embedded metadata; a manifest with sample_rate_hz and session_id is required."
        )
    if fmt == "raw":
        if manifest.dtype is None or manifest.dtype not in DTYPE_MAP:
            raise ValueError(
                f"Raw IQ import requires explicit dtype in manifest. Supported: {sorted(DTYPE_MAP)}"
            )
        np_dtype, _ = DTYPE_MAP[manifest.dtype]
        raw = np.fromfile(path, dtype=np_dtype)
        iq = _complex_or_interleaved_to_2ch(raw, manifest.dtype, iq_order=manifest.iq_order)
        is_windowed = False
        dtype_str = manifest.dtype
    else:
        arr = np.load(path, allow_pickle=False)
        if arr.dtype == object:
            raise ValueError("NPY object arrays are forbidden")
        if arr.ndim == 3 and arr.shape[1] == 2 and arr.dtype.kind == "f":
            iq = np.ascontiguousarray(arr, dtype=np.float32)
            is_windowed = True
            dtype_str = "float32_iq"
        elif arr.ndim == 1 and np.iscomplexobj(arr):
            iq = _complex_or_interleaved_to_2ch(arr, "cf32_le", iq_order=manifest.iq_order)
            is_windowed = False
            dtype_str = "cf32_le"
        elif arr.ndim == 2 and arr.shape[0] == 2 and arr.dtype.kind == "f":
            iq = np.ascontiguousarray(
                arr if manifest.iq_order == "iq" else arr[[1, 0], :], dtype=np.float32
            )
            is_windowed = False
            dtype_str = "float32_iq"
        else:
            raise ValueError(f"Unsupported NPY shape/dtype: {arr.shape} ({arr.dtype})")

    return LoadedSignal(
        iq=iq,
        is_windowed=is_windowed,
        dtype_str=dtype_str,
        sample_rate_hz=float(manifest.sample_rate_hz),
        center_frequency_hz=manifest.center_frequency_hz,
        session_id=manifest.session_id,
        source=manifest.source,
        modulation=manifest.modulation,
        snr_db=manifest.snr_db,
        snr_source=manifest.snr_source,
        data_path=path,
    )


def _load_hdf5(path: Path, manifest: CaptureManifest | None) -> LoadedSignal:
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError(f"HDF5 file exceeds size limit ({MAX_IMPORT_BYTES} bytes)")
    key = manifest.dataset_key if manifest and manifest.dataset_key else "iq"
    with h5py.File(path, "r") as hf:
        if key not in hf:
            raise ValueError(f"HDF5 key '{key}' not found. Available keys: {list(hf.keys())}")
        arr = hf[key][...]
        if arr.ndim == 3 and arr.shape[1] == 2 and arr.dtype.kind == "f":
            iq = np.ascontiguousarray(arr, dtype=np.float32)
            is_windowed = True
        elif arr.ndim == 1 and np.iscomplexobj(arr):
            iq = _complex_or_interleaved_to_2ch(arr, "cf32_le")
            is_windowed = False
        elif arr.ndim == 2 and arr.shape[0] == 2 and arr.dtype.kind == "f":
            iq = np.ascontiguousarray(arr, dtype=np.float32)
            is_windowed = False
        else:
            raise ValueError(f"Unsupported HDF5 '{key}' shape/dtype: {arr.shape} ({arr.dtype})")
        attrs = dict(hf.attrs)
        labels = hf["label"][...] if "label" in hf else None
        snr_arr = hf["snr_db"][...] if "snr_db" in hf else None

    if iq.size == 0 or not np.isfinite(iq).all():
        raise ValueError("HDF5 signal contains empty or non-finite values")
    sample_rate = (
        manifest.sample_rate_hz
        if manifest and manifest.sample_rate_hz is not None
        else attrs.get("sample_rate_hz")
    )
    session_id = (
        manifest.session_id
        if manifest and manifest.session_id
        else str(attrs.get("session_id", path.stem))
    )
    snr_db = manifest.snr_db if manifest else (float(attrs["snr_db"]) if "snr_db" in attrs else None)
    return LoadedSignal(
        iq=iq,
        is_windowed=is_windowed,
        dtype_str="float32_iq",
        sample_rate_hz=float(sample_rate) if sample_rate is not None else None,
        center_frequency_hz=manifest.center_frequency_hz if manifest else None,
        session_id=session_id,
        source=manifest.source if manifest else "hdf5",
        modulation=manifest.modulation if manifest else (str(attrs["modulation"]) if "modulation" in attrs else None),
        snr_db=snr_db,
        snr_source=manifest.snr_source if manifest else ("unknown" if snr_db is None else "estimated"),
        labels=labels,
        snr_per_item=np.asarray(snr_arr, dtype=np.float32) if snr_arr is not None and is_windowed else None,
        data_path=path,
    )


def _load_csv(path: Path, manifest: CaptureManifest | None) -> LoadedSignal:
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ValueError(f"CSV file exceeds size limit ({MAX_IMPORT_BYTES} bytes)")
    if manifest is None or manifest.sample_rate_hz is None or manifest.session_id is None:
        raise ValueError("CSV import requires a manifest with sample_rate_hz and session_id")
    i_col = manifest.i_column or "i"
    q_col = manifest.q_column or "q"
    i_vals: list[float] = []
    q_vals: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or i_col not in reader.fieldnames or q_col not in reader.fieldnames:
            raise ValueError(
                f"CSV must contain explicit columns '{i_col}' and '{q_col}'. Found: {reader.fieldnames}"
            )
        for row in reader:
            i_vals.append(float(row[i_col]))
            q_vals.append(float(row[q_col]))
    if not i_vals:
        raise ValueError("CSV contains no sample rows")
    iq = np.stack([np.asarray(i_vals, dtype=np.float32), np.asarray(q_vals, dtype=np.float32)], axis=0)
    if not np.isfinite(iq).all():
        raise ValueError("CSV contains non-finite values")
    return LoadedSignal(
        iq=iq,
        is_windowed=False,
        dtype_str="float32_iq",
        sample_rate_hz=float(manifest.sample_rate_hz),
        center_frequency_hz=manifest.center_frequency_hz,
        session_id=manifest.session_id,
        source=manifest.source,
        modulation=manifest.modulation,
        snr_db=manifest.snr_db,
        snr_source=manifest.snr_source,
        data_path=path,
    )


def load_signal_file(
    relative_path: str,
    *,
    fmt: str | None = None,
    manifest: CaptureManifest | None = None,
    workspace_root: Path | None = None,
) -> LoadedSignal:
    """Safely load and validate a signal capture inside RFML_WORKSPACE."""
    path = safe_path(relative_path, workspace_root, must_exist=True)
    ws_root = path.parents[len(Path(relative_path).parts) - 1] if workspace_root is None else workspace_root
    resolved_fmt = detect_format(path, fmt)
    if resolved_fmt == "sigmf":
        return _load_sigmf(path, manifest, ws_root.resolve())
    if resolved_fmt == "npz":
        return _load_npz(path, manifest)
    if resolved_fmt in ("npy", "raw"):
        return _load_raw_or_npy(path, resolved_fmt, manifest)
    if resolved_fmt == "hdf5":
        return _load_hdf5(path, manifest)
    if resolved_fmt == "csv":
        return _load_csv(path, manifest)
    raise ValueError(f"Unsupported signal format: {resolved_fmt}")
