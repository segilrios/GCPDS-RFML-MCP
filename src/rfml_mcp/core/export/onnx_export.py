"""ONNX model export and ONNX Runtime numerical parity verification."""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from rfml_mcp.core.datasets import load_dataset_arrays
from rfml_mcp.core.environment import resolve_device
from rfml_mcp.core.models import build
from rfml_mcp.core.training.checkpoints import load_verified_weights
from rfml_mcp.schemas import OnnxExportRequest
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    get_workspace,
    register_file_artifact,
    relative_to_workspace,
    safe_path,
    utc_now_iso,
)


def _export_onnx_file(
    model: torch.nn.Module,
    sample: torch.Tensor,
    out_path: Path,
    *,
    opset: int,
    dynamic_batch: bool,
) -> None:
    """Export PyTorch model to ONNX while redirecting stdout to stderr for STDIO MCP safety."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(sys.stderr):
        if opset >= 18:
            dyn_shapes = ({0: torch.export.Dim("batch", min=1, max=4096)},) if dynamic_batch else None
            torch.onnx.export(
                model,
                (sample,),
                str(out_path),
                input_names=["input"],
                output_names=["logits"],
                opset_version=opset,
                dynamo=True,
                external_data=False,
                dynamic_shapes=dyn_shapes,
            )
        else:
            dyn_axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
            torch.onnx.export(
                model,
                (sample,),
                str(out_path),
                input_names=["input"],
                output_names=["logits"],
                opset_version=opset,
                dynamo=False,
                dynamic_axes=dyn_axes,
            )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)


def model_verify_parity(
    run_id: str,
    *,
    device: str = "cpu",
    atol: float = 1e-5,
    rtol: float = 1e-4,
    num_samples: int = 16,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Compare PyTorch eval logits against ONNX Runtime logits on real validation samples."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    arch_cfg = json.loads(mdl_row["config_json"])
    onnx_path = safe_path(f"{run_row['run_dir']}/model.onnx", ws, must_exist=True)

    dev = resolve_device(device)
    model, _ = build(arch_cfg, max_parameters=2_000_000, profile="experimental")
    model.load_state_dict(load_verified_weights(db, run_id, map_location=dev))
    model = model.to(dev).eval()

    x_val, _, _, _, _ = load_dataset_arrays(run_row["dataset_id"], "validation", workspace_root=ws)
    x_batch = np.ascontiguousarray(x_val[: min(num_samples, len(x_val))], dtype=np.float32)
    x_one = np.ascontiguousarray(x_batch[:1], dtype=np.float32)

    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    in_name = sess.get_inputs()[0].name

    with torch.no_grad():
        pt_batch = model(torch.from_numpy(x_batch).to(dev)).cpu().numpy()
        pt_one = model(torch.from_numpy(x_one).to(dev)).cpu().numpy()

    ort_batch = sess.run(None, {in_name: x_batch})[0]
    ort_one = sess.run(None, {in_name: x_one})[0]

    abs_diff = np.abs(pt_batch - ort_batch)
    abs_diff_one = np.abs(pt_one - ort_one)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    max_abs_one = float(np.max(abs_diff_one))
    passed = bool(
        np.allclose(pt_batch, ort_batch, atol=atol, rtol=rtol)
        and np.allclose(pt_one, ort_one, atol=atol, rtol=rtol)
    )

    return {
        "run_id": run_id,
        "onnx_path": relative_to_workspace(onnx_path, ws),
        "device": str(dev),
        "ort_providers": sess.get_providers(),
        "num_samples_checked": int(len(x_batch)),
        "atol": atol,
        "rtol": rtol,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "batch1_max_abs_diff": max_abs_one,
        "passed": passed,
    }


def model_export_onnx(
    run_id: str,
    *,
    opset: int = 18,
    dynamic_batch: bool = True,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Export a trained run's best weights to ONNX and verify numerical parity with ONNX Runtime."""
    req = OnnxExportRequest(
        run_id=run_id,
        opset=opset,
        dynamic_batch=dynamic_batch,
        atol=atol,
        rtol=rtol,
    )
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (req.run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {req.run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (run_row["dataset_id"],))
    arch_cfg = json.loads(mdl_row["config_json"])
    ds_manifest = json.loads((ws / ds_row["manifest_path"]).read_text(encoding="utf-8"))

    model, _ = build(arch_cfg, max_parameters=2_000_000, profile="experimental")
    model.load_state_dict(load_verified_weights(db, req.run_id, map_location="cpu"))
    model.eval()

    run_dir = ws / run_row["run_dir"]
    onnx_path = run_dir / "model.onnx"
    sample = torch.randn(2, *arch_cfg["input_shape"], dtype=torch.float32)
    _export_onnx_file(model, sample, onnx_path, opset=req.opset, dynamic_batch=req.dynamic_batch)

    parity = model_verify_parity(
        req.run_id,
        device="cpu",
        atol=req.atol,
        rtol=req.rtol,
        workspace_root=ws,
    )
    contract = {
        "schema_version": "1.0",
        "run_id": req.run_id,
        "model_id": run_row["model_id"],
        "dataset_id": run_row["dataset_id"],
        "opset": req.opset,
        "dynamic_batch": req.dynamic_batch,
        "input_name": "input",
        "output_name": "logits",
        "input_shape": ["batch" if req.dynamic_batch else 2, *arch_cfg["input_shape"]],
        "output_shape": ["batch" if req.dynamic_batch else 2, arch_cfg["num_classes"]],
        "dtype": "float32",
        "class_map": ds_manifest["class_map"],
        "preprocessing": {
            "representation": ds_manifest["representation"],
            "normalization": ds_manifest["normalization"],
            "window_length": ds_manifest["window_length"],
        },
        "parity": parity,
        "exported_at": utc_now_iso(),
    }
    contract_path = run_dir / "onnx_contract.json"
    atomic_write_json(contract_path, contract)

    ref_onnx = register_file_artifact(
        db, owner_type="run", owner_id=req.run_id, artifact_type="model_onnx", file_path=onnx_path
    )
    ref_contract = register_file_artifact(
        db, owner_type="run", owner_id=req.run_id, artifact_type="onnx_contract", file_path=contract_path
    )
    return {
        **contract,
        "onnx_size_bytes": onnx_path.stat().st_size,
        "artifact_refs": [ref_onnx, ref_contract],
    }
