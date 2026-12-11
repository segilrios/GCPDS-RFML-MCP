"""Self-contained Python code, Jupyter notebook, and experiment bundle exporter."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import jinja2
import nbformat as nbf
import torch
import yaml

from rfml_mcp.core.environment import environment_validate
from rfml_mcp.core.evaluation.manager import evaluation_run
from rfml_mcp.core.models import build, render_model_python_code
from rfml_mcp.core.training.checkpoints import load_verified_weights
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    atomic_write_text,
    ensure_subdir,
    get_workspace,
    register_file_artifact,
    relative_to_workspace,
    safe_path,
    sha256_file,
    utc_now_iso,
)

from .onnx_export import model_export_onnx

_TRAIN_PY_TEMPLATE = '''"""Standalone reproducible training script exported by GCPDS-RFML-MCP."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import build_model


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train exported RFML CNN standalone")
    parser.add_argument("--data", default="dataset.npz", help="Path to dataset NPZ")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--out-weights", default="retrained_weights.pt")
    args = parser.parse_args()

    bundle_dir = Path(__file__).resolve().parent
    cfg = yaml.safe_load((bundle_dir / args.config).read_text(encoding="utf-8"))
    seed_all(int(cfg.get("seed", 42)))

    data_path = Path(args.data) if Path(args.data).is_absolute() else (bundle_dir / args.data)
    with np.load(data_path, allow_pickle=False) as d:
        x_tr, y_tr = d["x_train"], d["y_train"]
        x_val, y_val = d["x_val"], d["y_val"]

    bs = int(cfg["batch_size"])
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 42)))
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=bs, shuffle=True, generator=gen)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)), batch_size=bs, shuffle=False)

    device = torch.device("cuda" if cfg.get("device") == "auto" and torch.cuda.is_available() else "cpu")
    model = build_model().to(device)

    opt_cfg = cfg["optimizer"]
    opt_cls = getattr(torch.optim, opt_cfg["type"])
    opt_kwargs = {"lr": float(opt_cfg["lr"]), "weight_decay": float(opt_cfg.get("weight_decay", 0.0))}
    if opt_cfg["type"] == "SGD":
        opt_kwargs["momentum"] = float(opt_cfg.get("momentum", 0.9))
    optimizer = opt_cls(model.parameters(), **opt_kwargs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg["loss"].get("label_smoothing", 0.0)))

    best_val_acc = -1.0
    history = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            if cfg.get("gradient_clip_norm"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["gradient_clip_norm"]))
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            tr_ok += int((logits.argmax(1) == yb).sum().item())
            tr_n += len(yb)

        model.eval()
        val_loss, val_ok, val_n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += float(loss_fn(logits, yb).item()) * len(yb)
                val_ok += int((logits.argmax(1) == yb).sum().item())
                val_n += len(yb)
        va_acc = val_ok / max(1, val_n)
        history.append({"epoch": epoch, "train_loss": tr_loss / tr_n, "train_acc": tr_ok / tr_n, "val_loss": val_loss / val_n, "val_acc": va_acc})
        print(f"Epoch {epoch:02d}: train_loss={tr_loss/tr_n:.4f} val_loss={val_loss/val_n:.4f} val_acc={va_acc:.4f}")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), bundle_dir / args.out_weights)

    with (bundle_dir / "retrained_history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Finished standalone training. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
'''


_INFERENCE_PY_TEMPLATE = '''"""Standalone PyTorch and ONNX Runtime inference script exported by GCPDS-RFML-MCP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import build_model


def preprocess_iq(iq: np.ndarray, prep: dict) -> np.ndarray:
    arr = np.asarray(iq, dtype=np.float32)
    norm_cfg = prep.get("normalization", {})
    if norm_cfg.get("method") == "joint_power":
        eps = float(norm_cfg.get("eps", 1e-12))
        power = np.mean(np.sum(arr.astype(np.float64) ** 2, axis=1), axis=1)
        scale = np.sqrt(np.maximum(power, eps))[:, None, None].astype(np.float32)
        arr = arr / scale
    return np.ascontiguousarray(arr, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone RFML inference")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default="pytorch")
    parser.add_argument("--input-npz", default=None, help="Optional NPZ file containing array 'x_val' or 'iq'")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    bundle_dir = Path(__file__).resolve().parent
    labels = json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8"))
    inv_labels = {int(v): k for k, v in labels["class_map"].items()}
    prep = json.loads((bundle_dir / "preprocessing.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((bundle_dir / "model_config.json").read_text(encoding="utf-8"))

    if args.input_npz:
        with np.load(args.input_npz, allow_pickle=False) as d:
            key = "x_val" if "x_val" in d else "iq"
            x = np.asarray(d[key][: args.limit], dtype=np.float32)
            if key == "iq" and prep.get("representation", {}).get("type") == "iq":
                x = preprocess_iq(x, prep)
    else:
        x = np.zeros((args.limit, *model_cfg["input_shape"]), dtype=np.float32)

    if args.backend == "pytorch":
        model = build_model()
        state = torch.load(bundle_dir / "best_weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x)).numpy()
    else:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(bundle_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: x})[0]

    preds = np.argmax(logits, axis=1)
    results = [{"sample": i, "pred_id": int(p), "pred_label": inv_labels.get(int(p), str(p))} for i, p in enumerate(preds)]
    print(json.dumps({"backend": args.backend, "predictions": results}, indent=2))


if __name__ == "__main__":
    main()
'''


def _build_notebook(
    *,
    run_id: str,
    model_name: str,
    arch_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    ds_manifest: dict[str, Any],
    metrics: dict[str, Any] | None,
) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            f"# Experimento Reproducible RFML: `{model_name}` (`{run_id}`)\n\n"
            "Este notebook fue exportado por **GCPDS-RFML-MCP** para reproducir e inspeccionar el modelo, "
            "sus métricas y la inferencia PyTorch/ONNX sin depender del servidor MCP ni de un LLM.\n\n"
            f"- **Dataset:** `{ds_manifest['dataset_id']}` (representación `{ds_manifest['representation']['type']}`, "
            f"ventana `{ds_manifest['window_length']}`, `split_hash={ds_manifest['split_hash']}`)\n"
            f"- **Clases:** `{ds_manifest['classes']}`\n"
            f"- **Semilla:** `{train_cfg.get('seed')}` | **Épocas configuradas:** `{train_cfg.get('epochs')}`"
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import torch\n"
            "import yaml\n"
            "from model import build_model\n\n"
            "bundle_dir = Path('.')\n"
            "cfg = yaml.safe_load((bundle_dir / 'config.yaml').read_text())\n"
            "labels = json.loads((bundle_dir / 'labels.json').read_text())\n"
            "model_summary = json.loads((bundle_dir / 'model_summary.json').read_text())\n"
            "print('Modelo:', model_summary['name'], '| Parámetros:', model_summary['parameters'])\n"
            "print('Clases:', labels['class_map'])"
        ),
        nbf.v4.new_markdown_cell("## 1. Inspección de curvas de entrenamiento y métricas"),
        nbf.v4.new_code_cell(
            "if (bundle_dir / 'history.csv').exists():\n"
            "    hist_lines = (bundle_dir / 'history.csv').read_text().strip().splitlines()\n"
            "    print('Épocas registradas:', len(hist_lines) - 1)\n"
            "    print('\\n'.join(hist_lines[:6]))\n"
            "if (bundle_dir / 'metrics.json').exists():\n"
            "    metrics = json.loads((bundle_dir / 'metrics.json').read_text())\n"
            "    print('Accuracy:', metrics.get('accuracy'), '| Macro F1:', metrics.get('macro_f1'))"
        ),
        nbf.v4.new_markdown_cell("## 2. Carga segura de pesos PyTorch y verificación de paridad ONNX"),
        nbf.v4.new_code_cell(
            "model = build_model()\n"
            "state = torch.load(bundle_dir / 'best_weights.pt', map_location='cpu', weights_only=True)\n"
            "model.load_state_dict(state)\n"
            "model.eval()\n\n"
            "model_cfg = json.loads((bundle_dir / 'model_config.json').read_text())\n"
            "x_dummy = torch.randn(4, *cfg.get('input_shape', model_cfg['input_shape']))\n"
            "with torch.no_grad():\n"
            "    pt_logits = model(x_dummy).numpy()\n\n"
            "if (bundle_dir / 'model.onnx').exists():\n"
            "    import onnxruntime as ort\n"
            "    sess = ort.InferenceSession(str(bundle_dir / 'model.onnx'), providers=['CPUExecutionProvider'])\n"
            "    ort_logits = sess.run(None, {sess.get_inputs()[0].name: x_dummy.numpy()})[0]\n"
            "    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))\n"
            "    print('Max abs diff PyTorch vs ONNX Runtime:', max_diff)"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Reentrenamiento independiente\n"
            "Para reentrenar desde cero con el dataset exportado, ejecutar `python train.py --data dataset.npz` "
            "(cuando el bundle incluya `dataset.npz`) o `python inference.py --backend onnx`."
        ),
    ]
    # Replace pandas import in cell 1 so notebook requires zero extra packages like pandas
    cells[1] = nbf.v4.new_code_cell(
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import torch\n"
        "import yaml\n"
        "from model import build_model\n\n"
        "bundle_dir = Path('.')\n"
        "cfg = yaml.safe_load((bundle_dir / 'config.yaml').read_text())\n"
        "labels = json.loads((bundle_dir / 'labels.json').read_text())\n"
        "model_summary = json.loads((bundle_dir / 'model_summary.json').read_text())\n"
        "print('Modelo:', model_summary['name'], '| Parámetros:', model_summary['parameters'])\n"
        "print('Clases:', labels['class_map'])"
    )
    nb["cells"] = cells
    return nb


def code_generate(run_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Generate standalone model.py, train.py, and inference.py inside the run directory."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    _, mdl_summary = build(json.loads(mdl_row["config_json"]), max_parameters=2_000_000, profile="experimental")
    arch_cfg = mdl_summary["normalized_config"]
    run_dir = ws / run_row["run_dir"]

    model_py = render_model_python_code(arch_cfg)
    train_py = jinja2.Template(_TRAIN_PY_TEMPLATE).render()
    infer_py = jinja2.Template(_INFERENCE_PY_TEMPLATE).render()

    p_model = atomic_write_text(run_dir / "model.py", model_py)
    p_train = atomic_write_text(run_dir / "train.py", train_py)
    p_infer = atomic_write_text(run_dir / "inference.py", infer_py)

    refs = [
        register_file_artifact(db, owner_type="run", owner_id=run_id, artifact_type="code_model_py", file_path=p_model),
        register_file_artifact(db, owner_type="run", owner_id=run_id, artifact_type="code_train_py", file_path=p_train),
        register_file_artifact(db, owner_type="run", owner_id=run_id, artifact_type="code_inference_py", file_path=p_infer),
    ]
    return {"run_id": run_id, "files": ["model.py", "train.py", "inference.py"], "artifact_refs": refs}


def notebook_generate(run_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Generate a pedagogical, standalone Jupyter notebook (experiment.ipynb) for a run."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (run_row["dataset_id"],))
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (run_row["experiment_config_id"],),
    )

    arch_cfg = json.loads(mdl_row["config_json"])
    train_cfg = json.loads(exp_row["config_json"])
    ds_manifest = json.loads((ws / ds_row["manifest_path"]).read_text(encoding="utf-8"))
    run_dir = ws / run_row["run_dir"]
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    nb = _build_notebook(
        run_id=run_id,
        model_name=mdl_row["name"],
        arch_cfg=arch_cfg,
        train_cfg=train_cfg,
        ds_manifest=ds_manifest,
        metrics=metrics,
    )
    nb_path = run_dir / "experiment.ipynb"
    atomic_write_text(nb_path, nbf.writes(nb))
    ref = register_file_artifact(
        db, owner_type="run", owner_id=run_id, artifact_type="notebook_ipynb", file_path=nb_path
    )
    return {"run_id": run_id, "notebook_path": relative_to_workspace(nb_path, ws), "artifact_refs": [ref]}


def experiment_export(
    run_id: str,
    *,
    include_dataset_npz: bool = True,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Export a complete, self-contained, SHA-256-manifested experiment bundle."""
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if run_row is None:
        raise ValueError(f"Unknown run_id: {run_id}")
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    ds_row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (run_row["dataset_id"],))
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (run_row["experiment_config_id"],),
    )

    run_dir = ws / run_row["run_dir"]
    _, full_mdl_summary = build(json.loads(mdl_row["config_json"]), max_parameters=2_000_000, profile="experimental")
    arch_cfg = full_mdl_summary["normalized_config"]
    mdl_summary = json.loads(mdl_row["summary_json"])
    train_cfg = json.loads(exp_row["config_json"])
    ds_manifest = json.loads((ws / ds_row["manifest_path"]).read_text(encoding="utf-8"))

    # Ensure metrics, code, notebook, and ONNX exist
    if not (run_dir / "metrics.json").exists():
        evaluation_run(run_id, split="validation", include_dsp_baseline=True, workspace_root=ws)
    if not (run_dir / "model.onnx").exists():
        model_export_onnx(run_id, workspace_root=ws)
    code_generate(run_id, workspace_root=ws)
    notebook_generate(run_id, workspace_root=ws)

    export_dir = ensure_subdir(f"exports/experiments/{run_id}", ws)

    atomic_write_text(export_dir / "config.yaml", yaml.safe_dump(train_cfg, sort_keys=False))
    atomic_write_json(export_dir / "model_config.json", arch_cfg)
    atomic_write_json(export_dir / "model_summary.json", mdl_summary)
    atomic_write_json(export_dir / "dataset_manifest.json", ds_manifest)
    atomic_write_json(export_dir / "environment.json", environment_validate())
    atomic_write_json(
        export_dir / "labels.json",
        {"num_classes": ds_manifest["num_classes"], "classes": ds_manifest["classes"], "class_map": ds_manifest["class_map"]},
    )
    atomic_write_json(
        export_dir / "preprocessing.json",
        {
            "representation": ds_manifest["representation"],
            "normalization": ds_manifest["normalization"],
            "window_length": ds_manifest["window_length"],
            "hop": ds_manifest["hop"],
            "tail_policy": ds_manifest["tail_policy"],
        },
    )
    atomic_write_text(
        export_dir / "requirements.txt",
        "\n".join([
            "torch>=2.5,<3",
            "numpy>=1.26,<3",
            "pyyaml>=6,<7",
            "onnx>=1.16",
            "onnxruntime>=1.19",
        ])
        + "\n",
    )

    for fname in ("model.py", "train.py", "inference.py", "experiment.ipynb", "metrics.json", "history.csv", "best_weights.pt", "model.onnx", "onnx_contract.json"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)

    shutil.copy2(safe_path(ds_manifest["split_file"], ws, must_exist=True), export_dir / "split_indices.npz")
    if include_dataset_npz:
        shutil.copy2(safe_path(ds_manifest["data_file"], ws, must_exist=True), export_dir / "dataset.npz")

    for sub in ("checkpoints", "plots"):
        src_sub = run_dir / sub
        dst_sub = export_dir / sub
        if src_sub.exists():
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)

    readme_txt = (
        f"# Experimento RFML Exportado: {mdl_row['name']} ({run_id})\n\n"
        "## Reproducción rápida sin MCP\n"
        "```bash\n"
        "python model.py\n"
        "python inference.py --backend pytorch\n"
        "python inference.py --backend onnx\n"
        "python train.py --data dataset.npz\n"
        "```\n"
    )
    atomic_write_text(export_dir / "README.md", readme_txt)

    manifest_files: list[dict[str, Any]] = []
    for fpath in sorted(export_dir.rglob("*")):
        if fpath.is_file() and fpath.name != "manifest.json":
            manifest_files.append(
                {
                    "path": fpath.relative_to(export_dir).as_posix(),
                    "sha256": sha256_file(fpath),
                    "size_bytes": fpath.stat().st_size,
                }
            )
    manifest_path = export_dir / "manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "schema_version": "1.0",
            "run_id": run_id,
            "exported_at": utc_now_iso(),
            "files": manifest_files,
        },
    )
    ref = register_file_artifact(
        db, owner_type="run", owner_id=run_id, artifact_type="experiment_bundle_manifest", file_path=manifest_path
    )
    return {
        "run_id": run_id,
        "export_dir": relative_to_workspace(export_dir, ws),
        "file_count": len(manifest_files) + 1,
        "artifact_refs": [ref],
    }


def model_export(
    run_id: str,
    *,
    fmt: str = "onnx",
    opset: int = 18,
    dynamic_batch: bool = True,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Unified model export dispatcher supporting onnx, weights, code, and bundle."""
    ws = (workspace_root or get_workspace()).resolve()
    if fmt == "onnx":
        return model_export_onnx(run_id, opset=opset, dynamic_batch=dynamic_batch, workspace_root=ws)
    if fmt == "bundle":
        return experiment_export(run_id, workspace_root=ws)
    if fmt == "code":
        return code_generate(run_id, workspace_root=ws)
    if fmt == "weights":
        db = Database(ws)
        run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if run_row is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
        arch_cfg = json.loads(mdl_row["config_json"])
        model, _ = build(arch_cfg, max_parameters=2_000_000, profile="experimental")
        state = load_verified_weights(db, run_id, map_location="cpu")
        model.load_state_dict(state)
        out = ensure_subdir(f"exports/weights/{run_id}", ws) / "best_weights.pt"
        torch.save(model.state_dict(), out)
        ref = register_file_artifact(db, owner_type="run", owner_id=run_id, artifact_type="exported_weights", file_path=out)
        return {"run_id": run_id, "format": "weights", "artifact_refs": [ref]}
    raise ValueError(f"Unsupported export format '{fmt}'. Expected: onnx, bundle, code, weights.")
