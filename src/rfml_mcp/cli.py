"""Transport-independent CLI over the same rfml_mcp.core functions used by the MCP server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rfml_mcp.core.datasets import dataset_create, dataset_summary, dataset_validate
from rfml_mcp.core.environment import (
    environment_benchmark,
    environment_determinism,
    environment_resources,
    environment_validate,
)
from rfml_mcp.core.evaluation import evaluation_compare, evaluation_latency, evaluation_run
from rfml_mcp.core.export import experiment_export, model_export_onnx
from rfml_mcp.core.models import (
    list_allowed_layers,
    model_create,
    model_list_templates,
    model_validate_any,
)
from rfml_mcp.core.signals import (
    generate_synthetic_dataset_captures,
    signal_import,
    signal_inspect,
    signal_list,
    signal_validate,
)
from rfml_mcp.core.training import (
    training_configure,
    training_report,
    training_resume,
    training_run,
    training_status,
)


def _load_json_or_inline(value: str) -> Any:
    p = Path(value)
    if p.exists() and p.is_file():
        return p.read_text(encoding="utf-8")
    return json.loads(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="rfml", description="GCPDS-RFML-MCP standalone CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("environment")
    sub.add_parser("resources")
    sub.add_parser("benchmark")
    sub.add_parser("determinism")

    v = sub.add_parser("validate")
    v.add_argument("config")

    ins = sub.add_parser("inspect")
    ins.add_argument("path")

    sub.add_parser("layers")
    sub.add_parser("templates")

    sig_imp = sub.add_parser("signal-import")
    sig_imp.add_argument("path")
    sig_imp.add_argument("--format", default=None)
    sig_imp.add_argument("--manifest", default=None)

    sub.add_parser("signal-list")
    sig_val = sub.add_parser("signal-validate")
    sig_val.add_argument("capture_id")

    synth = sub.add_parser("generate-synthetic")
    synth.add_argument("--sessions", type=int, default=3)
    synth.add_argument("--samples", type=int, default=8192)

    ds_c = sub.add_parser("dataset-create")
    ds_c.add_argument("config_json")
    ds_v = sub.add_parser("dataset-validate")
    ds_v.add_argument("dataset_id")
    ds_s = sub.add_parser("dataset-summary")
    ds_s.add_argument("dataset_id")

    mc = sub.add_parser("model-create")
    mc.add_argument("--config", default=None)
    mc.add_argument("--template", default=None)
    mc.add_argument("--profile", default="course")

    tc = sub.add_parser("train-configure")
    tc.add_argument("dataset_id")
    tc.add_argument("model_id")
    tc.add_argument("--config", default=None)

    tr = sub.add_parser("train-run")
    tr.add_argument("experiment_config_id")
    tr.add_argument("--wait", action="store_true")

    ts = sub.add_parser("train-status")
    ts.add_argument("run_id")

    tres = sub.add_parser("train-resume")
    tres.add_argument("run_id")
    tres.add_argument("--epochs", type=int, default=2)
    tres.add_argument("--wait", action="store_true")

    trep = sub.add_parser("train-report")
    trep.add_argument("run_id")

    ev = sub.add_parser("evaluate")
    ev.add_argument("run_id")
    ev.add_argument("--split", default="validation")
    ev.add_argument("--authorize-test", action="store_true")

    evc = sub.add_parser("compare")
    evc.add_argument("run_ids", nargs="+")
    evc.add_argument("--split", default="validation")

    evl = sub.add_parser("latency")
    evl.add_argument("run_id")

    exo = sub.add_parser("export-onnx")
    exo.add_argument("run_id")

    exb = sub.add_parser("export-bundle")
    exb.add_argument("run_id")

    a = parser.parse_args()
    if a.cmd == "environment":
        res = environment_validate()
    elif a.cmd == "resources":
        res = environment_resources()
    elif a.cmd == "benchmark":
        res = environment_benchmark()
    elif a.cmd == "determinism":
        res = environment_determinism()
    elif a.cmd == "validate":
        res = model_validate_any(config=_load_json_or_inline(a.config))
    elif a.cmd == "inspect":
        res = signal_inspect(relative_path=a.path)
    elif a.cmd == "layers":
        res = list_allowed_layers()
    elif a.cmd == "templates":
        res = model_list_templates()
    elif a.cmd == "signal-import":
        res = signal_import(a.path, fmt=a.format, manifest_path=a.manifest)
    elif a.cmd == "signal-list":
        res = signal_list()
    elif a.cmd == "signal-validate":
        res = signal_validate(a.capture_id)
    elif a.cmd == "generate-synthetic":
        res = generate_synthetic_dataset_captures(
            sessions_per_group=a.sessions, samples_per_session=a.samples
        )
    elif a.cmd == "dataset-create":
        cfg = json.loads(Path(a.config_json).read_text(encoding="utf-8"))
        res = dataset_create(cfg)
    elif a.cmd == "dataset-validate":
        res = dataset_validate(a.dataset_id)
    elif a.cmd == "dataset-summary":
        res = dataset_summary(a.dataset_id)
    elif a.cmd == "model-create":
        cfg = _load_json_or_inline(a.config) if a.config else None
        res = model_create(config=cfg, template=a.template, profile=a.profile)
    elif a.cmd == "train-configure":
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else None
        res = training_configure(a.dataset_id, a.model_id, training_config=cfg)
    elif a.cmd == "train-run":
        res = training_run(a.experiment_config_id, wait=a.wait)
    elif a.cmd == "train-status":
        res = training_status(a.run_id)
    elif a.cmd == "train-resume":
        res = training_resume(a.run_id, allowed_overrides={"additional_epochs": a.epochs}, wait=a.wait)
    elif a.cmd == "train-report":
        res = training_report(a.run_id)
    elif a.cmd == "evaluate":
        res = evaluation_run(
            a.run_id, split=a.split, final_test_authorized=a.authorize_test
        )
    elif a.cmd == "compare":
        res = evaluation_compare(a.run_ids, split=a.split)
    elif a.cmd == "latency":
        res = evaluation_latency(a.run_id)
    elif a.cmd == "export-onnx":
        res = model_export_onnx(a.run_id)
    elif a.cmd == "export-bundle":
        res = experiment_export(a.run_id)
    else:  # pragma: no cover
        raise ValueError(f"Unknown command: {a.cmd}")

    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
