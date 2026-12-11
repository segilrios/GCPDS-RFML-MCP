"""Dynamic CNN builder, templates, immutable patches, and standalone codegen tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rfml_mcp.core.models import (
    build,
    build_template_config,
    model_add_layer,
    model_create,
    model_estimate_cost,
    model_generate_code,
    model_list_templates,
    model_modify,
    model_remove_layer,
    model_summary,
)


def test_all_templates_and_receptive_field() -> None:
    tpl_list = model_list_templates()
    assert len(tpl_list["templates"]) >= 7

    for item in tpl_list["templates"]:
        tpl_name = item["template"]
        cfg = build_template_config(tpl_name, num_classes=4)
        model, summary = build(cfg, max_parameters=250_000)
        assert summary["parameters"] <= 250_000
        x = torch.randn(2, *cfg["input_shape"])
        out = model(x)
        assert out.shape == (2, 4)
        if tpl_name == "CompactCNN1D":
            assert summary["parameters"] == 11044
            assert summary["receptive_field_1d"] == 11


def test_yaml_and_complex_conv_extension() -> None:
    yaml_cfg = """
name: complex_ext_cnn
input_shape: [2, 128]
num_classes: 4
layers:
  - id: c1
    type: ComplexConv1d
    out_channels: 16
    kernel_size: 5
    padding: 2
  - id: r1
    type: ReLU
  - id: gap
    type: AdaptiveAvgPool1d
    output_size: 1
  - id: flt
    type: Flatten
  - id: cls
    type: Linear
    out_features: 4
"""
    model, summary = build(yaml_cfg)
    assert summary["output_shape"] == [2, 4]
    assert model(torch.randn(3, 2, 128)).shape == (3, 4)


def test_validation_rejections() -> None:
    base = build_template_config("CompactCNN1D", num_classes=4)
    # Reject Softmax before CrossEntropyLoss
    bad_soft = {**base, "layers": [*base["layers"], {"type": "Softmax"}]}
    with pytest.raises(ValueError, match="forbidden"):
        build(bad_soft)

    # Reject invalid groups divisibility
    bad_grp = build_template_config("CompactCNN1D", num_classes=4)
    bad_grp["layers"][2]["groups"] = 3  # 32 not divisible by 3
    with pytest.raises(ValueError, match="invalid Conv1d"):
        build(bad_grp)

    # Reject activation memory explosion
    huge_act = {
        "name": "huge_act",
        "input_shape": [2, 128],
        "num_classes": 4,
        "layers": [
            {"type": "Conv1d", "out_channels": 2048, "kernel_size": 3, "padding": 1},
            {"type": "AdaptiveAvgPool1d", "output_size": 1},
            {"type": "Flatten"},
            {"type": "Linear", "out_features": 4},
        ],
    }
    with pytest.raises(ValueError, match="budget exceeded"):
        build(huge_act, max_activation_elements=50_000)


def test_immutable_patches_and_standalone_codegen(tmp_path: Path) -> None:
    m1 = model_create(template="CompactCNN1D", workspace_root=tmp_path)
    mid1 = m1["model_id"]
    assert m1["parameters"] == 11044

    m2 = model_modify(
        mid1,
        {"op": "update_params", "layer_id": "conv1", "params": {"out_channels": 16}},
        workspace_root=tmp_path,
    )
    assert m2["model_id"] != mid1
    assert m2["parent_model_id"] == mid1
    assert model_summary(mid1, workspace_root=tmp_path)["parameters"] == 11044

    m3 = model_add_layer(
        m2["model_id"],
        position=1,
        layer={"id": "bn1", "type": "BatchNorm1d"},
        workspace_root=tmp_path,
    )
    m4 = model_remove_layer(m3["model_id"], layer_id="bn1", workspace_root=tmp_path)
    assert m4["parameters"] == m2["parameters"]

    cost = model_estimate_cost(m4["model_id"], batch_size=64, workspace_root=tmp_path)
    assert cost["macs_per_batch"] > 0

    gen = model_generate_code(model_id=m4["model_id"], workspace_root=tmp_path)
    py_path = tmp_path / "generated_model.py"
    py_path.write_text(gen["code"], encoding="utf-8")
    proc = subprocess.run([sys.executable, str(py_path)], capture_output=True, text=True, check=True)
    assert "output=(2, 4)" in proc.stdout
