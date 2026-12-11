"""Declarative CNN builder, preflight shape/cost profiler, and immutable model versioning."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from rfml_mcp.schemas import ArchitectureConfig, LayerPatch, get_profile_budget
from rfml_mcp.storage import Database, canonical_hash, get_workspace, new_id, utc_now_iso

from .registry import PARAMS, REGISTRY
from .templates import build_template_config


def parse_architecture_input(config: dict[str, Any] | str) -> dict[str, Any]:
    """Parse a declarative architecture from dict, JSON string, or YAML string safely."""
    if isinstance(config, dict):
        return copy.deepcopy(config)
    if isinstance(config, str):
        parsed = yaml.safe_load(config)
        if not isinstance(parsed, dict):
            raise ValueError("Architecture specification must deserialize to a mapping/object")
        return parsed
    raise ValueError("Architecture config must be a dict or JSON/YAML string")


def _apply_init(layer: nn.Module, init_method: str) -> None:
    if init_method == "default":
        return
    for mod in layer.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            if init_method == "kaiming_normal":
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
            elif init_method == "kaiming_uniform":
                nn.init.kaiming_uniform_(mod.weight, nonlinearity="relu")
            elif init_method == "xavier_normal":
                nn.init.xavier_normal_(mod.weight)
            elif init_method == "xavier_uniform":
                nn.init.xavier_uniform_(mod.weight)
            elif init_method == "orthogonal":
                nn.init.orthogonal_(mod.weight)
            else:
                raise ValueError(f"Unsupported init method: {init_method}")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


def _estimate_layer_macs(layer: nn.Module, out_shape: list[int]) -> int:
    """Estimate multiply-accumulate operations per sample for a single layer."""
    if isinstance(layer, nn.Conv1d):
        l_out = out_shape[2]
        k = layer.kernel_size[0]
        return int(l_out * layer.out_channels * (layer.in_channels // layer.groups) * k)
    if isinstance(layer, nn.Conv2d):
        h_out, w_out = out_shape[2], out_shape[3]
        kh, kw = layer.kernel_size
        return int(h_out * w_out * layer.out_channels * (layer.in_channels // layer.groups) * kh * kw)
    if isinstance(layer, nn.Linear):
        return int(layer.in_features * layer.out_features)
    if hasattr(layer, "depthwise") and hasattr(layer, "pointwise"):
        # SeparableConv1d
        dw = layer.depthwise
        pw = layer.pointwise
        l_out = out_shape[2]
        return int(l_out * (dw.in_channels * dw.kernel_size[0] + pw.in_channels * pw.out_channels))
    if hasattr(layer, "conv1") and hasattr(layer, "conv2"):
        m = _estimate_layer_macs(layer.conv1, out_shape) + _estimate_layer_macs(layer.conv2, out_shape)
        if hasattr(layer, "shortcut") and isinstance(layer.shortcut, nn.Sequential):
            m += _estimate_layer_macs(layer.shortcut[0], out_shape)
        return m
    if hasattr(layer, "conv_re") and hasattr(layer, "conv_im"):
        l_out = out_shape[2]
        c_in = layer.conv_re.in_channels
        c_out = layer.conv_re.out_channels
        k = layer.conv_re.kernel_size[0]
        return int(4 * l_out * c_out * c_in * k)
    return 0


def _validate_int_or_pair(val: Any, name: str, allow_zero: bool = False) -> None:
    lo = 0 if allow_zero else 1
    if isinstance(val, int) and type(val) is int:
        if not lo <= val <= 4096:
            raise ValueError(f"Parameter '{name}'={val} out of bounds [{lo}, 4096]")
        return
    if isinstance(val, (list, tuple)) and len(val) == 2 and all(type(v) is int for v in val):
        if not all(lo <= v <= 4096 for v in val):
            raise ValueError(f"Parameter '{name}'={val} out of bounds [{lo}, 4096]")
        return
    raise ValueError(f"Parameter '{name}' has invalid type/value: {val}")


def _to_pair(v: int | list[int] | tuple[int, int]) -> tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


def build(
    config: dict[str, Any] | str,
    max_parameters: int = 250_000,
    *,
    profile: str = "course",
    max_activation_elements: int = 2_000_000,
    max_layers: int | None = None,
    batch_size_for_estimate: int = 128,
) -> tuple[nn.Module, dict[str, Any]]:
    """Validate and instantiate a declarative CNN architecture with shape, budget, and cost checks."""
    raw_dict = parse_architecture_input(config)
    budget = get_profile_budget(
        "experimental" if profile == "experimental" else "course",
        overrides={"max_parameters": max_parameters} if max_parameters != 250_000 else None,
    )
    cfg = ArchitectureConfig.model_validate(raw_dict)
    max_l = max_layers or budget.max_layers
    if len(cfg.layers) > max_l:
        raise ValueError(f"Architecture has {len(cfg.layers)} layers, exceeding limit {max_l}")

    if len(cfg.input_shape) == 2:
        if not (1 <= cfg.input_shape[0] <= 1024 and 1 <= cfg.input_shape[1] <= budget.max_window_length):
            raise ValueError(f"1D input_shape {cfg.input_shape} outside profile bounds")
    elif len(cfg.input_shape) == 3:
        if not (
            1 <= cfg.input_shape[0] <= 128
            and 1 <= cfg.input_shape[1] <= 1024
            and 1 <= cfg.input_shape[2] <= 4096
        ):
            raise ValueError(f"2D input_shape {cfg.input_shape} outside profile bounds")

    x = torch.zeros(2, *cfg.input_shape, dtype=torch.float32)
    modules: list[nn.Module] = []
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    normalized_layers: list[dict[str, Any]] = []
    editable_layers: list[dict[str, Any]] = []
    total_params = 0
    trainable_params = 0
    total_macs = 0
    peak_act_elements = int(x[0].numel())
    receptive_field_1d: int | None = 1 if len(cfg.input_shape) == 2 else None
    rf_jump = 1

    for i, raw in enumerate(cfg.layers):
        spec = copy.deepcopy(raw)
        orig_keys = set(spec.keys())
        kind = spec.pop("type", None)
        layer_id = spec.pop("id", None) or f"layer_{i}"
        if layer_id in seen_ids:
            raise ValueError(f"Duplicate layer id '{layer_id}'")
        seen_ids.add(layer_id)
        init_method = spec.pop("init", "default")
        trainable = spec.pop("trainable", True)
        if type(trainable) is not bool:
            raise ValueError(f"Layer '{layer_id}': 'trainable' must be a boolean")

        if kind in ("Softmax", "LogSoftmax"):
            raise ValueError(
                f"Layer '{layer_id}': {kind} before CrossEntropyLoss is forbidden; return raw logits"
            )
        if kind not in REGISTRY:
            raise ValueError(f"Layer '{layer_id}': type '{kind}' is not in the explicit allowlist")
        extra_keys = set(spec) - PARAMS[kind]
        if extra_keys:
            raise ValueError(f"Layer '{layer_id}': unsupported parameters {sorted(extra_keys)} for {kind}")

        def _infer(key: str, val: Any) -> None:
            if key in spec and spec[key] != val:
                raise ValueError(f"Layer {i} ({layer_id}): {key} mismatch (got {spec[key]}, expected {val})")
            spec[key] = val

        # Dimension & parameter checks before instantiation
        if kind in ("Conv1d", "SeparableConv1d", "ResidualBlock1d", "BatchNorm1d", "MaxPool1d", "AvgPool1d", "AdaptiveAvgPool1d", "ComplexConv1d"):
            if x.ndim != 3:
                raise ValueError(f"Layer {i} ({layer_id}, {kind}): expected 3D tensor [B, C, L], got {list(x.shape)}")
        if kind in ("Conv2d", "ResidualBlock2d", "BatchNorm2d", "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "Dropout2d"):
            if x.ndim != 4:
                raise ValueError(f"Layer {i} ({layer_id}, {kind}): expected 4D tensor [B, C, H, W], got {list(x.shape)}")

        if kind == "Conv1d":
            _infer("in_channels", int(x.shape[1]))
            g = spec.get("groups", 1)
            k = spec.get("kernel_size")
            c = spec.get("out_channels")
            if any(type(v) is not int or v < 1 for v in (g, k, c)) or c % g != 0 or x.shape[1] % g != 0:
                raise ValueError(f"Layer {i} ({layer_id}): invalid Conv1d channels/groups/kernel_size")
            if k > 4096 or c > 2048:
                raise ValueError(f"Layer {i} ({layer_id}): Conv1d size limit exceeded")
            est = c * ((x.shape[1] // g) * k + int(spec.get("bias", True)))
            if total_params + est > max_parameters:
                raise ValueError(f"Parameter budget exceeded at layer {i} ({layer_id})")

        elif kind == "Conv2d":
            _infer("in_channels", int(x.shape[1]))
            g = spec.get("groups", 1)
            k = spec.get("kernel_size")
            c = spec.get("out_channels")
            if type(g) is not int or g < 1 or type(c) is not int or c < 1 or c % g != 0 or x.shape[1] % g != 0:
                raise ValueError(f"Layer {i} ({layer_id}): invalid Conv2d channels/groups")
            _validate_int_or_pair(k, "kernel_size")
            kh, kw = _to_pair(k)
            est = c * ((x.shape[1] // g) * kh * kw + int(spec.get("bias", True)))
            if total_params + est > max_parameters:
                raise ValueError(f"Parameter budget exceeded at layer {i} ({layer_id})")

        elif kind in ("SeparableConv1d", "ResidualBlock1d", "ComplexConv1d"):
            _infer("in_channels", int(x.shape[1]))
            c = spec.get("out_channels")
            if type(c) is not int or not 1 <= c <= 2048:
                raise ValueError(f"Layer {i} ({layer_id}): invalid out_channels")

        elif kind == "ResidualBlock2d":
            _infer("in_channels", int(x.shape[1]))
            c = spec.get("out_channels")
            if type(c) is not int or not 1 <= c <= 2048:
                raise ValueError(f"Layer {i} ({layer_id}): invalid out_channels")

        elif kind in ("BatchNorm1d", "BatchNorm2d"):
            _infer("num_features", int(x.shape[1]))

        elif kind == "GroupNorm":
            _infer("num_channels", int(x.shape[1]))
            ng = spec.get("num_groups")
            if type(ng) is not int or ng < 1 or x.shape[1] % ng != 0:
                raise ValueError(f"Layer {i} ({layer_id}): num_channels ({x.shape[1]}) must be divisible by num_groups ({ng})")

        elif kind == "LayerNorm":
            if "normalized_shape" not in spec:
                spec["normalized_shape"] = list(x.shape[1:])

        elif kind == "Linear":
            if x.ndim != 2:
                raise ValueError(f"Layer {i} ({layer_id}): Linear requires 2D [B, F] input (use Flatten first)")
            _infer("in_features", int(x.shape[1]))
            c = spec.get("out_features")
            if type(c) is not int or not 1 <= c <= 4096:
                raise ValueError(f"Layer {i} ({layer_id}): invalid Linear out_features")
            est = c * (x.shape[1] + int(spec.get("bias", True)))
            if total_params + est > max_parameters:
                raise ValueError(f"Parameter budget exceeded at layer {i} ({layer_id})")

        elif kind in ("Dropout", "Dropout2d"):
            p_val = spec.get("p", 0.5)
            if not isinstance(p_val, (int, float)) or not 0.0 <= float(p_val) < 1.0:
                raise ValueError(f"Layer {i} ({layer_id}): dropout p must be in [0, 1)")

        # Validate spatial parameters before instantiation
        for p_name in ("padding", "stride", "dilation", "kernel_size"):
            if p_name in spec and spec[p_name] is not None:
                if p_name == "padding" and spec[p_name] in ("same", "valid"):
                    continue
                _validate_int_or_pair(spec[p_name], p_name, allow_zero=(p_name == "padding"))

        if kind == "AdaptiveAvgPool1d" and "output_size" in spec:
            _validate_int_or_pair(spec["output_size"], "output_size", allow_zero=False)
        if kind == "AdaptiveAvgPool2d" and "output_size" in spec:
            val = spec["output_size"]
            if isinstance(val, list):
                spec["output_size"] = tuple(val)
            _validate_int_or_pair(spec["output_size"], "output_size", allow_zero=False)

        layer = REGISTRY[kind](**spec)
        _apply_init(layer, init_method)
        for param in layer.parameters():
            param.requires_grad = trainable

        n_params = sum(p.numel() for p in layer.parameters())
        n_trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
        total_params += n_params
        trainable_params += n_trainable
        if total_params > max_parameters:
            raise ValueError(f"Parameter budget exceeded ({total_params} > {max_parameters})")

        # Meta-device shape & activation element preflight before running real tensors
        layer_eval = copy.deepcopy(layer).eval()
        with torch.no_grad():
            meta_out = copy.deepcopy(layer_eval).to("meta")(torch.empty(tuple(x.shape), device="meta"))
            if meta_out.numel() > max_activation_elements or any(v <= 0 for v in meta_out.shape):
                raise ValueError(
                    f"Layer {i} ({layer_id}): activation budget exceeded or invalid shape {list(meta_out.shape)}"
                )
            before_shape = list(x.shape)
            x = layer_eval(x)

        if not torch.isfinite(x).all():
            raise ValueError(f"Layer {i} ({layer_id}): produced non-finite values")

        out_shape = list(x.shape)
        macs = _estimate_layer_macs(layer, out_shape)
        total_macs += macs
        peak_act_elements = max(peak_act_elements, int(x[0].numel()))

        # Track 1D receptive field for sequential 1D layers
        if receptive_field_1d is not None:
            if kind in ("Conv1d", "SeparableConv1d", "ComplexConv1d"):
                k_val = int(spec["kernel_size"])
                s_val = int(spec.get("stride", 1))
                d_val = int(spec.get("dilation", 1))
                receptive_field_1d += (d_val * (k_val - 1)) * rf_jump
                rf_jump *= s_val
            elif kind in ("MaxPool1d", "AvgPool1d"):
                k_val = int(spec["kernel_size"])
                s_val = int(spec.get("stride", k_val))
                receptive_field_1d += (k_val - 1) * rf_jump
                rf_jump *= s_val
            elif kind == "ResidualBlock1d":
                k_val = int(spec.get("kernel_size", 3))
                s_val = int(spec.get("stride", 1))
                d_val = int(spec.get("dilation", 1))
                receptive_field_1d += (d_val * (k_val - 1)) * rf_jump
                rf_jump *= s_val
                receptive_field_1d += (d_val * (k_val - 1)) * rf_jump
            elif kind in ("AdaptiveAvgPool1d", "Flatten", "Conv2d", "ResidualBlock2d"):
                pass

        modules.append(layer)
        rows.append(
            {
                "index": i,
                "id": layer_id,
                "type": kind,
                "input": before_shape,
                "output": out_shape,
                "parameters": n_params,
                "trainable_parameters": n_trainable,
                "macs_per_sample": macs,
                "init": init_method,
                "trainable": trainable,
            }
        )
        norm_spec = {"id": layer_id, "type": kind, **spec}
        if init_method != "default":
            norm_spec["init"] = init_method
        if not trainable:
            norm_spec["trainable"] = False
        normalized_layers.append(norm_spec)

        # Keep editable config free of auto-inferred input keys so upstream patches propagate cleanly
        edit_spec = {"id": layer_id, "type": kind}
        for k, v in spec.items():
            if k in ("in_channels", "num_features", "num_channels", "in_features", "normalized_shape") and k not in orig_keys:
                continue
            edit_spec[k] = v
        if init_method != "default":
            edit_spec["init"] = init_method
        if not trainable:
            edit_spec["trainable"] = False
        editable_layers.append(edit_spec)

    if list(x.shape) != [2, cfg.num_classes] or cfg.layers[-1]["type"] != "Linear":
        raise ValueError(
            f"Final output must be class logits [B, {cfg.num_classes}] from a Linear layer, "
            f"got {list(x.shape)} from {cfg.layers[-1]['type']}"
        )

    weights_bytes = total_params * 4
    act_mb_batch = (peak_act_elements * batch_size_for_estimate * 4) / (1024**2)
    est_train_mb = (weights_bytes * 4) / (1024**2) + act_mb_batch * 2.0
    if est_train_mb > budget.max_memory_mb:
        raise ValueError(f"Estimated training memory ({est_train_mb:.1f} MB) exceeds budget ({budget.max_memory_mb} MB)")

    summary = {
        "name": cfg.name,
        "parameters": total_params,
        "trainable_parameters": trainable_params,
        "input_shape": list(cfg.input_shape),
        "num_classes": cfg.num_classes,
        "output_shape": list(x.shape),
        "macs_per_sample": total_macs,
        "receptive_field_1d": receptive_field_1d,
        "weights_size_mb": round(weights_bytes / (1024**2), 6),
        "estimated_activation_mb_per_batch": round(act_mb_batch, 4),
        "estimated_training_memory_mb": round(est_train_mb, 4),
        "batch_size_for_estimate": batch_size_for_estimate,
        "layers": rows,
        "normalized_config": {
            "name": cfg.name,
            "input_shape": list(cfg.input_shape),
            "num_classes": cfg.num_classes,
            "layers": normalized_layers,
        },
        "editable_config": {
            "name": cfg.name,
            "input_shape": list(cfg.input_shape),
            "num_classes": cfg.num_classes,
            "layers": editable_layers,
        },
    }
    return nn.Sequential(*modules).train(), summary


def _register_model_record(
    *,
    normalized_config: dict[str, Any],
    summary: dict[str, Any],
    parent_model_id: str | None = None,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    model_id = new_id("mdl")
    cfg_hash = canonical_hash(normalized_config)
    summary_clean = {k: v for k, v in summary.items() if k not in ("normalized_config", "editable_config")}
    summary_clean["model_id"] = model_id
    summary_clean["parent_model_id"] = parent_model_id
    summary_clean["config_hash"] = cfg_hash
    created_at = utc_now_iso()

    editable_cfg = summary.get("editable_config", normalized_config)
    db.execute(
        """
        INSERT INTO models (
            model_id, parent_model_id, name, config_hash, num_classes,
            parameters, config_json, summary_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            model_id,
            parent_model_id,
            normalized_config["name"],
            cfg_hash,
            int(normalized_config["num_classes"]),
            int(summary["parameters"]),
            json.dumps(editable_cfg),
            json.dumps(summary_clean),
            created_at,
        ),
    )
    return {**summary_clean, "config": normalized_config}


def _load_model_row(model_id: str, ws: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    db = Database(ws)
    row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (model_id,))
    if row is None:
        raise ValueError(f"Unknown model_id: {model_id}")
    return row, json.loads(row["config_json"]), json.loads(row["summary_json"])


def model_create(
    *,
    config: dict[str, Any] | str | None = None,
    template: str | None = None,
    template_params: dict[str, Any] | None = None,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and register an immutable model architecture from config or template."""
    if config is None and template is None:
        raise ValueError("Provide either 'config' or 'template'")
    if config is not None and template is not None:
        raise ValueError("Provide either 'config' or 'template', not both")
    raw_cfg = (
        parse_architecture_input(config)
        if config is not None
        else build_template_config(template, **(template_params or {}))
    )
    budget = get_profile_budget("experimental" if profile == "experimental" else "course")
    _, summary = build(raw_cfg, max_parameters=budget.max_parameters, profile=profile)
    return _register_model_record(
        normalized_config=summary["normalized_config"],
        summary=summary,
        workspace_root=workspace_root,
    )


def model_validate_any(
    *,
    config: dict[str, Any] | str | None = None,
    model_id: str | None = None,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Validate an architecture config or re-validate an existing registered model_id without training."""
    ws = (workspace_root or get_workspace()).resolve()
    if model_id is not None:
        _, cfg, _ = _load_model_row(model_id, ws)
    elif config is not None:
        cfg = parse_architecture_input(config)
    else:
        raise ValueError("Provide either config or model_id")
    budget = get_profile_budget("experimental" if profile == "experimental" else "course")
    _, summary = build(cfg, max_parameters=budget.max_parameters, profile=profile)
    out = {k: v for k, v in summary.items() if k not in ("normalized_config", "editable_config")}
    out["valid"] = True
    if model_id is not None:
        out["model_id"] = model_id
    return out


def model_modify(
    model_id: str,
    patch: dict[str, Any] | LayerPatch,
    *,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Apply a typed immutable patch over layer IDs, creating a brand-new model_id revision."""
    ws = (workspace_root or get_workspace()).resolve()
    _, base_cfg, _ = _load_model_row(model_id, ws)
    p = patch if isinstance(patch, LayerPatch) else LayerPatch.model_validate(patch)
    layers = copy.deepcopy(base_cfg["layers"])

    def _find_idx(lid: str | None) -> int:
        if not lid:
            raise ValueError("layer_id is required for this patch operation")
        for idx, lyr in enumerate(layers):
            if lyr.get("id") == lid:
                return idx
        raise ValueError(f"Layer id '{lid}' not found in model '{model_id}'")

    if p.op == "update_params":
        idx = _find_idx(p.layer_id)
        if "type" in p.params and p.params["type"] != layers[idx]["type"]:
            raise ValueError("Use op='replace_layer' to change a layer type")
        layers[idx].update(p.params)
    elif p.op == "add_layer":
        if not p.layer:
            raise ValueError("'layer' spec is required for add_layer")
        pos = len(layers) if p.position is None else p.position
        if not 0 <= pos <= len(layers):
            raise ValueError(f"position {pos} out of range [0, {len(layers)}]")
        layers.insert(pos, copy.deepcopy(p.layer))
    elif p.op == "remove_layer":
        idx = _find_idx(p.layer_id)
        layers.pop(idx)
    elif p.op == "replace_layer":
        if not p.layer:
            raise ValueError("'layer' spec is required for replace_layer")
        idx = _find_idx(p.layer_id)
        new_lyr = copy.deepcopy(p.layer)
        new_lyr.setdefault("id", layers[idx].get("id"))
        layers[idx] = new_lyr

    new_cfg = {
        "name": f"{base_cfg['name']}_rev",
        "input_shape": base_cfg["input_shape"],
        "num_classes": base_cfg["num_classes"],
        "layers": layers,
    }
    budget = get_profile_budget("experimental" if profile == "experimental" else "course")
    _, summary = build(new_cfg, max_parameters=budget.max_parameters, profile=profile)
    return _register_model_record(
        normalized_config=summary["normalized_config"],
        summary=summary,
        parent_model_id=model_id,
        workspace_root=ws,
    )


def model_add_layer(
    model_id: str,
    position: int,
    layer: dict[str, Any],
    *,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Add a layer at position, returning a new model_id revision."""
    return model_modify(
        model_id,
        LayerPatch(op="add_layer", position=position, layer=layer),
        profile=profile,
        workspace_root=workspace_root,
    )


def model_remove_layer(
    model_id: str,
    layer_id: str,
    *,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Remove a layer by layer_id, returning a new model_id revision."""
    return model_modify(
        model_id,
        LayerPatch(op="remove_layer", layer_id=layer_id),
        profile=profile,
        workspace_root=workspace_root,
    )


def model_summary(model_id: str, *, workspace_root: Path | None = None) -> dict[str, Any]:
    """Return full stored architecture summary and configuration for a registered model."""
    ws = (workspace_root or get_workspace()).resolve()
    _, cfg, summary = _load_model_row(model_id, ws)
    return {**summary, "config": cfg}


def model_estimate_cost(
    model_id: str,
    *,
    batch_size: int = 128,
    profile: str = "course",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Estimate parameter count, weight footprint, activation memory, and MACs for a batch_size."""
    if not 1 <= batch_size <= 2048:
        raise ValueError("batch_size must be in [1, 2048]")
    ws = (workspace_root or get_workspace()).resolve()
    _, cfg, _ = _load_model_row(model_id, ws)
    budget = get_profile_budget("experimental" if profile == "experimental" else "course")
    _, summary = build(
        cfg,
        max_parameters=budget.max_parameters,
        profile=profile,
        batch_size_for_estimate=batch_size,
    )
    return {
        "model_id": model_id,
        "batch_size": batch_size,
        "parameters": summary["parameters"],
        "trainable_parameters": summary["trainable_parameters"],
        "macs_per_sample": summary["macs_per_sample"],
        "macs_per_batch": summary["macs_per_sample"] * batch_size,
        "receptive_field_1d": summary["receptive_field_1d"],
        "weights_size_mb": summary["weights_size_mb"],
        "estimated_activation_mb_per_batch": summary["estimated_activation_mb_per_batch"],
        "estimated_training_memory_mb": summary["estimated_training_memory_mb"],
    }
