"""Configurable CNN architecture templates for 1D IQ and 2D Spectrogram RFML."""
from __future__ import annotations

from typing import Any

TEMPLATE_CATALOG: dict[str, dict[str, Any]] = {
    "CompactCNN1D": {
        "task": "classification",
        "representation": "iq",
        "description": "Syntropy baseline compact 1D CNN (11,044 parameters for [2,128] -> 4 classes).",
        "default_input_shape": [2, 128],
    },
    "CustomCNN1D": {
        "task": "classification",
        "representation": "iq",
        "description": "Parametric multi-block 1D CNN with configurable filters, kernels, BN, pooling, and dropout.",
        "default_input_shape": [2, 128],
    },
    "RadioMLCNN": {
        "task": "classification",
        "representation": "iq",
        "description": "O'Shea-inspired temporal IQ CNN with dense feature head and dropout regularization.",
        "default_input_shape": [2, 128],
    },
    "SpectrogramCNN2D": {
        "task": "classification",
        "representation": "stft",
        "description": "2D CNN operating on STFT log-power spectrograms [1, F, T].",
        "default_input_shape": [1, 64, 5],
    },
    "ResNet1D": {
        "task": "classification",
        "representation": "iq",
        "description": "1D residual CNN with skip connections and global average pooling.",
        "default_input_shape": [2, 128],
    },
    "DepthwiseCNN1D": {
        "task": "classification",
        "representation": "iq",
        "description": "Lightweight depthwise-separable 1D CNN for low-parameter / edge deployment.",
        "default_input_shape": [2, 128],
    },
    "DilatedCNN1D": {
        "task": "classification",
        "representation": "iq",
        "description": "Multi-scale dilated 1D CNN expanding receptive field exponentially.",
        "default_input_shape": [2, 128],
    },
}


def model_list_templates(
    *,
    task: str | None = None,
    representation: str | None = None,
) -> dict[str, Any]:
    """List available architecture templates filtered by task or representation."""
    items = []
    for name, meta in TEMPLATE_CATALOG.items():
        if task is not None and meta["task"] != task:
            continue
        if representation is not None and meta["representation"] != representation:
            continue
        items.append({"template": name, **meta})
    return {"templates": items}


def build_template_config(
    template: str,
    *,
    input_shape: list[int] | tuple[int, ...] | None = None,
    num_classes: int = 4,
    blocks: int | None = None,
    filters: int | list[int] | None = None,
    kernel_size: int | None = None,
    dropout: float = 0.0,
    use_batchnorm: bool = False,
    activation: str = "ReLU",
    pool_every: int = 0,
    dense_units: int = 64,
    name: str | None = None,
) -> dict[str, Any]:
    """Build a declarative architecture dictionary from a named template and hyperparameters."""
    if template not in TEMPLATE_CATALOG:
        raise ValueError(f"Unknown template '{template}'. Available: {sorted(TEMPLATE_CATALOG)}")

    shape = list(input_shape or TEMPLATE_CATALOG[template]["default_input_shape"])
    model_name = name or template.lower()
    layers: list[dict[str, Any]] = []

    if template == "CompactCNN1D":
        f1 = filters[0] if isinstance(filters, list) else (filters or 32)
        f2 = filters[1] if isinstance(filters, list) and len(filters) > 1 else (f1 * 2 if filters is None or isinstance(filters, int) else 64)
        k1 = kernel_size or 7
        k2 = kernel_size or 5
        layers.append({"id": "conv1", "type": "Conv1d", "out_channels": int(f1), "kernel_size": int(k1), "padding": int(k1) // 2})
        if use_batchnorm:
            layers.append({"id": "bn1", "type": "BatchNorm1d"})
        layers.append({"id": "act1", "type": activation})
        if dropout > 0:
            layers.append({"id": "drop1", "type": "Dropout", "p": float(dropout)})
        layers.append({"id": "conv2", "type": "Conv1d", "out_channels": int(f2), "kernel_size": int(k2), "padding": int(k2) // 2})
        if use_batchnorm:
            layers.append({"id": "bn2", "type": "BatchNorm1d"})
        layers.append({"id": "act2", "type": activation})
        if dropout > 0:
            layers.append({"id": "drop2", "type": "Dropout", "p": float(dropout)})
        layers.extend([
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 1},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    elif template == "CustomCNN1D":
        n_blocks = blocks or 3
        base_f = filters if isinstance(filters, int) else 32
        f_list = filters if isinstance(filters, list) else [min(256, base_f * (2 ** min(i, 2))) for i in range(n_blocks)]
        k = kernel_size or 5
        for i in range(n_blocks):
            c_out = int(f_list[min(i, len(f_list) - 1)])
            layers.append({"id": f"conv{i+1}", "type": "Conv1d", "out_channels": c_out, "kernel_size": int(k), "padding": int(k) // 2})
            if use_batchnorm:
                layers.append({"id": f"bn{i+1}", "type": "BatchNorm1d"})
            layers.append({"id": f"act{i+1}", "type": activation})
            if pool_every > 0 and (i + 1) % pool_every == 0:
                layers.append({"id": f"pool{i+1}", "type": "MaxPool1d", "kernel_size": 2, "stride": 2})
            if dropout > 0:
                layers.append({"id": f"drop{i+1}", "type": "Dropout", "p": float(dropout)})
        layers.extend([
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 1},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    elif template == "RadioMLCNN":
        f1 = filters[0] if isinstance(filters, list) else (filters or 64)
        f2 = filters[1] if isinstance(filters, list) and len(filters) > 1 else max(32, f1 // 2)
        k = kernel_size or 7
        d = dropout if dropout > 0 else 0.25
        layers = [
            {"id": "conv1", "type": "Conv1d", "out_channels": int(f1), "kernel_size": int(k), "padding": int(k) // 2},
            {"id": "bn1", "type": "BatchNorm1d"},
            {"id": "act1", "type": activation},
            {"id": "pool1", "type": "MaxPool1d", "kernel_size": 2, "stride": 2},
            {"id": "drop1", "type": "Dropout", "p": float(d)},
            {"id": "conv2", "type": "Conv1d", "out_channels": int(f2), "kernel_size": 5, "padding": 2},
            {"id": "bn2", "type": "BatchNorm1d"},
            {"id": "act2", "type": activation},
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 4},
            {"id": "flatten", "type": "Flatten"},
            {"id": "fc1", "type": "Linear", "out_features": int(dense_units)},
            {"id": "act_fc", "type": activation},
            {"id": "drop_fc", "type": "Dropout", "p": float(d)},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ]

    elif template == "SpectrogramCNN2D":
        if len(shape) != 3:
            raise ValueError(f"SpectrogramCNN2D requires 3D input_shape [C, H, W], got {shape}")
        n_blocks = blocks or 2
        base_f = filters if isinstance(filters, int) else 24
        f_list = filters if isinstance(filters, list) else [min(128, base_f * (2 ** min(i, 2))) for i in range(n_blocks)]
        k = kernel_size or 3
        for i in range(n_blocks):
            c_out = int(f_list[min(i, len(f_list) - 1)])
            layers.append({"id": f"conv2d_{i+1}", "type": "Conv2d", "out_channels": c_out, "kernel_size": int(k), "padding": int(k) // 2})
            layers.append({"id": f"bn2d_{i+1}", "type": "BatchNorm2d"})
            layers.append({"id": f"act_{i+1}", "type": activation})
            if dropout > 0:
                layers.append({"id": f"drop2d_{i+1}", "type": "Dropout2d", "p": float(dropout)})
        layers.extend([
            {"id": "gap2d", "type": "AdaptiveAvgPool2d", "output_size": [1, 1]},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    elif template == "ResNet1D":
        n_blocks = blocks or 3
        base_f = filters if isinstance(filters, int) else 32
        f_list = filters if isinstance(filters, list) else [min(128, base_f * (2 ** min(i, 2))) for i in range(n_blocks)]
        k = kernel_size or 5
        if k % 2 == 0:
            k += 1
        for i in range(n_blocks):
            c_out = int(f_list[min(i, len(f_list) - 1)])
            layers.append(
                {
                    "id": f"res{i+1}",
                    "type": "ResidualBlock1d",
                    "out_channels": c_out,
                    "kernel_size": int(k),
                    "stride": 2 if i > 0 else 1,
                    "dropout": float(dropout),
                    "activation": activation,
                    "use_batchnorm": True,
                }
            )
        layers.extend([
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 1},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    elif template == "DepthwiseCNN1D":
        n_blocks = blocks or 3
        base_f = filters if isinstance(filters, int) else 32
        f_list = filters if isinstance(filters, list) else [min(256, base_f * (2 ** min(i, 2))) for i in range(n_blocks)]
        k = kernel_size or 7
        for i in range(n_blocks):
            c_out = int(f_list[min(i, len(f_list) - 1)])
            layers.append({"id": f"sepconv{i+1}", "type": "SeparableConv1d", "out_channels": c_out, "kernel_size": int(k), "padding": int(k) // 2})
            layers.append({"id": f"bn{i+1}", "type": "BatchNorm1d"})
            layers.append({"id": f"act{i+1}", "type": activation})
            if dropout > 0:
                layers.append({"id": f"drop{i+1}", "type": "Dropout", "p": float(dropout)})
        layers.extend([
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 1},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    elif template == "DilatedCNN1D":
        n_blocks = blocks or 3
        base_f = filters if isinstance(filters, int) else 32
        f_list = filters if isinstance(filters, list) else [min(128, base_f * (2 ** min(i, 2))) for i in range(n_blocks)]
        k = kernel_size or 3
        for i in range(n_blocks):
            dil = 2**i
            pad = dil * (int(k) - 1) // 2
            c_out = int(f_list[min(i, len(f_list) - 1)])
            layers.append({"id": f"dconv{i+1}", "type": "Conv1d", "out_channels": c_out, "kernel_size": int(k), "dilation": dil, "padding": pad})
            if use_batchnorm:
                layers.append({"id": f"bn{i+1}", "type": "BatchNorm1d"})
            layers.append({"id": f"act{i+1}", "type": activation})
            if dropout > 0:
                layers.append({"id": f"drop{i+1}", "type": "Dropout", "p": float(dropout)})
        layers.extend([
            {"id": "gap", "type": "AdaptiveAvgPool1d", "output_size": 1},
            {"id": "flatten", "type": "Flatten"},
            {"id": "classifier", "type": "Linear", "out_features": int(num_classes)},
        ])

    return {
        "name": model_name,
        "input_shape": shape,
        "num_classes": int(num_classes),
        "layers": layers,
    }
