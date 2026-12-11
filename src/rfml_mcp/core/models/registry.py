"""Explicit allowlist registry of PyTorch layers and custom DSP/CNN blocks (no eval/exec)."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "ReLU": nn.ReLU,
    "LeakyReLU": nn.LeakyReLU,
    "GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "Tanh": nn.Tanh,
}


class SeparableConv1d(nn.Module):
    """Depthwise separable 1D convolution (depthwise spatial + pointwise 1x1)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int | str = 0,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class ResidualBlock1d(nn.Module):
    """1D residual block with automatic 1x1 projection shortcut when dimensions change."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        dropout: float = 0.0,
        activation: str = "ReLU",
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("ResidualBlock1d requires an odd kernel_size for symmetric same-length padding")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}' in ResidualBlock1d")
        pad = dilation * (kernel_size - 1) // 2
        act_cls = _ACTIVATIONS[activation]
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            bias=not use_batchnorm,
        )
        self.bn1 = nn.BatchNorm1d(out_channels) if use_batchnorm else nn.Identity()
        self.act1 = act_cls()
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=pad,
            dilation=dilation,
            bias=not use_batchnorm,
        )
        self.bn2 = nn.BatchNorm1d(out_channels) if use_batchnorm else nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=not use_batchnorm),
                nn.BatchNorm1d(out_channels) if use_batchnorm else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()
        self.act_out = act_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act_out(out + self.shortcut(x))


class ResidualBlock2d(nn.Module):
    """2D residual block with automatic 1x1 projection shortcut when dimensions change."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dropout: float = 0.0,
        activation: str = "ReLU",
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("ResidualBlock2d requires an odd kernel_size for symmetric padding")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}' in ResidualBlock2d")
        pad = (kernel_size - 1) // 2
        act_cls = _ACTIVATIONS[activation]
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            bias=not use_batchnorm,
        )
        self.bn1 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        self.act1 = act_cls()
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=pad,
            bias=not use_batchnorm,
        )
        self.bn2 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=not use_batchnorm),
                nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()
        self.act_out = act_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act_out(out + self.shortcut(x))


class ComplexConv1d(nn.Module):
    """Experimental split-channel complex 1D convolution operating on [B, 2*C_complex, L].

    The first half of channels represents Real (I) and the second half Imaginary (Q).
    Outputs [B, 2*out_complex_channels, L_out].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int | str = 0,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_channels % 2 != 0 or out_channels % 2 != 0:
            raise ValueError("ComplexConv1d expects even total channels (2 * complex_channels)")
        c_in = in_channels // 2
        c_out = out_channels // 2
        self.conv_re = nn.Conv1d(
            c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.conv_im = nn.Conv1d(
            c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1] // 2
        xr, xi = x[:, :c, :], x[:, c:, :]
        yr = self.conv_re(xr) - self.conv_im(xi)
        yi = self.conv_re(xi) + self.conv_im(xr)
        return torch.cat([yr, yi], dim=1)


REGISTRY: dict[str, type[nn.Module]] = {
    "Conv1d": nn.Conv1d,
    "SeparableConv1d": SeparableConv1d,
    "ResidualBlock1d": ResidualBlock1d,
    "BatchNorm1d": nn.BatchNorm1d,
    "MaxPool1d": nn.MaxPool1d,
    "AvgPool1d": nn.AvgPool1d,
    "AdaptiveAvgPool1d": nn.AdaptiveAvgPool1d,
    "Conv2d": nn.Conv2d,
    "ResidualBlock2d": ResidualBlock2d,
    "BatchNorm2d": nn.BatchNorm2d,
    "MaxPool2d": nn.MaxPool2d,
    "AvgPool2d": nn.AvgPool2d,
    "AdaptiveAvgPool2d": nn.AdaptiveAvgPool2d,
    "Dropout2d": nn.Dropout2d,
    "GroupNorm": nn.GroupNorm,
    "LayerNorm": nn.LayerNorm,
    "ReLU": nn.ReLU,
    "LeakyReLU": nn.LeakyReLU,
    "GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "Tanh": nn.Tanh,
    "Dropout": nn.Dropout,
    "Flatten": nn.Flatten,
    "Linear": nn.Linear,
    "ComplexConv1d": ComplexConv1d,
}

PARAMS: dict[str, set[str]] = {
    "Conv1d": {"out_channels", "in_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias", "padding_mode"},
    "SeparableConv1d": {"in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "bias"},
    "ResidualBlock1d": {"in_channels", "out_channels", "kernel_size", "stride", "dilation", "dropout", "activation", "use_batchnorm"},
    "BatchNorm1d": {"num_features", "eps", "momentum", "affine", "track_running_stats"},
    "MaxPool1d": {"kernel_size", "stride", "padding", "dilation", "ceil_mode"},
    "AvgPool1d": {"kernel_size", "stride", "padding", "ceil_mode", "count_include_pad"},
    "AdaptiveAvgPool1d": {"output_size"},
    "Conv2d": {"out_channels", "in_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias", "padding_mode"},
    "ResidualBlock2d": {"in_channels", "out_channels", "kernel_size", "stride", "dropout", "activation", "use_batchnorm"},
    "BatchNorm2d": {"num_features", "eps", "momentum", "affine", "track_running_stats"},
    "MaxPool2d": {"kernel_size", "stride", "padding", "dilation", "ceil_mode"},
    "AvgPool2d": {"kernel_size", "stride", "padding", "ceil_mode", "count_include_pad"},
    "AdaptiveAvgPool2d": {"output_size"},
    "Dropout2d": {"p"},
    "GroupNorm": {"num_groups", "num_channels", "eps", "affine"},
    "LayerNorm": {"normalized_shape", "eps", "elementwise_affine"},
    "ReLU": set(),
    "LeakyReLU": {"negative_slope"},
    "GELU": {"approximate"},
    "SiLU": set(),
    "Tanh": set(),
    "Dropout": {"p"},
    "Flatten": {"start_dim", "end_dim"},
    "Linear": {"in_features", "out_features", "bias"},
    "ComplexConv1d": {"in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "bias"},
}

LAYER_FAMILIES: dict[str, str] = {
    "Conv1d": "1d",
    "SeparableConv1d": "1d",
    "ResidualBlock1d": "1d",
    "BatchNorm1d": "1d",
    "MaxPool1d": "1d",
    "AvgPool1d": "1d",
    "AdaptiveAvgPool1d": "1d",
    "Conv2d": "2d",
    "ResidualBlock2d": "2d",
    "BatchNorm2d": "2d",
    "MaxPool2d": "2d",
    "AvgPool2d": "2d",
    "AdaptiveAvgPool2d": "2d",
    "Dropout2d": "2d",
    "GroupNorm": "shared",
    "LayerNorm": "shared",
    "ReLU": "shared",
    "LeakyReLU": "shared",
    "GELU": "shared",
    "SiLU": "shared",
    "Tanh": "shared",
    "Dropout": "shared",
    "Flatten": "shared",
    "Linear": "shared",
    "ComplexConv1d": "extension_1d",
}


def list_allowed_layers() -> dict[str, Any]:
    """Return all registered layer types, allowed parameters, and families."""
    return {
        k: {
            "family": LAYER_FAMILIES[k],
            "params": sorted(PARAMS[k]),
        }
        for k in sorted(PARAMS)
    }
