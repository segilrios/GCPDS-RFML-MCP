"""Schemas for declarative CNN architectures and typed patches."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .common import StrictModel

InitMethod = Literal[
    "default",
    "kaiming_normal",
    "kaiming_uniform",
    "xavier_normal",
    "xavier_uniform",
    "orthogonal",
]


class LayerSpec(StrictModel):
    """Typed layer specification. Specific parameter bounds are enforced per layer type."""

    model_config = {"extra": "allow"}

    id: str | None = Field(default=None, max_length=64)
    type: str = Field(min_length=1, max_length=64)
    init: InitMethod = "default"
    trainable: bool = True


class ArchitectureConfig(StrictModel):
    """Declarative CNN architecture configuration."""

    name: str = Field(min_length=1, max_length=80)
    input_shape: tuple[int, ...] = Field(min_length=2, max_length=3)
    num_classes: int = Field(ge=2, le=256)
    layers: list[dict[str, Any]] = Field(min_length=1, max_length=64)


class LayerPatch(StrictModel):
    """Typed immutable modification patch over an existing model revision."""

    op: Literal["update_params", "add_layer", "remove_layer", "replace_layer"]
    layer_id: str | None = Field(default=None, max_length=64)
    position: int | None = Field(default=None, ge=0, le=128)
    params: dict[str, Any] = Field(default_factory=dict)
    layer: dict[str, Any] | None = None
