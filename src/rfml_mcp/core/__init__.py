"""Core computational modules for GCPDS-RFML-MCP (transport-independent)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rfml_mcp.core.environment import (
    environment_benchmark,
    environment_determinism,
    environment_resources,
    environment_validate,
    resolve_device,
)
from rfml_mcp.core.models import (
    PARAMS,
    REGISTRY,
    build,
    build_template_config,
    list_allowed_layers,
    model_add_layer,
    model_create,
    model_estimate_cost,
    model_generate_code,
    model_list_templates,
    model_modify,
    model_remove_layer,
    model_summary,
    model_validate_any,
)
from rfml_mcp.core.signals import signal_inspect
from rfml_mcp.storage import get_workspace, safe_path


def environment() -> dict[str, Any]:
    """Backward-compatible environment summary."""
    return environment_validate()


def workspace() -> Path:
    """Backward-compatible workspace root accessor."""
    return get_workspace()


def inspect_npz(relative_path: str) -> dict[str, Any]:
    """Backward-compatible local NPZ inspection."""
    if not str(relative_path).endswith(".npz"):
        safe_path(relative_path)
        raise ValueError("only NPZ <=128 MiB in inspect_npz")
    return signal_inspect(relative_path=relative_path)


__all__ = [
    "PARAMS",
    "REGISTRY",
    "build",
    "build_template_config",
    "environment",
    "environment_benchmark",
    "environment_determinism",
    "environment_resources",
    "environment_validate",
    "inspect_npz",
    "list_allowed_layers",
    "model_add_layer",
    "model_create",
    "model_estimate_cost",
    "model_generate_code",
    "model_list_templates",
    "model_modify",
    "model_remove_layer",
    "model_summary",
    "model_validate_any",
    "resolve_device",
    "safe_path",
    "workspace",
]
