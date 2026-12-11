"""Model builder, registry, templates, and code generation exports."""
from .builder import (
    build,
    model_add_layer,
    model_create,
    model_estimate_cost,
    model_modify,
    model_remove_layer,
    model_summary,
    model_validate_any,
    parse_architecture_input,
)
from .codegen import model_generate_code, render_model_python_code
from .registry import PARAMS, REGISTRY, list_allowed_layers
from .templates import TEMPLATE_CATALOG, build_template_config, model_list_templates

__all__ = [
    "PARAMS",
    "REGISTRY",
    "TEMPLATE_CATALOG",
    "build",
    "build_template_config",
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
    "parse_architecture_input",
    "render_model_python_code",
]
