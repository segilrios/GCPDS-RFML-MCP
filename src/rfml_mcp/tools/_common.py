"""Shared structured envelope and error-handling wrapper for MCP tools."""
from __future__ import annotations

import logging
import sys
from typing import Any, Callable

from pydantic import ValidationError

from rfml_mcp.schemas import ArtifactRef, ErrorDetail, ToolErrorResponse, ToolResponse
from rfml_mcp.storage import WorkspaceSecurityError

logger = logging.getLogger("rfml_mcp")


def configure_stderr_logging() -> None:
    """Configure logging strictly to stderr so STDIO MCP JSON-RPC remains clean."""
    root_logger = logging.getLogger("rfml_mcp")
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)


def run_tool(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Execute a core function and wrap output in the normalized MCP envelope."""
    try:
        raw = dict(fn())
        warnings = [str(w) for w in raw.pop("warnings", []) or []]
        if "warning" in raw and isinstance(raw["warning"], str):
            warnings.append(raw["warning"])
        refs_raw = raw.pop("artifact_refs", []) or []
        refs = [
            ArtifactRef.model_validate(r) if not isinstance(r, ArtifactRef) else r
            for r in refs_raw
        ]
        return ToolResponse(data=raw, warnings=warnings, artifact_refs=refs).model_dump()
    except ValidationError as exc:
        err = exc.errors()[0] if exc.errors() else {}
        field = ".".join(str(p) for p in err.get("loc", [])) or None
        return ToolErrorResponse(
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message=str(err.get("msg", exc)),
                field=field,
                retryable=False,
            )
        ).model_dump()
    except WorkspaceSecurityError as exc:
        return ToolErrorResponse(
            error=ErrorDetail(
                code="SECURITY_BOUNDARY_ERROR",
                message=str(exc),
                field="path",
                retryable=False,
            )
        ).model_dump()
    except FileNotFoundError as exc:
        return ToolErrorResponse(
            error=ErrorDetail(
                code="NOT_FOUND",
                message=str(exc),
                retryable=False,
            )
        ).model_dump()
    except ValueError as exc:
        return ToolErrorResponse(
            error=ErrorDetail(
                code="INVALID_ARGUMENT",
                message=str(exc),
                retryable=False,
            )
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("Unhandled tool error")
        return ToolErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_ERROR",
                message=f"{type(exc).__name__}: {exc}",
                retryable=False,
            )
        ).model_dump()
