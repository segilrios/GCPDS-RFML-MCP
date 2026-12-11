"""Common schemas, envelopes, and profile budgets."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base Pydantic model forbidding unexpected keys."""

    model_config = ConfigDict(extra="forbid")


class ArtifactRef(StrictModel):
    """Reference to a workspace artifact."""

    artifact_id: str
    artifact_type: str
    relative_path: str
    sha256: str


class ErrorDetail(StrictModel):
    """Structured error payload for MCP tools."""

    code: str
    message: str
    field: str | None = None
    retryable: bool = False


class ToolResponse(StrictModel):
    """Standard success envelope for MCP tools."""

    ok: Literal[True] = True
    schema_version: str = "1.0"
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    artifact_refs: list[ArtifactRef] = Field(default_factory=list)


class ToolErrorResponse(StrictModel):
    """Standard error envelope for MCP tools."""

    ok: Literal[False] = False
    schema_version: str = "1.0"
    error: ErrorDetail
    warnings: list[str] = Field(default_factory=list)


class ProfileBudget(StrictModel):
    """Resource and architecture budget profile."""

    profile_name: Literal["course", "experimental"] = "course"
    max_parameters: int = Field(default=250_000, ge=1, le=50_000_000)
    max_runtime_seconds: int = Field(default=7200, ge=1, le=86400)
    max_batch_size: int = Field(default=256, ge=1, le=4096)
    max_epochs: int = Field(default=20, ge=1, le=500)
    max_concurrent_runs: int = Field(default=1, ge=1, le=8)
    max_window_length: int = Field(default=4096, ge=1, le=65536)
    max_layers: int = Field(default=32, ge=1, le=128)
    max_activation_elements: int = Field(default=2_000_000, ge=1024, le=100_000_000)
    max_memory_mb: float = Field(default=4096.0, ge=16.0, le=65536.0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


def get_profile_budget(
    profile: Literal["course", "experimental"] = "course",
    overrides: dict[str, Any] | None = None,
) -> ProfileBudget:
    """Return a validated budget profile, enforcing course limits by default."""
    if profile == "course":
        base = ProfileBudget(profile_name="course")
        if overrides:
            merged = base.model_dump()
            merged.update(overrides)
            candidate = ProfileBudget.model_validate(merged)
            # Course profile enforces the upper bounds strictly
            if candidate.max_parameters > 250_000:
                raise ValueError("Course profile enforces max_parameters <= 250000")
            if candidate.max_runtime_seconds > 7200:
                raise ValueError("Course profile enforces max_runtime_seconds <= 7200")
            if candidate.max_batch_size > 256:
                raise ValueError("Course profile enforces max_batch_size <= 256")
            if candidate.max_epochs > 20:
                raise ValueError("Course profile enforces max_epochs <= 20")
            return candidate
        return base

    # Experimental profile relaxes course caps while keeping hard safety ceilings
    base = ProfileBudget(
        profile_name="experimental",
        max_parameters=2_000_000,
        max_runtime_seconds=28_800,
        max_batch_size=1024,
        max_epochs=100,
        max_concurrent_runs=2,
        max_window_length=16_384,
        max_layers=64,
        max_activation_elements=16_000_000,
        max_memory_mb=8192.0,
    )
    if overrides:
        merged = base.model_dump()
        merged.update(overrides)
        return ProfileBudget.model_validate(merged)
    return base
