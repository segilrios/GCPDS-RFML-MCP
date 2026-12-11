"""MCP tool registrations for environment and signal / GNU Radio operations."""
from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from rfml_mcp.core.environment import environment_benchmark as _env_benchmark
from rfml_mcp.core.environment import environment_determinism as _env_determinism
from rfml_mcp.core.environment import environment_resources as _env_resources
from rfml_mcp.core.environment import environment_validate as _env_validate
from rfml_mcp.core.gnuradio import check_gnuradio_runtime as _gr_check
from rfml_mcp.core.gnuradio import discover_shared_captures as _gr_discover
from rfml_mcp.core.gnuradio import import_gnuradio_bundle as _gr_import
from rfml_mcp.core.gnuradio import inspect_external_mcp_tools as _gr_inspect_tools
from rfml_mcp.core.signals import generate_synthetic_dataset_captures as _gen_synth
from rfml_mcp.core.signals import signal_import as _sig_import
from rfml_mcp.core.signals import signal_inspect as _sig_inspect
from rfml_mcp.core.signals import signal_list as _sig_list
from rfml_mcp.core.signals import signal_plot as _sig_plot
from rfml_mcp.core.signals import signal_statistics as _sig_stats
from rfml_mcp.core.signals import signal_validate as _sig_validate

from ._common import run_tool


def register_environment_and_signal_tools(mcp: FastMCP) -> None:
    """Register environment, signal, and GNU Radio tools."""

    @mcp.tool()
    def environment_validate() -> dict[str, Any]:
        """Validate Python, PyTorch, optional packages, GPU/CPU, and RFML_WORKSPACE."""
        return run_tool(_env_validate)

    @mcp.tool()
    def environment_resources() -> dict[str, Any]:
        """Report logical/physical CPU cores, free RAM, workspace disk space, and GPU memory."""
        return run_tool(_env_resources)

    @mcp.tool()
    def environment_benchmark(
        device: str = "auto",
        repetitions: int = 20,
        batch_size: int = 64,
        window_length: int = 128,
    ) -> dict[str, Any]:
        """Run a bounded Conv1d forward/backward timing benchmark on CPU or CUDA."""
        return run_tool(
            lambda: _env_benchmark(
                device=device,
                repetitions=repetitions,
                batch_size=batch_size,
                window_length=window_length,
            )
        )

    @mcp.tool()
    def environment_determinism(seed: int = 42, device: str = "cpu") -> dict[str, Any]:
        """Verify two identically seeded forward/backward runs produce matching tensors."""
        return run_tool(lambda: _env_determinism(seed=seed, device=device))

    @mcp.tool()
    def signal_import(
        relative_path: str,
        format: str | None = None,
        manifest: dict[str, Any] | None = None,
        manifest_path: str | None = None,
    ) -> dict[str, Any]:
        """Import a SigMF, NPZ, NPY, raw IQ, HDF5, or CSV capture inside RFML_WORKSPACE."""
        return run_tool(
            lambda: _sig_import(
                relative_path,
                fmt=format,
                manifest=manifest,
                manifest_path=manifest_path,
            )
        )

    @mcp.tool()
    def signal_list(
        modulation: str | None = None,
        session_id: str | None = None,
        source: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List registered signal captures with optional filters and pagination."""
        return run_tool(
            lambda: _sig_list(
                modulation=modulation,
                session_id=session_id,
                source=source,
                limit=limit,
                offset=offset,
            )
        )

    @mcp.tool()
    def signal_inspect(
        relative_path: str | None = None,
        capture_id: str | None = None,
    ) -> dict[str, Any]:
        """Inspect a capture by capture_id or relative_path without mutating state."""
        return run_tool(
            lambda: _sig_inspect(relative_path=relative_path, capture_id=capture_id)
        )

    @mcp.tool()
    def signal_statistics(
        capture_id: str,
        sample_start: int = 0,
        sample_limit: int | None = None,
    ) -> dict[str, Any]:
        """Compute power, DC offset, crest factor, clipping ratio, and Welch PSD peak."""
        return run_tool(
            lambda: _sig_stats(
                capture_id,
                sample_start=sample_start,
                sample_limit=sample_limit,
            )
        )

    @mcp.tool()
    def signal_plot(
        capture_id: str,
        plot_type: str = "all",
        sample_limit: int = 4096,
    ) -> dict[str, Any]:
        """Generate PNG plots (time_iq, constellation, psd, spectrogram, or all) for a capture."""
        return run_tool(
            lambda: _sig_plot(capture_id, plot_type=plot_type, sample_limit=sample_limit)
        )

    @mcp.tool()
    def signal_validate(capture_id: str) -> dict[str, Any]:
        """Verify SHA-256 integrity, finiteness, power, and label metadata of a capture."""
        return run_tool(lambda: _sig_validate(capture_id))

    @mcp.tool()
    def gnuradio_status() -> dict[str, Any]:
        """Check whether system GNU Radio runtime bindings exist and discover shared captures."""
        return run_tool(
            lambda: {
                "runtime": _gr_check(),
                "shared_captures": _gr_discover("captures"),
            }
        )

    @mcp.tool()
    def gnuradio_import_workspace(subdir: str = "captures") -> dict[str, Any]:
        """Discover and import SigMF or manifested GNU Radio file sinks inside RFML_WORKSPACE."""
        return run_tool(lambda: _gr_import(subdir=subdir))

    @mcp.tool()
    def gnuradio_inspect_mcp_contract(tools_list_payload: list[dict[str, Any]]) -> dict[str, Any]:
        """Inspect tools reported by an external GNU Radio MCP tools/list response."""
        return run_tool(lambda: _gr_inspect_tools(tools_list_payload))

    @mcp.tool()
    def signal_generate_synthetic(
        modulations: list[str] | None = None,
        snr_levels_db: list[float] | None = None,
        sessions_per_group: int = 3,
        samples_per_session: int = 8192,
        base_seed: int = 42,
        subdir: str = "captures/synthetic_rf",
    ) -> dict[str, Any]:
        """Generate labeled synthetic_reference_rf SigMF captures when live GNU Radio is unavailable."""
        return run_tool(
            lambda: _gen_synth(
                modulations=modulations,
                snr_levels_db=snr_levels_db,
                sessions_per_group=sessions_per_group,
                samples_per_session=samples_per_session,
                base_seed=base_seed,
                subdir=subdir,
            )
        )
