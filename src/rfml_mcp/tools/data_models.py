"""MCP tool registrations for datasets, representations, augmentations, and models."""
from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from rfml_mcp.core.datasets import augmentation_configure as _aug_cfg
from rfml_mcp.core.datasets import augmentation_verify as _aug_verify
from rfml_mcp.core.datasets import dataset_balance as _ds_balance
from rfml_mcp.core.datasets import dataset_create as _ds_create
from rfml_mcp.core.datasets import dataset_export as _ds_export
from rfml_mcp.core.datasets import dataset_normalize as _ds_norm
from rfml_mcp.core.datasets import dataset_split as _ds_split
from rfml_mcp.core.datasets import dataset_summary as _ds_summary
from rfml_mcp.core.datasets import dataset_validate as _ds_validate
from rfml_mcp.core.datasets import dataset_window as _ds_window
from rfml_mcp.core.datasets import pipeline_benchmark as _pipe_bench
from rfml_mcp.core.datasets import pipeline_validate as _pipe_val
from rfml_mcp.core.datasets import representation_configure as _rep_cfg
from rfml_mcp.core.datasets import stft_configure as _stft_cfg
from rfml_mcp.core.export import model_export as _mdl_export
from rfml_mcp.core.models import list_allowed_layers as _mdl_layers
from rfml_mcp.core.models import model_add_layer as _mdl_add
from rfml_mcp.core.models import model_create as _mdl_create
from rfml_mcp.core.models import model_estimate_cost as _mdl_cost
from rfml_mcp.core.models import model_generate_code as _mdl_codegen
from rfml_mcp.core.models import model_list_templates as _mdl_templates
from rfml_mcp.core.models import model_modify as _mdl_modify
from rfml_mcp.core.models import model_remove_layer as _mdl_remove
from rfml_mcp.core.models import model_summary as _mdl_summary
from rfml_mcp.core.models import model_validate_any as _mdl_validate

from ._common import run_tool


def register_dataset_and_model_tools(mcp: FastMCP) -> None:
    """Register dataset, representation, augmentation, and CNN architecture tools."""

    @mcp.tool()
    def dataset_create(
        name: str,
        capture_ids: list[str],
        window_length: int = 128,
        hop: int = 128,
        tail_policy: str = "drop",
        split: dict[str, float] | None = None,
        split_strategy: str = "session_stratified",
        representation: str = "iq",
        stft_config: dict[str, Any] | None = None,
        normalization: str = "joint_power",
        balance: str = "none",
        augmentations: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Create a versioned, session-split RF dataset from imported capture_ids."""
        payload: dict[str, Any] = {
            "name": name,
            "capture_ids": capture_ids,
            "window_length": window_length,
            "hop": hop,
            "tail_policy": tail_policy,
            "split_strategy": split_strategy,
            "representation": representation,
            "normalization": normalization,
            "balance": balance,
            "seed": seed,
        }
        if split is not None:
            payload["split"] = split
        if stft_config is not None:
            payload["stft_config"] = stft_config
        if augmentations is not None:
            payload["augmentations"] = augmentations
        return run_tool(lambda: _ds_create(payload))

    @mcp.tool()
    def dataset_window(
        dataset_id: str,
        window_length: int,
        hop: int,
        tail_policy: str = "drop",
    ) -> dict[str, Any]:
        """Create a new dataset revision with updated window length, hop, and tail policy."""
        return run_tool(lambda: _ds_window(dataset_id, window_length, hop, tail_policy))

    @mcp.tool()
    def dataset_split(
        dataset_id: str,
        fractions: dict[str, float],
        strategy: str = "session_stratified",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Create a new dataset revision with updated session split fractions/strategy."""
        return run_tool(lambda: _ds_split(dataset_id, fractions, strategy=strategy, seed=seed))

    @mcp.tool()
    def dataset_normalize(
        dataset_id: str,
        method: str = "joint_power",
        eps: float = 1e-12,
    ) -> dict[str, Any]:
        """Create a new dataset revision with updated normalization (joint_power, standard_train, none)."""
        return run_tool(lambda: _ds_norm(dataset_id, method=method, eps=eps))

    @mcp.tool()
    def dataset_balance(
        dataset_id: str,
        method: str = "class_weights",
    ) -> dict[str, Any]:
        """Create a new dataset revision applying train-only class balancing."""
        return run_tool(lambda: _ds_balance(dataset_id, method=method))

    @mcp.tool()
    def dataset_summary(dataset_id: str) -> dict[str, Any]:
        """Return dataset splits, shape, class_map, SNR counts, and lineage."""
        return run_tool(lambda: _ds_summary(dataset_id))

    @mcp.tool()
    def dataset_validate(dataset_id: str) -> dict[str, Any]:
        """Validate session disjointness, SHA-256 content leakage, finiteness, and labels."""
        return run_tool(lambda: _ds_validate(dataset_id))

    @mcp.tool()
    def dataset_export(dataset_id: str, format: str = "npz") -> dict[str, Any]:
        """Export dataset splits to NPZ or HDF5 inside RFML_WORKSPACE."""
        return run_tool(lambda: _ds_export(dataset_id, fmt=format))

    @mcp.tool()
    def representation_configure(
        dataset_id: str,
        representation: str,
        fft_mode: str = "magnitude",
        unwrap_phase: bool = False,
        stft_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a new dataset revision with iq, amplitude_phase, fft, or stft representation."""
        return run_tool(
            lambda: _rep_cfg(
                dataset_id,
                representation,
                fft_mode=fft_mode,
                unwrap_phase=unwrap_phase,
                stft_config=stft_config,
            )
        )

    @mcp.tool()
    def stft_configure(
        dataset_id: str,
        n_fft: int = 64,
        hop_length: int = 16,
        window: str = "hann",
        center: bool = False,
        scale: str = "log_power",
        two_sided: bool = True,
    ) -> dict[str, Any]:
        """Configure STFT spectrogram representation on a new dataset revision."""
        return run_tool(
            lambda: _stft_cfg(
                dataset_id,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                center=center,
                scale=scale,
                two_sided=two_sided,
            )
        )

    @mcp.tool()
    def augmentation_configure(dataset_id: str, transforms: dict[str, Any]) -> dict[str, Any]:
        """Configure train-only physical RF augmentations on a new dataset revision."""
        return run_tool(lambda: _aug_cfg(dataset_id, transforms))

    @mcp.tool()
    def augmentation_verify(dataset_id: str, num_samples: int = 16, seed: int = 123) -> dict[str, Any]:
        """Verify train-only augmentation finiteness, power invariants, and val/test invariance."""
        return run_tool(lambda: _aug_verify(dataset_id, num_samples=num_samples, seed=seed))

    @mcp.tool()
    def pipeline_validate(dataset_id: str) -> dict[str, Any]:
        """Run end-to-end semantic validation of dataset splits, normalization, and augmentations."""
        return run_tool(lambda: _pipe_val(dataset_id))

    @mcp.tool()
    def pipeline_benchmark(dataset_id: str, batch_size: int = 128, num_batches: int = 20) -> dict[str, Any]:
        """Measure PyTorch DataLoader throughput on a dataset."""
        return run_tool(lambda: _pipe_bench(dataset_id, batch_size=batch_size, num_batches=num_batches))

    @mcp.tool()
    def model_list_layers() -> dict[str, Any]:
        """List allowlisted PyTorch/CNN layer types, families, and configurable parameters."""
        return run_tool(_mdl_layers)

    @mcp.tool()
    def model_list_templates(
        task: str | None = None,
        representation: str | None = None,
    ) -> dict[str, Any]:
        """List configurable CNN templates for 1D IQ and 2D Spectrogram tasks."""
        return run_tool(lambda: _mdl_templates(task=task, representation=representation))

    @mcp.tool()
    def model_create(
        config: dict[str, Any] | str | None = None,
        template: str | None = None,
        template_params: dict[str, Any] | None = None,
        profile: str = "course",
    ) -> dict[str, Any]:
        """Validate, profile, and register an immutable CNN architecture from config or template."""
        return run_tool(
            lambda: _mdl_create(
                config=config,
                template=template,
                template_params=template_params,
                profile=profile,
            )
        )

    @mcp.tool()
    def model_modify(
        model_id: str,
        typed_patch: dict[str, Any],
        profile: str = "course",
    ) -> dict[str, Any]:
        """Apply a typed immutable patch over layer IDs, creating a new model_id revision."""
        return run_tool(lambda: _mdl_modify(model_id, typed_patch, profile=profile))

    @mcp.tool()
    def model_add_layer(
        model_id: str,
        position: int,
        layer: dict[str, Any],
        profile: str = "course",
    ) -> dict[str, Any]:
        """Insert a layer at position, returning a new immutable model_id revision."""
        return run_tool(lambda: _mdl_add(model_id, position, layer, profile=profile))

    @mcp.tool()
    def model_remove_layer(
        model_id: str,
        layer_id: str,
        profile: str = "course",
    ) -> dict[str, Any]:
        """Remove a layer by layer_id, returning a new immutable model_id revision."""
        return run_tool(lambda: _mdl_remove(model_id, layer_id, profile=profile))

    @mcp.tool()
    def model_validate(
        config: dict[str, Any] | str | None = None,
        model_id: str | None = None,
        profile: str = "course",
    ) -> dict[str, Any]:
        """Validate shapes, groups, budgets, receptive field, and forward finiteness without training."""
        return run_tool(lambda: _mdl_validate(config=config, model_id=model_id, profile=profile))

    @mcp.tool()
    def model_summary(model_id: str) -> dict[str, Any]:
        """Return architecture configuration, layer shapes, parameters, and MACs for a model_id."""
        return run_tool(lambda: _mdl_summary(model_id))

    @mcp.tool()
    def model_estimate_cost(
        model_id: str,
        batch_size: int = 128,
        profile: str = "course",
    ) -> dict[str, Any]:
        """Estimate parameters, MACs, receptive field, weight size, and batch training memory."""
        return run_tool(lambda: _mdl_cost(model_id, batch_size=batch_size, profile=profile))

    @mcp.tool()
    def model_generate_code(
        model_id: str | None = None,
        config: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate standalone executable PyTorch model.py code from a model_id or config."""
        return run_tool(lambda: _mdl_codegen(model_id=model_id, config=config))

    @mcp.tool()
    def model_export(
        run_id: str,
        format: str = "onnx",
        opset: int = 18,
        dynamic_batch: bool = True,
    ) -> dict[str, Any]:
        """Export a trained run in onnx, bundle, code, or weights format."""
        return run_tool(
            lambda: _mdl_export(run_id, fmt=format, opset=opset, dynamic_batch=dynamic_batch)
        )
