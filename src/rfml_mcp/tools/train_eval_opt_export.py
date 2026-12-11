"""MCP tool registrations for training, evaluation, optimization, and export."""
from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from rfml_mcp.core.evaluation import evaluation_compare as _eval_compare
from rfml_mcp.core.evaluation import evaluation_confusion_matrix as _eval_cm
from rfml_mcp.core.evaluation import evaluation_diagnose as _eval_diag
from rfml_mcp.core.evaluation import evaluation_errors as _eval_errors
from rfml_mcp.core.evaluation import evaluation_latency as _eval_latency
from rfml_mcp.core.evaluation import evaluation_run as _eval_run
from rfml_mcp.core.evaluation import evaluation_snr as _eval_snr
from rfml_mcp.core.evaluation import representation_compare as _rep_compare
from rfml_mcp.core.export import code_generate as _code_gen
from rfml_mcp.core.export import experiment_export as _exp_export
from rfml_mcp.core.export import model_export_onnx as _export_onnx
from rfml_mcp.core.export import model_verify_parity as _verify_parity
from rfml_mcp.core.export import notebook_generate as _nb_gen
from rfml_mcp.core.optimization import optimization_best as _opt_best
from rfml_mcp.core.optimization import optimization_create as _opt_create
from rfml_mcp.core.optimization import optimization_report as _opt_report
from rfml_mcp.core.optimization import optimization_run as _opt_run
from rfml_mcp.core.optimization import optimization_status as _opt_status
from rfml_mcp.core.optimization import optimization_stop as _opt_stop
from rfml_mcp.core.training import training_ablation as _tr_ablation
from rfml_mcp.core.training import training_configure as _tr_configure
from rfml_mcp.core.training import training_overfit_check as _tr_overfit
from rfml_mcp.core.training import training_report as _tr_report
from rfml_mcp.core.training import training_resume as _tr_resume
from rfml_mcp.core.training import training_run as _tr_run
from rfml_mcp.core.training import training_status as _tr_status
from rfml_mcp.core.training import training_stop as _tr_stop

from ._common import run_tool


def register_train_eval_opt_export_tools(mcp: FastMCP) -> None:
    """Register training, evaluation, Optuna optimization, and export tools."""

    @mcp.tool()
    def training_configure(
        dataset_id: str,
        model_id: str,
        training_config: dict[str, Any] | None = None,
        profile: str = "course",
    ) -> dict[str, Any]:
        """Validate dataset/model compatibility and budget, returning an experiment_config_id."""
        return run_tool(
            lambda: _tr_configure(
                dataset_id,
                model_id,
                training_config=training_config,
                profile=profile,
            )
        )

    @mcp.tool()
    def training_run(
        experiment_config_id: str,
        idempotency_key: str | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Launch an independent PyTorch worker subprocess for an experiment_config_id."""
        return run_tool(
            lambda: _tr_run(
                experiment_config_id,
                idempotency_key=idempotency_key,
                wait=wait,
            )
        )

    @mcp.tool()
    def training_status(run_id: str) -> dict[str, Any]:
        """Query live or final status, epoch progress, metrics, and ETA of a training run."""
        return run_tool(lambda: _tr_status(run_id))

    @mcp.tool()
    def training_stop(run_id: str, force: bool = False) -> dict[str, Any]:
        """Cooperatively request cancellation of an active training run."""
        return run_tool(lambda: _tr_stop(run_id, force=force))

    @mcp.tool()
    def training_resume(
        run_id: str,
        checkpoint_id: str | None = None,
        allowed_overrides: dict[str, Any] | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Resume training from a SHA-256 verified checkpoint into a new linked run_id."""
        return run_tool(
            lambda: _tr_resume(
                run_id,
                checkpoint_id=checkpoint_id,
                allowed_overrides=allowed_overrides,
                wait=wait,
            )
        )

    @mcp.tool()
    def training_overfit_check(
        experiment_config_id: str,
        steps: int = 30,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Run a fast single-batch overfit check verifying loss decrease and finite gradients."""
        return run_tool(
            lambda: _tr_overfit(
                experiment_config_id,
                steps=steps,
                batch_size=batch_size,
            )
        )

    @mcp.tool()
    def training_report(run_id: str) -> dict[str, Any]:
        """Return epoch history, checkpoint IDs, and artifact references for a run."""
        return run_tool(lambda: _tr_report(run_id))

    @mcp.tool()
    def training_ablation(
        experiment_config_id: str,
        factor: str,
        values: list[Any],
        wait: bool = True,
    ) -> dict[str, Any]:
        """Run a controlled single-factor ablation across identical frozen splits."""
        return run_tool(
            lambda: _tr_ablation(
                {
                    "experiment_config_id": experiment_config_id,
                    "factor": factor,
                    "values": values,
                    "wait": wait,
                }
            )
        )

    @mcp.tool()
    def evaluation_run(
        run_id: str,
        split: str = "validation",
        final_test_authorized: bool = False,
        include_dsp_baseline: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a trained run on validation (or explicitly authorized test) with SNR breakdown and plots."""
        return run_tool(
            lambda: _eval_run(
                run_id,
                split=split,
                final_test_authorized=final_test_authorized,
                include_dsp_baseline=include_dsp_baseline,
            )
        )

    @mcp.tool()
    def evaluation_confusion_matrix(evaluation_id: str) -> dict[str, Any]:
        """Return confusion matrix and per-class precision/recall/F1 for an evaluation_id."""
        return run_tool(lambda: _eval_cm(evaluation_id))

    @mcp.tool()
    def evaluation_snr(evaluation_id: str) -> dict[str, Any]:
        """Return accuracy, macro F1, and sample count n per SNR bin for an evaluation_id."""
        return run_tool(lambda: _eval_snr(evaluation_id))

    @mcp.tool()
    def evaluation_compare(
        run_ids: list[str],
        split: str = "validation",
        final_test_authorized: bool = False,
    ) -> dict[str, Any]:
        """Compare multiple trained runs verifying split_hash equivalence and generating comparison plots."""
        return run_tool(
            lambda: _eval_compare(
                run_ids,
                split=split,
                final_test_authorized=final_test_authorized,
            )
        )

    @mcp.tool()
    def representation_compare(
        run_ids: list[str],
        split: str = "validation",
        final_test_authorized: bool = False,
    ) -> dict[str, Any]:
        """Compare runs trained on different representations (e.g., IQ vs STFT)."""
        return run_tool(
            lambda: _rep_compare(
                run_ids,
                split=split,
                final_test_authorized=final_test_authorized,
            )
        )

    @mcp.tool()
    def evaluation_latency(
        run_id: str,
        device: str = "cpu",
        batch_size: int = 1,
        warmup: int = 10,
        repetitions: int = 100,
    ) -> dict[str, Any]:
        """Measure inference latency (p50, p95, mean ms) and throughput for a run."""
        return run_tool(
            lambda: _eval_latency(
                run_id,
                device=device,
                batch_size=batch_size,
                warmup=warmup,
                repetitions=repetitions,
            )
        )

    @mcp.tool()
    def evaluation_errors(
        evaluation_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """Return paginated misclassified samples for an evaluation_id."""
        return run_tool(lambda: _eval_errors(evaluation_id, page=page, page_size=page_size))

    @mcp.tool()
    def evaluation_diagnose(run_id: str) -> dict[str, Any]:
        """Diagnose overfitting, underfitting, convergence issues, or split anomalies from run evidence."""
        return run_tool(lambda: _eval_diag(run_id))

    @mcp.tool()
    def optimization_create(
        base_experiment_config_id: str,
        search_space: dict[str, Any],
        name: str = "optuna_study",
        objective: str = "val_macro_f1",
        direction: str = "maximize",
        n_trials: int = 10,
        total_runtime_seconds: int = 1800,
        seed: int = 42,
        template_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a bounded Optuna hyperparameter/architecture study optimizing validation metrics."""
        return run_tool(
            lambda: _opt_create(
                {
                    "name": name,
                    "base_experiment_config_id": base_experiment_config_id,
                    "objective": objective,
                    "direction": direction,
                    "n_trials": n_trials,
                    "total_runtime_seconds": total_runtime_seconds,
                    "seed": seed,
                    "search_space": search_space,
                    "template_name": template_name,
                }
            )
        )

    @mcp.tool()
    def optimization_run(study_id: str) -> dict[str, Any]:
        """Execute a created Optuna study strictly on validation data (test split stays locked)."""
        return run_tool(lambda: _opt_run(study_id))

    @mcp.tool()
    def optimization_status(study_id: str) -> dict[str, Any]:
        """Return trial counts, status, and current best trial for an Optuna study."""
        return run_tool(lambda: _opt_status(study_id))

    @mcp.tool()
    def optimization_best(study_id: str) -> dict[str, Any]:
        """Return the best trial configuration and validation score for an Optuna study."""
        return run_tool(lambda: _opt_best(study_id))

    @mcp.tool()
    def optimization_stop(study_id: str) -> dict[str, Any]:
        """Request cooperative stop of a running Optuna study."""
        return run_tool(lambda: _opt_stop(study_id))

    @mcp.tool()
    def optimization_report(study_id: str) -> dict[str, Any]:
        """Generate JSON and Markdown reports for an Optuna optimization study."""
        return run_tool(lambda: _opt_report(study_id))

    @mcp.tool()
    def model_export_onnx(
        run_id: str,
        opset: int = 18,
        dynamic_batch: bool = True,
        atol: float = 1e-5,
        rtol: float = 1e-4,
    ) -> dict[str, Any]:
        """Export trained run to ONNX and verify numerical parity against PyTorch."""
        return run_tool(
            lambda: _export_onnx(
                run_id,
                opset=opset,
                dynamic_batch=dynamic_batch,
                atol=atol,
                rtol=rtol,
            )
        )

    @mcp.tool()
    def model_verify_parity(
        run_id: str,
        device: str = "cpu",
        atol: float = 1e-5,
        rtol: float = 1e-4,
        num_samples: int = 16,
    ) -> dict[str, Any]:
        """Verify PyTorch eval vs ONNX Runtime logit equivalence on validation samples."""
        return run_tool(
            lambda: _verify_parity(
                run_id,
                device=device,
                atol=atol,
                rtol=rtol,
                num_samples=num_samples,
            )
        )

    @mcp.tool()
    def experiment_export(run_id: str, include_dataset_npz: bool = True) -> dict[str, Any]:
        """Export a complete self-contained experiment bundle with code, notebook, ONNX, and SHA-256 manifest."""
        return run_tool(lambda: _exp_export(run_id, include_dataset_npz=include_dataset_npz))

    @mcp.tool()
    def notebook_generate(run_id: str) -> dict[str, Any]:
        """Generate a pedagogical, standalone Jupyter notebook (experiment.ipynb) for a run."""
        return run_tool(lambda: _nb_gen(run_id))

    @mcp.tool()
    def code_generate(run_id: str) -> dict[str, Any]:
        """Generate standalone model.py, train.py, and inference.py scripts for a run."""
        return run_tool(lambda: _code_gen(run_id))
