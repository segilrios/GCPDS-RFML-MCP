"""PyTorch training engine, overfit sanity check, optimizers, and schedulers."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from rfml_mcp.core.datasets import make_dataloader
from rfml_mcp.core.environment import resolve_device
from rfml_mcp.core.models import build
from rfml_mcp.schemas import TrainingConfig
from rfml_mcp.storage import (
    Database,
    atomic_write_json,
    atomic_write_text,
    get_workspace,
    utc_now_iso,
)

from .checkpoints import restore_rng_states, save_checkpoint, save_weights_only


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    """Instantiate an allowlisted PyTorch optimizer."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has zero trainable parameters")
    opt = cfg.optimizer
    if opt.type == "Adam":
        return torch.optim.Adam(params, lr=opt.lr, weight_decay=opt.weight_decay, betas=opt.betas, eps=opt.eps)
    if opt.type == "AdamW":
        return torch.optim.AdamW(params, lr=opt.lr, weight_decay=opt.weight_decay, betas=opt.betas, eps=opt.eps)
    if opt.type == "SGD":
        return torch.optim.SGD(params, lr=opt.lr, momentum=opt.momentum, weight_decay=opt.weight_decay)
    if opt.type == "RMSprop":
        return torch.optim.RMSprop(params, lr=opt.lr, momentum=opt.momentum, weight_decay=opt.weight_decay, eps=opt.eps)
    raise ValueError(f"Unsupported optimizer '{opt.type}'")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainingConfig) -> Any:
    """Instantiate an allowlisted LR scheduler."""
    sch = cfg.scheduler
    if sch.type == "none":
        return None
    if sch.type == "StepLR":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.step_size, gamma=sch.gamma)
    if sch.type == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=sch.eta_min)
    if sch.type == "ReduceLROnPlateau":
        mode = "min" if sch.monitor == "val_loss" else "max"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, patience=sch.patience, factor=sch.factor
        )
    raise ValueError(f"Unsupported scheduler '{sch.type}'")


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = list(history[0].keys())
    lines = [",".join(fieldnames)]
    for row in history:
        lines.append(",".join(str(row[k]) for k in fieldnames))
    atomic_write_text(path, "\n".join(lines) + "\n")


def _evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            bs = int(yb.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
            targets_all.append(yb.cpu().numpy())
    if total_n == 0:
        raise ValueError("Validation loader yielded zero samples")
    y_true = np.concatenate(targets_all)
    y_pred = np.concatenate(preds_all)
    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "loss": total_loss / total_n,
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def training_overfit_check(
    experiment_config_id: str,
    *,
    steps: int = 30,
    batch_size: int = 32,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Run a bounded single-batch overfit check to verify model/data/loss/gradient health."""
    if not 2 <= steps <= 200:
        raise ValueError("steps must be in [2, 200]")
    ws = (workspace_root or get_workspace()).resolve()
    db = Database(ws)
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?", (experiment_config_id,)
    )
    if exp_row is None:
        raise ValueError(f"Unknown experiment_config_id: {experiment_config_id}")
    cfg = TrainingConfig.model_validate(json.loads(exp_row["config_json"]))
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (cfg.model_id,))
    if mdl_row is None:
        raise ValueError(f"Unknown model_id: {cfg.model_id}")
    arch_cfg = json.loads(mdl_row["config_json"])

    seed_everything(cfg.seed, cfg.deterministic)
    dev = resolve_device(cfg.device)
    model, _ = build(arch_cfg, max_parameters=cfg.budget.max_parameters, profile=cfg.profile)
    model = model.to(dev)
    optimizer = build_optimizer(model, cfg)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.loss.label_smoothing)

    loader, _, _ = make_dataloader(
        cfg.dataset_id,
        "train",
        batch_size=min(batch_size, cfg.batch_size),
        shuffle=True,
        seed=cfg.seed,
        apply_train_aug=False,
        workspace_root=ws,
    )
    xb, yb = next(iter(loader))
    xb, yb = xb.to(dev), yb.to(dev)

    losses: list[float] = []
    grad_norms: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        if not torch.isfinite(loss):
            raise ValueError("Overfit check encountered non-finite loss")
        loss.backward()
        if cfg.gradient_clip_norm is not None:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm).item())
        else:
            norm = float(
                sum(float(p.grad.detach().norm(2).item() ** 2) for p in model.parameters() if p.grad is not None) ** 0.5
            )
        if not np.isfinite(norm):
            raise ValueError("Overfit check encountered non-finite gradient norm")
        optimizer.step()
        losses.append(float(loss.item()))
        grad_norms.append(norm)

    with torch.no_grad():
        model.eval()
        final_acc = float(torch.mean((torch.argmax(model(xb), dim=1) == yb).float()).item())

    return {
        "experiment_config_id": experiment_config_id,
        "steps": steps,
        "batch_size": int(xb.shape[0]),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_decreased": bool(losses[-1] < losses[0]),
        "final_batch_accuracy": final_acc,
        "gradients_finite": True,
        "losses": losses,
        "max_grad_norm": max(grad_norms),
    }


def run_training_session(
    *,
    db: Database,
    run_id: str,
    run_dir: Path,
    cfg: TrainingConfig,
    arch_cfg: dict[str, Any],
    config_hash: str,
    resume_payload: dict[str, Any] | None = None,
    should_stop: Callable[[], bool] | None = None,
    heartbeat_cb: Callable[[int, dict[str, Any], float | None], None] | None = None,
) -> dict[str, Any]:
    """Execute the full epoch training loop with atomic checkpoints and early stopping."""
    seed_everything(cfg.seed, cfg.deterministic)
    dev = resolve_device(cfg.device)

    model, model_summary = build(arch_cfg, max_parameters=cfg.budget.max_parameters, profile=cfg.profile)
    model = model.to(dev)

    train_loader, dl_gen, ds_manifest = make_dataloader(
        cfg.dataset_id,
        "train",
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle,
        num_workers=cfg.num_workers,
        prefetch_factor=cfg.prefetch_factor,
        seed=cfg.seed,
        apply_train_aug=True,
        workspace_root=db.workspace_root,
    )
    val_loader, _, _ = make_dataloader(
        cfg.dataset_id,
        "validation",
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        prefetch_factor=cfg.prefetch_factor,
        seed=cfg.seed,
        apply_train_aug=False,
        workspace_root=db.workspace_root,
    )

    if list(ds_manifest["input_shape"]) != list(arch_cfg["input_shape"]):
        raise ValueError(
            f"Dataset input_shape {ds_manifest['input_shape']} != model input_shape {arch_cfg['input_shape']}"
        )
    if int(ds_manifest["num_classes"]) != int(arch_cfg["num_classes"]):
        raise ValueError(
            f"Dataset num_classes {ds_manifest['num_classes']} != model num_classes {arch_cfg['num_classes']}"
        )

    class_weights_tensor = None
    if cfg.loss.use_class_weights and ds_manifest.get("class_weights"):
        class_weights_tensor = torch.tensor(ds_manifest["class_weights"], dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=cfg.loss.label_smoothing,
    )
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    use_amp = cfg.precision == "amp" and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_val_loss: float | None = None
    best_val_macro_f1: float | None = None
    best_monitor_val: float | None = None
    best_ckpt_id: str | None = None
    latest_ckpt_id: str | None = None
    epochs_without_improve = 0

    if resume_payload is not None:
        model.load_state_dict(resume_payload["model_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        if scheduler is not None and resume_payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        if scaler is not None and resume_payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_epoch = int(resume_payload["epoch"])
        history = list(resume_payload.get("history") or [])
        best_val_loss = resume_payload.get("best_val_loss")
        best_val_macro_f1 = resume_payload.get("best_val_macro_f1")
        restore_rng_states(resume_payload.get("rng_states") or {}, dataloader_gen=dl_gen)
        if history:
            mon = cfg.early_stopping.monitor
            vals = [h[mon] for h in history if mon in h]
            if vals:
                best_monitor_val = min(vals) if cfg.early_stopping.mode == "min" else max(vals)

    t_start = time.monotonic()
    final_status = "COMPLETED"
    stop_reason = None

    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        if should_stop and should_stop():
            final_status = "CANCELLED"
            stop_reason = "Cancellation requested before epoch start"
            break
        elapsed = time.monotonic() - t_start
        if elapsed > cfg.budget.max_runtime_seconds:
            final_status = "TIMED_OUT"
            stop_reason = f"Exceeded max_runtime_seconds ({cfg.budget.max_runtime_seconds}s)"
            break

        epoch_t0 = time.monotonic()
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            if should_stop and should_stop():
                final_status = "CANCELLED"
                stop_reason = "Cancellation requested during epoch"
                break
            if (time.monotonic() - t_start) > cfg.budget.max_runtime_seconds:
                final_status = "TIMED_OUT"
                stop_reason = f"Exceeded max_runtime_seconds ({cfg.budget.max_runtime_seconds}s)"
                break

            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}")
                scaler.scale(loss).backward()
                if cfg.gradient_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = loss_fn(logits, yb)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                if cfg.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
                optimizer.step()

            bs = int(yb.shape[0])
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((torch.argmax(logits, dim=1) == yb).sum().item())
            train_total += bs

        if final_status != "COMPLETED":
            # Save a consistent boundary checkpoint at last completed epoch if interrupted mid-epoch
            break

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_metrics = _evaluate_loader(model, val_loader, loss_fn, dev)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sch_metric = val_metrics["loss"] if cfg.scheduler.monitor == "val_loss" else val_metrics["macro_f1"]
                scheduler.step(sch_metric)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_dur = time.monotonic() - epoch_t0
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "lr": current_lr,
            "epoch_seconds": round(epoch_dur, 4),
        }
        history.append(row)
        _write_history_csv(run_dir / "history.csv", history)

        is_best = False
        mon_name = cfg.early_stopping.monitor
        mon_val = row[mon_name]
        if best_monitor_val is None:
            is_best = True
            best_monitor_val = mon_val
            epochs_without_improve = 0
        else:
            improved = (
                (mon_val < best_monitor_val - cfg.early_stopping.min_delta)
                if cfg.early_stopping.mode == "min"
                else (mon_val > best_monitor_val + cfg.early_stopping.min_delta)
            )
            if improved:
                is_best = True
                best_monitor_val = mon_val
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1

        if best_val_loss is None or row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
        if best_val_macro_f1 is None or row["val_macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = row["val_macro_f1"]

        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs or is_best:
            latest_ckpt_id = save_checkpoint(
                db,
                run_id=run_id,
                run_dir=run_dir,
                tag="latest",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_loss=best_val_loss,
                best_val_macro_f1=best_val_macro_f1,
                history=history,
                config_hash=config_hash,
                dataset_hash=ds_manifest["config_hash"],
                model_id=cfg.model_id,
                dataloader_gen=dl_gen,
            )

        if is_best:
            best_ckpt_id = save_checkpoint(
                db,
                run_id=run_id,
                run_dir=run_dir,
                tag="best",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_loss=best_val_loss,
                best_val_macro_f1=best_val_macro_f1,
                history=history,
                config_hash=config_hash,
                dataset_hash=ds_manifest["config_hash"],
                model_id=cfg.model_id,
                dataloader_gen=dl_gen,
            )
            save_weights_only(db, run_id=run_id, run_dir=run_dir, model=model, filename="best_weights.pt")

        # Guarantee at least best_weights.pt exists after epoch 1
        if not (run_dir / "best_weights.pt").exists():
            save_weights_only(db, run_id=run_id, run_dir=run_dir, model=model, filename="best_weights.pt")

        remaining_epochs = cfg.epochs - epoch
        avg_ep_time = (time.monotonic() - t_start) / max(1, epoch - start_epoch)
        eta_seconds = remaining_epochs * avg_ep_time
        if heartbeat_cb:
            heartbeat_cb(epoch, row, eta_seconds)

        if cfg.early_stopping.enabled and epochs_without_improve >= cfg.early_stopping.patience:
            stop_reason = f"Early stopping triggered after {epochs_without_improve} epochs without improvement"
            break

    total_time = time.monotonic() - t_start
    result_summary = {
        "run_id": run_id,
        "status": final_status,
        "stop_reason": stop_reason,
        "epochs_completed": history[-1]["epoch"] if history else start_epoch,
        "total_epochs": cfg.epochs,
        "best_val_loss": best_val_loss,
        "best_val_macro_f1": best_val_macro_f1,
        "best_checkpoint_id": best_ckpt_id,
        "latest_checkpoint_id": latest_ckpt_id,
        "training_seconds": round(total_time, 4),
        "device": str(dev),
        "parameters": model_summary["parameters"],
        "history": history,
        "finished_at": utc_now_iso(),
    }
    atomic_write_json(run_dir / "training_metrics.json", result_summary)
    return result_summary
