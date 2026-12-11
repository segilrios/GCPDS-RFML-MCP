"""Standalone background worker subprocess executing a queued RFML training run."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

from rfml_mcp.schemas import TrainingConfig
from rfml_mcp.storage import Database, atomic_write_json, utc_now_iso

from .checkpoints import load_verified_checkpoint
from .engine import run_training_session

_SIGNAL_STOP = False


def _handle_signal(signum: int, _frame: object) -> None:
    global _SIGNAL_STOP
    _SIGNAL_STOP = True


def main() -> int:
    parser = argparse.ArgumentParser(description="GCPDS-RFML-MCP detached training worker")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    ws = Path(args.workspace).resolve()
    db = Database(ws)
    run_row = db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (args.run_id,))
    if run_row is None:
        print(f"Run {args.run_id} not found", file=sys.stderr)
        return 1

    run_dir = ws / run_row["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    exp_row = db.fetch_one(
        "SELECT * FROM experiment_configs WHERE experiment_config_id = ?",
        (run_row["experiment_config_id"],),
    )
    mdl_row = db.fetch_one("SELECT * FROM models WHERE model_id = ?", (run_row["model_id"],))
    if exp_row is None or mdl_row is None:
        db.execute(
            "UPDATE runs SET status = 'FAILED', error_message = ?, finished_at = ? WHERE run_id = ?",
            ("Missing experiment_config or model record", utc_now_iso(), args.run_id),
        )
        return 1

    cfg = TrainingConfig.model_validate(json.loads(exp_row["config_json"]))
    arch_cfg = json.loads(mdl_row["config_json"])
    pid = os.getpid()
    now = utc_now_iso()
    db.execute(
        "UPDATE runs SET status = 'RUNNING', pid = ?, started_at = ?, heartbeat_at = ? WHERE run_id = ?",
        (pid, now, now, args.run_id),
    )

    resume_payload = None
    if run_row["parent_checkpoint_id"]:
        try:
            resume_payload = load_verified_checkpoint(db, run_row["parent_checkpoint_id"])
        except Exception as exc:
            db.execute(
                "UPDATE runs SET status = 'FAILED', error_message = ?, finished_at = ? WHERE run_id = ?",
                (f"Checkpoint verification failed: {exc}", utc_now_iso(), args.run_id),
            )
            return 1

    def _should_stop() -> bool:
        if _SIGNAL_STOP:
            return True
        row = db.fetch_one("SELECT status FROM runs WHERE run_id = ?", (args.run_id,))
        return bool(row and row["status"] == "CANCEL_REQUESTED")

    def _heartbeat(epoch: int, row_metrics: dict, eta: float | None) -> None:
        db.execute(
            """
            UPDATE runs SET
                current_epoch = ?,
                metrics_json = ?,
                eta_seconds = ?,
                heartbeat_at = ?
            WHERE run_id = ?
            """,
            (epoch, json.dumps(row_metrics), eta, utc_now_iso(), args.run_id),
        )

    try:
        summary = run_training_session(
            db=db,
            run_id=args.run_id,
            run_dir=run_dir,
            cfg=cfg,
            arch_cfg=arch_cfg,
            config_hash=exp_row["config_hash"],
            resume_payload=resume_payload,
            should_stop=_should_stop,
            heartbeat_cb=_heartbeat,
        )
        atomic_write_json(run_dir / "config.json", cfg.model_dump())
        atomic_write_json(run_dir / "model_config.json", arch_cfg)
        atomic_write_json(run_dir / "model_summary.json", json.loads(mdl_row["summary_json"]))

        db.execute(
            """
            UPDATE runs SET
                status = ?,
                current_epoch = ?,
                best_val_loss = ?,
                best_val_macro_f1 = ?,
                best_checkpoint_id = ?,
                latest_checkpoint_id = ?,
                eta_seconds = 0.0,
                heartbeat_at = ?,
                finished_at = ?,
                error_message = ?
            WHERE run_id = ?
            """,
            (
                summary["status"],
                summary["epochs_completed"],
                summary["best_val_loss"],
                summary["best_val_macro_f1"],
                summary["best_checkpoint_id"],
                summary["latest_checkpoint_id"],
                utc_now_iso(),
                summary["finished_at"],
                summary.get("stop_reason") if summary["status"] != "COMPLETED" else None,
                args.run_id,
            ),
        )
        return 0
    except Exception as exc:
        db.execute(
            "UPDATE runs SET status = 'FAILED', error_message = ?, heartbeat_at = ?, finished_at = ? WHERE run_id = ?",
            (str(exc), utc_now_iso(), utc_now_iso(), args.run_id),
        )
        print(f"Training worker failed for {args.run_id}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
