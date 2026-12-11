#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/rfml_mplconfig}"
mkdir -p "$MPLCONFIGDIR"

echo "[test] Running Ruff lint..."
.venv/bin/ruff check src tests scripts

echo "[test] Running pytest suite..."
.venv/bin/python -m pytest -v

echo "[test] All checks passed."
