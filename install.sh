#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d ".venv" ]; then
  echo "[install] Creating virtual environment .venv using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[rf,export,optimize,dev]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q tests/test_core.py

echo "[install] Done. Run ./test.sh to verify the complete suite or ./run_mcp.sh to start the MCP server."
