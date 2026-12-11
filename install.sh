#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WITH_GNURADIO=0

for arg in "$@"; do
  case "$arg" in
    --with-gnuradio)
      WITH_GNURADIO=1
      ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: ./install.sh [--with-gnuradio]" >&2
      exit 1
      ;;
  esac
done

if [ ! -d ".venv" ]; then
  echo "[install] Creating virtual environment .venv using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install 'torch>=2.5,<3' 'torchaudio>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e '.[rf,export,optimize,streaming,torchsig,dev]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q tests/test_core.py

if [ "$WITH_GNURADIO" -eq 1 ]; then
  echo "[install] Installing system GNU Radio via apt..."
  sudo apt-get update
  sudo apt-get install -y gnuradio
  /usr/bin/python3 -c "from gnuradio import gr; print('[install] GNU Radio version:', gr.version())"
fi

echo "[install] Done. Run ./test.sh to verify the complete suite or ./run_mcp.sh to start the MCP server."
