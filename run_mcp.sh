#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RFML_WORKSPACE="${RFML_WORKSPACE:-$ROOT_DIR/workspace}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/rfml_mplconfig}"

mkdir -p "$RFML_WORKSPACE" "$MPLCONFIGDIR"
exec "$ROOT_DIR/.venv/bin/python" -m rfml_mcp.server "$@"
