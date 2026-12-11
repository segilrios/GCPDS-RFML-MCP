#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$ROOT_DIR/.venv/bin/python"
WS_DIR="${RFML_WORKSPACE:-$ROOT_DIR/workspace}"

mkdir -p "$WS_DIR"

if command -v codex >/dev/null 2>&1; then
  echo "[register_codex] Registering rfml-cnn MCP server in Codex..."
  codex mcp add rfml-cnn --env RFML_WORKSPACE="$WS_DIR" -- "$VENV_PY" -m rfml_mcp.server
  codex mcp list
else
  echo "codex CLI not found in PATH. Register manually using:"
  echo "  codex mcp add rfml-cnn --env RFML_WORKSPACE=\"$WS_DIR\" -- \"$VENV_PY\" -m rfml_mcp.server"
  echo ""
  echo "Or add this TOML block to ~/.codex/config.toml:"
  cat <<EOF
[mcp_servers.rfml-cnn]
command = "$VENV_PY"
args = ["-m", "rfml_mcp.server"]

[mcp_servers.rfml-cnn.env]
RFML_WORKSPACE = "$WS_DIR"
EOF
fi
