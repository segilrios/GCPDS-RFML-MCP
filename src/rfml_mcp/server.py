"""STDIO MCP server entrypoint exposing all verified GCPDS-RFML-MCP tools."""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rfml_mplconfig")

from mcp.server.fastmcp import FastMCP

from rfml_mcp.tools import (
    configure_stderr_logging,
    register_dataset_and_model_tools,
    register_environment_and_signal_tools,
    register_train_eval_opt_export_tools,
)

configure_stderr_logging()

mcp = FastMCP("GCPDS-RFML-MCP")
register_environment_and_signal_tools(mcp)
register_dataset_and_model_tools(mcp)
register_train_eval_opt_export_tools(mcp)


def main() -> None:
    """Run the MCP server over STDIO."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
