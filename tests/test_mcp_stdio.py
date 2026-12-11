"""Real MCP STDIO client integration tests (initialize, tools/list, tools/call, error handling)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


def test_mcp_stdio_full_protocol(tmp_path: Path) -> None:
    async def _run() -> None:
        env = dict(os.environ)
        env["RFML_WORKSPACE"] = str(tmp_path)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "rfml_mcp.server"],
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                assert init.serverInfo.name == "GCPDS-RFML-MCP"

                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                expected_core = {
                    "environment_validate",
                    "environment_resources",
                    "signal_generate_synthetic",
                    "signal_import",
                    "signal_validate",
                    "dataset_create",
                    "dataset_validate",
                    "model_list_layers",
                    "model_list_templates",
                    "model_create",
                    "model_validate",
                    "training_configure",
                    "training_run",
                    "training_status",
                    "evaluation_run",
                    "model_export_onnx",
                    "experiment_export",
                }
                assert expected_core.issubset(names)

                # Call environment_validate
                res_env = await session.call_tool("environment_validate", {})
                env_payload = json.loads(res_env.content[0].text)
                assert env_payload["ok"] is True
                assert env_payload["data"]["workspace"] == str(tmp_path.resolve())

                # Call model_validate with invalid layer -> structured error envelope
                res_bad = await session.call_tool(
                    "model_validate",
                    {
                        "config": {
                            "name": "bad",
                            "input_shape": [2, 128],
                            "num_classes": 4,
                            "layers": [{"type": "exec"}],
                        }
                    },
                )
                bad_payload = json.loads(res_bad.content[0].text)
                assert bad_payload["ok"] is False
                assert bad_payload["error"]["code"] == "INVALID_ARGUMENT"

                # Call signal_generate_synthetic -> dataset_create -> model_create -> train -> eval
                res_gen = await session.call_tool(
                    "signal_generate_synthetic",
                    {
                        "modulations": ["BPSK", "QPSK"],
                        "snr_levels_db": [10.0],
                        "sessions_per_group": 3,
                        "samples_per_session": 1024,
                    },
                )
                gen_data = json.loads(res_gen.content[0].text)
                assert gen_data["ok"] is True
                cap_ids = gen_data["data"]["capture_ids"]

                res_ds = await session.call_tool(
                    "dataset_create",
                    {"name": "mcp_ds", "capture_ids": cap_ids, "window_length": 128, "hop": 128},
                )
                ds_id = json.loads(res_ds.content[0].text)["data"]["dataset_id"]

                res_mdl = await session.call_tool(
                    "model_create",
                    {"template": "CompactCNN1D", "template_params": {"num_classes": 2}},
                )
                mdl_id = json.loads(res_mdl.content[0].text)["data"]["model_id"]

                res_cfg = await session.call_tool(
                    "training_configure",
                    {
                        "dataset_id": ds_id,
                        "model_id": mdl_id,
                        "training_config": {"epochs": 2, "batch_size": 16},
                    },
                )
                exp_id = json.loads(res_cfg.content[0].text)["data"]["experiment_config_id"]

                res_run = await session.call_tool(
                    "training_run", {"experiment_config_id": exp_id, "wait": True}
                )
                run_data = json.loads(res_run.content[0].text)["data"]
                assert run_data["status"] == "COMPLETED"

                res_eval = await session.call_tool(
                    "evaluation_run", {"run_id": run_data["run_id"], "split": "validation"}
                )
                eval_data = json.loads(res_eval.content[0].text)
                assert eval_data["ok"] is True
                assert "macro_f1" in eval_data["data"]

    asyncio.run(_run())
