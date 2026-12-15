"""End-to-end MCP client check of the Windows launcher, including foreign cwd."""
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from rf_agent.capabilities import tool_specs


ROOT = Path(__file__).resolve().parents[1]
try:
    MCP_V2 = importlib.metadata.version("mcp").startswith("2.")
except importlib.metadata.PackageNotFoundError:
    MCP_V2 = False


@unittest.skipUnless(os.name == "nt" and MCP_V2, "requires the Windows RF environment with MCP SDK v2")
class StdioClientTests(unittest.TestCase):
    def test_discovery_validation_and_archive(self):
        from mcp import Client, StdioServerParameters

        async def check(directory):
            parameters = StdioServerParameters(
                command=os.environ["COMSPEC"],
                args=["/d", "/c", "call", str(ROOT / "RF-Agent-MCP.cmd")],
                cwd=directory,
                env={"RFDESIGNBENCH_HFSS_PYTHON": sys.executable},
            )
            async with Client(parameters, mode="legacy", read_timeout_seconds=45) as client:
                self.assertEqual(client.server_info.name, "rf-designbench")
                tools = (await client.list_tools()).tools
                self.assertEqual({t.name: t.input_schema for t in tools},
                                 {s["name"]: s["inputSchema"] for s in tool_specs()})
                state = None
                for message, expected in (
                    ("我想做一个 3.5 GHz 的微带功分器", "clarify"),
                    ("两路等分、输出同相，用隔离电阻，参考阻抗 50 Ω", "candidate"),
                    ("把两条支路的宽度改为 1.0 mm，其他尺寸保持", "candidate"),
                    ("按当前尺寸开始 HFSS 求解，最多修正 0 次", "ready_to_submit"),
                ):
                    args = {"message": message}
                    if state is not None:
                        args["state"] = state
                    turn = await client.call_tool("rf_design_turn", args)
                    self.assertFalse(turn.is_error)
                    response = turn.structured_content
                    self.assertEqual(response["stage"], expected)
                    self.assertNotIn("action", response)
                    state = response["state"]
                self.assertEqual(response["geometry_ir"]["parameters"]["w70_mm"], 1.0)
                self.assertEqual(response["max_repairs"], 0)
                denied = await client.call_tool("rf_submit_design", {"geometry": response["geometry_ir"],
                                                "max_repairs": 0, "request_id": "dialogue-readonly"})
                self.assertEqual(denied.structured_content["error"]["code"], "RF_JOB_WRITE_DENIED")
                invalid = await client.call_tool("rf_submit_build", {"geometry": {}})
                self.assertTrue(invalid.is_error)
                self.assertEqual(invalid.structured_content["error"]["code"], "RF_JOB_WRITE_DENIED")
                error = await client.call_tool("rf_size_device", {"device": "rat_race", "f0_ghz": 1e-320})
                self.assertTrue(error.is_error)
                self.assertEqual(error.structured_content["error"]["code"], "INVALID_INPUT")
                self.assertEqual(error.structured_content, json.loads(error.content[0].text))
                valid = await client.call_tool("rf_validate_geometry", {})
                self.assertFalse(valid.is_error)
                self.assertEqual(valid.structured_content["status"], "VALID_IR")
                self.assertIsNone(valid.structured_content["electrical_verdict"])
                index = await client.call_tool("rf_list_runs", {})
                self.assertFalse(index.is_error)
                runs = index.structured_content["runs"]
                if runs:
                    run_id = index.structured_content["default_run_id"]
                    if (ROOT / "runs" / "rf_agent" / run_id / "coupler.aedtresults").is_dir():
                        report = await client.call_tool("rf_get_run", {"run_id": run_id})
                        self.assertFalse(report.is_error)
                        data = report.structured_content
                        self.assertEqual(data, json.loads(report.content[0].text))
                        self.assertEqual(data["id"], run_id)
                        self.assertEqual(data["model_status"], "HFSS_SOLVED_AND_VERIFIED")
                        for key in ("model", "touchstone"):
                            self.assertTrue((ROOT / data["artifacts"][key]["path"]).is_file())

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(check(directory))
