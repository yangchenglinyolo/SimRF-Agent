"""Exercise the installed DSH RF plugin with one real read-only model turn."""

import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from rf_agent.capabilities import invoke, tool_specs
from rf_agent.device_families import FAMILIES
from rf_agent.session import PHASE, ROOT, runtime
from rf_agent.tool_policy import ToolPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="baseline_002")
    parser.add_argument("--device", choices=[name for name, family in FAMILIES.items() if family["native_band_ghz"]],
                        help="Family of the existing HFSS run")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sizing", action="store_true", help="Verify calibrated branchline geometry")
    action.add_argument("--size-device", choices=FAMILIES,
                        help="Verify a topology-specific candidate sizing worksheet")
    parser.add_argument("--f0-ghz", type=float, default=3.5)
    parser.add_argument("--load-ohm", type=float)
    args = parser.parse_args()
    sys.path.insert(0, str(PHASE))
    from dsh_local_session import run_session

    name = "rf_synthesize_geometry" if args.sizing else "rf_get_run"
    arguments = {"run_id": args.run_id}
    if args.size_device:
        name, arguments = "rf_size_device", {"device": args.size_device, "f0_ghz": args.f0_ghz}
        if args.load_ohm is not None:
            arguments["load_ohm"] = args.load_ohm
    elif args.device and not args.sizing:
        arguments["device"] = args.device
    expected = invoke(name, arguments)
    target = ROOT / "runs/rf_sessions" / ("dsh_plugin_" + uuid4().hex[:12])
    prompt = (f"Call {name} exactly once with {json.dumps(arguments)}. " +
              ("After the tool returns, reply with only the single word CANDIDATE." if args.sizing or args.size_device else
               "After the tool returns, reply with the run ID only."))
    stream, native, session = run_session(
        **runtime(), task=prompt, files={}, output=target,
        profiles=[PHASE / "local_read.patch.yml", Path(__file__).with_name("rf-agent.patch.yml")],
        environment={"RF_BACKEND_PYTHON": sys.executable},
    )
    headers = [e["data"]["header"]["tools"] for e in native if e["type"] == "request/header"]
    expected_tools = {spec["name"] for spec in tool_specs(ToolPolicy()) if spec["name"].startswith("rf_")}
    if not headers or any({t["name"] for t in row if t["name"].startswith("rf_")} != expected_tools for row in headers):
        raise ValueError(f"Read-only RF capability list differs. Inspect {session}")
    calls = [e["data"] for e in native if e["type"] == "tool/call"]
    results = [e["data"] for e in native if e["type"] == "tool/result"]
    wire = [e for e in stream if e["type"] == "tool_result"]
    visible = expected
    if args.sizing:
        visible = {k: expected[k] for k in ("status","notice","geometry_ir","reference_run_id")}
        visible.update(reference_model=expected["reference_artifacts"]["model"]["path"],
                       reference_touchstone=expected["reference_artifacts"]["touchstone"]["path"])
    if (len(calls) != 1 or len(results) != 1 or len(wire) != 1 or calls[0]["name"] != name
            or json.loads(calls[0]["arguments"]) != arguments or results[0]["message"]["isError"]
            or calls[0]["callId"] != results[0]["message"]["toolCallId"] or calls[0]["callId"] != wire[0]["callId"]
            or wire[0]["status"] != "completed" or json.loads(wire[0]["result"]) != visible
            or results[0]["meta"] != expected or stream[-1].get("reason", {}).get("kind") != "completed"):
        raise ValueError(f"DSH tool round trip does not match the independent archive calculation. Inspect {session}")
    print(json.dumps({"status": "VERIFIED", "run_id": arguments.get("run_id"), "arguments": arguments, "call_id": calls[0]["callId"],
                      "session": str(session), "session_id": native[0]["id"],
                      "tool": name, "artifacts": expected.get("artifacts", expected.get("reference_artifacts"))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
