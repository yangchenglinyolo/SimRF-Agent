"""Replay role permissions, handoffs, decisions and HFSS artifacts from an archived design job."""
import argparse
import json
from pathlib import Path

from . import feedback_loop
from .controller import TOOLS, digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(workflow_path):
    path = Path(workflow_path).resolve(strict=True)
    flow = feedback_loop.read_json(path)
    require(flow["status"] == "completed", "Workflow did not complete")
    roles = flow["roles"]
    require([r["role"] for r in roles] == ["Planner", "Builder"] +
            ["Diagnostician", "Repair"] * flow["repair_solves"], "Role sequence is incomplete")
    previous = None
    for handoff in roles:
        for ref, key in (("input_path","packet_sha256"), ("native_session","session_sha256"),
                         ("stream_path","stream_sha256"), ("handoff_path","handoff_sha256")):
            require(digest(handoff[ref]) == handoff[key], f"Evidence digest changed: {ref}")
        stored = feedback_loop.read_json(Path(handoff["handoff_path"]))
        require(all(handoff[k] == v for k,v in stored.items()) and
                handoff["predecessor_sha256"] == previous, "Broken handoff chain")
        packet = feedback_loop.read_json(Path(handoff["input_path"]))
        require(packet["previous_handoff"].get("handoff_sha256") == previous and
                handoff["choice"] in packet["choices"], "Action outside supplied options")
        previous = handoff["handoff_sha256"]
        native = [json.loads(line) for line in Path(handoff["native_session"]).read_bytes().splitlines()]
        headers = [e["data"]["header"] for e in native if e["type"] == "request/header"]
        op = TOOLS[handoff["role"]]
        require(native[0]["id"] == handoff["session_id"] and headers and all(
            h["config"]["provider"] == "rf-local" and h["config"]["model"] == handoff["model"] and
            [t["name"] for t in h["tools"]] == [op] for h in headers), "Unexpected model, scope or tool")
        calls = [e["data"] for e in native if e["type"] == "tool/call"]
        results = [e["data"] for e in native if e["type"] == "tool/result"]
        stream = [json.loads(line) for line in Path(handoff["stream_path"]).read_bytes().splitlines()]
        wire = [r for r in stream if r["type"] == "tool_call"]
        wire_results = [r for r in stream if r["type"] == "tool_result"]
        require(len(calls) == len(results) == 1 and calls[0]["name"] == op and
                len(wire) == len(wire_results) == 1 and wire[0]["tool"] == op and
                wire[0]["input"] == json.loads(calls[0]["arguments"]) and
                wire[0]["callId"] == wire_results[0]["callId"] == handoff["call_id"] and
                wire_results[0]["status"] == "completed" and
                stream[-1].get("reason", {}).get("kind") == "completed" and
                calls[0]["callId"] == handoff["call_id"] == results[0]["message"]["toolCallId"] and
                not results[0]["message"]["isError"] and results[0]["meta"]["choice"] == handoff["choice"] and
                results[0]["meta"]["packet_sha256"] == handoff["packet_sha256"], "Native decision mismatch")
    trajectory = feedback_loop.read_json(Path(flow["trajectory_path"]))
    require(trajectory["status"] == "completed" and trajectory["repair_solves"] == flow["repair_solves"]
            and flow["repair_solves"] <= flow["max_repairs"], "Invalid solve budget")
    current = feedback_loop.inspect_run(trajectory["baseline"]["run_dir"])
    trials = [e for e in trajectory["events"] if e["type"] == "repair"]
    choices = [op for op in flow["operations"] if op["role"] == "Repair"]
    require(len(trials) == len(choices) == flow["repair_solves"], "HFSS trial and selected action counts differ")
    for trial, choice in zip(trials, choices):
        solved = feedback_loop.inspect_run(trial["result"]["run_dir"])
        feedback_loop.verify_intervention(current, solved, trial["proposal"])
        decision = feedback_loop.compare(current, solved)
        require(choice["call_id"] in {r["call_id"] for r in roles if r["role"] == "Repair" and
                r["choice"] == trial["proposal"]["parameter"]} and choice["result"] == solved["evidence"] and
                trial["comparison"] == decision and choice["decision"] == decision["decision"] and
                choice["candidate"]["new_mm"] == trial["proposal"]["new_mm"], "Selected intervention was not the solved trial")
        if decision["decision"] == "accept":
            current = solved
    require(flow["current_run"] == current["run_id"] and flow["current_evidence"] == current["evidence"] and
            flow["pvs"] == current["pvs"] and flow["metrics"] == current["metrics"] and
            flow["all_constraints_passed"] == current["passed"], "Reported final revision disagrees with replay")
    return {"verified":True, "workflow_path":str(path), "workflow_sha256":digest(path),
            "role_sequence":[r["role"] for r in roles], "role_call_ids":[r["call_id"] for r in roles],
            "repair_solves":len(trials), "final_run":current["run_id"], "final_evidence":current["evidence"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workflow")
    args = parser.parse_args()
    print(json.dumps(replay(args.workflow), ensure_ascii=False, indent=2))
