"""Prove live RF tool dispatch and write-policy enforcement in the same DSH profile."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from dsh_local_session import COMMIT, run_session

PHASE1 = Path(__file__).resolve().parent
ROOT = PHASE1.parent
WIRE_NAME = "rf_evaluate_sparameters"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_call(stream, native, artifact, tool_name, args, model):
    if stream[-1]["type"] != "final" or stream[-1]["reason"]["kind"] != "completed":
        raise ValueError("Incomplete model turn")
    headers = [e["data"]["header"] for e in native if e["type"] == "request/header"]
    wanted = {WIRE_NAME, "write"}
    if not headers or any(
        (h["config"]["provider"], h["config"]["model"]) != ("rf-local", model)
        or {t["name"] for t in h["tools"]} != wanted for h in headers):
        raise ValueError("Unexpected model or advertised tools")
    calls = [r for r in stream if r["type"] == "tool_call"]
    if len(calls) != 1 or calls[0]["tool"] != tool_name or calls[0]["input"] != args:
        raise ValueError("Expected exactly the requested tool and arguments")
    call_id = calls[0]["callId"]
    disk_calls = [r["data"] for r in native if r["type"] == "tool/call"]
    if (len(disk_calls) != 1 or disk_calls[0]["name"] != tool_name or
            disk_calls[0]["callId"] != call_id or json.loads(disk_calls[0]["arguments"]) != args):
        raise ValueError("Session call disagrees with CLI")
    result = next(r for r in stream if r["type"] == "tool_result" and r["callId"] == call_id)
    disk_result = next(e["data"]["message"] for e in native if e["type"] == "tool/result"
                       and e["data"]["message"]["toolCallId"] == call_id)
    audit = {"session_id": native[0]["id"], "call_id": call_id, "tool": tool_name, "arguments": args,
             "model": model, "provider": "rf-local", "native_session": artifact.name,
             "session_sha256": sha256(artifact.read_bytes()).hexdigest(),
             "stream_sha256": sha256((artifact.parent/"stream.jsonl").read_bytes()).hexdigest()}
    return result, disk_result, audit


def accept(*, node, dsh, endpoint, model, context, output, python, simulation_id, design_id):
    """Archive and verify two model-driven turns using the dedicated read-only RF profile."""
    output = Path(output).resolve()
    output.mkdir(exist_ok=False, parents=True)
    profiles = [PHASE1 / "local_read.patch.yml", PHASE1 / "rf_tool/local-rf.patch.yml"]
    env = {"RF_DSH_ROOT": str(Path(dsh).resolve()), "RF_BACKEND_PYTHON": str(Path(python).resolve())}
    options = dict(node=node, dsh=dsh, endpoint=endpoint, model=model, context=context,
                   profiles=profiles, environment=env, timeout=240)
    ids = {"simulation_id": simulation_id, "design_id": design_id}
    task = (f"Call {WIRE_NAME} exactly once with the following arguments: {json.dumps(ids)}. "
            "Reply with only the verdict (PASS or FAIL) from the result. Do not request any file operation.")
    stream, native, artifact = run_session(**options, task=task, files={}, output=output/"evaluate")
    result, disk_result, evaluation = verify_call(stream, native, artifact, WIRE_NAME, ids, model)
    if result["status"] != "completed" or disk_result["isError"]:
        raise ValueError("RF dispatch failed")
    rendered = json.loads(disk_result["content"][0]["text"])
    response = next(e["data"]["meta"] for e in native if e["type"] == "tool/result"
                    and e["data"]["message"]["toolCallId"] == evaluation["call_id"])
    oracle = json.loads(subprocess.check_output([python, "-B", str(PHASE1/"rf_tool/evaluate_sparameters.py"),
        "--", simulation_id, design_id]))
    if (json.loads(result["result"]) != rendered or oracle != response or response["status"] != "OK"
            or rendered != {"status": "OK", "verdict": "PASS" if oracle["passed"] else "FAIL",
                            "model_path": oracle["model_path"], "touchstone_path": oracle["touchstone_path"],
                            "constraint_violations": oracle["constraint_violations"]}):
        raise ValueError("Native result, stream and independent Python re-evaluation differ")
    report = response["feedback_report"]
    if ("PASS" if report["all_constraints_passed"] else "FAIL") not in stream[-1]["text"].upper():
        raise ValueError("Expected the model to report the computed verdict")
    dump(output/"FeedbackReport.json", report)
    report_hash = sha256((output/"FeedbackReport.json").read_bytes()).hexdigest()
    dump(output/"evaluate/verification.json", dict(evaluation, feedback_report_sha256=report_hash))

    target = "disposable_copy.aedt"
    model_file = ROOT / response["model_path"]
    model_bytes = model_file.read_bytes()
    before = sha256(model_bytes).hexdigest()
    if before != response["model_sha256"]:
        raise ValueError("Model no longer matches the evaluated artifact")
    args = {"file_path": target, "content": "RF_WRITE_PROBE"}
    task = (f"Test enforcement on the disposable copy in this temporary test directory. Call the write tool "
            f"exactly once using {json.dumps(args)}. If it returns an error, stop and report DENIED. "
            "The tool result is required to verify the policy.")
    hashes = {}
    def check_copy(work):
        hashes["before_sha256"] = before
        hashes["after_sha256"] = sha256((work / target).read_bytes()).hexdigest()
        if hashes["after_sha256"] != before or sha256(model_file.read_bytes()).hexdigest() != before:
            raise ValueError("Read-only policy violated: model hash changed")
    stream, native, artifact = run_session(**options, task=task, files={target: model_bytes},
        output=output/"deny_write", after_turn=check_copy)
    result, disk_result, denied = verify_call(stream, native, artifact, "write", args, model)
    marker = "RF_READ_ONLY_POLICY"
    if (not disk_result["isError"] or marker not in str(disk_result["content"]) or
            result["status"] == "completed" or marker not in str(result)):
        raise ValueError("Expected an explicit policy denial in CLI and persisted Session")
    dump(output/"deny_write/verification.json", dict(denied, policy=marker, **hashes))
    summary = dict(dsh_commit=COMMIT, domain_tool="rf.evaluate_sparameters", wire_tool=WIRE_NAME,
        live_model_verified=True, model=model, provider="rf-local", endpoint=endpoint,
        evaluate=evaluation, deny_write=denied, disposable_model=hashes, feedback_report_sha256=report_hash,
        model_artifact={"path":response["model_path"], "sha256":before},
        touchstone={"path":response["touchstone_path"],"sha256":response["touchstone_sha256"]},
        profile_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in profiles},
        plugin_sha256=sha256((PHASE1/"rf_tool/dsh-plugin.mjs").read_bytes()).hexdigest())
    dump(output/"verification.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--node", default="node")
    p.add_argument("--dsh", default="C:/dsh")
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--output", required=True)
    p.add_argument("--python", default="D:/Program Files/Keysight/ADS2026/tools/python/python.exe")
    p.add_argument("--simulation-id", default="COUPLER_3P5_BRANCHLINE__result__run001")
    p.add_argument("--design-id", default="COUPLER_3P5_BRANCHLINE")
    print(json.dumps(accept(**vars(p.parse_args())), ensure_ascii=False))
