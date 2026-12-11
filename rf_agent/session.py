"""Call the pinned DSH harness and return verified domain output from its Session."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "phase1"


def local_model_runtime():
    settings = json.loads((PHASE / "local_model_runtime.json").read_text("utf-8"))
    start = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(PHASE / "local_model_service.ps1"), "start"]
    # Windows PowerShell 5.1 needs its own built-in module paths, including Get-FileHash.
    # A Python process launched from PowerShell 7 otherwise passes incompatible modules on.
    service_env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    subprocess.run(start, timeout=110, check=True, stdout=subprocess.DEVNULL, env=service_env)
    return {name: settings[name] for name in ("endpoint", "model", "context")}


def dsh_runtime():
    installed = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WinGet/Packages"
    candidates = sorted(installed.glob("OpenJS.NodeJS.LTS_*/node-v24.*/node.exe"))
    node = os.environ.get("RF_NODE") or next(iter(candidates), None) or shutil.which("node")
    if not node:
        raise RuntimeError("DSH requires Node 24.9+; set RF_NODE to its executable")
    dsh = Path(os.environ.get("RF_DSH_ROOT", "C:/dsh")).resolve(strict=True)
    return dict(node=node, dsh=dsh)


def runtime():
    return {**dsh_runtime(), **local_model_runtime()}


def ask(question, simulation_id, design_id):
    # The DSH CLI is a script package with sibling imports.
    sys.path.insert(0, str(PHASE))
    from dsh_local_session import run_session
    options = runtime()
    args = dict(simulation_id=simulation_id, design_id=design_id)
    prompt = ("工程师的问题：" + question + "\n"
              "This is an evaluation of a registered four-port RF coupler. Its target-band constraints "
              "are evaluated from its S parameters. The host has resolved the case IDs. "
              "Call rf_evaluate_sparameters exactly once with the following arguments: " + json.dumps(args)
              + ". Reply with only the verdict (PASS or FAIL) from the result.")
    output = ROOT / "runs/rf_sessions" / uuid4().hex
    stream, native, artifact = run_session(**options, task=prompt, files={}, output=output,
        profiles=[PHASE / "local_read.patch.yml", PHASE / "rf_tool/local-rf.patch.yml",
                  Path(__file__).with_name("evaluate-only.patch.yml")],
        environment={"RF_DSH_ROOT": str(options["dsh"]), "RF_BACKEND_PYTHON": sys.executable})
    ref = {"session": artifact.relative_to(ROOT).as_posix(), "session_id": native[0]["id"]}
    calls = [e["data"] for e in native if e["type"] == "tool/call"]
    if len(calls) != 1 or calls[0]["name"] != "rf_evaluate_sparameters" or json.loads(calls[0]["arguments"]) != args:
        return dict(status="ERROR", error_code="EXPECTED_TOOL_CALL_MISSING", **ref)
    for e in native:
        if e["type"] != "tool/result" or e["data"]["message"]["toolCallId"] != calls[0]["callId"]:
            continue
        if e["data"]["message"]["isError"]:
            return dict(status="ERROR", error_code="TOOL_REFUSED", detail=e["data"]["message"]["content"], **ref)
        response = e["data"]["meta"]
        if stream[-1].get("reason", {}).get("kind") == "completed" and response.get("status") == "OK":
            return {**response, **ref}
    return dict(status="ERROR", error_code="NO_VERIFIED_RESULT", **ref)
