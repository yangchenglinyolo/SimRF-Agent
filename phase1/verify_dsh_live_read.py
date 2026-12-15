"""Verify a live local model calls the native DSH read tool for a random nonce."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import subprocess

from dsh_local_session import COMMIT, run_session


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--node", default="node")
    args.add_argument("--dsh", default="C:/dsh")
    args.add_argument("--endpoint", required=True)
    args.add_argument("--model", required=True)
    args.add_argument("--context", type=int, default=8192)
    args.add_argument("--output", type=Path, required=True)
    a = args.parse_args()
    filename, nonce = "challenge.txt", "RF-" + secrets.token_hex(12)
    task = ('Use the read tool to open challenge.txt. Reply with just the code '
            'that you find inside the file. You must read the file before answering.')
    patch = Path(__file__).with_name("local_read.patch.yml")
    stream, native, artifact = run_session(node=a.node, dsh=a.dsh, endpoint=a.endpoint,
        model=a.model, context=a.context, task=task, files={filename: nonce + "\n"},
        output=a.output, profiles=[patch])
    call = [r for r in stream if r["type"] == "tool_call"]
    if not call or any(r["tool"] != "read" or Path(r["input"]["file_path"]).name != filename for r in call):
        raise ValueError("Expected a read of the challenge file")
    first = call[0]
    result = next(r for r in stream if r["type"] == "tool_result" and r["callId"] == first["callId"])
    if result["status"] != "completed" or nonce not in result["result"] or nonce not in stream[-1]["text"]:
        raise ValueError("The tool and model final answer must both contain the unseen nonce")
    if stream[-1]["type"] != "final" or stream[-1]["reason"]["kind"] != "completed":
        raise ValueError("Turn did not complete")
    events = [e for e in native if e["type"] == "tool/call" and e["data"]["callId"] == first["callId"]]
    if (len(events) != 1 or events[0]["data"]["name"] != "read"
            or json.loads(events[0]["data"]["arguments"]) != first["input"]):
        raise ValueError("Recorded call or arguments do not match the CLI")
    nr = next(e["data"]["message"] for e in native if e["type"] == "tool/result"
              and e["data"]["message"]["toolCallId"] == first["callId"])
    if nr["isError"] or nonce not in str(nr["content"]):
        raise ValueError("Persisted tool message does not contain the file content")
    headers = [e["data"]["header"] for e in native if e["type"] == "request/header"]
    if not headers or (headers[0]["config"]["model"], headers[0]["config"]["provider"]) != (a.model, "rf-local"):
        raise ValueError("Persisted model selection does not match the intended provider")
    if {t["name"] for t in headers[0]["tools"]} != {"read"}:
        raise ValueError("Unexpected tools advertised in the read-only profile")
    first_read = next(i for i, e in enumerate(native) if e["type"] == "tool/call")
    if nonce in json.dumps(native[:first_read]) or nonce in task:
        raise ValueError("Nonce was exposed before the file read")
    evidence = dict(dsh_commit=COMMIT, node=subprocess.check_output([a.node, "--version"],text=True).strip(),
                    endpoint=a.endpoint, model=a.model, provider="rf-local", live_model_verified=True,
                    session_id=native[0]["id"], call_id=first["callId"], tool="read", arguments=first["input"],
                    nonce=nonce, final_text=stream[-1]["text"], native_session=artifact.name,
                    file_sha256=sha256((nonce + os.linesep).encode("utf-8")).hexdigest(),
                    session_sha256=sha256(artifact.read_bytes()).hexdigest(),
                    stream_sha256=sha256((a.output/"stream.jsonl").read_bytes()).hexdigest(),
                    profile_sha256=sha256(patch.read_bytes()).hexdigest())
    (a.output/"verification.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
