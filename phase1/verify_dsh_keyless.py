"""Run the upstream keyless tool-call fixture and retain its verified Session."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


COMMIT = "fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159"
MARKER = "CLI_TOOL_ROUND_TRIP"


def verify_events(events):
    calls = [e["data"] for e in events if e["type"] == "tool/call"]
    results = [e["data"]["message"] for e in events if e["type"] == "tool/result"]
    if len(calls) != 1 or len(results) != 1:
        raise ValueError("Expected exactly one tool call and result")
    call, result = calls[0], results[0]
    if (call["name"] != "pwsh" or result["toolCallId"] != call["callId"]
            or result["isError"] or MARKER not in str(result["content"])):
        raise ValueError("The PowerShell result does not match its call or expected marker")
    return call["callId"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsh", type=Path, default=Path("C:/dsh"))
    parser.add_argument("--node", default="node")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    dsh = args.dsh.resolve()
    git = ["git", "-c", "safe.directory=" + dsh.as_posix(), "-C", str(dsh)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT or subprocess.call([*git, "diff", "--quiet", "HEAD", "--"]):
        raise ValueError("The DSH tracked tree must match the pinned commit")
    driver = dsh / "packages/test-support/loader-smoke/tests/fixtures/headless-driver.ts"
    patch = dsh / "apps/cli/tests/profiles/headless/tests/fixtures/cli.patch.yml"
    version = subprocess.check_output([args.node, "--version"], text=True).strip()
    # The stock shell runs inside its own Windows sandbox. Use a disposable
    # short path and give the process only the OS environment it needs.
    with tempfile.TemporaryDirectory(prefix="dsh-keyless-") as name:
        cwd = Path(name)
        keep = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP",
                "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMDATA",
                "HOMEDRIVE", "HOMEPATH", "PSMODULEPATH", "NUMBER_OF_PROCESSORS"}
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env.update(DSH_HOME=str(cwd / ".dsh"), DSH_AGENTS_HOME=str(cwd / ".agents"),
                   DSH_TELEMETRY_DISABLED="1", TSX_TSCONFIG_PATH=str(dsh / "tsconfig.json"))
        cmd = [args.node, "--import", (dsh / "node_modules/tsx/dist/loader.mjs").as_uri(),
               str(driver), str(patch), "prove the tool path"]
        result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace")[-6000:])
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        stream = [row for row in rows if row["type"] == "session_event"]
        sessions = {row["sessionId"] for row in stream}
        if len(sessions) != 1 or rows[-1]["type"] != "result" or MARKER not in rows[-1]["output"]:
            raise ValueError("The stream does not contain a complete single-session turn")
        sid = sessions.pop()
        call_id = verify_events([row["event"] for row in stream])
        files = list((cwd / ".sessions").rglob("*.jsonl.zstd"))
        if len(files) != 1:
            raise ValueError("Expected one compressed native Session")
        unpack = """
import { readFileSync } from 'node:fs'
import { zstdDecompressSync } from 'node:zlib'
const { scanZstdFrames } = await import(process.argv[1])
const contents = readFileSync(process.argv[2])
const { frames, tornStart } = scanZstdFrames(contents)
if (tornStart !== undefined) throw new Error('Incomplete Session frame')
for (const { start, end } of frames) {
    process.stdout.write(zstdDecompressSync(contents.subarray(start, end)))
}
"""
        scanner = dsh / "packages/session/session-persistence-jsonl/src/zstd.ts"
        raw = subprocess.check_output([*cmd[:3], "--input-type=module", "-e", unpack,
                                       scanner.as_uri(), str(files[0])], env=env, cwd=cwd)
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if (records[0]["type"] != "session" or records[0]["id"] != sid
                or verify_events(records) != call_id):
            raise ValueError("Native Session disagrees with streamed events")
        headers = [e["data"]["header"] for e in records if e["type"] == "request/header"]
        if not headers or "cli-mock" not in json.dumps(headers[0]["config"]):
            raise ValueError("Missing persisted cli-mock model configuration")
        dest = args.output.resolve()
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "stream.jsonl").write_bytes(result.stdout)
        shutil.copyfile(files[0], dest / "session.jsonl.zstd")
        summary = {
            "dsh_commit": commit, "node": version, "fixture": str(patch.relative_to(dsh)),
            "provider": "cli-mock", "live_model_verified": False, "session_id": sid,
            "tool": "pwsh", "call_id": call_id, "verified_tool_result": MARKER,
            "session_sha256": hashlib.sha256(files[0].read_bytes()).hexdigest(),
            "stream_sha256": hashlib.sha256(result.stdout).hexdigest(),
        }
        (dest / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
