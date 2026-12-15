"""Run the pinned, stock DSH headless CLI against one loopback model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

from verify_dsh_keyless import COMMIT


def _verify_dsh_commit(dsh: Path, expected: str) -> None:
    git_bin = shutil.which("git")
    if git_bin:
        git = [git_bin, "-c", "safe.directory=" + dsh.as_posix(), "-C", str(dsh)]
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if commit != expected or subprocess.call([*git, "diff", "--quiet", "HEAD", "--"]):
            raise ValueError("Unexpected DSH revision or tracked source changes")
        return
    head_file = dsh / ".git" / "HEAD"
    if not head_file.is_file():
        raise ValueError("Unexpected DSH revision or tracked source changes")
    head = head_file.read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref_rel = head[5:].strip()
        ref_file = dsh / ".git" / ref_rel
        if ref_file.is_file():
            head = ref_file.read_text(encoding="utf-8").strip()
        else:
            packed = dsh / ".git" / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.startswith("#") and line.endswith(" " + ref_rel):
                        head = line.split(" ", 1)[0].strip()
                        break
    if head != expected:
        raise ValueError("Unexpected DSH revision or tracked source changes")


def run_session(*, node, dsh, endpoint, model, context, task, files, output,
                profiles, environment=None, timeout=240, after_turn=None,
                permission_mode="read-only", writable_dirs=(), workspace=None):
    """Persist the CLI stream and native Session; launch from a private or configured workspace."""
    address = urlsplit(endpoint)
    if (address.scheme != "http" or address.hostname not in {"127.0.0.1", "::1"}
            or address.username or address.password or address.query or address.fragment):
        raise ValueError("The acceptance profile only allows a loopback model endpoint")
    output, dsh = Path(output).resolve(), Path(dsh).resolve()
    profiles = [Path(p).resolve(strict=True) for p in profiles]
    _verify_dsh_commit(dsh, COMMIT)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="rf-dsh-") as tmp:
        work = Path(workspace).resolve() if workspace is not None else (Path(tmp) / "workspace")
        work.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            if Path(name).name != name:
                raise ValueError("Fixture name must be a basename")
            if isinstance(content, bytes):
                (work / name).write_bytes(content)
            else:
                (work / name).write_text(content, encoding="utf-8")
        os_keys = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "TEMP",
                   "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMFILES",
                   "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH", "PSMODULEPATH",
                   "NUMBER_OF_PROCESSORS"}
        env = {k: v for k, v in os.environ.items() if k.upper() in os_keys}
        env.update(environment or {})
        env.update(DSH_HOME=str(Path(tmp) / "dsh-home"), DSH_AGENTS_HOME=str(Path(tmp) / "agents"),
                   DSH_PERMISSION_MODE=permission_mode, DSH_TELEMETRY_DISABLED="1",
                   TSX_TSCONFIG_PATH=str(dsh / "tsconfig.json"),
                   RF_LOCAL_ENDPOINT=endpoint, RF_LOCAL_MODEL=model,
                   RF_LOCAL_CONTEXT=str(context), RF_SESSION_DIR=str(Path(tmp) / "sessions"),
                   RF_LOOPBACK_PLACEHOLDER="local-inference")
        cmd = [str(node), "--import", (dsh / "node_modules/tsx/dist/esm/index.mjs").as_uri(),
               str(dsh / "apps/cli/src/bin.ts"), "headless"]
        for patch in profiles:
            cmd.extend(["--patch", str(patch)])
        cmd.extend(["--json", "--permission-mode", permission_mode, "--approval-policy", "never"])
        for folder in writable_dirs:
            cmd.extend(["--add-dir", str(Path(folder).resolve())])
        cmd.append(task)
        with (output / "stream.jsonl").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
            try:
                run = subprocess.run(cmd, cwd=work, env=env, stdout=stdout, stderr=stderr, timeout=timeout)
            finally:
                for artifact in (Path(tmp) / "sessions").rglob("*.jsonl"):
                    shutil.copyfile(artifact, output / artifact.name)
        if run.returncode:
            raise RuntimeError("DSH exited with status %d; inspect %s" % (run.returncode, output))
        if after_turn is not None:
            after_turn(work)
    stream = [json.loads(line) for line in (output / "stream.jsonl").read_bytes().splitlines() if line]
    first = next(row for row in stream if row["type"] == "session")
    logs = [p for p in output.glob("*.jsonl") if p.name != "stream.jsonl"]
    for p in logs:
        native = [json.loads(line) for line in p.read_bytes().splitlines() if line]
        if native[0].get("type") == "session" and native[0]["id"] == first["sessionId"]:
            return stream, native, p
    raise ValueError("Could not correlate the native Session and CLI stream")
