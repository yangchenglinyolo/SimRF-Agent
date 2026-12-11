"""Start stock DSH Desktop or DeepSeek Harness Web for RFDesignBench."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from rf_agent.session import PHASE, ROOT, dsh_runtime
from rf_agent.tool_policy import ID
from .desktop import find_desktop, start_desktop


def _verify_dsh_commit(dsh: Path, expected: str) -> bool:
    git_bin = shutil.which("git")
    if git_bin:
        git = [git_bin, "-c", "safe.directory=" + dsh.as_posix(), "-C", str(dsh)]
        return (
            subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == expected
            and subprocess.call([*git, "diff", "--quiet", "HEAD", "--"]) == 0
        )
    head_file = dsh / ".git" / "HEAD"
    if not head_file.is_file():
        return False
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
    return head == expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", action="store_true", help="Use stock DSH Web instead of DSH Desktop")
    parser.add_argument("--port", type=int, help="Port for DSH Web (default: an available local port)")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--write-scope", help="Use stock DSH Web with a named RF job budget shared by retries")
    parser.add_argument("--solve-budget", type=int)
    parser.add_argument("--use-desktop-credentials", action="store_true",
                        help="Mount DSH Desktop home + credentials for configured DSH models")
    args = parser.parse_args(argv)
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("port must be 0–65535")
    if (args.write_scope is None) != (args.solve_budget is None) or (
        args.write_scope is not None and (not re.fullmatch(ID, args.write_scope)
                                          or not 0 <= args.solve_budget <= 999_999_999)
    ):
        parser.error("submission requires an ASCII --write-scope and --solve-budget between 0 and 999999999")

    # Port and browser flags select the stock Web carrier. Desktop owns its own loopback port.
    use_web = args.web or args.port is not None or args.no_open or args.write_scope is not None or args.use_desktop_credentials
    desktop = None if use_web else find_desktop()
    env = os.environ.copy()
    for key in ("RF_TOOL_WRITE_SCOPE", "RF_TOOL_SOLVE_BUDGET", "RF_TOOL_ARCHIVE_SCOPE", "RF_TOOL_ARCHIVE_SHA256"):
        env.pop(key, None)
    env.update(DSH_TELEMETRY_DISABLED="1", RF_BACKEND_PYTHON=sys.executable)
    if args.write_scope:
        env.update(RF_TOOL_WRITE_SCOPE=args.write_scope, RF_TOOL_SOLVE_BUDGET=str(args.solve_budget))
    if desktop:
        return start_desktop(desktop, env)

    options = dsh_runtime()
    dsh = options["dsh"]
    expected = json.loads((PHASE / "dsh_commit.json").read_bytes())["commit"]
    if not _verify_dsh_commit(dsh, expected):
        parser.error("the pinned DSH checkout is missing or has tracked changes")
    folder = Path(__file__).resolve().parent
    extra_overlays = []
    if args.use_desktop_credentials:
        desktop_home = Path(os.environ["APPDATA"]) / "dsh-desktop" / "harness"
        env.update(DSH_HOME=str(desktop_home),
                   DSH_PERMISSION_MODE="workspace-write" if args.write_scope else "read-only",
                   DSH_TELEMETRY_DISABLED="1", TSX_TSCONFIG_PATH=str(dsh / "tsconfig.json"),
                   RF_DSH_WRITE_ROOTS="[]")
        cordis = desktop_home / "profiles" / "desktop" / "cordis.patch.yml"
        if cordis.is_file():
            extra_overlays.append(cordis)
        extra_overlays.append(folder / "rf-headless-credentials.patch.yml")
    else:
        profile_home = ROOT / "runs" / "rf_dsh_web"
        env.update(DSH_HOME=str(profile_home / "home"), DSH_AGENTS_HOME=str(profile_home / "agents"),
                   DSH_PERMISSION_MODE="workspace-write" if args.write_scope else "read-only",
                   DSH_TELEMETRY_DISABLED="1", TSX_TSCONFIG_PATH=str(dsh / "tsconfig.json"),
                   RF_DSH_WRITE_ROOTS="[]")
    if args.write_scope:
        solver_root = env.get("RF_SOLVER_WORK_DIR", "C:/hfss_work/rfa")
        env["RF_DSH_WRITE_ROOTS"] = json.dumps(
            [str(ROOT / "runs" / subdir) for subdir in ("rf_jobs", "rf_agent", "rf_model_audits")]
            + [str(ROOT / "hub" / "rag"), solver_root]
        )
    cmd = [str(options["node"]), "--import", (dsh / "node_modules/tsx/dist/esm/index.mjs").as_uri(),
           str(dsh / "apps/cli/src/bin.ts"), "web"]
    for overlay in (*extra_overlays, folder / "rf-agent.patch.yml", folder / "rf-interaction.patch.yml", folder / "rf-web.patch.yml"):
        cmd.extend(["--patch", str(overlay)])
    cmd.extend(["--host", "127.0.0.1", "--port", str(0 if args.port is None else args.port)])
    if args.no_open:
        cmd.append("--no-open")
    try:
        return subprocess.call(cmd, cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
