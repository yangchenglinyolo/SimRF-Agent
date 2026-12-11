"""Pack the local DSH bundle without copying RF projects, models, or user configuration."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).resolve().parent
PACKAGE_NAME = "@rfdesignbench/dsh-rf-tools"
FILES = ("package.json", "cordis.patch.yml", "workbench.mjs", "workbench.client.js", "README.md",
         "locale/en.json", "locale/zh.json", "tools.local.mjs")


def pack(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pnpm = shutil.which("pnpm.cmd") or shutil.which("pnpm")
    if not pnpm:
        raise RuntimeError("pnpm is required to pack a DSH bundle")
    with TemporaryDirectory(prefix="rf-dsh-package-") as directory:
        staging = Path(directory)
        for name in FILES[:-1]:
            destination = staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, destination)
        # Keep the real RF backend in this project. Only its local import goes into this machine's bundle.
        entry = json.dumps((SOURCE / "rf-agent.mjs").as_uri())
        (staging / "tools.local.mjs").write_text(f"export * from {entry};\n", encoding="utf-8")
        manifest = json.loads((staging / "package.json").read_bytes())
        if manifest.get("scripts") or manifest.get("name") != PACKAGE_NAME:
            raise ValueError("Expected the local RF bundle without package scripts")
        subprocess.run([pnpm, "pack", "--pack-destination", str(staging)], cwd=staging,
                       env={**os.environ, "npm_config_ignore_scripts": "true"}, check=True, timeout=60)
        paths = list(staging.glob("*.tgz"))
        if len(paths) != 1:
            raise RuntimeError("Expected one packed DSH bundle")
        with tarfile.open(paths[0], "r:gz") as content:
            expected = {f"package/{name}" for name in FILES}
            actual = {member.name for member in content.getmembers() if member.isfile()}
            if actual != expected:
                raise RuntimeError("Packed DSH bundle does not match the local file allowlist")
        archive = output / f"rfdesignbench-dsh-rf-tools-{manifest['version']}.tgz"
        shutil.copyfile(paths[0], archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE.parents[2] / "runs/rf_desktop_bundle")
    args = parser.parse_args()
    print(pack(args.output))


if __name__ == "__main__":
    main()
