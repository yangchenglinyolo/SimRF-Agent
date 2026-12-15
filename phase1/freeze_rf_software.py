"""Capture the project-owned agent and evaluator code used for a local delivery."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def freeze(output):
    patterns = ("RF-Agent.cmd", "rf_agent/*.py", "rf_agent/*.mjs", "rf_agent/*.yml",
                "phase0/scripts/*.py", "phase0/schemas/*.json", "phase0/evaluation_protocol.json",
                "phase0/requirements.txt", "phase1/*.py", "phase1/*.ps1", "phase1/*.yml",
                "phase1/local_model_runtime.json", "phase1/dsh_commit.json", "phase1/dsh_environment.json",
                "phase1/rf_tool/*.py", "phase1/rf_tool/*.mjs", "phase1/rf_tool/*.yml",
                "tools/hfss/hfss_common.py", "benchmarks/pvda/*", "benchmarks/pvda_pso_protocol.json",
                "benchmarks/cmaes_protocol.json","phase0/tests/*.py","tests/test_rf*.py","tests/test_six_arm_verifier.py",
                "hub/rag/rag.py","hub/rag/corpus.py","hub/rag/rag.ps1","hub/rag/test_rag.py")
    files = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    output.mkdir(parents=True,exist_ok=True)
    archive = output / "implementation.zip"
    hashes = {}
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for path in files:
            data=path.read_bytes()
            name=path.relative_to(ROOT).as_posix()
            info=ZipInfo(name,(1980,1,1,0,0,0))
            z.writestr(info,data,compress_type=ZIP_DEFLATED)
            hashes[name]=hashlib.sha256(data).hexdigest()
    pinned=json.loads((ROOT/"phase1/dsh_commit.json").read_text("utf-8"))
    upstream=ROOT/"phase1/dsh"
    pinned["lockfile_sha256"]=hashlib.sha256((upstream/"pnpm-lock.yaml").read_bytes()).hexdigest()
    pinned["package_manager"]=json.loads((upstream/"package.json").read_text("utf-8"))["packageManager"]
    model=json.loads((ROOT/"phase1/local_model_runtime.json").read_text("utf-8"))
    from importlib.metadata import version
    import platform
    manifest=dict(purpose="Final project-owned code snapshot; original per-run source hashes remain in solver evidence.",
                  archive=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  dsh=pinned,model=dict(name=model["model_name"],sha256=model["model_sha256"],revision=model["model_revision"]),
                  runtime=dict(python=platform.python_version(),pyaedt=version("pyaedt"),jsonschema=version("jsonschema"),
                               numpy=version("numpy"),cmaes=version("cmaes")),files=hashes)
    manifest["external_knowledge_artifacts"]={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        for name in ("hub/rag/rf_knowledge.sqlite3","hub/rag/sources.lock.json","hub/rag/cards.json")}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n","utf-8")
    with ZipFile(archive) as stored:
        assert stored.testzip() is None and set(stored.namelist())==set(hashes)
        assert all(hashlib.sha256(stored.read(f)).hexdigest()==v for f,v in hashes.items())
    return manifest["sha256"]


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="Destination for implementation.zip and manifest.json")
    print(freeze(parser.parse_args().output))
