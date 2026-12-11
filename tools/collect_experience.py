"""Collect small run conclusions, never raw datasets, credentials or solver trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def collect(root):
    root=Path(root)
    rows=[]
    paths=[]
    for parent,dirs,files in os.walk(root):
        dirs[:]=[d for d in dirs if d not in {"__pycache__",".git",".venv","llm_calls"} and not d.endswith((".aedtresults",".pyaedt"))]
        if "verdict.json" in files:
            paths.append(Path(parent)/"verdict.json")
    for path in sorted(paths):
        if path.stat().st_size>5_000_000:
            continue
        try:
            obj=json.loads(path.read_text(encoding="utf-8"))
        except (OSError,ValueError):
            continue
        dual=obj.get("dual_loop",{})
        rows.append({"source":str(path.relative_to(root)),"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            **{key:obj.get(key) for key in ("family","mode","status","reason","scope","evaluation_status","workflow_status","used_budget","elapsed_s","independent_acceptance_status")},
            "build_status":dual.get("build_status"),"solve_validity":dual.get("solve_validity"),
            "performance_status":dual.get("performance_status"),
            "acceptance_status":obj.get("acceptance_status",dual.get("acceptance_status","UNKNOWN")),
            "intervention_count":len(dual.get("interventions",[])),
            "note":"historical run conclusion; no raw evidence bundled, not independently recertified"})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    rows=collect(args.runs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump({"schema":"rfdb.experience.v1","runs":rows},stream,ensure_ascii=False,indent=2)
    print(f"Collected {len(rows)} conclusions; raw simulation data excluded")


if __name__=="__main__":
    main()
