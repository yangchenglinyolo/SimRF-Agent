"""Build a microstrip recipe in a new owned AEDT process; never starts a solve."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from emdesignarena.geometry import Recipe, Stackup, compile_geometry
from emdesignarena.backend.hfss3d_builder import build_microstrip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe",type=Path)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--version",default="2026.1")
    args=p.parse_args()
    raw=json.loads(args.recipe.read_text(encoding="utf-8"))
    raw["stackup"]=Stackup(**raw["stackup"])
    recipe=Recipe(**raw)
    if not compile_geometry(recipe).get("static_gates_passed"):
        raise ValueError("recipe failed static gates")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from ansys.aedt.core import Hfss
    app=None
    report={"maturity":"PREVIEW","native_validation":False,"simulation_allowed":False}
    try:
        app=Hfss(project=str((args.output_dir/"PGGS.aedt").resolve()),design="PGGS_Microstrip",
                 solution_type="Modal",version=args.version,non_graphical=True,new_desktop=True)
        report=build_microstrip(app,recipe)
        if not app.save_project():
            raise RuntimeError("project save failed")
        report["project"]=str((args.output_dir/"PGGS.aedt").resolve())
    except Exception as exc:
        report.update(error=str(exc),native_validation=False,simulation_allowed=False,maturity="PREVIEW")
        raise
    finally:
        report["recipe"]=asdict(recipe)
        report["aedt_version_requested"]=args.version
        (args.output_dir/"evidence.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        if app is not None:
            app.release_desktop(close_projects=True,close_desktop=True)


if __name__=="__main__":
    main()
