"""Current Wilkinson builder: canonical geometry, solid copper, two-pass convergence.

Model revision solid_copper_v3 requires fresh solver evidence. Historical sheet
models and their results are retained under audit/fixes_20261028/original/.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from tools.agent import design as geometry
from tools.agent import design_spec
from hfss_common import (SUBSTRATE, launch_hfss, ensure_substrate, create_substrate,
                         create_airbox, create_lumped_port, create_lumped_rlc_sheet,
                         configure_setup, solve_and_export, publish_artifacts, write_json,
                         collect_messages)

MODEL_REVISION = "solid_copper_v3"
DEFAULT_RUN_DIR = ROOT / "runs/hfss_baselines_v3/wilkinson_3p5"
DEFAULT_WORK_DIR = Path(os.environ.get("RFDESIGNBENCH_HFSS_WORK_ROOT", os.environ.get("RF_SOLVER_WORK_DIR", r"C:\hfss_work\rfa"))) / "wilkinson_3p5_v3"
PROJECT_STEM = "divider_3p5_baseline"
TOUCHSTONE_NAME = "divider_3p5_baseline.s3p"


def prepare(parameters=None):
    supplied = parameters or {}
    allowed = set(geometry.DEFAULT_PARAMS) | {"out_start_x_mm","res_x0_mm","res_x1_mm","design_id","revision","design_hash"}
    if set(supplied) - allowed:
        raise ValueError("unsupported builder parameters: " + str(sorted(set(supplied)-allowed)))
    params = geometry.merge_known(supplied)
    layout = geometry.derive_layout(params)
    for key in ("out_start_x_mm","res_x0_mm","res_x1_mm"):
        if key in supplied and abs(float(supplied[key])-layout[key])>1e-9:
            raise ValueError("derived parameter disagrees with canonical geometry: " + key)
    task = json.loads((ROOT / "benchmarks/tasks/divider_3p5_wilkinson.json").read_text(encoding="utf-8"))
    spec = design_spec.build_spec(params, revision=supplied.get("revision",1),task=task,
                                  design_id=supplied.get("design_id",design_spec.DESIGN_ID))
    if supplied.get("design_hash") and supplied["design_hash"] != spec["design_hash"]:
        raise ValueError("submitted DesignSpec hash differs from actual builder inputs")
    return layout, spec


def build(work_dir, final_dir, solve, quick=False, parameters=None, hpc_cores=8, hpc_tasks=1):
    work_dir, final_dir = Path(work_dir), Path(final_dir)
    layout,spec = prepare(parameters)
    # Every candidate receives an empty directory; never reuse old solver outputs.
    if work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError("work directory is not empty: " + str(work_dir))
    work_dir.mkdir(parents=True,exist_ok=True)
    board = layout["board"]
    cu,h = SUBSTRATE["copper_thickness_mm"],SUBSTRATE["height_mm"]
    payload = {"task_id":spec["task_id"],"model_revision":MODEL_REVISION,
               "actual_design_hash":spec["design_hash"],"design_spec":spec,
               "geometry":layout,"substrate":SUBSTRATE,
               "conductor":{"conductor_model":"solid_copper","copper_thickness_mm":cu},
               "solver":{"max_delta_s":.02,"minimum_converged_passes":2,"screening_only":bool(quick)}}
    app = launch_hfss("Wilkinson_3p5_v3")
    try:
        ensure_substrate(app)
        create_substrate(app,board["x0"],board["y0"],board["x1"],board["y1"])
        ground=app.modeler.create_box([board["x0"],board["y0"],-h-cu],
            [board["x1"]-board["x0"],board["y1"]-board["y0"],cu],name="Ground",material="copper")
        ground.solve_inside=False
        names=[]
        for trace in layout["traces"]:
            obj=app.modeler.create_box([trace["x0"],trace["y0"],0],
                [trace["x1"]-trace["x0"],trace["y1"]-trace["y0"],cu],name=trace["name"],material="copper")
            obj.solve_inside=False
            names.append(obj.name)
        trace_name=names[0]
        if not app.modeler.unite(names):
            raise RuntimeError("copper trace union failed")
        app.modeler[trace_name].material_name="copper"
        app.modeler[trace_name].solve_inside=False
        resistor=layout["resistor"]
        create_lumped_rlc_sheet(app,"IsolationResistor",resistor["x0"],resistor["x1"],
                               resistor["y0"],resistor["y1"],resistor["ohm"])
        for port in layout["ports"]:
            create_lumped_port(app,port["name"],port["x"],port["y"],port["width"],z_top=cu)
        margin=25.
        create_airbox(app,(board["x0"]-margin,board["y0"]-margin,-h-cu-margin,
            board["x1"]+margin,board["y1"]+margin,cu+margin),
            (board["x0"],board["y0"],board["x1"],board["y1"]),[trace_name,"Ground"])
        configure_setup(app,start_ghz=3.3 if quick else 2.5,stop_ghz=3.7 if quick else 4.5,
                        points=5 if quick else 401,max_passes=3 if quick else 12,
                        sweep_type="Discrete" if quick else "Interpolating")
        if not quick:
            app.create_linear_count_sweep(setup="Setup1",unit="GHz",
                start_frequency=3.325,stop_frequency=3.675,num_of_freq_points=51,
                name="Acceptance",save_fields=False,sweep_type="Discrete")
        messages, native_valid = app.validate_full_design(ports=3)
        build_evidence={"schema":"rf_build_validation.v1", "design_hash":spec["design_hash"],
                        "native_validation":bool(native_valid),"messages":messages,
                        "maturity":"BUILD_VERIFIED" if native_valid else "PREVIEW",
                        "model_revision":MODEL_REVISION,"solver_started":False}
        write_json(work_dir/"build_validation.json",build_evidence)
        final_dir.mkdir(parents=True,exist_ok=True)
        write_json(final_dir/"build_validation.json",build_evidence)
        if not native_valid:
            raise RuntimeError("HFSS geometry/ports failed validation")
        app.save_project(str(work_dir/f"{PROJECT_STEM}.aedt"))
        write_json(work_dir/"design_variables.json",payload)
        if solve:
            result=solve_and_export(app,work_dir,TOUCHSTONE_NAME,payload,PROJECT_STEM,
                                    hpc_cores=hpc_cores,hpc_tasks=hpc_tasks)
            if not quick:
                result["acceptance_solved"]=bool(app.analyze_setup("Acceptance",blocking=True,
                    cores=hpc_cores,tasks=hpc_tasks,use_auto_settings=False))
                if not result["acceptance_solved"]:
                    raise RuntimeError("discrete acceptance sweep failed")
                acceptance=work_dir/"divider_3p5_baseline_acceptance.s3p"
                app.export_touchstone(setup="Setup1",sweep="Acceptance",output_file=str(acceptance),
                                      renormalization=True,impedance=50)
                from hfss_common import sha256_file
                result["acceptance_touchstone_sha256"]=sha256_file(acceptance)
                app.save_project(str(work_dir/f"{PROJECT_STEM}.aedt"))
                result["project_sha256"]=sha256_file(work_dir/f"{PROJECT_STEM}.aedt")
                write_json(work_dir/"run_summary.json",result)
        else:
            (work_dir/"solver_log.txt").write_text("\n".join(collect_messages(app)),encoding="utf-8")
            result={"built":True,"solved":False,"model_revision":MODEL_REVISION}
    finally:
        app.release_desktop(close_projects=True,close_desktop=True)
    # AEDT may flush result/cache files while closing. Archive only after the
    # task-owned desktop is released so the delivered native tree is complete.
    result["published_to"]=publish_artifacts(work_dir,final_dir,PROJECT_STEM,TOUCHSTONE_NAME,
        extra_files=["divider_3p5_baseline_acceptance.s3p"] if not quick else None)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=DEFAULT_RUN_DIR)
    parser.add_argument("--work-dir",type=Path,default=DEFAULT_WORK_DIR)
    parser.add_argument("--parameters-json",type=Path)
    parser.add_argument("--no-solve",action="store_true")
    parser.add_argument("--hpc-cores",type=int,default=8,help="total cores, not cores per task")
    parser.add_argument("--hpc-tasks",type=int,default=1)
    parser.add_argument("--quick",action="store_true",help="screening only; cannot certify the full band")
    args=parser.parse_args()
    supplied=json.loads(args.parameters_json.read_text(encoding="utf-8")) if args.parameters_json else None
    if args.hpc_cores<1 or not 1<=args.hpc_tasks<=args.hpc_cores:
        parser.error("require cores >= tasks >= 1")
    print(json.dumps(build(args.work_dir,args.run_dir,not args.no_solve,args.quick,supplied,
                           args.hpc_cores,args.hpc_tasks),ensure_ascii=False,default=str,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
