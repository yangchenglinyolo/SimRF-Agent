"""Compile the four-port branchline Geometry IR into a native HFSS project and a verified S4P."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

from phase0.scripts.compute_s4p_metrics import evaluate
from tools.hfss import hfss_common as hf

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs" / "rf_agent"
WORK = Path(os.environ.get("RF_SOLVER_WORK_DIR", "C:/hfss_work/rfa"))
TOPOLOGY = "single_section_microstrip_branchline"
PARAMETERS = {
    "series_width_mm": ("y_BLC_w_Series", 2.8),
    "shunt_width_mm": ("x_BLC_w_Shunt", 1.7),
    "arm_length_mm": ("x_BLC_l_Arm", 12.5),
    "feed_width_mm": ("y_BLC_w_Feed", 1.7),
    "feed_length_mm": ("x_BLC_l_Feed", 5.0),
}
ROLES = {"P1": "input", "P2": "through", "P3": "coupled", "P4": "isolated"}
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}\Z")


def baseline_ir() -> dict:
    return {"design_id": "RF_AGENT_BRANCHLINE", "revision": 1, "topology": TOPOLOGY, "units": "mm",
            "parameters": {name: default for name, (_, default) in PARAMETERS.items()}}


def validate_ir(ir: dict) -> None:
    if not isinstance(ir, dict) or set(ir) != set(baseline_ir()):
        raise ValueError("Unexpected Geometry IR fields")
    if not isinstance(ir["design_id"], str) or not SAFE_NAME.fullmatch(ir["design_id"]):
        raise ValueError("Invalid design ID")
    if type(ir["revision"]) is not int or ir["revision"] < 1:
        raise ValueError("Expected a positive integer revision")
    if ir["units"] != "mm" or ir["topology"] != TOPOLOGY:
        raise ValueError("Unsupported topology or units")
    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != PARAMETERS.keys():
        raise ValueError("The branchline template requires exactly five dimensions")
    for name, value in p.items():
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 45:
            raise ValueError(f"Invalid physical dimension: {name}")
        if Decimal(str(value)) % Decimal("0.1"):
            raise ValueError(f"{name} must lie on the 0.1 mm grid")
    if 2 * max(p["series_width_mm"], p["feed_width_mm"], p["shunt_width_mm"]) >= p["arm_length_mm"]:
        raise ValueError("Branchline conductors must leave distinct arms and separated outputs")
    if p["feed_length_mm"] <= p["shunt_width_mm"] / 2:
        raise ValueError("Feed end lies inside branch junction")


def _end_face(obj, x, y, z, area):
    for face in obj.faces:
        pos = face.center
        if pos and all(abs(float(a) - b) < 1e-4 for a,b in zip(pos,(x,y,z))) and abs(face.area-area)<1e-5:
            return int(face.id)
    raise ValueError(f"Expected copper end face missing for {obj.name} at {(x,y,z)}")


def _build_geometry(app, ir: dict, work: Path) -> dict:
    p = ir["parameters"]
    for name, (variable, _) in PARAMETERS.items():
        app[variable] = f"{p[name]:.1f}mm"
    h, t = hf.SUBSTRATE["height_mm"], hf.SUBSTRATE["copper_thickness_mm"]
    app["z_SUB_h_Core"] = f"{h}mm"
    app["z_BLC_h_Copper"] = f"{t}mm"
    w, s, l, f, d = (data[0] for data in PARAMETERS.values())
    z, thick = "z_SUB_h_Core", "z_BLC_h_Copper"
    left, right = f"-{d}", f"{l}+{d}"
    size = [f"{l}+2*{d}", f"{l}+24mm"]
    hf.ensure_substrate(app)
    m = app.modeler
    sub = m.create_box([left,"-12mm",f"-{z}"], [*size,z], name="Substrate", material="RO4350B")
    ground = m.create_box([left,"-12mm",f"-{z}-{thick}"], [*size,thick], name="Ground", material="copper")
    ground.solve_inside = False
    # Coordinates meet at the four arm centerlines. The union keeps native dimensions and design history.
    rectangles = [
        ("SignalCopper",0,f"-{w}/2",l,w), ("SeriesTop",0,f"{l}-{w}/2",l,w),
        ("ShuntLeft",f"-{s}/2",0,s,l), ("ShuntRight",f"{l}-{s}/2",0,s,l),
        ("FeedP1",left,f"-{f}/2",d,f), ("FeedP2",l,f"-{f}/2",d,f),
        ("FeedP3",l,f"{l}-{f}/2",d,f), ("FeedP4",left,f"{l}-{f}/2",d,f),
    ]
    strips = [m.create_box([x,y,0],[dx,dy,thick],name=name,material="copper").name
              for name,x,y,dx,dy in rectangles]
    if not m.unite(strips):
        raise RuntimeError("Unable to unite branchline signal metal")
    signal=m["SignalCopper"]
    signal.solve_inside=False
    length, feed, width = p["arm_length_mm"], p["feed_length_mm"], p["feed_width_mm"]
    ports=[("P1",left,0,-feed,0), ("P2",right,0,length+feed,0),
           ("P3",right,l,length+feed,length), ("P4",left,l,-feed,length)]
    port_info={}
    for name,xe,ye,x,y in ports:
        sheet=m.create_rectangle("YZ",[xe,f"{ye}-{f}/2",f"-{z}-{thick}"],[f,f"{z}+2*{thick}"],name=f"{name}_sheet")
        a,b=[x,y,-h],[x,y,0]
        boundary=app.lumped_port(sheet.name,integration_line=[a,b],impedance=50,name=name,renormalize=True)
        if not boundary or boundary.name != name: raise ValueError("Port definition failed: "+name)
        # AEDT 2026.1 rejects expression edits to lumped integration-line coordinates.
        # Each new IR revision rebuilds the terminal and its line at the new position.
        intline=boundary.props["Modes"]["Mode1"]["IntLine"]
        sig_face=_end_face(signal,x,y,t/2,width*t)
        gnd_face=_end_face(ground,x,length/2,-h-t/2,(length+24)*t)
        box=sheet.bounding_box
        expected=[x,y-width/2,-h-t,x,y+width/2,t]
        if any(abs(i-j)>1e-4 for i,j in zip(box,expected)):
            raise ValueError("Port sheet bounds differ from terminal plane: "+name)
        port_info[name]={"role":ROLES[name], "reference_ohm":50,"sheet":sheet.name,
                         "sheet_bounds_mm":list(box),"signal_face_id":sig_face,"ground_face_id":gnd_face,
                         "signal_overlap_mm2":width*t,"ground_overlap_mm2":width*t,
                         "integration_line_mm":[a,b],"native_integration_line":dict(intline)}
    # At least one quarter free-space wavelength clearance at the lower evaluation edge.
    outer=(-feed-25,-37,-26,length+feed+25,length+37,26)
    air=hf.create_airbox(app,outer,None)
    if not air or not any(b.name=="Radiation" for b in app.boundaries): raise RuntimeError("Missing radiation boundary")
    hf.configure_setup(app,start_ghz=3.1,stop_ghz=3.9,points=161,max_passes=20)
    valid=bool(app.validate_simple(log_file=str(work/"validation.log")))
    if not valid: raise ValueError("AEDT design validation failed; see validation.log")
    return {"aedt_validation":True,"port_roles":ROLES,"ports":port_info,"radiation":"Radiation",
            "airbox_extents_mm":list(outer),"units":"mm","copper_thickness_mm":t,"material":hf.SUBSTRATE,
            "solid_metals":[signal.name,ground.name],"substrate":sub.name,
            "integration_line_refresh":"Rebuild from the edited IR whenever a port moves.",
            "grid_mm":0.1,"adaptive":{"frequency_ghz":3.5,"max_delta_s":0.02,"minimum_converged_passes":2},
            "sweep":{"points":161,"start_ghz":3.1,"stop_ghz":3.9,"type":"Interpolating"}}


def _convergence(path: Path):
    raw=path.read_text(errors="replace")
    def field(name,cast):
        match=re.search(rf"^{name}\s*:\s*(\S+)",raw, re.M)
        if not match: raise ValueError("Missing convergence field: "+name)
        return cast(match.group(1))
    info = {"converged":field("Converged",str).lower()=="yes","passes":field("Completed",int),
            "delta_s":field("Current",float),"target":field("Target",float),
            "consecutive":field("Current Consecutive Passes",int),"required_consecutive":field("Target Consecutive Passes",int)}
    if not (info["converged"] and 0 <= info["delta_s"] <= info["target"] <= 0.02
            and info["target"] > 0
            and info["passes"] >= info["consecutive"] >= info["required_consecutive"] >= 2):
        raise RuntimeError("HFSS convergence criteria were not reached: "+str(info))
    return info


def build_and_solve(ir, run_id, *, archive_root=ARCHIVE, work_root=WORK):
    validate_ir(ir)
    is_res = os.path.isreserved(run_id) if hasattr(os.path, "isreserved") else Path(run_id).is_reserved()
    if not SAFE_NAME.fullmatch(run_id) or is_res:
        raise ValueError("Use a short ASCII run identifier")
    final=(Path(archive_root)/run_id).resolve()
    work=(Path(work_root)/run_id).resolve()
    if not str(work).isascii() or len(str(work))>90 or final==work:
        raise ValueError("Need distinct archive and short ASCII solve path with space for native result files")
    existing = final/"evidence.json"
    if existing.exists():
        ev=json.loads(existing.read_text(encoding="utf-8"))
        if (ev["geometry_ir"]==ir and ev["builder_sha256"]==hf.sha256_file(__file__) and
                all(hf.sha256_file(final/name)==ev[key] for name,key in
                    (("coupler.aedt","model_sha256"),("coupler.s4p","touchstone_sha256")))):
            return ev
        raise FileExistsError(f"Existing run differs from the requested inputs: {run_id}")
    if final.exists() or work.exists():
        raise FileExistsError(f"Reserved or unfinished run: {run_id}; choose a new run ID")
    work.mkdir(parents=True,exist_ok=False)
    hf.write_json(work/"geometry_ir.json",ir)
    from ansys.aedt.core import __version__ as pyaedt_version
    from .model_audit import require_live_preflight
    app=hf.launch_hfss("Branchline")
    try:
        preflight=_build_geometry(app,ir,work)
        require_live_preflight(app, ir, work, preflight)
        summary=hf.solve_and_export(app,work,"coupler.s4p",ir,"coupler",hpc_cores=4,hpc_tasks=1)
        if not all(summary.get(key) for key in ("solved","setup_solved_flag","sweep_solved")):
            raise RuntimeError("The adaptive setup or sweep did not solve")
        convergence=_convergence(work/"convergence.prop")
    finally:
        app.release_desktop(close_projects=True,close_desktop=True)
    if any(len(str(p))>=260 for p in work.rglob("*")):
        raise RuntimeError("Native result path exceeds 259 characters")
    metrics = evaluate(work/"coupler.s4p")
    names = re.findall(r"^!\s*Port\[(\d+)\]\s*=\s*(\S+)\s*$",(work/"coupler.s4p").read_text(),re.M)
    if names != [(str(i),f"P{i}") for i in range(1,5)] or metrics["frequency_points"]!=161:
        raise ValueError("Export does not match the scheduled sweep and port mapping")
    metrics["source_path"]=str(final/"coupler.s4p")
    metrics["model_path"]=str(final/"coupler.aedt")
    hf.write_json(work/"metrics.json",metrics)
    hf.publish_artifacts(work,final,"coupler","coupler.s4p",["validation.log","preflight.json","geometry_ir.json","metrics.json"])
    ev={"status":"SOLVED","run_id":run_id,"geometry_ir":ir,"work_dir":str(work),"archive_dir":str(final),
        "model_path":str(final/"coupler.aedt"),"touchstone_path":str(final/"coupler.s4p"),
        "model_sha256":hf.sha256_file(final/"coupler.aedt"),"touchstone_sha256":hf.sha256_file(final/"coupler.s4p"),
        "builder_sha256":hf.sha256_file(__file__),"hfss_common_sha256":hf.sha256_file(hf.__file__),
        "geometry_ir_sha256":hf.sha256_file(final/"geometry_ir.json"),
        "preflight":preflight,"convergence":convergence,"metrics_path":str(final/"metrics.json"),
        "solver":"HFSS 2026.1 DrivenModal","pyaedt_version":pyaedt_version,"python_version":sys.version,
        "completed_utc":datetime.now(timezone.utc).isoformat()}
    hf.write_json(existing,ev)
    return ev


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--ir",type=Path,help="Geometry IR JSON; defaults to the quantized seed")
    args=parser.parse_args()
    instance=json.loads(args.ir.read_text(encoding="utf-8")) if args.ir else baseline_ir()
    print(json.dumps(build_and_solve(instance,args.run_id),indent=2,allow_nan=False))
