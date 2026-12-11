"""Inspect two-section A-side bridge geometry, fixed ports and paired native endpoint evidence."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_loadfeed import sheet_rectangles
from .dual_hybrid_stage_power import read_lines
from .dual_hybrid_point_audit import direct_matrix
from tools.hfss.hfss_evidence import require_convergence


def verify_geometry(before, after, variant, center_width=1.4):
    if variant not in ("wide_control", "two_section"):raise ValueError("Unknown A-side geometry")
    old,ports=native_board(before);new,ports2=native_board(after)
    trial=variant=="two_section"
    if ports!=ports2:raise ValueError("An external reference plane changed")
    expected={k:dict(v) for k,v in old.items()}
    for name in ("Ground","Air","Substrate"):
        expected[name]["XPosition"]-=12.5;expected[name]["XSize"]+=12.5
    if trial:
        for name in ("AT","AB"):
            box=expected[name];yc=box["YPosition"]+box["YSize"]/2
            box.update(XPosition=box["XPosition"]-12.5,XSize=box["XSize"]+12.5,YPosition=yc-1.35,YSize=2.7)
        for name in ("AInner","AOuter"):
            box=expected[name];xc=box["XPosition"]+box["XSize"]/2-(12.5 if name=="AOuter" else 0)
            box.update(XPosition=xc-.2,XSize=.4)
        expected["AMiddle"]=dict(expected["AInner"],XPosition=-center_width/2,XSize=center_width)
        for name in ("PadA0","PadA1","ViaA0","ViaA1","LoadFeedAT","LoadFeedAB"):
            expected[name]["XPosition"]-=12.5
    if new.keys()!=expected.keys():raise ValueError("Primitive inventory differs")
    for k,v in expected.items():
        if new[k].keys()!=v.keys() or any(abs(p-new[k][n])>1e-7 for n,p in v.items()):raise ValueError("Unexpected geometry: "+k)
    a,b=sheet_rectangles(before),sheet_rectangles(after)
    if len(a)!=10 or a.keys()!=b.keys():raise ValueError("Port or component sheets differ")
    for key,(axis,coords) in a.items():
        shift=-12.5 if trial and key.startswith("LoadA") else 0
        wanted=np.array(coords);wanted[0]+=shift
        if axis!=b[key][0] or not np.allclose(wanted,b[key][1],atol=1e-7,rtol=0):raise ValueError(key+" extent")
        if key.startswith("Load"):
            spec=("BoundType='Lumped RLC'",)
            line=np.array(read_lines(before,key,spec));line[[0,3]]+=shift
            if not np.allclose(line,read_lines(after,key,spec),atol=1e-7,rtol=0):raise ValueError(key+" current line")
    return dict(variant=variant,verified_primitives=len(new),fixed_external_ports=len(ports),
                load_and_port_sheets=len(a),board_xmin=new["Substrate"]["XPosition"],
                phase_rungs=3 if trial else 2,center_width_mm=center_width if trial else None)


def endpoints(case):
    d=case["details"];plan=json.loads(path_for(d["gap_endpoint_plan"]).read_bytes())["proposal"]
    codes=[0,127];levels=["lower","upper"];mhz=plan["direct_mhz"];sig={};evidence=[]
    for r in d["native_runs"]:
        level=r["level"];c=r["code"]; key=(level,c)
        item,=[v for v in plan["states"] if (v["level"],v["code"])==key]
        g,log,rel,cfg=[json.loads(path_for(r[k]).read_bytes()) for k in ("readback","log","release","configuration")]
        if (key in sig or not g["pass"] or log["errors"] or not rel["decision"].get("token")
            or g["control_pair"]!=[item["a_v"],item["b_v"]] or g["physical_la1_nh"]!=plan["l1_nh"] or g["physical_la2_nh"]!=.82 or cfg["code"]!=c
            or g["direct_mhz"]!=mhz or case["file_sha256"][r["presolve"]]!=g["presolve_sha256"] or case["file_sha256"][r["project"]]!=log["final_sha256"]
            or not rel["released_at"]<=g["checked_at"]<=log["solve_start"]<=log["solve_end"]):raise ValueError("Invalid fixed-bias endpoint")
        require_convergence(path_for(r["convergence"]),require_current=True)
        sig[key]=direct_matrix(path_for(r["export"]),mhz)[:,1,0]
        evidence.append({k:r[k] for k in ("project","export","code","level","readback","convergence")})
    rows=[]
    for j,f in enumerate(mhz):
        data={}
        for lv in levels:
            v=np.array([sig[lv,c][j] for c in codes]);p=abs(v)**2
            data[lv]=dict(power=p.tolist(),s21=[[float(z.real),float(z.imag)] for z in v],
                          endpoint_principal_deg=float(np.angle(v[1]*v[0].conjugate(),deg=True)) if min(p)>1e-16 else None)
        data["worst_endpoint_power_gap"]=min(data["upper"]["power"])-max(data["lower"]["power"])
        data["mhz"]=f;rows.append(data)
    return dict(observed=dict(rows=rows,codes=codes,verified_phase_coverage=False),case_id=case["id"],evidence=evidence)


def topology_plan(case):
    result=endpoints(case);d=case["details"];sc=json.loads(path_for(d["topology_ads"]).read_bytes())
    base,=[r for r in sc["rows"] if r["cell"]==sc["reference"]]
    for r in sc["rows"]:
        for h in ("ds_sha256","net_sha256"):
            if r[h] not in case["file_sha256"].values():raise ValueError("Topology circuit input changed")
    viable=[r for r in sc["rows"] if r["cell"]!=base["cell"] and r["passing"]==len(r["points"])==51 and r["min_gap"]>0]
    if not viable:raise ValueError("No nominal topology passes the fixed two-row screen")
    best=max(viable,key=lambda r:(r["min_gap"],r["min_common_deg"]))
    if not best["two_section_a"]:raise ValueError("The registered physical recipe is for an A-side two-section bridge")
    plan=json.loads(path_for(d["gap_endpoint_plan"]).read_bytes())["proposal"]
    result.update(prediction=dict(notice=sc["notice"],selection=best["cell"],compared=sc["families"]),
             proposal=dict(test="two_section_a_matched_footprint",center_width_mm=best["center_width_mm"],l1_nh=plan["l1_nh"],
                 states=plan["states"],direct_mhz=plan["direct_mhz"],variants=["wide_control","two_section"],
                 criterion="Compare common board outlines, identical physical B and fixed external planes at both A endpoints. Quantify power separation and relative endpoint angle before probing internal commands."))
    return result
