"""Replay a controlled coupler swap from native boards, reporting only sampled endpoint observables."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_coupler_topology import topology_plan, verify_geometry
from .dual_hybrid_point_audit import direct_matrix
from tools.hfss.hfss_evidence import require_convergence


def endpoint_common_limit(angles_by_level, ceiling=450., sign=1):
    """Largest endpoint-compatible overlap for ordered trajectories within an explicit span ceiling."""
    if sign not in (-1,1) or not np.isfinite(ceiling) or not 0<ceiling<720:
        raise ValueError("Expected a declared direction and a sub-two-turn span ceiling")
    phases=np.asarray(angles_by_level,dtype=float)*sign
    if phases.shape!=(2,2) or not np.isfinite(phases).all():raise ValueError("Expected both endpoint phases on both rows")
    starts=phases[:,0];spans=np.mod(phases[:,1]-starts,360)
    spans+=360*np.floor((ceiling-spans)/360)
    if (spans<0).any():return 0.
    ends=starts+spans
    return float(max(0,max(min(ends[0],ends[1]+360*n)-max(starts[0],starts[1]+360*n) for n in range(-2,3))))


def assess(case,reference):
    plan=topology_plan(reference)["proposal"];d=case["details"]
    receipt=json.loads(path_for(d["physical_topology"]).read_bytes())
    if receipt["proposal"]!=plan or receipt["case_id"]!=reference["id"]:raise ValueError("Changed M3 release")
    mhz=plan["direct_mhz"];mat={};evidence=[];levels=("lower","upper");codes=(0,127)
    ref={(r["level"],r["code"]):r for r in reference["details"]["native_runs"]}
    for key,r in ref.items():
        mat["original",*key]=direct_matrix(path_for(r["export"]),mhz)
        evidence.append(dict(variant="original",**{k:r[k] for k in ("level","code","project","export")}))
    for r in d["native_runs"]:
        variant,lv,c=r["variant"],r["level"],r["code"];id0=variant,lv,c
        if variant not in plan["variants"] or id0 in mat:raise ValueError("Unmatched geometries")
        parent=ref[lv,c];state,=[v for v in plan["states"] if (lv,c)==(v["level"],v["code"])]
        cfg,g,rel,log=[json.loads(path_for(r[k]).read_bytes()) for k in ("configuration","readback","release","log")]
        if (log["errors"] or not g["pass"] or g["control_pair"]!=[state["a_v"],state["b_v"]] or not rel["decision"].get("token")
                or cfg["center_width_mm"]!=plan["center_width_mm"] or cfg["variant"]!=variant or g["direct_mhz"]!=mhz
                or g["physical_la1_nh"]!=plan["l1_nh"] or g["physical_la2_nh"]!=.82 or len(g["exterior_faces"])!=6
                or g["presolve_sha256"]!=case["file_sha256"][r["presolve"]] or log["final_sha256"]!=case["file_sha256"][r["project"]]
                or not rel["released_at"]<=g["checked_at"]<=log["solve_start"]<=log["solve_end"]):raise ValueError("Native geometry or provenance disagrees")
        audit=verify_geometry(path_for(parent["presolve"]).read_bytes().decode("latin1"),path_for(r["presolve"]).read_bytes().decode("latin1"),variant,plan["center_width_mm"])
        if audit!=g["topology"]:raise ValueError("Native geometry audit does not replay")
        require_convergence(path_for(r["convergence"]),require_current=True)
        mat[id0]=direct_matrix(path_for(r["export"]),mhz)
        evidence.append({k:r[k] for k in ("variant","level","code","project","export","readback","convergence")})
    rows=[]
    for j,f in enumerate(mhz):
        row=dict(mhz=f)
        for v in ("original",*plan["variants"]):
            rr={}
            for lv in levels:
                m=np.array([mat[v,lv,c][j] for c in codes]);z=m[:,1,0]
                power=abs(z)**2;reflected=abs(m[:,0,0])**2
                rr[lv]=dict(power=power.tolist(),reflected=reflected.tolist(),residual=(1-power-reflected).tolist(),
                        principal_deg=float(np.angle(z[1]*z[0].conjugate(),deg=True)) if np.min(power)>1e-16 else None,
                        absolute_deg=np.angle(z,deg=True).tolist())
            rr["endpoint_gap"]=min(rr["upper"]["power"])-max(rr["lower"]["power"])
            rr["ordered_endpoint_upper_bound_deg"]=endpoint_common_limit([rr[lv]["absolute_deg"] for lv in levels]) if all(rr[lv]["principal_deg"] is not None for lv in levels) else None
            row[v]=rr
        rows.append(row)
    approx=json.loads(path_for(d["endpoint_predictions"]).read_bytes())
    if approx["codes"]!=list(codes) or approx["mhz"]!=mhz:raise ValueError("Different ADS endpoint axes")
    differences={}
    predicted=approx["topologies"]
    for lv in levels:
        p0,p1=[np.array(predicted[v][lv]["power"]) for v in plan["variants"]]
        m0,m1=[np.array([r[v][lv]["power"] for r in rows]).T for v in plan["variants"]]
        changes=(m1-m0)-(p1-p0)
        ii,jj=np.unravel_index(np.argmax(abs(changes)),changes.shape)
        differences[lv]=dict(maximum_absolute_power_residual=float(np.maximum(abs(m0-p0),abs(m1-p1)).max()),
                worst_change_error=float(changes[ii,jj]),at_code=codes[ii],at_mhz=mhz[jj],
                sign_agreements=int(np.count_nonzero(np.sign(m1-m0)==np.sign(p1-p0))),comparisons=int(changes.size))
    return dict(case_id=case["id"],model_check=dict(notice=approx["notice"],power_residuals=differences),
        observed=dict(rows=rows,codes=list(codes),all_codes_verified=False,common_380_verified=False,
        endpoint_bound_assumptions=dict(direction="increasing with A code",maximum_individual_span_deg=450,only_endpoints=True),
        conservative_endpoint_gap={v:min(r[v]["endpoint_gap"] for r in rows) for v in ["original",*plan["variants"]]}),evidence=evidence)
