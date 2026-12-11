"""Verify the measured part incorporated in a single intact-board sheet over the full and direct sweeps."""
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_fixed_shunt import equivalent
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_loadfeed_result import summarize
from .dual_hybrid_point_audit import direct_matrix
from .native_field_storage import require_full_field_points

def read(k):
    return json.loads(path_for(k).read_bytes())

def assess(case,parent):
    conf=case["details"];pins=case["file_sha256"];form=conf["fixed_shunt_result"];saved=read(form);q=saved["proposal"]
    if saved["case_id"]!=parent["id"] or q["test"]!="fixed_component_across_one_resistor" or q["source"] not in parent["file_sha256"]:
        raise ValueError("Measured load or prior physical selection changed")
    ffull=list(range(3100,3901,4));direct=q["direct_mhz"];levels=("low","middle","high")
    full=[];trial=[];new_spots={};old_spots={};evidence=[]
    rvals,lvals=equivalent(path_for(q["source"]),q["frequency_ghz"])
    for v,k in ((rvals,"effective_r_ohm"),(lvals,"effective_l_nh")):np.testing.assert_allclose(v,q[k],atol=1e-10,rtol=0)
    runs={r["level"]:r for r in conf["native_runs"]}
    if len(conf["native_runs"])!=3 or set(runs)!=set(levels):raise ValueError("The three fixed commands must be present")
    for lv,bias in zip(levels,(.5,4.2,6)):
        r=runs[lv];old=r["baseline"];cfg=read(old["config"]);prev=read(old["full_gate"]);og=read(old["discrete_gate"])
        g,s,rel=[read(r[k]) for k in ("readback","log","release")]
        if (r["arm"]!=q["states"][lv] or (cfg["code"],cfg["state_a"],cfg["state_b"],cfg["r_ohm"],cfg["lb_nh"],cfg["la2_nh"])!=(119,12,bias,50,1.2,.82)
            or not rel["decision"].get("token") or rel["decision"]["selected_action"]!="fit_fixed_shunt" or rel["plan"]!=q
            or {pins[form],parent["file_sha256"][q["source"]],pins[old["full_snapshot"]],pins[old["discrete_export"]]}-set(rel["inputs"].values())
            or not g["pass"] or g["changed"]!="LoadR"+("0" if q["location"]=="upper" else "1") or min(g["contact"])<=0 or not prev["pass"] or not og["pass"]
            or g["part"]!=q["part"] or sorted(g["ports"])!=["P1","P2"] or len(g["radiation_faces"])!=6 or g["full_points"]!=len(ffull) or g["direct_mhz"]!=direct
            or s["errors"] or not rel["released_at"]<=g["checked_at"]<=s["solve_start"]<=s["direct_end"]<=s["solve_end"]
            or s["final_sha256"]!=pins[r["project"]] or g["presolve_sha256"]!=pins[r["presolve"]] or prev["presolve_sha256"]!=pins[old["full_snapshot"]]):
            raise ValueError("Failed native release, disk readback or same-session timeline")
        for k,line in g["lines"].items():np.testing.assert_allclose(line,og["resolved_load_lines"][k]["world_mm"],atol=1e-7,rtol=0)
        if set(g["lines"])!=set(og["resolved_load_lines"]):raise ValueError("Missing RLC line")
        before,after=[native_board(path_for(k).read_bytes().decode("latin1")) for k in (old["full_snapshot"],r["presolve"])]
        require_full_field_points(path_for(r["presolve"]).read_bytes().decode("latin1"),"Spot",direct)
        if before!=after:raise ValueError("Copper or external ports changed")
        for k,expected in (("rp",rvals),("lp",lvals)):
            data=np.loadtxt(path_for(r[k]),skiprows=1)
            np.testing.assert_allclose(data,np.array([q["frequency_ghz"],expected]).T,rtol=1e-8,atol=1e-8)
        for curve,t in (("direct_conv",.01),("convergence",.02)):require_convergence(path_for(r[curve]),target=t,require_current=True)
        if ("Interpolating sweep converged and is passive" not in path_for(r["profile"]).read_text(errors="replace")
            or "Discrete HFSS Frequency Sweep" not in path_for(r["direct_prof"]).read_text(errors="replace")):raise ValueError("Missing native sweep evidence")
        full.append(direct_matrix(path_for(old["full_export"]),ffull));trial.append(direct_matrix(path_for(r["export"]),ffull))
        new_spots[lv]=direct_matrix(path_for(r["direct"]),direct)
        base=read(old["discrete_plan"])["frequency_mhz"]
        m=direct_matrix(path_for(old["discrete_export"]),base);ref=dict(zip(base,m))
        if lv!="low":
            added=read(old["minimum_plan"])["mhz"];mat=direct_matrix(path_for(old["minimum_export"]),added)
            for freq,v in zip(added,mat):
                if freq in ref:np.testing.assert_allclose(v,ref[freq],atol=1e-6,rtol=0)
                ref[freq]=v
        old_spots[lv]=ref
        evidence.append(dict(level=lv,project=r["project"],full_s2p=r["export"],direct_s2p=r["direct"],baseline=old))
    full=np.asarray(full);trial=np.asarray(trial);p0=abs(full[:,:,1,0])**2;p1=abs(trial[:,:,1,0])**2
    orig,new=[summarize(v,ffull) for v in (p0,p1)];comparisons=[]
    for i,mhz in enumerate(direct):
        a=[float(abs(old_spots[lv][mhz][1,0])**2) if mhz in old_spots[lv] else None for lv in levels]
        b=[float(abs(new_spots[lv][i,1,0])**2) for lv in levels]
        k=ffull.index(mhz);gain=b[2]-b[1]-(a[2]-a[1]);sweep=(p1[2,k]-p1[1,k])-(p0[2,k]-p0[1,k])
        comparisons.append(dict(mhz=mhz,original=a,trial=b,original_margin=a[2]-a[1],trial_margin=b[2]-b[1],resolution=resolved_change(float(sweep),gain)))
    sel=[r for r in comparisons if r["mhz"] in q["focus_mhz"]]
    retained=bool(all(r["resolution"]["direction"]=="improved" for r in sel) and new["band_margin"]>=orig["band_margin"] and new["low_error"]<=orig["low_error"] and new["center_middle_error"]<=orig["center_middle_error"] and new["high_floor"]>=orig["high_floor"])
    ph=np.angle(trial[:,100,1,0]*full[:,100,1,0].conj(),deg=True).tolist()
    return dict(case_id=case["id"],evidence=evidence,observed=dict(part=q["part"],location=q["location"],original=orig,trial=new,direct=comparisons,center_phase_delta_deg=ph,retained=retained))
