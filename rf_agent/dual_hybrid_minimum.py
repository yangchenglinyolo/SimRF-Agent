"""Resolve before/after full-sweep extrema at a shared frequency grid on existing independent meshes."""
import json
import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_input_match import external_metrics
from .dual_hybrid_point_audit import direct_matrix


def read(path):
    return json.loads(path_for(path).read_bytes())


def comparison_grid(mhz, original, trial, anchors):
    mhz=np.asarray(mhz)
    y=np.asarray([original,trial])
    if (mhz.ndim!=1 or len(mhz)<3 or not np.all(np.diff(mhz)>0) or not np.all(mhz==mhz.astype(int))
        or y.shape!=(2,len(mhz)) or not np.isfinite(y).all() or any(k not in mhz for k in anchors)):
        raise ValueError("Expected paired finite responses on one increasing MHz grid")
    sampled=set(anchors);valleys=[]
    for data in y:
        i=int(data.argmin())
        valleys.append(int(mhz[i]))
        sampled.update(int(v) for v in mhz[max(i-1,0):i+2])
    return sorted(sampled),valleys


def propose(case,reference):
    runs={r["level"]:r for r in case["details"]["native_runs"]}
    controls={r["level"]:r for r in reference["details"]["native_runs"] if r["mode"]=="original"}
    physical=read(case["details"]["loadfeed_result"])["proposal"]
    states=[];curves=[];evidence=[]
    for mode in ("original","trial"):
        s=[]
        for level in ("middle","high"):
            trial=runs[level];base=controls[level]
            if mode=="original":
                pairs=[base["full_project"],base["full_export"],base["project"],base["export"]];src=reference
            else:
                pairs=[trial["project"],trial["export"],trial["direct_project"],trial["direct_export"]];src=case
            if any(p not in src["file_sha256"] for p in pairs):raise ValueError("Unregistered full/discrete control")
            f,m=network(path_for(pairs[1]),2);mhz=np.rint(1000*f).astype(int).tolist()
            if len(mhz)!=201 or mhz!=list(range(3100,3901,4)):raise ValueError("Unexpected frequency grid")
            s.append(abs(m[:,1,0])**2)
            name=base["arm"] if mode=="original" else trial["arm"]
            states.append(dict(mode=mode,level=level,arm=name,project_sha256=src["file_sha256"][pairs[2]],export_sha256=src["file_sha256"][pairs[3]]))
            evidence.append(dict(mode=mode,level=level,project=pairs[0],export=pairs[1],direct_project=pairs[2],direct_export=pairs[3]))
        curves.append(s[1]-s[0])
    anchors=[physical["adapt_mhz"],3500]
    points,valleys=comparison_grid(mhz,*curves,anchors)
    return dict(case_id=case["id"],evidence=evidence,
        observed=dict(interpolated_minimum_mhz=valleys,interpolated_minimum=[float(min(c)) for c in curves],
                      sampled_sweep=[[float(c[mhz.index(k)]) for k in points] for c in curves]),
        proposal=dict(test="paired_margin_minima",mode_order=["original","trial"],minimum_mhz=valleys,mhz=points,anchors=anchors,
                      source_grid=physical["frequency_mhz"],states=states,adapt_mhz=physical["adapt_mhz"],
                      criterion="Check each predicted valley and its neighboring samples on both unchanged meshes. Report only the minimum over the common direct set; compare the signed change at identical frequencies."))


def assess(case,parent,reference,*,power_budget=False):
    conf=case["details"];pins=case["file_sha256"]
    rec=read(conf["loadfeed_minimum"])
    baseline=propose(parent,reference)
    if rec["proposal"]!=baseline["proposal"] or rec["case_id"]!=parent["id"]:raise ValueError("Mismatch with native minimum proposal")
    q=rec["proposal"];runs={(r["mode"],r["level"]):r for r in conf["native_runs"]}
    if len(runs)!=4 or len(conf["native_runs"])!=4:raise ValueError("Missing matched HFSS controls")
    powers={};evidence=[];channels={}
    for item in q["states"]:
        r=runs[item["mode"],item["level"]]
        rel,g,log=[read(r[k]) for k in ("release","readback","log")]
        if (r["arm"]!=item["arm"] or pins[conf["loadfeed_minimum"]] not in rel["inputs"].values() or not rel["decision"].get("token")
            or rel["decision"]["selected_action"]!="audit_both_minima" or rel["parent_sha256"]!=item["project_sha256"]
            or item["export_sha256"]!=pins[r["parent_export"]] or rel["mesh_sha256"]!=pins[r["mesh"]]
            or not g["passed"] or log["errors"] or g["mhz"]!=q["mhz"] or g["mesh"]!=log["mesh"] or log["mesh"]!=rel["mesh_sha256"]
            or not rel["released_at"]<=g["checked_at"]<=log["solve_start"]<=log["solve_end"]
            or g["presolve_sha256"]!=pins[r["presolve"]] or log["final_sha256"]!=pins[r["project"]]):
            raise ValueError("Reusing the independent mesh or model did not verify")
        require_convergence(path_for(r["convergence"]),target=.01,require_current=True)
        prof=path_for(r["profile"]).read_text(errors="replace")
        if not all(x in prof for x in ("Discrete HFSS Frequency Sweep","Normal Completion")):raise ValueError("Missing native frequency solve")
        original=direct_matrix(path_for(r["parent_export"]),q["source_grid"])
        for key in ("before","after"):
            np.testing.assert_allclose(direct_matrix(path_for(r[key]),q["source_grid"]),original,rtol=0,atol=1e-12)
        m=direct_matrix(path_for(r["export"]),q["mhz"])
        for f in q["anchors"]:
            np.testing.assert_allclose(m[q["mhz"].index(f)],original[q["source_grid"].index(f)],rtol=0,atol=1e-6)
        powers[item["mode"],item["level"]]=abs(m[:,1,0])**2
        if power_budget:
            parameters=external_metrics(np.asarray(q["mhz"])/1000,m,range(len(m)))
            channels[item["mode"],item["level"]]=parameters["references"]
        evidence.append({k:r[k] for k in ("arm","mode","level","project","export","parent_export","release","readback","convergence","mesh")})
    a,b=[powers[k,"high"]-powers[k,"middle"] for k in q["mode_order"]]
    x,y=np.array(baseline["observed"]["sampled_sweep"])
    rows=[dict(mhz=f,original=float(a[i]),trial=float(b[i]),sweep_original=float(x[i]),sweep_trial=float(y[i]),
               resolution=resolved_change(float(y[i]-x[i]),float(b[i]-a[i]))) for i,f in enumerate(q["mhz"])]
    if power_budget:
        for i,row in enumerate(rows):
            row["channels"]={}
            for mode in q["mode_order"]:
                middle,high=[channels[mode,level][i] for level in ("middle","high")]
                residuals=[1-p["output"]-p["reflected"] for p in (middle,high)]
                if min(residuals)<-1e-6:raise ValueError("Negative unaccounted port power")
                reflection=middle["reflected"]-high["reflected"]
                residual=residuals[0]-residuals[1]
                if abs(reflection+residual-row[mode])>1e-12:raise ValueError("External power closure failed")
                row["channels"][mode]=dict(middle=middle,high=high,reflection_contribution=reflection,
                                           residual_contribution=residual,middle_residual=residuals[0],high_residual=residuals[1])
    return dict(case_id=case["id"],evidence=evidence,observed=dict(rows=rows,
        direct_minimum_mhz=[q["mhz"][int(c.argmin())] for c in (a,b)],direct_minimum=[float(c.min()) for c in (a,b)],
        interpolated_minimum_mhz=q["minimum_mhz"],interpolated_minimum=baseline["observed"]["interpolated_minimum"],selection=q["mhz"]))
