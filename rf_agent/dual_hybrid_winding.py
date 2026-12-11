"""Plan direct interior-code comparisons on the same frozen phase-first load table."""
import json
import numpy as np

from hub.rag.corpus import path_for
from .dual_hybrid_phase_priority import assess_endpoints
from .dual_hybrid_coverage import trajectory
from .dual_hybrid_three_levels import shared_phase_span
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_fixture import read_fixture
from .mxd_loads import fixture_response
from .dual_hybrid_loadfeed import verify_feed
from tools.hfss.hfss_evidence import require_convergence


def plan(case, screen):
    verified = assess_endpoints(case, screen)
    objective = json.loads(path_for(screen["details"]["phase_objective"]).read_bytes())
    window = objective["window"]
    codes = window["codes"]
    targets = objective["phase_priority"]
    if verified["observed"]["full_winding_observed"] or not (codes[0] == 0 and codes[-1] == 127):
        raise ValueError("Expected verified endpoints and a frozen reference codebook")
    arms = []
    for code_index, code in enumerate(codes[1:-1], start=1):
        for level in targets["levels"]:
            arm = window["levels"][level]["arms"][code_index]
            ev, = [r for r in objective["evidence"] if r["project"].split("/")[-1] == arm+".aedt"]
            arms.append(dict(level=level, code=code, arm=arm, project=ev["project"], export=ev["export"]))
    low, high = window["band_mhz"]
    return dict(case_id=case["id"], rows=arms, evidence=verified["evidence"],
                proposal=dict(test="phase_first_interior", states=arms, l1_nh=verified["observed"]["l1_nh"],
                              codes=codes, direct_mhz=[low, objective["phase_priority"]["center"]["mhz"], high],
                              criterion="Trace the ordered interior codes at the center and both band edges. Inspect adjacent complex steps and power minima before assigning a common winding."))


def _read(path):
    return json.loads(path_for(path).read_bytes())


def interval_probes(codes, measured, predictors):
    """Choose native probes for large measured steps and hidden travel between sampled phasors."""
    codes=np.asarray(codes)
    measured=np.asarray(measured)
    if (codes.ndim!=1 or len(codes)<2 or not np.issubdtype(codes.dtype,np.integer)
            or codes[0]!=0 or codes[-1]!=127 or np.any(np.diff(codes)<=0)
            or measured.shape!=codes.shape or not np.isfinite(measured).all()):
        raise ValueError("Expected finite paired phasors in frozen 128-command order")
    predictors={k:np.asarray(v) for k,v in predictors.items()}
    for v in predictors.values():
        if np.shape(v)!=(128,) or not np.isfinite(v).all():
            raise ValueError("A predictor must retain all 128 finite commands")
    risks=[]
    for i,(a,b) in enumerate(zip(codes,codes[1:])):
        a,b=int(a),int(b)
        near_zero=min(abs(measured[i]),abs(measured[i+1]))<1e-12
        step=None if near_zero else float(np.angle(measured[i+1]*measured[i].conjugate(),deg=True))
        reasons=[];add=set()
        if near_zero or step<0 or abs(step)>=90:
            reasons.append("undefined_phase" if near_zero else ("native_reverse" if step<0 else "native_large_step"))
            if b-a>1:add.add((a+b)//2)
        travels={}
        for name,signal in predictors.items():
            seg=signal[a:b+1]
            steps=abs(np.angle(seg[1:]*seg[:-1].conjugate(),deg=True))
            distance=np.r_[0,np.cumsum(steps)]
            travels[name]=float(distance[-1])
            if b-a<=1 or distance[-1]<100:continue
            reasons.append(name)
            for j,span in enumerate(steps):
                if span>=90:add.update((a+j,a+j+1))
            pieces=int(np.ceil(distance[-1]/75))
            for target in np.linspace(0,distance[-1],pieces+1)[1:-1]:
                add.add(a+int(np.argmin(abs(distance-target))))
            add.add(a+int(np.argmin(abs(seg))))
        if reasons:
            risks.append(dict(interval=[a,b],native_step_deg=step,predicted_travel_deg=travels,
                              reasons=reasons,additional=sorted(c for c in add if a<c<b)))
    return risks


def _model_predictions(study,screen,fixture,corrected,mhz):
    idx=_read(fixture["details"]["bias_scan"]["index"])
    if fixture["file_sha256"][idx["bank"]]!=idx["grid_sha256"]:
        raise ValueError("Unpinned 128-state manufacturer load model")
    codebook=_read(corrected["details"]["corrected_codebook"])
    cfg=_read(screen["details"]["phase_priority_l1"])
    if corrected["file_sha256"][corrected["details"]["corrected_codebook"]]!=cfg["voltage_table_sha256"]:
        raise ValueError("Bias table does not match the circuit selected by M3")
    run,=[r for r in fixture["details"]["native_runs"] if r["arm"]=="bias_rect_ten"]
    f,mat=read_fixture(path_for(run["export"]))
    points=[list(np.rint(1000*f).astype(int)).index(freq) for freq in mhz]
    ind=study["proposal"]["l1_nh"]
    candidate,=[r for r in cfg["rows"] if r["l1_nh"]==ind]
    result={}
    with np.load(path_for(idx["bank"]),allow_pickle=False) as bank, np.load(path_for(study["ads_rows"]),allow_pickle=False) as ads:
        np.testing.assert_array_equal(ads["mhz"],mhz)
        np.testing.assert_array_equal(ads["codes"],np.arange(128))
        np.testing.assert_allclose(bank["frequency_ghz"],f,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(bank["bias_v"],codebook["bias_a_v"])
        bank_a=bank["gamma_a"][:,points]; volts=bank["bias_v"].tolist()
        for lv in ("middle","high"):
            ds_hash=candidate["files"][lv]["ds_sha256"]
            if str(ads[lv+"_ds_sha256"])!=ds_hash or ds_hash not in screen["file_sha256"].values():
                raise ValueError("ADS response does not reproduce the selected native dataset")
            bias=codebook["bias_b_v"] if lv=="middle" else [6.0]*128
            b=bank_a[[volts.index(v) for v in bias]]
            z=fixture_response(mat[points],f[points],bank_a,b,phase_l2_nh=.82,phase_l1_nh=ind)
            result[lv]=dict(ads=ads[lv],fixture=z[:,:,1,0])
    return result,codebook


def assess(case,endpoints,screen,fixture,corrected):
    d=case["details"];receipt=_read(d["winding_plan"]);q=plan(endpoints,screen)["proposal"]
    if receipt["proposal"]!=q or receipt["case_id"]!=endpoints["id"]:
        raise ValueError("Different frozen interior-code proposal")
    mhz=q["direct_mhz"];codes=q["codes"];levels=("middle","high")
    predictions,book=_model_predictions(dict(proposal=q,ads_rows=d["ads_rows"]),screen,fixture,corrected,mhz)
    whole=_read(screen["details"]["phase_objective"])
    ev_by_arm={r["project"].split("/")[-1].removesuffix(".aedt"):r for r in whole["evidence"]}
    expected={(s["level"],s["code"]):s for s in q["states"]}
    signals={};baseline={};evidence=[];numerical_recoveries=[]
    for parent in endpoints["details"]["native_runs"]:
        if parent["mode"]!="t":continue
        z=direct_matrix(path_for(parent["export"]),list(range(3400,3601,4)))[[0,25,50]]
        signals[parent["level"], parent["code"]]=z
        evidence.append({k:parent[k] for k in ("level","code","project","export")})
    for r in d["native_runs"]:
        key=(r["level"],r["code"]);src=expected[key]
        if key in signals or r["parent"]!=src["arm"]:raise ValueError("Duplicate or unmatched interior reference")
        conf,g,s,rel=[_read(r[k]) for k in ("configuration","readback","log","release")]
        bias=[book["bias_a_v"][key[1]], book["bias_b_v"][key[1]] if key[0]=="middle" else 6.]
        if (not g["pass"] or s["errors"] or conf["code"]!=key[1] or g["control_pair"]!=bias or g["direct_mhz"]!=mhz
                or g["physical_la1_nh"]!=q["l1_nh"] or g["physical_la2_nh"]!=.82 or not rel["decision"].get("token")
                or not rel["released_at"]<=g["checked_at"]<=s["solve_start"]<=s["solve_end"]
                or g["presolve_sha256"]!=case["file_sha256"][r["presolve"]] or s["final_sha256"]!=case["file_sha256"][r["project"]]):
            raise ValueError("Physical bias, inductance or solver provenance changed")
        parent_gate=_read(ev_by_arm[src["arm"]]["readback"])
        if parent_gate["presolve_sha256"]!=case["file_sha256"][r["parent_snapshot"]]:
            raise ValueError("Archived parent geometry disagrees with its native readback")
        saved_project=path_for(r["presolve"]).read_bytes().decode("latin1")
        verify_feed(path_for(r["parent_snapshot"]).read_bytes().decode("latin1"),saved_project,0)
        if 'numerical_recovery' in g:
            record=g['numerical_recovery']
            native_tokens=[f"DrivenSolverType='{record['solver']}'",f"PercentRefinement={record['percent_refinement']}",
                      f"IterativeResidual={record['relative_residual']:g}",f"MaxDeltaS={record['max_delta_s']:g}",
                      f"MinimumConvergedPasses={record['minimum_converged_passes']}","ImportMesh=true",
                      f"Design='{record['seed_design']}'",f"Soln='{record['seed_solution']}'","ForceSourceToSolve=false"]
            if (conf.get('numerical_recovery')!=record or conf.get('seed_project')!=g.get('seed_project')
                    or any(v not in saved_project for v in native_tokens)):
                raise ValueError("Numerical recovery settings differ from native readback")
            numerical_recoveries.append(dict(level=key[0],code=key[1],settings=record,readback=r['readback']))
        require_convergence(path_for(r["convergence"]),require_current=True)
        signals[key]=direct_matrix(path_for(r["export"]),mhz)
        evidence.append({k:r[k] for k in ("level","code","project","export","readback","convergence","profile")})
    for lv in levels:
        for c,arm in zip(codes,whole["window"]["levels"][lv]["arms"]):
            ref=ev_by_arm[arm]
            baseline[lv,c]=direct_matrix(path_for(ref["export"]),list(range(3100,3901,4)))[[75,100,125]]
    rows=[];additional=set()
    for j,f in enumerate(mhz):
        row=dict(mhz=f)
        for variant,matrices in (("reference",baseline),("trial",signals)):
            vals={};traces=[]
            for lv in levels:
                state_matrices=np.array([matrices[lv,c][j] for c in codes])
                zs=state_matrices[:,1,0]
                t=trajectory(codes,zs,128,1)
                angles=np.rad2deg(np.unwrap(np.angle(zs)));traces.append(angles)
                power=abs(zs)**2
                k=int(power.argmin())
                gamma=state_matrices[k,0,0]
                zin=50*(1+gamma)/(1-gamma) if abs(1-gamma)>1e-12 else None
                reflected=float(abs(gamma)**2)
                v=dict(span_deg=t["sampled_span_deg"],reversed_steps=t["reversed_steps"],largest_step_deg=t["largest_observed_step_deg"],
                       phase_deg=angles.tolist(),power=power.tolist(),min_power_code=codes[k],
                       at_minimum=dict(output=float(power[k]),reflected=reflected,
                                       unobserved=float(1-reflected-power[k]),
                                       zin_ohm=[float(zin.real),float(zin.imag)] if zin is not None else None))
                if variant=="trial":
                    risks=interval_probes(codes,zs,{k:z[:,j] for k,z in predictions[lv].items()})
                    v["intervals"]=risks
                    for r in risks:additional.update(r["additional"])
                vals[lv]=v
            valid=all(v["span_deg"] is not None and v["reversed_steps"]==0 for v in vals.values())
            vals["sampled_common_deg"]=float(shared_phase_span(traces)) if valid else None
            row[variant]=vals
        rows.append(row)
    return dict(case_id=case["id"],rows=rows,evidence=evidence,observed=dict(codes=codes,complete=len(codes)==128,
                center=rows[mhz.index(3500)],band_verified=False,numerical_recoveries=numerical_recoveries),
                prediction=dict(notice="电路级预测，未经 HFSS 验证",source_models=["ads","fixture"]),
                proposal=dict(test="resolve_winding_intervals",additional_codes=sorted(additional),direct_mhz=mhz,l1_nh=q["l1_nh"]))
