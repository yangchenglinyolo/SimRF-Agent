"""Choose a single physical test from frozen-code phase evidence and registered ADS candidates."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_loadfeed import verify_feed
from tools.hfss.hfss_evidence import require_convergence


def assess_endpoints(case, screen):
    details = case["details"]
    plan = json.loads(path_for(details["phase_first_endpoints"]).read_bytes())
    proposal = propose(screen)["proposal"]
    if plan["proposal"] != proposal or plan["case_id"] != screen["id"]:
        raise ValueError("Candidate selection differs from the verified phase-first proposal")
    grid = list(range(3400,3601,4))
    signals, snapshots, evidence = {}, {}, []
    for r in details["native_runs"]:
        mode, level, code = r["mode"], r["level"], r["code"]
        key = (mode,level,code)
        if key in signals or mode not in ("b","t"):
            raise ValueError("Duplicate or unknown endpoint solution")
        selected, = [v for v in proposal["states"] if (v["level"],v["code"])==(level,code)]
        if r["parent"]!=selected["arm"]:
            raise ValueError("Endpoint bias reference changed")
        conf, g, rel, log = [json.loads(path_for(r[k]).read_bytes()) for k in ("configuration","readback","release","log")]
        ind = proposal["l1_nh" if mode=="t" else "baseline_l1_nh"]
        if (not g["pass"] or log["errors"] or not rel["decision"].get("token") or g["physical_la1_nh"]!=ind
                or g["physical_la2_nh"]!=.82 or g["direct_mhz"]!=grid or conf["code"]!=code
                or not rel["released_at"]<=g["checked_at"]<=log["solve_start"]<=log["solve_end"]
                or g["presolve_sha256"]!=case["file_sha256"][r["presolve"]] or log["final_sha256"]!=case["file_sha256"][r["project"]]):
            raise ValueError("Endpoint release, readback or solver provenance changed")
        require_convergence(path_for(r["convergence"]),require_current=True)
        snapshots[key]=(path_for(r["presolve"]).read_bytes().decode("latin1"), g["control_pair"])
        signals[key]=direct_matrix(path_for(r["export"]),grid)
        evidence.append({k:r[k] for k in ("mode","level","code","project","export","readback","convergence","profile")})
    rows=[]
    for item in proposal["states"]:
        lv,c=item["level"],item["code"]
        left,bias=snapshots["b",lv,c];right,bias2=snapshots["t",lv,c]
        if bias!=bias2:raise ValueError("Changed voltage on a paired board")
        verify_feed(left,right,0)
    for j,f in enumerate(grid):
        row={"mhz":f}
        for lv in ("middle","high"):
            ref=np.array([signals["b",lv,c][j,1,0] for c in (0,127)])
            test=np.array([signals["t",lv,c][j,1,0] for c in (0,127)])
            if min(abs(ref).min(),abs(test).min())<1e-10:raise ValueError("Undefined endpoint phase")
            shift=test/ref
            reflected=abs(np.array([signals["t",lv,c][j,0,0] for c in (0,127)]))**2
            row[lv]=dict(reference_power=(abs(ref)**2).tolist(),trial_power=(abs(test)**2).tolist(),
                         trial_reflected=reflected.tolist(),trial_unaccounted=(1-reflected-abs(test)**2).tolist(),
                         phase_shift_deg=np.angle(shift,deg=True).tolist(),
                         relative_endpoint_change_deg=float(np.angle(shift[1]/shift[0],deg=True)))
        rows.append(row)
    return dict(case_id=case["id"],evidence=evidence,
                observed=dict(frequency=rows,center=rows[grid.index(3500)],l1_nh=proposal["l1_nh"],
                              parent_l1_nh=proposal["baseline_l1_nh"],codes=[0,127],band_mhz=[grid[0],grid[-1]],
                              full_winding_observed=False))

def propose(case):
    d=case['details']
    objective=json.loads(path_for(d['phase_objective']).read_bytes())
    screen=json.loads(path_for(d['phase_priority_l1']).read_bytes())
    prior=objective['phase_priority']
    if (d['reference_case']!=objective['case_id'] or screen['objective_sha256']!=case['file_sha256'][d['phase_objective']]
            or screen['baseline_l1_nh']!=2.2 or prior['band_phase_verified']):
        raise ValueError('Expected a verified unresolved reference case and matching screen')
    rows=screen['rows']
    if any(r['commands']!=128 or set(r['files'])!={'middle','high'} for r in rows):
        raise ValueError('Both frozen 128-command rows must be present')
    for r in rows:
        for item in r['files'].values():
            for suffix,hash_key in ((item['cell']+'.ds','ds_sha256'),('generated.net','netlist_sha256')):
                if not any(p.endswith('/'+item['cell']+'/'+suffix) and h==item[hash_key] for p,h in case['file_sha256'].items()):
                    raise ValueError('Missing pinned ADS data or netlist')
    ref,=[r for r in rows if r['l1_nh']==screen['baseline_l1_nh']]
    plausible=[r for r in rows if r!=ref]
    # When no tested circuit covers the band, test the proposed widening of the end-to-end span directly.
    trial=max(plausible,key=lambda r:(r['phase_passing_points'],r['min_endpoint_overlap'],-abs(r['l1_nh']-ref['l1_nh'])))
    w=objective['window']
    arms=[dict(level=level,code=w['codes'][i],arm=w['levels'][level]['arms'][i])
          for level in prior['levels'] for i in (0,-1)]
    return dict(case_id=case['id'],evidence=objective['evidence'],
                observed=dict(band_mhz=w['band_mhz'],center_common_deg=prior['center']['common_deg'],resolved_points=prior['resolved_points']),
                prediction=dict(notice=screen['notice'],selected=trial,reference=ref),
                proposal=dict(test='phase_first_endpoints',l1_nh=trial['l1_nh'],baseline_l1_nh=ref['l1_nh'],states=arms,
                              criterion='Measure the relative changes of the two endpoint phases at fixed bias on both rows. Winding and full power coverage require intermediate commands.'))
