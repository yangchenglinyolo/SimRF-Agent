"""Rank fixed power-command pairs by common phase first, then a conservative power separation."""
import numpy as np
import json
from hub.rag.corpus import path_for
from .mxd_loads import fixture_response,bridge_response


def propose(case):
    details=case["details"]
    screen=json.loads(path_for(details["phase_gap_search"]).read_bytes())
    ads=json.loads(path_for(details["ads_receipt"]).read_bytes())
    selected=screen["selected"]
    rows=ads["rows"]
    candidates=[r["best_phase_passing_pair"] for r in screen["trials"] if r["passing_pairs"]]
    if (not candidates or max(candidates,key=lambda v:v["worst_power_separation"])!=selected
            or selected["min_common_deg"]<380 or selected["worst_power_separation"]<=0
            or screen["mhz"]!=list(range(3400,3601,4)) or screen["states_per_power_row"]!=128
            or ads["screen_sha256"]!=case["file_sha256"][details["phase_gap_search"]]
            or ads["l1_nh"]!=selected["l1_nh"] or ads["voltage_a"]!=screen["tested_b_voltages"]):
        raise ValueError("Frozen command evidence does not reproduce the phase-first selection")
    states=[]
    for code in (0,127):
        for level in ("lower","upper"):
            row=rows[level]
            if row["b_v"]!=selected[level+"_b_v"] or not all(h in case["file_sha256"].values() for h in (row["ds_sha256"],row["netlist_sha256"])):
                raise ValueError("Unregistered power row")
            states.append(dict(code=code,level=level,a_v=ads["voltage_a"][code],b_v=row["b_v"],
                               arm=f"mp5_c{code:03d}",cell=row["cell"]))
    return dict(case_id=case["id"],observed=dict(reference_case="dual35-phase-first-endpoints",full_winding_observed=False),
                evidence=[{k:r[k] for k in ("project","export")} for r in details["native_runs"]],
                prediction=dict(notice=screen["notice"],selected=selected),
                proposal=dict(test="phase_gap_endpoints",l1_nh=ads["l1_nh"],states=states,direct_mhz=[3400,3500,3600],
                criterion="Compare the complex endpoint transfers and transmitted powers on both fixed B rows. Resolve winding with ordered interior commands."))

def power_pair_metrics(signal, target_deg):
    """One frequency, all fixed B voltages by ordered A code; every entry is a circuit prediction."""
    z=np.asarray(signal)
    if z.ndim!=2 or z.shape[1]<3 or not np.isfinite(z).all():
        raise ValueError("Expected finite complex command sweeps")
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
    steps=np.diff(phase,axis=1)
    valid=(np.min(abs(z),axis=1)>1e-12)&(np.min(steps,axis=1)>=0)&(np.max(abs(steps),axis=1)<150)
    first=phase[:,0];last=phase[:,-1]
    # Nearest centers maximize overlap of two intervals on a common phase lift.
    centers=(first+last)/2
    turn=360*np.rint((centers[:,None]-centers[None,:])/360)
    overlap=np.maximum(0,np.minimum(last[:,None],last[None,:]+turn)-np.maximum(first[:,None],first[None,:]+turn))
    good=valid[:,None]&valid[None,:]&(overlap>=target_deg)
    powers=abs(z)**2
    # This positive separation holds for every pair of sampled commands in the two rows.
    margin=np.min(powers,axis=1)[None,:]-np.max(powers,axis=1)[:,None]
    return good,overlap,margin,valid

def search(frequencies,ten,six,device_gamma,voltages,inductances,target_deg=380):
    f=np.asarray(frequencies);gamma=np.asarray(device_gamma);bias=np.asarray(voltages)
    if (f.ndim!=1 or len(f)<3 or np.any(np.diff(f)<=0) or gamma.shape!=(128,len(f))
            or bias.shape!=(128,) or np.any(np.diff(bias)<=0) or not np.isfinite(gamma).all()
            or np.shape(ten)!=(len(f),10,10) or np.shape(six)!=(len(f),6,6)
            or not np.isclose(f[0],3.4) or not np.isclose(f[-1],3.6)):
        raise ValueError("Expected the registered 3.4–3.6 GHz frequency window and common 128-control device bank")
    trials=[]
    for ind in inductances:
        modes={}
        for label,core,solve in [('ads',six,bridge_response),('fixture',ten,fixture_response)]:
            good=np.ones((128,128),dtype=bool)
            min_overlap=np.full((128,128),np.inf);min_gap=min_overlap.copy()
            all_valid=good.copy();count=np.zeros((128,128),int)
            for j,ghz in enumerate(f):
                g=gamma[:,j]
                # B voltage indexes the rows, A indexes the columns.
                z=solve(core[j],ghz,g[None,:],g[:,None],phase_l1_nh=ind,phase_l2_nh=.82)[...,1,0]
                qualifies,overlap,gap,valid=power_pair_metrics(z,target_deg)
                good &= qualifies
                all_valid &= valid[:,None]&valid[None,:]
                count+=qualifies
                min_overlap=np.minimum(min_overlap,overlap);min_gap=np.minimum(min_gap,gap)
            modes[label]=dict(good=good,valid=all_valid,overlap=min_overlap,gap=min_gap,count=count)
        ads,fixture=modes['ads'],modes['fixture']
        # A nominal candidate must cover the entire band in each model. Track the best unresolved alternative too.
        eligible=ads['good']&fixture['good']
        np.fill_diagonal(eligible,False)
        margin=np.minimum(ads['gap'],fixture['gap'])
        common=np.minimum(ads['overlap'],fixture['overlap'])
        def describe(i,j):
            return dict(l1_nh=float(ind),lower_b_v=float(bias[i]),upper_b_v=float(bias[j]),
                    worst_power_separation=float(margin[i,j]),min_common_deg=float(common[i,j]),
                    by_model={k:dict(all_monotone=bool(v['valid'][i,j]),qualifying_frequencies=int(v['count'][i,j]),
                                     minimum_common_deg=float(v['overlap'][i,j]),minimum_power_separation=float(v['gap'][i,j])) for k,v in modes.items()})
        feasible=None
        if eligible.any():
            i,j=np.unravel_index(np.argmax(np.where(eligible,margin,-np.inf)),margin.shape);feasible=describe(i,j)
        count=np.minimum(ads['count'],fixture['count'])
        valid=ads['valid']&fixture['valid']&(margin>0)
        np.fill_diagonal(valid,False)
        fallback=None
        if valid.any():
            i,j=max(zip(*np.nonzero(valid)),key=lambda ij:(int(count[ij]),float(common[ij]),float(margin[ij])))
            fallback=describe(i,j)
        trials.append(dict(l1_nh=float(ind),passing_pairs=int((eligible&(margin>0)).sum()),
                           best_phase_passing_pair=feasible,best_positive_gap_alternative=fallback))
    passed=[r['best_phase_passing_pair'] for r in trials if r['passing_pairs']]
    best=max(passed,key=lambda r:r['worst_power_separation']) if passed else None
    return dict(notice="电路级预测，未经 HFSS 验证",target_deg=target_deg,mhz=np.rint(f*1000).astype(int).tolist(),
                states_per_power_row=128,tested_b_voltages=bias.tolist(),trials=trials,selected=best)
