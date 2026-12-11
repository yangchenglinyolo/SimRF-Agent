"""Measure phase-command increments without interpolating missing native states."""
import json
from pathlib import Path
import numpy as np
from hub.rag import corpus,rag
from tools.hfss.hfss_evidence import require_convergence,read_snp
from .dual_hybrid_point_audit import direct_matrix

IDEAL=380/127

def phase_steps(codes,z,limit):
    c=np.asarray(codes);z=np.asarray(z)
    if c.ndim!=1 or len(c)<2 or z.shape!=c.shape or not np.isfinite(z).all() or not np.issubdtype(c.dtype,np.integer) or c[0]<0 or c[-1]>=128 or np.any(np.diff(c)<=0) or not np.isfinite(limit) or limit<=0:
        raise ValueError("Invalid ordered command series or phase-step limit")
    adjacent=[];sparse=[];undefined=[]
    for a,b,x,y in zip(c,c[1:],z,z[1:]):
        pair=[int(a),int(b)]
        if min(abs(x),abs(y))<1e-12:
            undefined.append(pair);continue
        degree=float(np.angle(y*x.conjugate(),deg=True))
        info=dict(codes=pair,signed_principal_deg=degree,single_step_lower_bound_deg=abs(degree)/(int(b)-int(a)))
        (adjacent if b==a+1 else sparse).append(info)
    strongest=max(adjacent+sparse,key=lambda r:r["single_step_lower_bound_deg"],default=None)
    worst=max(adjacent,key=lambda r:abs(r["signed_principal_deg"]),default=None)
    phases=np.array([r["signed_principal_deg"] for r in adjacent])
    complete=len(adjacent)==127 and not undefined
    reverse=int(np.count_nonzero(phases<0))
    large=int(np.count_nonzero(abs(phases)>limit+1e-9))
    violated=bool(strongest and strongest["single_step_lower_bound_deg"]>limit+1e-9)
    return dict(observed_adjacent=len(adjacent),missing_or_undefined_adjacent=127-len(adjacent),adjacent=adjacent,
                sparse=sparse,undefined=undefined,worst_observed=worst,strongest_bound=strongest,
                full_rms_step_error_deg=float(np.sqrt(np.mean((phases-IDEAL)**2))) if complete else None,
                measured_reverse_count=reverse,over_3_deg=int(np.sum(abs(phases)>3+1e-9)),over_4_deg=int(np.sum(abs(phases)>4+1e-9)),
                exceeds_user_reference=large,ordered_criterion_status=("exceeds" if violated or np.any(phases<=0) else "passes" if complete else "unresolved"))

def joint_limits(signals,mhz,step_rows,budgets,threshold,goal,preferred_power=None):
    """Reject a violated bound at any measured point; certify only the full frozen 128 x 51 grid."""
    from .dual_hybrid_three_levels import shared_phase_span
    from .dual_hybrid_code_allocation import required_intervals
    variants=[]
    for variant in dict.fromkeys(v for v,lv in signals):
        levels=[lv for v,lv in signals if v==variant]
        power_order=('middle','high') if 'middle' in levels else ('lower','upper')
        if set(power_order)!=set(levels):
            raise ValueError('Joint acceptance requires the two registered power levels')
        covers=[]
        joint_powers=[]
        worst=None
        reverse=0
        complete=True
        for j,f in enumerate(mhz):
            traces=[]
            powers={}
            states_complete=True
            ordered_and_bounded=True
            for level in levels:
                book=signals[variant,level]
                z=np.asarray([book[c][j] for c in sorted(book)])
                status=step_rows[variant,level,f]
                bound=status['strongest_bound']
                if bound and (worst is None or bound['single_step_lower_bound_deg']>worst['single_step_lower_bound_deg']):
                    worst=dict(level=level,mhz=f,**bound)
                reverse+=status['measured_reverse_count']
                if status['observed_adjacent']!=127:
                    states_complete=False
                if status['ordered_criterion_status'] == 'exceeds' or not bound:
                    ordered_and_bounded=False
                traces.append(np.rad2deg(np.unwrap(np.angle(z))))
                powers[level]=abs(z)**2
            complete=complete and states_complete
            if not (states_complete and ordered_and_bounded):
                continue
            span=float(shared_phase_span(traces))
            if span+1e-9>=goal:
                covers.append(f)
                low,high=power_order
                high_floor=float(min(powers[high]))
                low_ceiling=float(max(powers[low]))
                joint_powers.append(dict(mhz=f,common_phase_deg=span,weakest_high=high_floor,strongest_low=low_ceiling,
                                         minimum_power_separation=high_floor-low_ceiling))
        full_grid=list(mhz)==list(range(3400,3601,4))
        violated=worst is not None and worst['single_step_lower_bound_deg']>threshold+1e-9
        budget,=[b for b in budgets if b['variant']==variant and set(b['levels'])==set(levels)]
        required=int(sum(required_intervals([e['max_observed_separation_deg'] for e in budget['retained_intervals']],threshold)))
        variants.append(dict(variant=variant,levels=levels,magnitude_limit_status=('exceeds' if violated else 'passes' if full_grid and complete else 'unresolved'),
            largest_observed_or_implied_step=worst,actual_reversals_over_sampled_frequencies=reverse,
            minimum_intervals_with_retained_anchors=required,available_intervals=127,full_128=complete,full_51_frequency_grid=full_grid,
            verified_common_phase_and_step_points=covers,power_at_verified_points=joint_powers,
            joint_accepted=bool(full_grid and complete and len(covers)==len(mhz))))
        if preferred_power is not None:
            from .command_power_bracket import assess
            low,high=power_order
            bracket=assess(signals[variant,low],signals[variant,high],mhz,preferred_power)
            variants[-1]['phase_and_step_accepted']=variants[-1]['joint_accepted']
            variants[-1]['power_bracket']=bracket
            variants[-1]['joint_accepted']=bool(variants[-1]['phase_and_step_accepted']
                                                and bracket['endpoint_status']=='met_on_full_sampled_grid')
    return dict(step_limit_deg=threshold,common_goal_deg=goal,variants=variants)


def review(case,threshold,endpoint_case=None,goal=None,preferred_power=None):
    d=case['details'];items=[]
    if 'phase_priority_l1' in d:
        obj=json.loads(corpus.path_for(d['phase_objective']).read_bytes());w=obj['window']
        ev={Path(v['project']).stem:v for v in obj['evidence']}
        for lv in ('middle','high'):
            for c,arm in zip(w['codes'],w['levels'][lv]['arms'],strict=True):
                items.append(('reference',lv,c,ev[arm]))
        mhz=list(range(3400,3601,4))
    elif 'winding_plan' in d and endpoint_case:
        items=[('trial',r['level'],r['code'],r) for r in d['native_runs']]
        items.extend(('trial',r['level'],r['code'],r) for r in endpoint_case['details']['native_runs'] if r['mode']=='t')
        mhz=[3400,3500,3600]
    elif 'physical_topology' in d or 'gap_endpoint_plan' in d:
        items=[(r.get('variant','original'),r['level'],r['code'],r) for r in d['native_runs']]
        mhz=[3400,3500,3600]
    else:raise ValueError("Choose a registered dual-hybrid frozen command case")
    pins=json.loads(rag.LOCK.read_bytes());signals={};evidence=[]
    for variant,level,c,r in items:
        for k in ('export','project','readback','log','convergence','configuration'):
            if corpus.digest(corpus.path_for(r[k]))!=pins.get(r[k]):raise ValueError("Physical evidence fingerprint differs")
        rd=lambda k:json.loads(corpus.path_for(r[k]).read_bytes())
        gate=rd('readback');log=rd('log');cfg=rd('configuration')
        if (not gate['pass'] or log['errors'] or log['final_sha256']!=pins[r['project']] or cfg['code']!=c
                or gate['control_pair']!=[cfg['state_a'],cfg['state_b']] or gate['checked_at']>log['solve_start']):
            raise ValueError("Invalid readback, bias or project")
        require_convergence(corpus.path_for(r['convergence']),require_current=True)
        path=corpus.path_for(r['export']);freq,_,_=read_snp(path,2);full=np.rint(np.asarray(freq)*1000).astype(int).tolist()
        s=direct_matrix(path,full)[[full.index(f) for f in mhz],1,0]
        book=signals.setdefault((variant,level),{})
        if c in book:raise ValueError("Duplicate frozen code")
        book[c]=s
        evidence.append(dict(variant=variant,level=level,code=c,project=r['project'],export=r['export']))
    confirmations=[]
    if preferred_power is not None:
        from .command_power_repeats import reconcile
        confirmations=reconcile(signals,evidence,mhz)
    rows=[];summary=[]
    for (variant,level),book in signals.items():
        codes=sorted(book);series=np.array([book[c] for c in codes]);part=[]
        for j,f in enumerate(mhz):
            result=phase_steps(codes,series[:,j],threshold)
            part.append(dict(variant=variant,level=level,mhz=f,**result))
        rows.extend(part)
        peak=max((r for r in part if r['worst_observed']),key=lambda r:abs(r['worst_observed']['signed_principal_deg']),default=None)
        bound=max((r for r in part if r['strongest_bound']),key=lambda r:r['strongest_bound']['single_step_lower_bound_deg'],default=None)
        summary.append(dict(variant=variant,level=level,solved_codes=codes,sampled_frequencies=len(mhz),proven_excess_or_reversal_frequencies=sum(r['ordered_criterion_status']=='exceeds' for r in part),
            complete_verified_frequencies=sum(r['ordered_criterion_status']=='passes' for r in part),
            largest_observed=(dict(mhz=peak['mhz'],**peak['worst_observed']) if peak else None),
            largest_lower_bound=(dict(mhz=bound['mhz'],**bound['strongest_bound']) if bound else None)))
    from .dual_hybrid_code_allocation import anchor_budget
    report=dict(case_id=case['id'],threshold_deg=threshold,nominal_deg=IDEAL,mhz=mhz,rows=rows,summary=summary,evidence=evidence)
    report['retained_anchor_budget']=anchor_budget(report)
    if goal is not None:
        keyed={(r['variant'],r['level'],r['mhz']):r for r in rows}
        report['joint_acceptance']=joint_limits(signals,mhz,keyed,report['retained_anchor_budget'],threshold,goal,preferred_power)
    if confirmations:
        report['direct_repeats']=confirmations
        for repeat in confirmations:
            report['evidence'].extend(repeat['sources'])
    return report
