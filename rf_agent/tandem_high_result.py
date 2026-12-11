"""Recheck the directly loaded high-tier command against its preregistered power-partition test."""
import json
import numpy as np
from hub.rag.corpus import path_for, digest
from .tandem_power_probe import port_power
from .native_adaptive_history import verified_history, check_solver_matrices
from tools.hfss.hfss_evidence import read_snp, require_convergence, require_passive_reciprocal, require_linear_grid


def budget(s):
    rows=port_power(s)
    accepted=1-rows['reflected']
    if np.any(accepted<1e-10):
        raise ValueError('Cannot determine the fraction transmitted from accepted power')
    return {k:np.asarray(v).tolist() for k,v in dict(**rows,accepted=accepted,transmitted_per_accepted=rows['transmitted']/accepted).items()}


def summarize_probe(direct, passes, selected, threshold):
    if not 0 <= selected < len(direct) or not 0 < threshold < 1 or len(passes)<3:
        raise ValueError('Missing direct solution or independent adaptive tail')
    np.testing.assert_allclose(passes[-1],direct[selected],rtol=0,atol=1e-10)
    tail=budget(passes[-3:])
    shares=tail['reflected_share']
    decision=('reflected_majority' if min(shares)>threshold else
              'residual_majority' if max(shares)<threshold else 'unresolved')
    return dict(decision=decision,threshold=threshold,tail=tail,direct=budget(direct))


def replay(card):
    details=card['details'];data=details['tandem_high_probe'];run,=details['native_runs']
    read=lambda k:json.loads(path_for(k).read_bytes())
    cfg=read(run['configuration']);sol=read(run['log']);gate=read(run['readback']);plan=read(data['receipt'])
    forecast=read(data['forecast']);p=plan['proposal'];site=plan['prediction']['site']
    if (sol['errors'] or digest(path_for(run['project']))!=sol['final_sha256'] or sol['source_sha256']!=gate['source_sha256']
            or gate['gate']!='PASS' or sol['source_sha256']!=digest(path_for(run['presolve'])) or cfg['level']!='high'
            or any(cfg[k]!=p[k] for k in ('code','a_v','b_v','adaptive_ghz')) or digest(path_for(data['ads_bank']))!=forecast['bank_sha256']
            or forecast['site']!=site or digest(path_for(data['receipt']))!=forecast['plan_sha256']):
        raise ValueError('Native, circuit or prospective command identity mismatch')
    cv=require_convergence(path_for(run['convergence']),target=.01,require_current=True)
    matrices=[]
    for k,n in [(run['export'],51),(data['direct'],3)]:
        f,s,ports=read_snp(path_for(k),2)
        require_linear_grid(f,3.4,3.6,n);require_passive_reciprocal(s)
        if ports!={1:'P1',2:'P2'}:raise ValueError('Wrong port order')
        matrices.append(np.array(s))
    band,spots=matrices
    j=np.flatnonzero(np.isclose(f,p['adaptive_ghz'],rtol=0,atol=1e-9)).item()
    passes=verified_history(path_for(data['pass_report']),path_for(run['convergence']),spots[j],p['adaptive_ghz'])
    check_solver_matrices([path_for(k) for k in data['pass_files']],passes,p['adaptive_ghz'])
    obs=summarize_probe(spots,passes,j,p['threshold'])
    with np.load(path_for(data['ads_bank']),allow_pickle=False) as ref:
        freq=ref['f'];ads=ref['s']
    require_linear_grid(freq,3.4,3.6,51)
    if ads.shape!=band.shape:raise ValueError('ADS or native sweep grid mismatch')
    ib=np.flatnonzero(np.isclose(freq,p['adaptive_ghz'],rtol=0,atol=1e-9)).item()
    pred=budget(ads)
    np.testing.assert_allclose([pred['reflected'][ib],pred['transmitted'][ib]],[site['reflection'],site['output']],rtol=0,atol=2e-7)
    obs.update(selected_index=j,adaptive_ghz=p['adaptive_ghz'],pass_count=len(passes),convergence=cv,
               direct_mhz=np.rint(np.array(f)*1000).astype(int).tolist(),band_mhz=np.rint(freq*1000).astype(int).tolist(),band=budget(band),
               band_direct_max_abs=float(abs(band[::25]-spots).max()),solve_minutes=(sol['solve_end']-sol['solve_start'])/60,
               code=cfg['code'],a_v=cfg['a_v'],b_v=cfg['b_v'])
    return dict(case_id=card['id'],observed=obs,evidence=[run['project'],data['direct'],run['export'],run['convergence'],data['receipt']],
                prediction=dict(notice="电路级预测，未经 HFSS 验证",band=pred,
                    complex_error_rms=np.sqrt(np.mean(abs(ads-band)**2,axis=0)).tolist(),
                    reflected_error_at_probe=site['reflection']-obs['direct']['reflected'][j],
                    transmitted_error_at_probe=site['output']-obs['direct']['transmitted'][j]))
