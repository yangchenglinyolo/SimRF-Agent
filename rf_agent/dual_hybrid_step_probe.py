"""Release or replay a native adjacent-code bracket refinement at fixed high-power bias."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_loadfeed import verify_feed
from tools.hfss.hfss_evidence import require_convergence

def read(k):return json.loads(path_for(k).read_bytes())

def propose(case):
    d=case['details'];cfg=read(d['step_resize']);obs=read(d['step_reference'])
    stage,=[r for r in obs['summary'] if r['level']=='high']
    failure=stage['largest_observed'];br=cfg['limiting_native_bracket']
    ids=br['new_codes'];old=br['old_codes'];volts=cfg['a_v'][ids[0]:ids[1]+1]
    if (len(cfg['a_v'])!=128 or len(set(cfg['a_v']))!=128 or old!=failure['codes'] or br['limiting_mhz']!=failure['mhz']
        or not np.allclose(volts,br['between_v'],rtol=0,atol=1e-10) or
        cfg['ads_files']['high']['ds_sha256'] not in case['file_sha256'].values()
        or cfg['ads_files']['high']['net_sha256'] not in case['file_sha256'].values()):raise ValueError("New commands are not the registered 128-state candidate")
    states=[];ev=[]
    for k in old:
        r,=[r for r in obs['evidence'] if r['level']=='high' and r['code']==k];ev.append(r)
    for code,v in enumerate(volts,ids[0]):
        parent=ev[-1] if code==ids[1] else ev[0]
        states.append(dict(code=code,a_v=v,b_v=cfg['b_v']['high'][code],parent=parent['project'].split('/')[-1][:-5],
                   old_code=parent['code'],level='high',cell=cfg['ads_files']['high']['cell']))
    return dict(case_id=case['id'],observed=dict(native_bracket=failure,shared_anchor_budget=cfg['budget']),evidence=ev,
        proposal=dict(test='phase_step_bracket',states=states,old_codes=old,new_codes=ids,focus_mhz=failure['mhz'],
            direct_mhz=[3400,3500,3600],l1_nh=2.2,criterion='Compare the directly re-solved endpoint step to all newly inserted neighboring steps on the same high-power copper board.'))

def assess(case,source):
    d=case['details'];released=read(d['step_probe_plan']);q=propose(source)['proposal']
    if q!=released['proposal']:raise ValueError("Physical test differs from M3 release")
    data={};evidence=[]
    for r in d['native_runs']:
        c=r['code'];item,=[v for v in q['states'] if v['code']==c]
        cfg,g,log,rel=[read(r[k]) for k in ('configuration','readback','log','release')]
        if (c in data or cfg['code']!=c or cfg['parent']!=item['parent'] or not rel['decision'].get('token') or g['direct_mhz']!=q['direct_mhz']
                or g['control_pair']!=[item['a_v'],item['b_v']] or g['physical_la1_nh']!=2.2 or g['physical_la2_nh']!=.82
                or log['errors'] or not g['pass'] or not rel['released_at']<=g['checked_at']<=log['solve_start']<=log['solve_end']
                or case['file_sha256'][r['project']]!=log['final_sha256'] or case['file_sha256'][r['presolve']]!=g['presolve_sha256']):
            raise ValueError("A physical phase-step probe changed")
        verify_feed(path_for(r['parent_snapshot']).read_bytes().decode('latin1'),path_for(r['presolve']).read_bytes().decode('latin1'),0)
        require_convergence(path_for(r['convergence']),require_current=True)
        data[c]=direct_matrix(path_for(r['export']),q['direct_mhz'])[:,1,0]
        evidence.append({k:r[k] for k in ('code','project','export','convergence','readback')})
    codes=list(range(q['new_codes'][0],q['new_codes'][1]+1));z=np.array([data[c] for c in codes]);rows=[]
    if np.min(abs(z))<1e-12:raise ValueError("Undefined transfer phase")
    for j,f in enumerate(q['direct_mhz']):
        steps=np.angle(z[1:,j]*z[:-1,j].conjugate(),deg=True);i=int(np.argmax(abs(steps)))
        rows.append(dict(mhz=f,original_step_deg=float(np.angle(z[-1,j]*z[0,j].conjugate(),deg=True)),
             signed_steps_deg=steps.tolist(),max_step_deg=float(abs(steps[i])),worst_pair=codes[i:i+2],reverse_steps=int((steps<0).sum()),
             power=(abs(z[:,j])**2).tolist()))
    return dict(case_id=case['id'],observed=dict(rows=rows,local_codes=codes,all_128_verified=False,common_380_verified=False),evidence=evidence)


def reassess_edge(case):
    d=case['details'];q=read(d['edge_step_repeat'])['proposal'];codes=q['codes'];mhz=q['direct_mhz']
    matrices={};shots={};evidence=[]
    for r in d['native_runs']:
        code,mode=r['code'],r['mode'];key=mode,code
        g,log,rel,cfg=[read(r[k]) for k in ('readback','log','release','configuration')]
        if (key in matrices or code not in codes or cfg['code']!=code or mode not in ('original','tight') or log['errors'] or not g['pass']
            or not rel['decision'].get('token') or g['direct_mhz']!=mhz or cfg['state_b']!=6 or g['control_pair']!=[cfg['state_a'],cfg['state_b']]
            or case['file_sha256'][r['project']]!=log['final_sha256'] or case['file_sha256'][r['presolve']]!=g['presolve_sha256']
            or not rel['released_at']<=g['checked_at']<=log['solve_start']<=log['solve_end']):raise ValueError("Unverified phase-step repeat")
        if mode=='tight' and (g['adapt_mhz']!=q['adapt_mhz'] or g['target_delta_s']!=q['max_delta_s']):raise ValueError("Different numerical settings")
        require_convergence(path_for(r['convergence']),target=q['max_delta_s'] if mode=='tight' else .02,require_current=True)
        matrices[key]=direct_matrix(path_for(r['export']),mhz)[:,1,0]
        shots[key]=(g['control_pair'],path_for(r['presolve']).read_bytes().decode('latin1'))
        evidence.append({k:r[k] for k in ('mode','code','project','export','convergence','readback')})
    for c in codes:
        ga,sa=shots['original',c];gb,sb=shots['tight',c]
        if ga!=gb:raise ValueError("Changed bias on repeat")
        verify_feed(sa,sb,0)
    rows=[]
    for j,f in enumerate(mhz):
        vals={m:np.array([matrices[m,c][j] for c in codes]) for m in ('original','tight')}
        steps={m:float(np.angle(v[1]*v[0].conjugate(),deg=True)) for m,v in vals.items()}
        rows.append(dict(mhz=f,tight_step_deg=steps['tight'],original_step_deg=steps['original'],
                         difference_deg=float(np.angle(np.exp(1j*np.deg2rad(steps['tight']-steps['original'])),deg=True)),
                         power=(abs(vals['tight'])**2).tolist(),complex_changes=abs(vals['tight']-vals['original']).tolist()))
    return dict(case_id=case['id'],observed=dict(codes=codes,adapt_mhz=q['adapt_mhz'],max_delta_s=q['max_delta_s'],rows=rows),evidence=evidence)


def local_step_limit(case, limit, source=None):
    """Check measured adjacent commands on one mesh and keep unmeasured commands unresolved."""
    from .dual_hybrid_code_allocation import required_intervals
    if not np.isfinite(limit) or limit<=0:
        raise ValueError("Invalid phase step limit")
    if source is None:
        result=reassess_edge(case)
        observed=result['observed']
        codes=observed['codes']
        steps=[(row['mhz'],[row['tight_step_deg']]) for row in observed['rows']]
        evidence=[item for item in result['evidence'] if item['mode']=='tight']
        mesh='edge_readapt'
    else:
        result=assess(case,source)
        observed=result['observed']
        codes=observed['local_codes']
        steps=[(row['mhz'],row['signed_steps_deg']) for row in observed['rows']]
        evidence=result['evidence']
        mesh='original'
    if len(codes)<2 or np.any(np.diff(codes)!=1):
        raise ValueError("Expected consecutive frozen commands")
    controls={r['code']:read(r['readback'])['control_pair'] for r in evidence}
    if len({v[1] for v in controls.values()})!=1:
        raise ValueError("Absorber bias varies between commands")
    rows=[]
    for mhz,angles in steps:
        intervals=[]
        for a,b,angle in zip(codes[:-1],codes[1:],angles,strict=True):
            count=int(required_intervals([abs(angle)],limit)[0])
            intervals.append(dict(codes=[a,b],a_v=[controls[a][0],controls[b][0]],degrees=angle,
                passes_magnitude=abs(angle)<=limit+1e-9,reverse=angle<0,minimum_intervals=count))
        rows.append(dict(mhz=mhz,intervals=intervals,within_limit=sum(r['passes_magnitude'] for r in intervals),
                         reverse_count=sum(r['reverse'] for r in intervals)))
    return dict(case_id=case['id'],scope='sampled_high_power_bracket',mesh=mesh,limit_deg=limit,
                full_128=False,joint_accepted=False,rows=rows,evidence=evidence)
