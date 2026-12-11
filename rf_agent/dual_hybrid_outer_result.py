"""Recompute matched bridge performance and loaded-state ordering for a single as-built trace change."""
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_devices import _read, _loaded
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_order_direct import score
from .dual_hybrid_outer import verify_geometry, propose
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_stage_power import read_lines

def read(name):
    return json.loads(path_for(name).read_bytes())

def fixture_metrics(f,s):
    indices = {}
    for key,excitation,upper,lower in [('A',0,2,3),('B',1,4,5)]:
        u,v=s[:,upper,excitation],s[:,lower,excitation]
        balance=np.abs(20*np.log10(abs(u/v)))
        quadrature=np.abs(np.angle(-1j*u/v,deg=True))
        wanted=abs((u+1j*v)/np.sqrt(2))**2
        indices[key]=dict(worst_balance_db=float(balance.max()),worst_quadrature_deg=float(quadrature.max()),
            balance_peak_mhz=int(round(1000*f[balance.argmax()])),quadrature_peak_mhz=int(round(1000*f[quadrature.argmax()])),
            min_wanted_power=float(wanted.min()),center_balance_db=float(balance[100]),center_quadrature_deg=float(quadrature[100]))
    return indices

def fixture_pair(case,runs,width,proposal_hash,fine=False):
    checks=[]
    roles=('fine_reference','fine_trial') if fine else ('fixture_reference','fixture_trial')
    for role in roles:
        r=runs[role]
        _,gate,f,s,_ = _read(case,r,6)
        require_convergence(path_for(r['convergence']),target=.01 if fine else .02,require_current=True)
        if set(gate['ports'])!={f'P{i}' for i in range(1,7)}:
            raise ValueError('Wrong matched-port configuration')
        raw=path_for(r['presolve']).read_bytes().decode('latin1')
        if fine:
            ref=runs['fixture_reference' if role=='fine_reference' else 'fixture_trial']
            original=path_for(ref['presolve']).read_bytes().decode('latin1')
            rel=read(r['release'])
            if (native_board(raw)!=native_board(original) or case['file_sha256'][ref['project']] not in rel['inputs'].values()
                or not rel['decision'].get('token') or rel['decision']['selected_action']!='resolve_outer_matched'):
                raise ValueError('Fine grid no longer repeats the corresponding standard board')
        checks.append((raw, fixture_metrics(f,s)))
    (before,base),(after,candidate)=checks
    g,p=native_board(before)
    h,p1=native_board(after)
    if set(g)!=set(h) or p!=p1 or abs(g['BOuter']['XSize']-1.7)>1e-7:
        raise ValueError('Different fixture geometry or port definition')
    for k in range(1,7):
        tokens=("RenormImp='50ohm'","UseIntLine=true","DoDeembed=false")
        if read_lines(before,f'P{k}',tokens)!=read_lines(after,f'P{k}',tokens):
            raise ValueError('Fixture reference plane changed')
    g['BOuter']['XPosition']-=(width-1.7)/2
    g['BOuter']['XSize']=width
    for name,b in g.items():
        if b.keys()!=h[name].keys() or any(abs(v-h[name][k])>1e-7 for k,v in b.items()):
            raise ValueError('Unexpected extra fixture geometry change on '+name)
    r=runs[roles[1]]
    release=read(r['release'])
    selected_action='resolve_outer_matched' if fine else 'measure_outer_matched'
    if proposal_hash not in release['inputs'].values() or release['decision'].get('selected_action')!=selected_action or not release['decision'].get('token'):
        raise ValueError('Unreleased matched control')
    np.testing.assert_allclose(read(r['readback'])['vertical_width_readback_mm'], [1.7,1.7,1.7,width],atol=1e-7,rtol=0)
    return dict(original=base,trial=candidate)

def full_metrics(power,mhz):
    row=score(power,10**-.5)
    low,middle,high=power
    center=mhz.index(3500)
    row.update(worst_mhz=mhz[int((high-middle).argmin())],center_output=power[:,center].tolist(),
        center_middle_error=float(abs(middle[center]-10**-.5)),ordered_points=int(sum((high>middle)&(middle>low))))
    return row

def assess(case,screen):
    details=case['details']
    pins=case['file_sha256']
    receipt=details['outer_width_result']
    q=read(receipt)['proposal']
    if q!=propose(screen)['proposal']:raise ValueError('Proposal did not replay')
    by_role={r['level']:r for r in details['native_runs']}
    old={r['level']:r for r in screen['details']['native_runs']}
    if set(by_role)!={'low','middle','high','fixture_trial','fixture_reference','fine_trial','fine_reference'}:raise ValueError('Incomplete controls')
    matched=fixture_pair(case,by_role,q['width_mm'],pins[receipt])
    fine=fixture_pair(case,by_role,q['width_mm'],pins[receipt],fine=True)
    resolution={}
    for stage in ('A','B'):
        resolution[stage]={}
        for metric,sign in [('worst_balance_db',-1),('worst_quadrature_deg',-1),('min_wanted_power',1)]:
            resolution[stage][metric]=resolved_change(*(sign*(v['trial'][stage][metric]-v['original'][stage][metric]) for v in (matched,fine)))
    z0=[];z1=[];d0=[];d1=[];proof=[]
    for item in q['arms']:
        lev=item['level'];r=by_role[lev];parent=old[lev]
        state,gate,f,m,_=_read(case,r,2)
        _loaded(case,r)
        prev=read(r['parent_readback']);rel=read(r['release'])
        if any(state[k]!=v for k,v in read(r['parent_configuration']).items() if k not in ('design','parent','ads_cell','proposal_file')):
            raise ValueError('Parent physical configuration changed')
        if (parent['arm']!=item['arm'] or state['parent']!=item['arm'] or state['state_b']!=item['b_v'] or state['code']!=q['code']
            or gate['outer_width_mm']!=q['width_mm'] or gate['loads']!=prev['loads'] or gate['source_sha256']!=prev['source_sha256']
            or not rel['decision'].get('token') or rel['decision']['selected_action']!='verify_single_outer_arm'
            or pins[receipt] not in rel['inputs'].values() or rel['released_at']>gate['checked_at']):
            raise ValueError('Loaded baseline or release differs')
        native=[path_for(k).read_bytes().decode('latin1') for k in (parent['parent_presolve'],r['presolve'],r['direct_presolve'])]
        verify_geometry(native[0],native[1],q['width_mm'])
        if native_board(native[1])!=native_board(native[2]):raise ValueError('Changed direct-mesh geometry')
        dr=read(r['direct_release']);log=read(r['direct_log']);dg=read(r['direct_readback'])
        og=read(parent['readback'])
        if (not dr['decision'].get('token') or dr['decision']['selected_action']!='verify_outer_direct' or pins[receipt] not in dr['inputs'].values()
            or dr['parent_sha256']!=pins[r['project']] or log['final_sha256']!=pins[r['direct_project']] or dg['presolve_sha256']!=pins[r['direct_presolve']]
            or log['errors'] or not dg['pass'] or not dr['released_at']<=dg['checked_at']<=log['solve_start']<=log['solve_end']
            or dg['frequency_mhz']!=q['frequency_mhz'] or dg['adapt_mhz']!=q['adapt_mhz']
            or {k:v['world_mm'] for k,v in dg['resolved_load_lines'].items()}!={k:v['world_mm'] for k,v in og['resolved_load_lines'].items()}):
            raise ValueError('Direct-point model, release or saved load references differ')
        require_convergence(path_for(r['direct_convergence']),target=.01,require_current=True)
        prof=path_for(r['direct_profile']).read_text(errors='replace')
        if not all(s in prof for s in ('Discrete HFSS Frequency Sweep','Normal Completion')):raise ValueError('Incomplete direct sweep')
        f0,oldmat=network(path_for(parent['parent_export']),2)
        np.testing.assert_allclose(f0,f,rtol=0,atol=1e-9)
        z0.append(oldmat);z1.append(m)
        d0.append(direct_matrix(path_for(parent['export']),q['frequency_mhz']))
        d1.append(direct_matrix(path_for(r['direct_export']),q['frequency_mhz']))
        proof.append(dict(original=parent,trial=r))
    mhz=np.rint(1000*f).astype(int).tolist()
    def powers(z):return abs(np.asarray(z)[:,:,1,0])**2
    oldp,newp=powers(z0),powers(z1)
    oldm,newm=full_metrics(oldp,mhz),full_metrics(newp,mhz)
    dm,nm=powers(d0),powers(d1)
    points=[]
    for j,m in enumerate(q['frequency_mhz']):
        k=mhz.index(m)
        baseline=float(dm[2,j]-dm[1,j]);trial=float(nm[2,j]-nm[1,j])
        shift=float(newp[2,k]-newp[1,k]-(oldp[2,k]-oldp[1,k]))
        check=resolved_change(shift,trial-baseline)
        points.append(dict(mhz=m,original=baseline,trial=trial,original_power=dm[:,j].tolist(),trial_power=nm[:,j].tolist(),comparison=check))
    local=next(r for r in points if r['mhz']==q['adapt_mhz'])
    retain=(newm['worst_margin']>oldm['worst_margin'] and newm['center_middle_error']<=oldm['center_middle_error']
        and newm['high_floor']>=oldm['high_floor'] and newm['low_error']<=oldm['low_error'] and local['comparison']['direction']=='improved')
    return dict(case_id=case['id'],evidence=proof+[dict(original=by_role['fixture_reference'],trial=by_role['fixture_trial']),dict(original=by_role['fine_reference'],trial=by_role['fine_trial'])],
        observed=dict(code=q['code'],width_mm=q['width_mm'],matched=matched,matched_fine=fine,matched_resolution=resolution,original=oldm,trial=newm,direct=points,
        center_phase_delta_deg=np.angle(np.array(z1)[:,100,1,0]*np.array(z0)[:,100,1,0].conj(),deg=True).tolist(),retain=retain))
