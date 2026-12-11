"""Prospectively test a geometry-derived lumped-sheet impedance scale on a held-out mixed control."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .tandem_terminal_audit import a_admittances,load_response
from .tandem_intervention import conditional_share
from tools.hfss.hfss_evidence import read_snp


def exposed_lengths(site,metal):
    """Lengths along the sheet center, between the copper edges, along the assigned line and on the sheet."""
    x,y,r,t=site['bounds'];a,b=np.asarray(site['current_line']);cy=(y+t)/2
    if not (np.allclose([a[1],b[1]],cy,atol=1e-7,rtol=0) and abs(a[2]-b[2])<1e-8):raise ValueError('Current line misses sheet center')
    spans=[]
    for part in metal:
        left,bottom,right,top=part['bounds']
        if bottom<cy<top and min(r,right)>max(x,left)+1e-8:spans.append((max(x,left),min(r,right),part['net']))
    merged=[]
    for l,u,net in sorted(spans):
        if merged and l<=merged[-1][1]+1e-8:
            if net!=merged[-1][2]:raise ValueError('Short across distinct conductors')
            merged[-1]=(merged[-1][0],max(merged[-1][1],u),net)
        else:merged.append((l,u,net))
    if len(merged)!=2 or abs(merged[0][0]-x)>1e-8 or abs(merged[1][1]-r)>1e-8:raise ValueError('Expected isolated copper lands at both ends')
    if [v[2] for v in (merged if b[0]>a[0] else merged[::-1])]!=site['ends']:raise ValueError('Incorrect land nets')
    gap=merged[1][0]-merged[0][1];line=abs(b[0]-a[0])
    if not 0<gap<line<r-x:raise ValueError('Invalid sheet overlap')
    return [float(v) for v in (gap,line,r-x)]


def replay(case):
    d=case['details'];plan=d['tandem_terminal_audit'];runs=d['native_runs']
    cfg=[json.loads(path_for(r['configuration']).read_bytes()) for r in runs]
    f,s,ports=read_snp(path_for(plan['six']),6);f=np.asarray(f)
    if ports!={i:'P'+str(i) for i in range(1,7)}:raise ValueError('Unknown port order')
    with np.load(path_for(plan['bank']),allow_pickle=False) as b:
        np.testing.assert_allclose(b['f'],f,atol=1e-10,rtol=0)
        controls=[b['terminations'][plan['level'],c['code']].copy() for c in cfg]
        archived=b['board'][plan['level'],[c['code'] for c in cfg]]
    if cfg[0]['lands']!=cfg[1]['lands'] or cfg[0]['board']!=cfg[1]['board']:raise ValueError('Physical geometry differs')
    block=cfg[0];board=block['board'];metal=board['coupon']['rectangles']+board['additions']+block['lands']['pads']
    sizes={v['name']:exposed_lengths(v,metal) for v in block['lands']['sites']}
    spans=np.array(list(sizes.values()))
    if len(spans)!=8 or not np.allclose(spans/spans[:,0:1],spans[0]/spans[0,0],atol=1e-8,rtol=0):
        raise ValueError('Common scaling hypothesis requires the same normalized overlap at all eight sheets')
    k=float(spans[0,0]);alphas=[1.,k/spans[0,1],k/spans[0,2]]
    ys=[a_admittances(c,f) for c in cfg]
    native=[]
    for run in runs:
        ff,m,n=read_snp(path_for(run['export']),2)
        np.testing.assert_allclose(ff,f,rtol=0,atol=1e-10)
        if n!={1:'P1',2:'P2'}:raise ValueError('Reference changed')
        native.append(np.array(m))
    center=np.flatnonzero(np.isclose(f,3.5,rtol=0,atol=1e-10)).item()
    result=[]
    for model,alpha in zip(['unscaled','gap_over_current_line','gap_over_sheet'],alphas):
        matrices=[]
        for j,(a0,a1) in enumerate([(0,0),(1,0),(1,1)]):
            z=50*(1+controls[0])/(1-controls[0])
            z[:,:2]=1/(ys[a0][:,0]+ys[a1][:,1])[:,None]
            term=(alpha*z-50)/(alpha*z+50)
            if alpha==1 and j in (0,2):
                np.testing.assert_allclose(term,controls[j//2],rtol=0,atol=1e-8)
            calc,_=load_response(s,term);matrices.append(calc)
        a,h,b=matrices
        if alpha==1:np.testing.assert_allclose([a[:,1,0],b[:,1,0]],archived,rtol=0,atol=2e-7)
        trans=[m[:,1,0] for m in matrices]
        err=abs(b-native[1])
        result.append(dict(model=model,scale=float(alpha),training_code8_center_error=float(abs(a[center,1,0]-native[0][center,1,0])),
                      code9_rms_s21_error=float(np.mean(err[:,1,0]**2)**.5),code9_full_matrix_rms_error=float(np.mean(err**2)**.5),
                      mixed_s21_ri=np.stack([h[:,1,0].real,h[:,1,0].imag],axis=1).tolist(),
                      mixed_A0_share=conditional_share(*trans).tolist(),
                      phase_step_errors_deg=np.angle((b[:,1,0]*a[:,1,0].conj())*(native[1][:,1,0]*native[0][:,1,0].conj()).conj(),deg=True).tolist()))
    best=min(result,key=lambda v:v['training_code8_center_error'])['model']
    return dict(case_id=case['id'],observed=dict(sheet_lengths_mm=sizes,center_fit_code=cfg[0]['code'],known_check_code=cfg[1]['code']),
        prediction=dict(notice='电路级预测，未经 HFSS 验证',frequency_mhz=np.rint(f*1000).astype(int).tolist(),rows=result,
                        selected_model=best,selection_rule='Minimum complex S21 error at 3.5 GHz for the original code 8 alone.',
                        prospective_target='Complex S21 at 51 frequencies for A0 at code 9, A1 at code 8. No mixed-state field or network enters this calculation.'),
        evidence=[plan['six'],plan['bank'],*[r[k] for r in runs for k in ('project','export','configuration')]],
        scope='Three uniform sheet-impedance hypotheses applied to the loaded six-port. A better fit cannot establish the physical source of the discrepancy.')

