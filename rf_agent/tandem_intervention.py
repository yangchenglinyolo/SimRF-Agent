"""Select a single physical branch-family change and evaluate it against the two fixed bias endpoints."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .tandem_terminal_audit import a_admittances,load_response,replay
from tools.hfss.hfss_evidence import read_snp


def conditional_share(z0,zm,z1):
    a=abs(np.asarray(zm)-z0);b=abs(z1-np.asarray(zm));total=a+b
    if not np.isfinite(total).all() or np.min(total)<1e-12:raise ValueError('No resolved complex transfer contrast')
    return a/total


def propose(case):
    proof=replay(case);details=case['details'];a=details['tandem_terminal_audit']
    if not proof['prediction']['model_only_exceeds_7_mhz']:raise ValueError('The registered reduced model has no excess-step bin')
    runs=details['native_runs']
    cfg=[json.loads(path_for(r['configuration']).read_bytes()) for r in runs]
    f,s,_=read_snp(path_for(a['six']),6)
    with np.load(path_for(a['bank']),allow_pickle=False) as bank:
        g=[bank['terminations'][a['level'],c['code']].copy() for c in cfg]
        ff=bank['f']
    np.testing.assert_allclose(ff,f,rtol=0,atol=1e-9)
    y0,y1=[a_admittances(c,ff) for c in cfg]
    mixed=g[0].copy()
    adm=y1[:,0]+y0[:,1]
    mixed[:,:2]=((1-50*adm)/(1+50*adm))[:,None]
    states=[load_response(s,t)[0][:,1,0] for t in [g[0],mixed,g[1]]]
    share=conditional_share(*states)
    idx=[0,25,50]
    return dict(case_id=case['id'],observed=proof['observed'],evidence=proof['evidence'],
        prediction=dict(notice='电路级预测，未经 HFSS 验证',direct_mhz=[3400,3500,3600],conditional_A0_share=share[idx].tolist(),
                        first_step_deg=np.angle(states[1]*states[0].conj(),deg=True)[idx].tolist()),
        proposal=dict(action='isolate_A0_pair',reference_codes=[c['code'] for c in cfg],
            changed_sheets=['ALoad0A0','ALoad1A0'],fixed_A_sheets=['ALoad0A1','ALoad1A1'],
            a0_v=cfg[1]['a_v'],a1_v=cfg[0]['a_v'],b_v=cfg[0]['b_v'],adaptive_mhz=3400,decision_mhz=3400,
            reference_projects=[r['project'] for r in runs],reference_exports=[r['export'] for r in runs],
            observable='Magnitude of the first complex S21 change divided by the sum of the two successive change magnitudes.',
            interpretation='Compare code 8, A0-only, then code 9. The second increment is conditional on the first change. A share above 0.5 means the A0-first change is larger on this path.'),
        scope='One extra native solve on an intermediate diagnostic command. Its two A-family biases need not be independently accessible on the eventual product.')

