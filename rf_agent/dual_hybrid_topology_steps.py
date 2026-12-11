"""Select and independently replay an adjacent-code probe on an existing two-section board."""
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_point_audit import direct_matrix


def read(key):
    return json.loads(path_for(key).read_bytes())


def propose(case):
    details=case['details']
    screen=read(details['seven_topology_screen'])
    budget=read(details['voltage_step_budget'])
    if budget['source_sha256']!=case['file_sha256'][details['seven_topology_screen']]:
        raise ValueError('Budget and voltage table have different sources')
    winner=min(screen['rows'],key=lambda r:r['center_selected']['peak_step_deg'])
    candidate=winner['center_selected']
    table=winner['selected_a_v']
    codes=candidate['limiting_codes']
    level=candidate['limiting_level']
    ref,=[r for r in details['native_runs'] if r['code']==0 and r['level']==level]
    cfg=read(ref['configuration'])
    if (len(table)!=128 or np.any(np.diff(table)<=0) or codes[1]!=codes[0]+1
            or cfg['ads_cell']!=winner['cell'] or cfg['variant']!='two_section'
            or screen['selected_at_mhz']!=3500 or cfg['la1_nh']!=screen['l1_nh']
            or screen['reference_b_v'][['lower','upper'].index(level)]!=cfg['state_b']
            or winner['dataset_sha256'] not in case['file_sha256'].values()
            or winner['netlist_sha256'] not in case['file_sha256'].values()):
        raise ValueError('Candidate differs from verified physical topology or frozen biases')
    return dict(case_id=case['id'],observed=dict(parent_code=ref['code'],parent_bias_v=[cfg['state_a'],cfg['state_b']],
                center_width_mm=cfg['center_width_mm']),evidence=[{k:ref[k] for k in ('project','export','readback','convergence')}],
                prediction=dict(notice=screen['notice'],signed_step_deg=candidate['signed_step_deg']),
                proposal=dict(test='registered_topology_adjacent_commands',codes=codes,a_v=[table[i] for i in codes],
                    level=level,b_v=cfg['state_b'],center_width_mm=cfg['center_width_mm'],cell=cfg['ads_cell'],
                    l1_nh=cfg['la1_nh'],parent=cfg['design'],adapt_mhz=candidate['limiting_mhz'],max_delta_s=.01,
                    direct_mhz=[3400,3500,3600],limit_deg=screen['limit_deg']))


def replay(case, plan_key='seven_topology_probe', *, proposal=None, include_balance=False):
    d=case['details']
    if proposal is None:
        proposal=read(d[plan_key])['proposal']
    codes=proposal['codes'];frequency=proposal['direct_mhz'];z={};reflected={};evidence=[]
    for run in d['native_runs']:
        c=run['code']
        cfg,g,log,release=[read(run[k]) for k in ('configuration','readback','log','release')]
        expected=[proposal['a_v'][codes.index(c)],proposal['b_v']]
        if (c in z or cfg['code']!=c or cfg['ads_cell']!=proposal['cell'] or g['control_pair']!=expected
                or g['topology']['center_width_mm']!=proposal['center_width_mm'] or g['topology']['phase_rungs']!=3
                or g['physical_la1_nh']!=proposal['l1_nh'] or g['adapt_mhz']!=proposal['adapt_mhz']
                or g['target_delta_s']!=proposal['max_delta_s'] or g['direct_mhz']!=frequency
                or not g['pass'] or log['errors'] or not release['decision'].get('token')
                or not release['released_at']<=g['checked_at']<=log['solve_start']<=log['solve_end']
                or case['file_sha256'][run['project']]!=log['final_sha256']
                or case['file_sha256'][run['presolve']]!=g['presolve_sha256']):
            raise ValueError('Topology bias pair differs from M3 or M4 release')
        require_convergence(path_for(run['convergence']),target=proposal['max_delta_s'],require_current=True)
        native=direct_matrix(path_for(run['export']),frequency)
        z[c]=native[:,1,0]
        reflected[c]=abs(native[:,0,0])**2
        evidence.append({k:run[k] for k in ('code','project','export','readback','convergence')})
    if set(z)!=set(codes) or min(float(np.min(abs(v))) for v in z.values())<1e-12:
        raise ValueError('Missing or undefined adjacent-code transfer')
    a,b=(z[c] for c in codes)
    rows=[dict(mhz=f,signed_step_deg=float(step),passes_magnitude=bool(abs(step)<=proposal['limit_deg']+1e-9),
               reverse=bool(step<0),power=[float(abs(a[j])**2),float(abs(b[j])**2)])
          for j,(f,step) in enumerate(zip(frequency,np.angle(b*a.conjugate(),deg=True),strict=True))]
    if include_balance:
        for j,row in enumerate(rows):
            row['reflected_power']=[float(reflected[c][j]) for c in codes]
            row['unaccounted_power']=[1-r-t for r,t in zip(row['reflected_power'],row['power'],strict=True)]
    return dict(case_id=case['id'],observed=dict(rows=rows,full_128=False,joint_accepted=False),evidence=evidence,proposal=proposal)
