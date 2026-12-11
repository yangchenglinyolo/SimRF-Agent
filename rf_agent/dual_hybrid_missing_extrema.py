"""Audit only missing points of moved extrema, keeping the already measured complex matrices and meshes."""
import numpy as np
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_shunt_valleys import read
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence

def propose(case, outcome):
    observed=outcome['observed'];conf=case['details']
    if outcome['case_id']!=case['id']:raise ValueError('Mismatched physical result')
    missing=observed['missing_minimum_neighbors_mhz']
    if not missing:return dict(case_id=case['id'],evidence=outcome['evidence'],observed=dict(coverage='complete'),proposal=None)
    anchors=[3316,3500];old_grid=[v['mhz'] for v in observed['direct']]
    if not set(anchors)<=set(old_grid) or set(old_grid)&set(missing):raise ValueError('New frequencies or anchors are inconsistent')
    rows=[]
    for mode,records in [('original',conf['matched_controls']['native_runs']),('trial',conf['native_runs'])]:
        for r in records:
            if r['level']=='low':continue
            source=r['export' if mode=='original' else 'direct']
            rows.append(dict(mode=mode,arm=r['arm'],level=r['level'],project_sha256=case['file_sha256'][r['project']],export_sha256=case['file_sha256'][source]))
    return dict(case_id=case['id'],evidence=outcome['evidence'],observed=dict(sweep_minimum_mhz=[observed[k]['worst_mhz'] for k in ('original','trial')]),
        proposal=dict(test='complete_moved_minimum_neighbors',states=rows,missing_mhz=missing,anchors=anchors,source_grid=old_grid,mhz=sorted(set(missing+anchors)),criterion='Add only unmeasured neighbors and repeat two existing anchors. Merge identical-frequency S parameters without averaging, compare extrema and channel changes on the common direct set.'))

def assess(case,parent,initial):
    conf=case['details'];pins=case['file_sha256'];form=conf['single_feed_extrema'];q=read(form)['proposal']
    if q!=propose(parent,initial)['proposal']:raise ValueError('Frequencies do not reproduce from original extrema')
    grid,signals,evidence=replay_samples(case,parent,form,q)
    from .dual_hybrid_branch_power import power_balance
    budgets=[power_balance(signals[m,'middle'],signals[m,'high']) for m in ('original','trial')]
    frames=[np.array([row['margin'] for row in v]) for v in budgets]
    im=[int(v.argmin()) for v in frames];minima=[float(m[i]) for m,i in zip(frames,im)]
    o=initial['observed'];sweep=o['gains']['band_margin'];res=resolved_change(sweep,minima[1]-minima[0])
    return dict(case_id=case['id'],evidence=evidence,observed=dict(frequency_mhz=grid,new_mhz=q['missing_mhz'],old_sample_minimum=o['direct_minimum'],direct_minimum=minima,direct_minimum_mhz=[grid[i] for i in im],
        extrema_resolution=res,retain=bool(res['direction']=='improved' and all(v>=0 for v in o['gains'].values())),rows=[dict(mhz=f,original=a,trial=b) for f,a,b in zip(grid,*budgets)]))

def replay_samples(case,parent,form,q):
    """Validate each unchanged mesh and retain the parent value at repeated frequencies."""
    conf=case['details'];pins=case['file_sha256']
    signals={};evidence=[];grid=sorted(set(q['source_grid']+q['mhz']));rg={(r['mode'],r['level']):r for r in conf['native_runs']}
    if len(rg)!=len(conf['native_runs']) or set(rg)!={(r['mode'],r['level']) for r in q['states']}:
        raise ValueError('Unmatched native state inventory')
    parent_runs={(mode,r['level']):r for mode,lst in [('original',parent['details']['matched_controls']['native_runs']),('trial',parent['details']['native_runs'])] for r in lst}
    for item in q['states']:
        key=item['mode'],item['level'];r=rg[key];previous=parent_runs[key]
        s,g,rel=[read(r[k]) for k in ('log','readback','release')]
        if (s['errors'] or not g['pass'] or len(g['lines'])!=8 or g['mhz']!=q['mhz'] or not rel['decision']['token'] or rel['decision']['selected_action']!=q['test']
            or rel['parent_sha256']!=item['project_sha256'] or pins[r['parent_export']]!=item['export_sha256'] or not pins[form] in rel['inputs'].values()
            or not rel['mesh_sha256']==s['mesh']==g['mesh']==pins[r['mesh']] or g['presolve_sha256']!=pins[r['presolve']] or s['final_sha256']!=pins[r['project']]
            or not rel['released_at']<=g['checked_at']<=s['solve_start']<=s['solve_end'] or read(previous['field_record'])['lines'].keys()!=g['lines'].keys()):
            raise ValueError('Added frequencies did not retain the original native model')
        for tag,line in read(previous['field_record'])['lines'].items():np.testing.assert_allclose(line['world_mm'],g['lines'][tag],atol=1e-7,rtol=0)
        require_convergence(path_for(r['convergence']),target=.01,require_current=True)
        if 'Discrete HFSS Frequency Sweep' not in path_for(r['profile']).read_text(errors='replace'):raise ValueError('Missing native sweep')
        prior=direct_matrix(path_for(r['parent_export']),q['source_grid'])
        for k in ('before','after'):np.testing.assert_allclose(direct_matrix(path_for(r[k]),q['source_grid']),prior,rtol=0,atol=1e-12)
        new=direct_matrix(path_for(r['export']),q['mhz']);bank=dict(zip(q['source_grid'],prior))
        for f,v in zip(q['mhz'],new):
            if f in bank:np.testing.assert_allclose(v,bank[f],atol=1e-6,rtol=0)
            else:bank[f]=v
        signals[key]=np.array([bank[f] for f in grid]);evidence.append({k:r[k] for k in ('mode','level','project','export','parent_export','mesh')})
    return grid,signals,evidence
