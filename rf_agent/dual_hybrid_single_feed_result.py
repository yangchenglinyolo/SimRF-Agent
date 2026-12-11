"""Replay native one-sided feed geometry, two independent meshes and matched-drive fields."""
import numpy as np
from hub.rag import corpus
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_loadfeed import LEVELS,gains
from .dual_hybrid_loadfeed_result import summarize
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_single_feed import verify_feed
from .dual_hybrid_branch_fields import branch_record
from .dual_hybrid_branch_power import power_balance
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_shunt_valleys import read
from .native_field_storage import require_full_field_points

def compare(full, direct, grid, points):
    """Locate limits independently on each grid; report coverage before accepting a candidate."""
    p=abs(np.asarray(full)[:,:,:,1,0])**2
    d=abs(np.asarray(direct)[:,:,:,1,0])**2
    if p.shape!=(2,3,len(grid)) or d.shape!=(2,3,len(points)) or any(f not in grid for f in points):
        raise ValueError('Expected complete paired low, middle, high data on nested grids')
    summary=[summarize(v,grid) for v in p]
    changes=gains(*summary)
    margins=d[:,2]-d[:,1]
    tested=[points[int(v.argmin())] for v in margins]
    sample=[float(v.min()) for v in margins]
    minima=resolved_change(changes['band_margin'],sample[1]-sample[0])
    required=set()
    for row in summary:
        pos=grid.index(row['worst_mhz'])
        required.update(grid[max(0,pos-1):pos+2])
    missing=sorted(required-set(points))
    budgets=[power_balance(m[1],m[2]) for m in direct]
    by_freq=[]
    for i,f in enumerate(points):
        j=grid.index(f);sweep=p[:,2,j]-p[:,1,j]
        resolution=resolved_change(float(sweep[1]-sweep[0]),float(margins[1,i]-margins[0,i]))
        by_freq.append(dict(mhz=f,original=budgets[0][i],trial=budgets[1][i],resolution=resolution))
    center=grid.index(3500)
    shift=np.angle(full[1][:,center,1,0]*full[0][:,center,1,0].conj(),deg=True)
    keep=bool(not missing and minima['direction']=='improved' and all(v>=0 for v in changes.values()))
    return dict(original=summary[0],trial=summary[1],gains=changes,paired_minimum=minima,direct_minimum=sample,direct_minimum_mhz=tested,
                missing_minimum_neighbors_mhz=missing,direct=by_freq,center_phase_delta_deg=shift.tolist(),retain=keep)

def assess(case,parent,hardware):
    conf=case['details'];pins=case['file_sha256'];form=conf['single_feed_trial'];saved=read(form);q=saved['proposal']
    if saved['case_id']!=parent['id'] or q['test']!='change_one_absorber_feed' or conf['hardware_case']!=hardware['id']:raise ValueError('Wrong selection or original hardware')
    rr={r['level']:r for r in conf['native_runs']}
    ctl=conf['matched_controls'];controls={r['level']:r for r in ctl['native_runs']}
    corpus.check_native_runs(dict(ctl,files=conf['files']),3)
    old={r['level']:r['baseline'] for r in hardware['details']['native_runs']}
    if len(rr)!=3 or len(controls)!=3 or set(rr)!=set(LEVELS) or set(controls)!=set(LEVELS):raise ValueError('Incomplete triplet')
    grid=list(range(3100,3901,4));points=q['frequency_mhz'];full=[[],[]];direct=[[],[]];fields=[];evidence=[]
    for label,item in zip(LEVELS,q['arms']):
        r,c,o=rr[label],controls[label],old[label]
        rel,g,s=[read(r[k]) for k in ('release','readback','log')]
        cfg=read(r['configuration']);og=read(o['full_gate']);og2=read(o['discrete_gate'])
        if (item['level']!=label or cfg['parent']!=item['arm'] or cfg['code']!=119 or cfg['r_ohm']!=50 or g['loads']!=og['loads']
            or g['source_sha256']!=og['source_sha256'] or g['control_pair']!=[12,item['b_v']] or g['side']!=q['side'] or g['load_feed_mm']!=q['trial_mm'] or len(g['exterior_faces'])!=6 or any(min(v)<=0 for v in g['contact_faces'].values())
            or not rel['decision'].get('token') or rel['decision']['selected_action']!=q['test'] or rel['plan']!=q or rel['parent_sha256']!=hardware['file_sha256'][o['full_project']]
            or not {pins[form],hardware['file_sha256'][o['full_snapshot']],hardware['file_sha256'][o['discrete_export']]}<=set(rel['inputs'].values())
            or not g['pass'] or s['errors'] or s['final_sha256']!=pins[r['project']] or g['presolve_sha256']!=pins[r['presolve']] or g['parent_snapshot_sha256']!=og['presolve_sha256']
            or not rel['released_at']<=g['checked_at']<=s['solve_start']<=s['direct_end']<=s['solve_end']):raise ValueError('Invalid intervention or solve timeline')
        rc,gc,sc=[read(c[k]) for k in ('release','readback','log')]
        if (sc['errors'] or not gc['pass'] or not rc['decision']['token'] or rc['decision']['selected_action']!='sample_single_feed_control'
            or rc['mhz']!=points or rc['parent_sha256']!=hardware['file_sha256'][o['discrete_project']]
            or not rc['mesh_sha256']==sc['mesh']==gc['mesh']==pins[c['mesh']] or pins[c['presolve']]!=gc['presolve_sha256']
            or not rc['released_at']<=gc['checked_at']<=sc['solve_start']<=sc['solve_end']):raise ValueError('Independent control mesh changed')
        require_convergence(path_for(r['convergence']),target=.02,require_current=True)
        require_convergence(path_for(r['direct_conv']),target=.01,require_current=True)
        require_convergence(path_for(c['convergence']),target=.01,require_current=True)
        if 'Interpolating sweep converged and is passive' not in path_for(r['profile']).read_text(errors='replace') or any('Discrete HFSS Frequency Sweep' not in path_for(k).read_text(errors='replace') for k in (r['direct_prof'],c['profile'])):raise ValueError('Missing native profile')
        raw0=path_for(o['full_snapshot']).read_bytes().decode('latin1');raw=path_for(r['presolve']).read_bytes().decode('latin1');rawc=path_for(c['presolve']).read_bytes().decode('latin1')
        verify_feed(raw0,raw,q['side'],q['delta_mm'])
        for mode,source,raw_model,sweep in [('original',c,rawc,'LoadFields'),('trial',r,raw,'Spot')]:
            require_full_field_points(raw_model,sweep,q['field_mhz'])
            mat=direct_matrix(path_for(source['export' if mode=='original' else 'direct']),points)
            j=0 if mode=='original' else 1;direct[j].append(mat)
            full[j].append(direct_matrix(path_for(o['full_export'] if mode=='original' else r['export']),grid))
            if mode=='original':
                original_grid=og2['frequency_mhz'];control=direct_matrix(path_for(o['discrete_export']),original_grid)
                for k in ('before','after'):np.testing.assert_allclose(direct_matrix(path_for(c[k]),original_grid),control,rtol=0,atol=1e-12)
                for f in set(points)&set(original_grid):np.testing.assert_allclose(mat[points.index(f)],control[original_grid.index(f)],atol=1e-6,rtol=0)
            if label=='low':continue
            ex=read(source['field_record']);locations={k:path_for(v) for k,v in source['surfaces'].items()}
            if ex['errors'] or not ex['finished'] or ex['sources']!=[1,0] or ex['ref_ohm']!=50 or ex['point_mhz']!=q['field_mhz'] or ex['arm']!=source['arm'] or set(locations)!=set(ex['exports']):raise ValueError('Incomplete matched-drive fields')
            from .dual_hybrid_stage_power import read_lines
            for tag,line in ex['lines'].items():
                expected=og2['resolved_load_lines'][tag]['world_mm'] if mode=='original' else read_lines(raw,tag,("BoundType='Lumped RLC'",))
                np.testing.assert_allclose(line['world_mm'],expected,atol=1e-7,rtol=0)
            if len(ex['lines'])!=8:raise ValueError('Incomplete branch coordinates')
            for f in q['field_mhz']:
                fields.append(dict(mode=mode,level=label,**branch_record(locations,dict(resolved_load_lines=ex['lines']),raw_model,f,mat[points.index(f)])))
        evidence.append(dict(level=label,control_project=c['project'],control_s2p=c['export'],baseline_full=o,trial_project=r['project'],trial_full=r['export'],trial_direct=r['direct']))
    observed=compare(np.asarray(full),np.asarray(direct),grid,points);observed.update(side=q['side'],delta_mm=q['delta_mm'],fields=fields)
    return dict(case_id=case['id'],observed=observed,evidence=evidence)
