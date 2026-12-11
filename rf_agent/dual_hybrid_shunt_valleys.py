"""Check both loaded-power minima after a fixed component moves the limiting frequency."""
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_minimum import comparison_grid
from .dual_hybrid_point_audit import direct_matrix

def read(k):
    return json.loads(path_for(k).read_bytes())

def propose(parent):
    rows={r['level']:r for r in parent['details']['native_runs']}
    grid=list(range(3100,3901,4))
    anchors=[3316,3500]
    curves=[];states=[];evidence=[]
    for mode in ('original','trial'):
        values=[]
        for level in ('middle','high'):
            r=rows[level];old=r['baseline']
            if mode=='original':
                project,export=old['discrete_project'],old['discrete_export']
                full,ff=old['full_project'],old['full_export']
                freqs=read(old['discrete_plan'])['frequency_mhz']
            else:
                project,export=r['project'],r['direct']
                full,ff=project,r['export']
                freqs=read(r['readback'])['direct_mhz']
            if any(k not in freqs for k in anchors):raise ValueError('Missing native anchors')
            direct_matrix(path_for(export),freqs)
            values.append(abs(direct_matrix(path_for(ff),grid)[:,1,0])**2)
            states.append(dict(arm=r['arm'],mode=mode,level=level,source_grid=freqs,project_sha256=parent['file_sha256'][project],export_sha256=parent['file_sha256'][export]))
            evidence.append(dict(mode=mode,level=level,project=full,export=ff,direct_project=project,direct_export=export))
        curves.append(values[1]-values[0])
    points,valleys=comparison_grid(grid,*curves,anchors)
    return dict(case_id=parent['id'],evidence=evidence,observed=dict(sweep=[[float(v[grid.index(f)]) for f in points] for v in curves]),proposal=dict(test='audit_fixed_shunt_valleys',criterion='Recompute both sweep extrema and their two neighbors on the unchanged 3.316 GHz adaptive meshes. Report minima only among the selected direct frequencies and compare the signed margins at common frequencies.',mhz=points,minimum_mhz=valleys,anchors=anchors,states=states))

def assess(case,parent,*,compare_minima=False):
    baseline=propose(parent);q=baseline['proposal'];conf=case['details'];pins=case['file_sha256']
    form=conf['fixed_shunt_minima'];saved=read(form)
    if saved['proposal']!=q or saved['case_id']!=parent['id']:raise ValueError('Different frozen minimum selection')
    runs={(r['mode'],r['level']):r for r in conf['native_runs']}
    if len(runs)!=4 or len(conf['native_runs'])!=4:raise ValueError('Missing native profiles')
    power={};evidence=[]
    for item in q['states']:
        key=item['mode'],item['level'];r=runs[key]
        rel,g,s=[read(r[k]) for k in ('release','readback','log')]
        if (not g['pass'] or s['errors'] or not rel['decision']['token'] or rel['decision']['selected_action']!=q['test']
            or g['mhz']!=q['mhz'] or not rel['released_at']<=g['checked_at']<=s['solve_start']<=s['solve_end']
            or rel['inputs'].get(rel['original_mesh'])!=pins[r['mesh']] or not g['mesh']==s['mesh']==pins[r['mesh']]==rel['mesh_sha256']
            or pins[form] not in rel['inputs'].values() or rel['parent_sha256']!=item['project_sha256']
            or pins[r['parent_export']]!=item['export_sha256'] or g['presolve_sha256']!=pins[r['presolve']] or s['final_sha256']!=pins[r['project']]):
            raise ValueError('Independent grid evidence changed')
        require_convergence(path_for(r['convergence']),target=.01,require_current=True)
        grid=item['source_grid'];old=direct_matrix(path_for(r['parent_export']),grid)
        for k in ('before','after'):np.testing.assert_allclose(direct_matrix(path_for(r[k]),grid),old,atol=1e-12,rtol=0)
        mat=direct_matrix(path_for(r['export']),q['mhz'])
        for f in q['anchors']:np.testing.assert_allclose(mat[q['mhz'].index(f)],old[grid.index(f)],atol=1e-6,rtol=0)
        if 'Discrete HFSS Frequency Sweep' not in path_for(r['profile']).read_text(errors='replace'):raise ValueError('Missing direct solve profile')
        power[key]=abs(mat[:,1,0])**2
        evidence.append({k:r[k] for k in ('mode','level','project','export','mesh','readback')})
    direct=[power[m,'high']-power[m,'middle'] for m in ('original','trial')]
    a,b=direct;x,y=np.asarray(baseline['observed']['sweep'])
    rows=[dict(mhz=f,original=float(a[i]),trial=float(b[i]),sweep_original=float(x[i]),sweep_trial=float(y[i]),resolution=resolved_change(float(y[i]-x[i]),float(b[i]-a[i]))) for i,f in enumerate(q['mhz'])]
    observed=dict(rows=rows,sweep_minimum_mhz=q['minimum_mhz'],direct_minimum_mhz=[q['mhz'][int(v.argmin())] for v in direct],direct_minimum=[float(min(v)) for v in direct],sweep_minimum=[float(min(v)) for v in (x,y)])
    if compare_minima:
        observed['minimum_resolution']=resolved_change(float(y.min()-x.min()),float(b.min()-a.min()))
        observed['direct_frequency_set_mhz']=q['mhz']
        observed['scope']='The discrete minimum is taken over the common measured points only. The reported sweep minimum is taken over the original 201-point sweep.'
    return dict(case_id=case['id'],observed=observed,evidence=evidence)
