"""Independently check the minimum absolute high-command output on both previously solved boards."""
from hub.rag.corpus import path_for
import numpy as np
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_minimum import comparison_grid
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_missing_extrema import replay_samples,read

def high_traces(parent,hardware):
    high,=[r for r in parent['details']['native_runs'] if r['level']=='high']
    base,=[r['baseline'] for r in hardware['details']['native_runs'] if r['level']=='high']
    return [(base['full_project'],base['full_export']),(high['project'],high['export'])]

def propose(audit,parent,hardware,outcome):
    original_form=read(audit['details']['single_feed_extrema'])['proposal']
    if audit['details']['reference_case']!=parent['id'] or parent['details']['hardware_case']!=hardware['id'] or audit['id']!=outcome['case_id']:
        raise ValueError('Mismatched geometry and limiting-point study')
    grid=list(range(3100,3901,4))
    evidence=high_traces(parent,hardware)
    power=[abs(direct_matrix(path_for(s),grid)[:,1,0])**2 for _,s in evidence]
    neighborhood,centers=comparison_grid(grid,*power,[])
    known=outcome['observed']['frequency_mhz'];missing=sorted(set(neighborhood)-set(known))
    anchors=original_form['anchors']
    plan=None
    if missing:
        plan=dict(test='audit_absolute_high_floor',states=[r for r in original_form['states'] if r['level']=='high'],
                  source_grid=original_form['source_grid'],existing_mhz=known,minimum_mhz=centers,missing_mhz=missing,anchors=anchors,
                  mhz=sorted(set(missing+anchors)),criterion='Check both high-state absolute output minima and adjacent samples at matching frequencies on the independently adapted meshes. Report local and global changes independently of the high-minus-middle criterion.')
    return dict(case_id=audit['id'],evidence=[dict(project=p,export=s) for p,s in evidence],observed=dict(full_minimum_mhz=centers,sweep_minimum=[float(min(v)) for v in power],already_sampled_mhz=known),proposal=plan)

def assess(case,audit,parent,hardware,outcome):
    form=case['details']['high_floor_study'];q=read(form)['proposal']
    proposed=propose(audit,parent,hardware,outcome)
    if q!=proposed['proposal'] or read(form)['case_id']!=audit['id']:raise ValueError('Changed physical high-floor selection')
    grid,signals,additional=replay_samples(case,parent,form,q)
    previous=outcome['observed']['rows']
    old=[{r['mhz']:r[m]['high']['output'] for r in previous} for m in ('original','trial')]
    for idx,mode in enumerate(('original','trial')):
        for f,p in zip(grid,abs(signals[mode,'high'][:,1,0])**2):
            if f in old[idx]:np.testing.assert_allclose(old[idx][f],p,atol=1e-9,rtol=0)
            else:old[idx][f]=float(p)
    grid=sorted(old[0])
    if grid!=sorted(old[1]) or not set(q['minimum_mhz'])<=set(grid):raise ValueError('Incomplete shared high-floor sampling')
    sweep_grid=list(range(3100,3901,4));sampled=[np.array([d[f] for f in grid]) for d in old];direct_floor=[float(min(t)) for t in sampled]
    wide=[abs(direct_matrix(path_for(s),sweep_grid)[:,1,0])**2 for _,s in high_traces(parent,hardware)]
    margins=proposed['observed']['sweep_minimum'];verdict=resolved_change(margins[1]-margins[0],direct_floor[1]-direct_floor[0])
    rows=[]
    for j,f in enumerate(grid):
        k=sweep_grid.index(f);sw=[float(v[k]) for v in wide];dd=[float(v[j]) for v in sampled]
        rows.append(dict(mhz=f,sweep=sw,direct=dd,change=resolved_change(sw[1]-sw[0],dd[1]-dd[0])))
    return dict(case_id=case['id'],evidence=additional+proposed['evidence'],observed=dict(full_minimum_mhz=q['minimum_mhz'],full_minimum=margins,direct_minimum_mhz=[grid[int(v.argmin())] for v in sampled],direct_minimum=direct_floor,rows=rows,minimum_resolution=verdict))
