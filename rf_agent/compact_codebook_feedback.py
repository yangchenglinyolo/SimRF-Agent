"""Replay quantized command retiming and choose a measurable threshold-crossing experiment."""
import csv
import json
import numpy as np
from hub.rag.corpus import digest,path_for
from .robust_voltage_steps import interval_evidence,repair_tier
from .voltage_step_margin import VoltageStepSearch
from .fixed_step_feedback import metrics
from .dual_hybrid_interstage import same_observations


def disk_radius(before,after,angle_margin):
    """Maximum common absolute complex perturbation before the two angles consume this margin."""
    theta=np.deg2rad(angle_margin)
    a,b=np.abs(before),np.abs(after)
    return a*b*np.sin(theta)/np.sqrt(a*a+b*b+2*a*b*np.cos(theta))


def witness(initial,revised,indices):
    """Prefer the old/new crossing surviving the largest absolute error at every assumed capacitance."""
    candidates=[]
    for f in indices:
        a=initial[:,:,:-1,f];b=initial[:,:,1:,f]
        c=revised[:,:,:-1,f];d=revised[:,:,1:,f]
        old=np.angle(b*a.conj(),deg=True);new=np.angle(d*c.conj(),deg=True)
        qualifies=((old>7)&(new>0)&(new<7)).all(axis=0)
        for tier,idx in zip(*np.where(qualifies)):
            i=(slice(None),tier,idx)
            margin=np.minimum(disk_radius(a[i],b[i],old[i]-7),
                              disk_radius(c[i],d[i],np.minimum(new[i],7-new[i])))
            candidates.append(dict(tier=('lo','hi')[tier],first=int(idx),frequency_index=int(f),frequency_mhz=3400+2*int(f),
                old_deg=old[i].tolist(),new_deg=new[i].tolist(),minimum_radius=float(margin.min()),
                min_magnitude=float(np.min(abs(np.array([a[i],b[i],c[i],d[i]]))))))
    if not candidates:return None
    return max(candidates,key=lambda r:(r['minimum_radius'],r['min_magnitude'],-r['first']))


def replay(card):
    s=card['details']['compact_codebook']
    load=lambda key:json.loads(path_for(s[key]).read_bytes())
    result=load('result');freeze=load('selection');old=load('original_freeze')['plan']
    if (digest(path_for(s['signals']))!=result['bank_sha256'] or digest(path_for(s['selection']))!=result['selection_sha256']
            or digest(path_for(s['protocol']))!=freeze['decision']['protocol_sha256']
            or not load('protocol')['registered_at']<=freeze['selected_at']):
        raise ValueError('Native bank and registered revision are not linked')
    for p,ref in s['pinned_inputs'].items():
        if digest(path_for(ref))!=load('protocol')['spec']['pins'][p]:raise ValueError('Calibration input changed')
    for original,local in s['ads_files'].items():
        if digest(path_for(local['file']))!=local['sha256']:raise ValueError('Changed native ADS file '+original)
    pick=freeze['decision'];scores={};keys=[result_key.rsplit('_',1)[0] for result_key in result['scores'] if result_key.endswith('_original')]
    keys.sort()
    with np.load(path_for(s['scan'])) as data,np.load(path_for(s['signals'])) as signals:
        for i,t in enumerate(('lo','hi')):
            g,b,z=[data[t+k] for k in ('_grid_cv','_base_cv','_scan')]
            if not same_observations(interval_evidence(g,b,z),old['intervals'][t]) or not same_observations(repair_tier(g,b,z,t),old['selection'][t]):
                raise ValueError('Earlier strict-ceiling experiment differs')
            opt=VoltageStepSearch(g,b,z,t,[0,18,127])
            if opt.minimum_limit()!=pick['minimum_deg_by_tier'][t]:raise ValueError('Best step on the centidegree grid differs')
            for name,limit in [('fewest',7.),('margin',pick['minimum_common_deg'])]:
                selected=opt.select(limit)
                if not same_observations(selected,pick['tables'][name][t]):raise ValueError('Optimal frozen commands differ')
                book=path_for(s['books'][name])
                if digest(book)!=result['codebooks_sha256'][name]:raise ValueError('Voltage table changed')
                with book.open(encoding='utf-8-sig',newline='') as handle:
                    rows=[r for r in csv.DictReader(handle) if r['tier']==t]
                np.testing.assert_array_equal(np.rint([float(r['A_V'])*100 for r in rows]),selected['centivolts'])
                np.testing.assert_allclose([float(r['B_V']) for r in rows],old['bias_B'][t],rtol=0,atol=1e-12)
                for j,key in enumerate(keys):
                    np.testing.assert_allclose(signals[key+'_'+name][i,:,::2],z[j,np.array(selected['centivolts'])-g[0]],rtol=0,atol=2e-7)
        baseline=np.array([signals[k+'_original'] for k in keys]);revised=np.array([signals[k+'_margin'] for k in keys])
        target=witness(baseline,revised,[0,50,100])
        if not same_observations(target,load('witness')['selection']):raise ValueError('The physical test selection differs')
        for name in ('original','fewest','margin'):
            rows=[]
            for k in keys:
                z=signals[k+'_'+name]
                for part,samples in [('development',z[:,:,::2]),('interleaved',z[:,:,1::2]),('all',z)]:
                    m=metrics(samples);r=result['scores'][k+'_'+name][part]
                    if not same_observations(m,{a:r[a] for a in m}):raise ValueError('Independent sample check differs')
                rows.append(dict(result['scores'][k+'_'+name]['all']))
            scores[name]=dict(min_pass=min(r['passed'] for r in rows),min_span=min(r['span'] for r in rows),
                max_step=max(r['max_step'] for r in rows),switch_peak=max(r['max_switch'] for r in rows),
                low_peak=max(r['largest_low_power'] for r in rows),high_floor=min(r['high_range'][0] for r in rows),
                high_peak=max(r['high_range'][1] for r in rows),gap_floor=min(r['minimum_signed_gap'] for r in rows))
    return dict(case_id=card['id'],observed=dict(notice=result['notice'],status='circuit_candidate',scores=scores,
        minimum_common_deg=pick['minimum_common_deg'],changes={n:[len(v[t]['edits']) for t in ('lo','hi')] for n,v in pick['tables'].items()},
        original_intervals=old['intervals'],witness=target),evidence=[s[k] for k in ('protocol','selection','signals','scan','result','witness')]+list(s['books'].values()))
