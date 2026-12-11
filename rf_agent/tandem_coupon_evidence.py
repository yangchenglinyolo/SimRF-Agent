"""Independent readback and RF diagnostics for the folded four-port coupon."""
import json
import re
from pathlib import Path

import numpy as np
from tools.hfss.hfss_common import sha256_file
from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal, require_convergence


def presolve(folder):
    folder=Path(folder)
    layout=json.loads((folder/'layout.json').read_bytes())
    rb=json.loads((folder/'readback.json').read_bytes())
    if sha256_file(folder/'presolve.aedt')!=rb['source_sha256'] or any(
            sha256_file(folder/(name+'.png'))!=digest for name,digest in rb['images'].items()):
        raise ValueError('Native model or geometry views changed')
    raw=(folder/'presolve.aedt').read_text('latin1')
    if "conductivity='58000000'" not in raw or "dielectric_loss_tangent='0.0037'" not in raw:
        raise ValueError('Missing copper or substrate loss')
    for term in layout['terminals']:
        name=term['port']
        block=raw.rsplit("$begin '"+name+"'",1)[-1].split("$end '"+name+"'",1)[0]
        if any(t not in block for t in ("BoundType='Lumped Port'","UseIntLine=true","RenormImp='50ohm'","DoDeembed=false")):
            raise ValueError('Saved port boundary differs: '+name)
        coordinates=[]
        for axis in 'XYZ':
            values=re.findall(axis+r"Position='([-+.\deE]+)(?:mm)?'",block)
            coordinates.append([float(v) for v in values])
        x,y=term['xy']
        np.testing.assert_allclose(coordinates,[[x,x],[y,y],[-.7445,.0175]],rtol=0,atol=1e-8)
        if len(set(rb['contacts'][name]['signal_and_ground_faces']))!=2:
            raise ValueError('Missing distinct signal and ground faces for '+name)
    for part in layout['rectangles']:
        np.testing.assert_allclose(rb['bounds'][part['name']],part['bounds'],rtol=0,atol=1e-8)
    section=rb['section'];dim=layout['dimensions_mm']
    for name in ('Core1Upper','Core1Lower'):
        vertices=np.array([p for n,ps in section.items() if n.startswith(name) for p in ps])
        y=(dim['width']+dim['gap'])/2 * (1 if name=='Core1Upper' else -1)
        edges=sorted({round(v,7) for v in vertices[:,1]})
        expected=[c+d for c in (y,y+dim['pitch']) for d in (-dim['width']/2,dim['width']/2)]
        np.testing.assert_allclose(edges,sorted(expected),rtol=0,atol=1e-7)
        np.testing.assert_allclose(sorted(set(vertices[:,2])),[0,.035],atol=1e-8,rtol=0)
    for name,z in [('Substrate',[-.762,0]),('Ground',[-.797,-.762])]:
        heights=sorted({round(p[2],7) for n,ps in section.items() if n.startswith(name) for p in ps})
        np.testing.assert_allclose(heights,z,rtol=0,atol=1e-7)
    return rb


def standalone_metrics(f,s):
    f=np.asarray(f);s=np.asarray(s)
    through=s[:,2,0];coupled=s[:,3,0]
    if np.any(abs(through)<1e-12) or np.any(abs(coupled)<1e-12):raise ValueError('Undefined port phase ratio')
    db=lambda x:20*np.log10(np.maximum(abs(x),1.e-16))
    phase=np.angle(coupled/through,deg=True)
    def extreme(values):
        i=int(np.argmax(values))
        return dict(value=float(values[i]),mhz=int(round(f[i]*1000)))
    return dict(worst_s11_db=extreme(db(s[:,0,0])),worst_s21_isolation_db=extreme(db(s[:,1,0])),
                worst_split_imbalance_db=extreme(abs(db(through)-db(coupled))),
                worst_quadrature_error_deg=extreme(abs(abs(phase)-90)),center_phase_coupled_minus_through_deg=float(phase[np.argmin(abs(f-3.5))]),
                signed_relative_phase_deg=phase.tolist(),through_db=db(through).tolist(),coupled_db=db(coupled).tolist(),
                input_db=db(s[:,0,0]).tolist(),isolated_db=db(s[:,1,0]).tolist())


def assess(model,band,direct,convergence,ads,session):
    if sha256_file(model)!=json.loads(Path(session).read_bytes())['final_sha256']:
        raise ValueError('Native model no longer matches the solved model')
    conv=require_convergence(convergence,target=.02,require_current=True)
    f,s,ports=read_snp(Path(band),4);fd,sd,pd=read_snp(Path(direct),4);fa,sa,pa=read_snp(Path(ads),4)
    expected={i:'P'+str(i) for i in range(1,5)}
    if ports!=expected or pd!=expected or list(pa.values())!=['Input','Isolated','Through','Coupled']:
        raise ValueError('Four-port roles changed')
    require_linear_grid(f,3.4,3.6,51);require_linear_grid(fd,3.4,3.6,3);require_linear_grid(fa,3.4,3.6,51)
    require_passive_reciprocal(s);require_passive_reciprocal(sd)
    s,sd,sa=np.asarray(s),np.asarray(sd),np.asarray(sa)
    ids=[0,25,50];difference=abs(sd-sa[ids]);i,r,c=map(int,np.unravel_index(difference.argmax(),difference.shape))
    discrepancy=float(difference[i,r,c])
    return dict(observed=dict(standalone=standalone_metrics(f,s),direct=standalone_metrics(fd,sd),convergence=conv,
                              band_to_direct_max_abs=float(abs(s[ids]-sd).max()),frequency_ghz=list(f)),
                comparison=dict(ads_direct_max_abs=discrepancy,limiting_mhz=int(round(fd[i]*1000)),ports=[r+1,c+1],
                                agrees_with_screen=discrepancy<=.10,
                                scope='Complex 50-ohm matrix discrepancy; 0.10 is the declared transfer diagnostic.'))


def replay(case):
    from hub.rag.corpus import path_for
    from .dual_hybrid_coupled_screen import replay as replay_loading
    details=case['details']
    entry=details['tandem_coupon']
    run=details['native_runs'][0]
    result=assess(*(path_for(name) for name in (run['project'],run['export'],entry['direct'],
                                               run['convergence'],entry['ads'],run['log'])))
    if entry['release']!=run['release']:
        raise ValueError('Different proposal release')
    manifest=json.loads(path_for(entry['substitution']).read_bytes())
    if manifest['imported_sha256']!=sha256_file(path_for(run['export'])):
        raise ValueError('ADS board imports a different four-port')
    load=replay_loading(case)
    return dict(case_id=case['id'], **result, prediction=load['prediction'],
                evidence=[run['project'],run['export'],entry['direct'],run['convergence'],entry['substitution']],
                scope='HFSS covers the isolated A coupler. The two 128-command boards are circuit-level predictions.')


def propose_retiming(case):
    """Locate the loaded control intervals before fitting a new center-frequency command table."""
    from hub.rag.corpus import path_for
    from .dual_hybrid_coupled_screen import summarize
    record=next(r for r in case['details']['coupled_comparison'] if r['name']=='coupon')
    with np.load(path_for(record['curves']),allow_pickle=False) as bank:
        f=np.rint(bank['f']*1000).astype(int)
        z=bank[record['signal']]
        a=bank[record['voltage_key']]
    nums=summarize(f,z,a,record['b_v'])
    phases=np.rad2deg(np.unwrap(np.angle(z),axis=1))
    ds=np.diff(phases,axis=1)
    centers=phases[:,:,np.flatnonzero(f==3500).item()]
    regions=[]
    for level in (0,1):
        fraction=(centers[level]-centers[level,0])/(centers[level,-1]-centers[level,0])
        for mhz in (3400,3500,3600):
            j=np.flatnonzero(f==mhz).item()
            code=int(abs(ds[level,:,j]).argmax())
            regions.append(dict(level=level,mhz=mhz,codes=[code,code+1],signed_deg=float(ds[level,code,j]),
                                a_v=a[level,code:code+2].tolist(),center_fraction=float(fraction[code:code+2].mean())))
    return dict(case_id=case['id'],observed=dict(frozen_commands=128,frequency_points=len(f)),
                prediction=dict(notice='电路级预测，未经 HFSS 验证',limiting_regions=regions,baseline_peak_deg=nums['peak_step_deg']),
                proposal=dict(variable='A bias table only',endpoints_v=a[:,[0,-1]].tolist(),b_v=record['b_v'],
                              center_mhz=3500,frequency_mhz=f.tolist(),target_step_deg=7,target_shared_deg=380,
                              criterion='Keep both endpoint travels; refit phase commands at 3.5 GHz and test unchanged rows across the band.'),
                evidence=[case['details']['native_runs'][0]['export'],record['curves']])


def check_launches(layout, lengths=(4.,8.,2.2,2.2), width=1.7):
    """Intersect outward terminal leads with existing copper, preserving which rail each lead joins."""
    if len(lengths)!=len(layout['terminals']) or min(lengths)<=0 or width<=0:
        raise ValueError('Expected one positive launch length per terminal')
    launches=[];conflicts=[]
    for term,length in zip(layout['terminals'],lengths,strict=True):
        x,y=term['xy'];end=x-term['inward']*length
        bounds=[min(x,end),y-width/2,max(x,end),y+width/2]
        launches.append(dict(port=term['port'],node=term['node'],net=term['net'],bounds=bounds))
        for part in layout['rectangles']:
            left,bottom,right,top=part['bounds']
            dx=min(bounds[2],right)-max(bounds[0],left)
            dy=min(bounds[3],top)-max(bounds[1],bottom)
            if dx>1e-9 and dy>1e-9:
                conflicts.append(dict(port=term['port'],copper=part['name'],wrong_net=part['net']!=term['net'],
                                      overlap_mm2=dx*dy,net=term['net']))
    return dict(launches=launches,conflicts=conflicts,all_clear=not conflicts)


def printed_link_plan(layout):
    """Bound equal printed folds by terminal landing extents and the B bridge's left rung."""
    from math import ceil, floor
    dims=layout['dimensions_mm']
    bare=check_launches(layout)
    envelope=(4.,8.,3.8,3.8)
    clearance=dims['gap']
    # Each outer leg spans only the intervening terminal on its side; identify it by ordinate.
    blocked=[]
    for tag in ('UFold','VFold'):
        leg=next(r['bounds'] for r in layout['rectangles'] if r['name']==tag)
        for i,term in enumerate(layout['terminals']):
            same_side=(tag=='UFold')==(term['inward']==-1)
            if same_side and leg[1]+1e-9<term['xy'][1]<leg[3]-1e-9:blocked.append(i)
    if len(blocked)!=2:raise ValueError('Unexpected terminal-to-fold geometry')
    min_throw=ceil((max(envelope[i] for i in blocked)+dims['link_width']/2+clearance)*10-1e-8)/10
    max_throw=floor((8.-1.7/2-dims['link_width']/2-clearance)*10+1e-8)/10
    lengths=[round(dims['pitch']+2*j/10,1) for j in range(round(min_throw*10),round(max_throw*10)+1)]
    if not lengths:raise ValueError('No printed clearance between terminal keepouts and B bridge')
    return dict(as_drawn=bare,terminal_envelopes_mm=list(envelope),b_rung_width_mm=1.7,b_node_separation_mm=8.,
                edge_clearance_mm=clearance,intervening_ports=[layout['terminals'][i]['port'] for i in blocked],
                min_throw_mm=min_throw,max_throw_mm=max_throw,trial_link_lengths_mm=lengths,
                scope='Outward straight leads and component landing envelopes; P1 is an internal probe reference, P2 joins the B bridge.')

