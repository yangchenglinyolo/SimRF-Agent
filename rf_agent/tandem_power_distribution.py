"""Compare object loss integrals and independent closed-box field flux with the two-port deficit."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .tandem_high_result import replay as port_replay
from .pillbox_power import nodes, copper, power_inwards


def flux_quadrature(config, field, receipt, limits, target, ports):
    metal=copper(config);points=[];areas=[];which=[]
    names={'BLoad0R','BLoad1R','P1','P2'}
    rows=receipt['rows']
    if {r['name'] for r in rows}!=names:raise ValueError('Missing port or resistor volume')
    for r in rows:
        p,a=nodes(r['bounds'],metal,r['order'])
        if r['count']!=len(p):raise ValueError('Wrong flux quadrature')
        points.append(p);areas.append(a);which.append(len(p))
    u,rev=np.unique(np.round(np.concatenate(points),10),axis=0,return_inverse=True)
    with np.load(path_for(field),allow_pickle=False) as bank:
        np.testing.assert_allclose(bank['coordinates_m'],u*.001,atol=2e-11,rtol=0)
        v=bank['poynting_w_m2'][rev]
    inward=[power_inwards(val,a) for val,a in zip(np.split(v,np.cumsum(which)[:-1]),areas,strict=True)]
    np.testing.assert_allclose(inward,[r['inward_w'] for r in rows],atol=1e-10,rtol=0)
    tail=sorted({r['order'] for r in rows})[-2:]
    sampled={(r['name'],r['h_mm'],r['order']):val for r,val in zip(rows,inward) if r['order'] in tail}
    pairs=sorted({(h,o) for name,h,o in sampled})
    bins={n:np.array([sampled[n,h,o] for h,o in pairs]) for n in names}
    check=max(float(np.max(abs(bins[k]/v-1))) for k,v in ports.items())
    spread=max(float(np.ptp(bins[n])/np.mean(bins[n])) for n in ('BLoad0R','BLoad1R'))
    total=bins['BLoad0R']+bins['BLoad1R']
    passes=(check<=limits['port_tolerance_relative'] and spread<=limits['max_resistor_spread_fraction'] and
            all(bins[n].min()>0 for n in ('BLoad0R','BLoad1R')) and total.max()<=target)
    if bool(passes)!=receipt['passed']:raise ValueError('Field controls disagree')
    return dict(orders=tail,box_margins_mm=sorted({h for h,o in pairs}),passed=bool(passes),port_max_relative_error=check,
                resistor_max_relative_spread=spread,boxes_w={k:v.tolist() for k,v in bins.items()},sum_w=total.tolist())


def replay(card):
    port=port_replay(card);obs=port['observed'];data=card['details']['tandem_power_fields'];run,=card['details']['native_runs']
    read=lambda k:json.loads(path_for(k).read_bytes())
    cfg=read(run['configuration']);rec=read(data['integrals']);rad=rec['radiation']
    if rec['errors'] or rec['drive_w']!=[1,0] or rec['ref_ohm']!=50 or rad['unit']!='GHz':raise ValueError('Invalid source field')
    np.testing.assert_allclose(np.array(rad['frequency'])*1000,obs['direct_mhz'],rtol=0,atol=1e-6)
    rv=rad['values'];np.testing.assert_allclose(rv['IncidentPower'],1,rtol=0,atol=1e-7)
    res=np.array(obs['direct']['residual']);np.testing.assert_allclose(rv['AcceptedPower'],res,atol=1e-8,rtol=0)
    loss=rec['integrals']
    groups={'A_loads':['ALoad0A0','ALoad0A1','ALoad1A0','ALoad1A1'],'B_reactive':['BLoad0B','BLoad1B'],
            'B_resistors':['BLoad0R','BLoad1R'],'copper':['Ground','Core1Upper','Core1Lower','IslandBLoad0','IslandBLoad1'],'substrate':['Substrate']}
    if sorted(sum(groups.values(),[]))!=sorted(loss):raise ValueError('Object ledger incomplete')
    grouped={k:np.sum([loss[n] for n in ns],axis=0) for k,ns in groups.items()}
    estimate=sum(grouped.values())+np.array(rv['RadiatedPower'])
    j=obs['selected_index'];target=res[j]
    ports=dict(P1=-obs['direct']['accepted'][j],P2=obs['direct']['transmitted'][j])
    results=[flux_quadrature(cfg,r['bank'],read(r['receipt']),read(r['protocol']),target,ports) for r in data['quadratures']]
    final=results[-1];vals=np.array(final['sum_w']);tail=np.array(obs['tail']['residual'])
    share=[float(vals.min()/max(target,tail.max())),float(vals.max()/min(target,tail.min()))]
    port_error=final['port_max_relative_error']
    sensitivity=[share[0]/(1+port_error),share[1]/(1-port_error)] if port_error<1 else [0.,1.]
    return dict(case_id=card['id'],evidence=[*port['evidence'],data['integrals'],*[r['bank'] for r in data['quadratures']]],
                observed=dict(direct_mhz=obs['direct_mhz'],residual_w=res.tolist(),radiation_w=rv['RadiatedPower'],integrals_w={k:v.tolist() for k,v in grouped.items()},
                              object_plus_radiation_minus_port_residual_w=(estimate-res).tolist(),field_comparisons=results,
                              share_with_mesh_tail=share,share_with_port_scale_sensitivity=sensitivity,
                              majority_resolved=bool(final['passed'] and (sensitivity[0]>.5 or sensitivity[1]<.5))),
                scope='Flux entering finite boxes includes local conductor and dielectric loss; all boxes use the same saved field mesh. Adaptive variation is observed at the external ports only.')
