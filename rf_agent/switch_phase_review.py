"""Evaluate phase changes at fixed power commands across native and candidate codebooks."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from .command_switch_phase import archived,circular,common_rotation,measure,repeat
from .phase_metrology import signed_step


def review(card,history,schedule):
    spec=card['details']['switch_phase_review']
    raw=schedule['details']['paired_bias_schedule']['studies']['factorial']
    read=lambda p:json.loads(path_for(p).read_bytes())
    data=read(raw['result'])
    if digest(path_for(raw['bank']))!=data['bank_sha256']:raise ValueError('Changed ADS signals')
    verified=archived(history);results={};commands=[]
    ready=read(spec['prepared']);prior=ready['models']
    with np.load(path_for(raw['bank'])) as bank:
        mhz=np.rint(bank['f']*1000).astype(int)
        np.testing.assert_array_equal(mhz,np.arange(3400,3601,4))
        for name,row in data['rows'].items():
            keys=row['source_keys']
            for token in keys:
                for k in ('dataset','netlist'):
                    if digest(path_for(raw['ads'][token][k]))!=data['source'][token][k+'_sha256']:
                        raise ValueError('ADS native source differs')
            switches=signed_step(*(bank[k] for k in keys))
            radius,rotation,codes=common_rotation(switches)
            j=int(np.argmax(radius))
            results[name]=dict(mhz=mhz.tolist(),ideal_radius_deg=radius.tolist(),ideal_rotation_deg=rotation.tolist(),
                worst_mhz=int(mhz[j]),worst_codes=codes[:,j].tolist(),worst_radius_deg=float(radius[j]),
                switch_at_limiting_codes_deg=switches[codes[:,j],j].tolist())
            if name!='original':continue
            for tier,token in enumerate(keys):
                for n in codes[:,j]:
                    cmd=dict(tier=tier,code=int(n),a_v=float(bank['a_v'][tier,n]),b_v=float(bank[token+'_cv'][n]/100))
                    match=[p['model'] for p in prior if all(p[k]==v for k,v in cmd.items())]
                    if len(match)>1:raise ValueError('Duplicate prior prepared command')
                    commands.append(dict(**cmd,prepared_model=match[0] if match else None))
    future=read(spec['protocol'])
    forecast=forecast_midpoint(path_for(spec['original_bank']),future['mhz'])
    np.testing.assert_allclose(forecast,future['prediction_deg'],atol=1e-11,rtol=0)
    return dict(case_id=card['id'],observed=verified['observed'],
        prediction=dict(notice='电路级预测，未经 HFSS 验证',frozen_schedule=results,original_midpoint_deg=forecast.tolist()),
        proposal=dict(action='complete_switch_corners',status='candidate',commands=commands,
            scope='Complete both power tiers of both limiting original-schedule codes. Bound applies to an additive phase rotation shared by the tier, with unchanged loaded responses; compare the physical states before any correction.'),
        evidence=verified['evidence']+[{'fixed_schedule':raw['result'],'signals':raw['bank'],
            'forecast':spec['protocol'],'selection':raw['freeze'],'prepared':spec['prepared']}])


def forecast_midpoint(bank_path,frequencies):
    with np.load(bank_path) as bank:
        mhz=np.rint(bank['frequency_ghz']*1000).astype(int)
        ix=np.searchsorted(mhz,frequencies)
        np.testing.assert_array_equal(mhz[ix],frequencies)
        z=bank['matrices'][:,63:65,:,1,0][:,:,ix]
        switches=signed_step(*z)
        between=signed_step(z[:,0],z[:,1])
        diff=circular(switches[1]-switches[0])
        np.testing.assert_allclose(circular(diff-(between[1]-between[0])),0,rtol=0,atol=1e-10)
        return diff


def verify_midpoint(card,low,high):
    from .midpoint_power_span import replay
    from .paired_phase_evidence import transmission
    base=replay(low,high)
    spec=card['details']['switch_phase_review']
    protocol=json.loads(path_for(spec['protocol']).read_bytes())
    tables=[]
    for source in (low,high):
        d=source['details']; runs={r['arm']:r for r in d['native_runs']}
        by_mesh=[]
        for pair in d['heldout_phase_transfer']['endpoints']:
            waves=[]
            for arm in pair:
                r=runs[arm];release=json.loads(path_for(r['release']).read_bytes())
                if release['released_at']<=protocol['registered_at']:raise ValueError('Forecast postdates native release')
                waves.append(transmission(path_for(r['direct']),11))
            by_mesh.append(waves)
        tables.append(by_mesh)
    cube=np.transpose(tables,(1,2,0,3))
    meshed=[measure(protocol['mhz'],[63,64],[0,1],v) for v in cube]
    forecast=forecast_midpoint(path_for(spec['original_bank']),protocol['mhz'])
    np.testing.assert_allclose(forecast,protocol['prediction_deg'],rtol=0,atol=1e-11)
    observed=repeat(*meshed,forecast)
    return dict(case_id=card['id'],observed=observed,evidence=base['evidence']+[spec['protocol']],
                scope='Original tandem, two commands and two actual common meshes at eleven directly solved frequencies.')
