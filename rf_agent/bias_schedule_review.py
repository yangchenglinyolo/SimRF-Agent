"""Replay both power tiers from their fixed 128-pair voltage tables and archived ADS solutions."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from tools.hfss.hfss_evidence import read_snp
from .dual_hybrid_interstage import same_observations
from .dual_hybrid_coupled_screen import summarize
from .tandem_power_ledger import incident_ledger
from .tier_bias_schedule import phase_coordinate,schedules,score
from .paired_bias_schedule import pair_endpoints


def verify_selection(name, screen, frozen, coords, terms, gamma, cv, mhz, sm):
    idx=np.searchsorted(mhz,screen['training_mhz'])
    if mhz[idx].tolist()!=[3400,3500,3600]:
        raise ValueError('Calibration frequency set changed')
    def row(tier,start,end):
        cmd=schedules(start,[end],coords[tier])[0]
        loads=terms[tier][:,idx].copy()
        loads[:,:,2:]=gamma[(cmd-cv[0])[:,None],idx][...,None]
        return incident_ledger(sm[idx],loads)['transmission']
    low_grid=screen['low_end_grid_cv']
    if name=='paired':
        control=screen['controls_cv']
        high_grid=screen['high_start_grid_cv']
        low=np.stack([row(0,control[0],end) for end in low_grid])
        high=np.stack([row(1,start,screen['fixed_high_end_cv']) for start in high_grid])
        ranked=pair_endpoints(low,high,low_grid,high_grid,control)
        if not same_observations(ranked,frozen):
            raise ValueError('Three-anchor ranking failed to reproduce')
    elif name=='factorial':
        ref=screen['low_start_cv']
        high=row(1,screen['challenge_high_start_cv'],screen['high_end_cv'])
        eligible=[]
        for end in low_grid:
            low=row(0,ref,end)
            span,_,_,_,contrast=score(high[None],low)
            steps=np.angle(low[1:]*low[:-1].conj(),deg=True)
            if steps.min()>0 and steps.max()<=7 and (abs(low)**2).max()<=.30 and contrast[0]>0:
                eligible.append((float(span[0]),-abs(end-ref),-end))
        best=max(eligible)
        if -best[2]!=frozen['chosen_low_end_cv'] or abs(best[0]-frozen['span_on_anchors_deg'])>1e-10:
            raise ValueError('Independent low-endpoint selection differs')
    else:
        raise ValueError('Unknown calibration experiment')


def replay(card):
    s=card['details']['paired_bias_schedule']
    read=lambda key:json.loads(path_for(key).read_bytes())
    f,sm,ports=read_snp(path_for(s['board']),6)
    if list(ports.values())!=[f'P{i}' for i in range(1,7)]:
        raise ValueError('Port order differs')
    f=np.array(f);sm=np.asarray(sm);mhz=np.rint(f*1000).astype(int)
    with np.load(path_for(s['fixed_bank'])) as archive:
        original=np.array(archive['candidate']);av=archive['candidate_a']
    with np.load(path_for(s['loads'])) as archive:g=archive['g']
    with np.load(path_for(s['b_loads'])) as archive:
        cv=archive['cv'];gamma=archive['g']
        if not np.array_equal(cv,np.arange(110,801)) or not np.array_equal(mhz,archive['mhz']):
            raise ValueError('B device admittance table changed')
    coords=[phase_coordinate(r[:,25]) for r in original]
    study={};citations=[s['board'],s['fixed_bank'],s['loads'],s['b_loads']]
    for key,p in s['studies'].items():
        meta=read(p['result']);choice=read(p['freeze']);reg=read(p['protocol'])
        if (reg['registered_at']>choice['selected_at'] or digest(path_for(p['freeze']))!=meta['selection_sha256']
                or digest(path_for(p['protocol']))!=choice.get('protocol_sha256',choice['selection'].get('protocol_sha256'))
                or digest(path_for(p['bank']))!=meta['bank_sha256'] or meta['notice']!='电路级预测，未经 HFSS 验证'):
            raise ValueError('The fixed calibration and its full-band verification are not linked')
        verify_selection(key,reg['screen'],choice['selection'],coords,g,gamma,cv,mhz,sm)
        rows={};waves={};controls={}
        with np.load(path_for(p['bank'])) as bank:
            np.testing.assert_array_equal(bank['a_v'],av)
            np.testing.assert_allclose(bank['f'],f,rtol=0,atol=1e-9)
            for token,src in meta['source'].items():
                t,begin,end=token.split('_');tier=int(t[1:]);cmd=schedules(int(begin),[int(end)],coords[tier])[0]
                np.testing.assert_array_equal(cmd,bank[token+'_cv'])
                files=p['ads'][token]
                if any(digest(path_for(files[n]))!=src[n+'_sha256'] for n in ('netlist','dataset')):
                    raise ValueError('Changed native ADS netlist or data')
                gg=g[tier].copy();gg[:,:,2:]=gamma[cmd-cv[0],:,None]
                actual=bank[token];reduced=incident_ledger(sm,gg)['transmission']
                np.testing.assert_allclose(reduced,actual,rtol=0,atol=2e-7)
                waves[token]=actual;controls[token]=cmd/100;citations.extend(files.values())
            for name,r in meta['rows'].items():
                x,y=r['source_keys'];z=np.stack([waves[x],waves[y]])
                bv=np.stack([controls[x],controls[y]])
                m=summarize(mhz,z,av,bv)
                if not same_observations(m,r['metrics']):raise ValueError('Full-band phase or power differs')
                phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
                lift=360*np.rint((phase[0,0]+phase[0,-1]-phase[1,0]-phase[1,-1])/720)
                span=np.minimum(phase[0,-1],phase[1,-1]+lift)-np.maximum(phase[0,0],phase[1,0]+lift)
                step=np.diff(phase,axis=1);minimum=step.min(axis=(0,1));maximum=step.max(axis=(0,1))
                ok=(span>=380)&(minimum>0)&(maximum<=7)
                freqs=mhz[ok].tolist()
                if freqs!=r.get('phase_pass_mhz',r.get('strict_phase_mhz')):
                    raise ValueError('Individual phase limits differ')
                code,point=np.unravel_index(np.argmin(abs(z[1])**2),z[1].shape)
                swing=float(abs(np.angle(z[1]*z[0].conj(),deg=True)).max())
                rows[name]=dict(controls_cv=r['controls_cv'],passes=len(freqs),held_out_passes=int(np.count_nonzero(ok[np.setdiff1d(np.arange(51),[0,25,50])])),
                    span=float(span.min()),span_min_mhz=int(mhz[np.argmin(span)]),max_step=float(maximum.max()),min_step=float(minimum.min()),
                    max_switch=swing,high_power=m['high_band_range'],low_power=m['low_band_range'],
                    power_limiter=[int(code),int(mhz[point])],min_power_and_phase_qualified=len(m['power_and_phase_qualifying_mhz']),
                    upper_limited_by_low_mhz=mhz[phase[0,-1]<=phase[1,-1]+lift].tolist(),phase_failed_mhz=mhz[~ok].tolist())
        study[key]=rows;citations.extend([p['result'],p['freeze'],p['protocol']])
    values=study['factorial'];refs=[values[k]['controls_cv'] for k in ('original','low_only','high_only','both')]
    l0,h0=refs[0];l1,h1=refs[-1]
    if refs!=[[l0,h0],[l1,h0],[l0,h1],[l1,h1]] or l0==l1 or h0==h1:
        raise ValueError('The two experimental factors do not vary independently')
    # For a high/low schedule pair the voltage command and phase margins must be checked at different physical states.
    arms=[]
    for k in ('original','both'):
        rec=read(s['studies']['factorial']['result'])['rows'][k]
        for tier,code in ((0,127),(1,0)):
            t,begin,end=rec['source_keys'][tier].split('_')
            if int(t[1:])!=tier:raise ValueError('Ranked schedule has a different tier ordering')
            arms.append(dict(tier=tier,code=code,a_v=float(av[tier,code]),b_v=int(begin if code==0 else end)/100))
    manifest=read(s['commands'])
    if manifest['result_sha256']!=digest(path_for(s['studies']['factorial']['result'])) or len(manifest['states'])!=len(arms):
        raise ValueError('Endpoint commands were extracted from a different experiment')
    for state,registered,curve in zip(arms,manifest['states'],s['curves'],strict=True):
        if any(state[k]!=registered[k] for k in state) or digest(path_for(curve))!=registered['sha256']:
            raise ValueError('Prepared HFSS device inputs do not reproduce the selected code')
        state['curve']=curve
    citations.extend([s['commands'],*s['curves']])
    return dict(case_id=card['id'],observed=dict(anchor_count=3,withheld_count=48,distinct_native_factor_settings=4),
                prediction=dict(notice='电路级预测，未经 HFSS 验证',studies=study),
                proposal=dict(action='prepare_endpoint_B_controls',commands=arms,status='candidate',
                    scope='Two within-tier B-voltage comparisons on fixed physical commands. Measure the endpoint changes independently. Absolute common phase winding requires further codes.'),
                evidence=list(dict.fromkeys(citations)))
