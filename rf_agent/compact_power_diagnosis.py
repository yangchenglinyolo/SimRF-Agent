"""Replay B-only voltage limits and the independent A-bridge length experiment."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from .common_b_power import screen
from .coupled_stage_diagnosis import cascade_loaded,reflection_terms,command_metrics
from .dual_hybrid_interstage import same_observations
from .compact_core_length import resize


def replay(card):
    k=card['details']['compact_power_diagnosis']
    load=lambda name:json.loads(path_for(k[name]).read_bytes())
    power=load('power_result');length=load('length_result')
    bf=load('power_selection')['decision'];af=load('length_selection')['plan']
    if (power['bank_sha256']!=digest(path_for(k['power_bank'])) or length['bank_sha256']!=digest(path_for(k['length_bank']))
            or power['decision_sha256']!=digest(path_for(k['power_selection'])) or length['frozen_sha256']!=digest(path_for(k['length_selection']))
            or bf['protocol_sha256']!=digest(path_for(k['power_protocol'])) or af['protocol_sha256']!=digest(path_for(k['length_protocol']))):
        raise ValueError('Registered design evidence changed')
    for source,h in k['sources'].items():
        if digest(path_for(source))!=h:raise ValueError('Native ADS artifact changed')
    with np.load(path_for(k['power_bank'])) as b,np.load(path_for(k['length_bank'])) as a:
        baseline=power['baseline_cv']
        analysis=screen(b['six'],b['ga'],b['gb'],b['low'],b['cv'],baseline)
        if not same_observations(analysis,bf['screen']):raise ValueError('Constant B sweep or power-only ceiling differs')
        ga,gb,grid,cut=a['ga'],a['gb'],a['grid'],a['cut']
        records=[];ident={}
        for j,l in enumerate(grid):
            rows=[]
            for t in (0,1):
                sm,first,last=cascade_loaded(cut[:,j],ga[t],gb[t])
                rows.append(sm[...,1,0])
            z=np.stack(rows,axis=1)
            records.append(dict(tenths=int(l),**command_metrics(z)))
            if l in (length['baseline'],length['tenths']):
                i,c,f=map(int,np.unravel_index(np.argmin(abs(sm[...,1,0])**2),sm[...,1,0].shape))
                ident[int(l)]=dict(cap_index=i,code=c,mhz=round(a['f'][f]*1000),**reflection_terms(first[i,c,f],last[i,0,f],sm[i,c,f]))
                expected=a['verified'][:,:,:,::2] if l==length['tenths'] else b['baseline'][:,:,:,::2]
                np.testing.assert_allclose(z,expected,rtol=0,atol=2e-7)
        win=max((r for r in records if r['eligible']),key=lambda q:(q['high_floor'],q['min_gap'],-q['max_switch'],-abs(q['tenths']-length['baseline'])))
        if not all(same_observations(u,v) for u,v in [(records,af['rows']),(win,af['choice']),(ident[length['baseline']],af['base_diagnosis']),
            (ident[length['tenths']],af['selected_diagnosis']),(command_metrics(a['verified']),length['observations']['all'])]):
            raise ValueError('Bridge separation or length revision differs')
        changed=command_metrics(b['verified']);original=command_metrics(b['baseline'])
    cfg=load('candidate_command');control=load('control_command');rb=load('candidate_readback');prepared=load('prepared')
    remade,_=resize(load('bare_coupon'),load('printed'),length['tenths']/10)
    if (not same_observations(cfg['board'],remade) or prepared['solved'] or rb['source_sha256']!=digest(path_for(k['candidate']))
            or cfg['curves']!=control['curves'] or (cfg['code'],cfg['a_v'],cfg['b_v'])!=(18,control['a_v'],control['b_v'])):
        raise ValueError('Geometry or loaded control changed')
    return dict(case_id=card['id'],observed=dict(notice=power['notice'],status='circuit_candidate',baseline=original,
        best_constant_b=changed,b_cv=power['preferred_cv'],voltage_limits=analysis['voltage_limits'],passive_limits=analysis['passive_limits'],
        power_allocation=power['diagnosis'],a_matched_decomposition=ident[length['baseline']],length_mm=length['tenths']/10,
        length_result=length['observations']['all'],power_change_high18=load('test_protocol')['spec']['power_change_by_cap']),
        evidence=[k[n] for n in ('power_selection','power_bank','length_selection','length_bank','length_result','candidate','candidate_readback','test_protocol')])
