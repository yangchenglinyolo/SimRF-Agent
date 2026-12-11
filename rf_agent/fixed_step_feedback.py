"""Replay a quantized one-command repair and its dense native ADS verification."""
import json
import numpy as np
from hub.rag.corpus import path_for,digest
from .command_switch_phase import common_rotation
from .fixed_code_step_repair import repair
from .dual_hybrid_interstage import same_observations


def metrics(z):
    phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
    steps=np.diff(phase,axis=1)
    shift=360*np.rint((phase[0,0]+phase[0,-1]-phase[1,0]-phase[1,-1])/720)
    common=np.minimum(phase[0,-1],phase[1,-1]+shift)-np.maximum(phase[0,0],phase[1,0]+shift)
    good=(common>=380)&(steps.min(axis=(0,1))>0)&(steps.max(axis=(0,1))<=7)
    p=abs(z)**2;switch=np.angle(z[1]*z[0].conj(),deg=True)
    return dict(points=len(common),passed=int(good.sum()),span=float(common.min()),max_step=float(steps.max()),
        min_step=float(steps.min()),high_range=[float(p[1].min()),float(p[1].max())],
        low_range=[float(p[0].min()),float(p[0].max())],max_switch=float(abs(switch).max()),
        common_radius=float(common_rotation(switch)[0].max()))


def replay(card):
    s=card['details']['fixed_step_repair']
    read=lambda k:json.loads(path_for(s[k]).read_bytes())
    before=read('parent_result');after=read('result');freeze=read('freeze')
    if (digest(path_for(s['bank']))!=after['bank_sha256'] or digest(path_for(s['parent_bank']))!=before['bank_sha256']
            or digest(path_for(s['freeze']))!=after['frozen_sha256'] or digest(path_for(s['protocol']))!=freeze['plan']['protocol_sha256']
            or read('protocol')['registered_at']>freeze['frozen_at']):
        raise ValueError('Unlinked protocol, command selection or archived signals')
    for sources,original in zip(s['ads'],[after['native'],*after['dense_sources']],strict=True):
        if any(digest(path_for(sources[k]))!=original[k+'_sha256'] for k in ('netlist','dataset')):
            raise ValueError('ADS native input or solution changed')
    gain=str(before['selected'])
    with np.load(path_for(s['parent_bank'])) as parent,np.load(path_for(s['alternatives'])) as choices,np.load(path_for(s['bank'])) as dense:
        base=parent['a_cv_'+gain];low=parent['low'];grid=choices['grid'];waves=choices['waves'];z=dense['signals']
        radius=freeze['plan']['search_radius_cv']
        np.testing.assert_array_equal(grid,base[:,None]+np.arange(-radius,radius+1))
        np.testing.assert_allclose(waves[:,radius],parent['signal_'+gain],rtol=0,atol=2e-7)
        selected=repair(base,grid,waves,low,float((abs(waves[:,radius])**2).min()))
        if not same_observations(selected,freeze['plan']['selected']):raise ValueError('The minimum-edit solution differs')
        np.testing.assert_array_equal(dense['high_a_cv'],selected['centivolts'])
        np.testing.assert_array_equal(dense['b_v'],parent['b_v'])
        np.testing.assert_array_equal(dense['low_a'],parent['low_a'])
        np.testing.assert_array_equal(dense['f_mhz'],np.arange(3400,3601,2))
        np.testing.assert_allclose(z[0, :, ::2],low,rtol=0,atol=2e-7)
        np.testing.assert_allclose(z[1, :, ::2],waves[np.arange(128),selected['indices']],rtol=0,atol=2e-7)
        scores={k:metrics(t) for k,t in [('all',z),('development',z[:,:,::2]),('interleaved',z[:,:,1::2])]}
        if any(not same_observations(v,after[k]) for k,v in scores.items()):raise ValueError('Dense fixed-table verification differs')
        initial=metrics(np.stack([low,parent['signal_0']]))
        calibrated=metrics(np.stack([low,parent['signal_'+gain]]))
        changed=selected['changed_codes'];freq=dense['f_mhz'];a=dense['high_a_cv'];b=dense['b_v'][1]
        step=np.angle(z[1,1:]*z[1,:-1].conj(),deg=True)
        c,j=np.unravel_index(np.argmax(step),step.shape)
        neighborhood=sorted({n for i in changed for n in (i-1,i,i+1) if 0<=n<128})
        commands=[dict(code=int(n),before_a_v=float(base[n]/100),after_a_v=float(a[n]/100),b_v=float(b[n])) for n in neighborhood]
    return dict(case_id=card['id'],observed=dict(native_ADS_verified=True,edit_count=len(changed),training_samples=51,interleaved_samples=50),
        prediction=dict(notice='电路级预测，未经 HFSS 验证',original=initial,calibrated=calibrated,**scores,
            limiting_high_pair=[int(c),int(c+1)],limiting_high_frequency_mhz=int(freq[j])),
        proposal=dict(action='retain_fixed_code_candidate',status='candidate',commands=commands,
            step_headroom_deg=7-scores['all']['max_step'],
            scope='Compare this margin with measured two-mesh resolution before a whole-board acceptance claim. Center-phase pull uses a fixed table. Interleaved points use the same bare-board interpolation.'),
        evidence=[s[k] for k in ('parent_result','parent_bank','parent_freeze','protocol','freeze','result','bank','alternatives','board','board_project')]+
                 [p for item in s['ads'] for p in item.values()])
