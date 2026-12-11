"""Counterfactual load absorption at fixed reflection phase on the board01 six-port."""
import csv
import json

import numpy as np
from hub.rag.corpus import NOTICE,path_for
from tools.hfss.hfss_evidence import read_snp
from .ads_board_replay import read_native
from .circular_power_gaps import THRESHOLDS,circular_gap
from .dual_hybrid_fixed_shunt import series_impedance
from .phase_power_locus import bias_reflections
from .tandem_power_ledger import incident_ledger

CASE_ID='dual35-method-board01-termination-loss-ablation'
MODES=('original','only_A_lossless','only_B_lossless','both_lossless')
CHANNELS=('reflected_w','output_w','a_net_w','b_net_w','board_residual_w')
EPS=1e-9


def phase_only(gamma,volts):
    magnitude=abs(gamma)
    if not np.isfinite(gamma).all() or np.any(magnitude>1+1e-9):
        raise ValueError("Invalid passive termination")
    unresolved=np.flatnonzero(magnitude<=EPS)
    if unresolved.size:
        raise ValueError("Cannot preserve the phase of a near-matched termination at "+str(volts[unresolved].tolist()))
    normalized=gamma/magnitude
    np.testing.assert_allclose(abs(normalized),1,rtol=0,atol=1e-15)
    phase_error=float(np.max(abs(np.angle(normalized*gamma.conjugate(),deg=True))))
    return normalized,dict(min_abs_gamma=float(np.min(magnitude)),minimum_at_voltage_v=float(volts[magnitude.argmin()]),
                           near_zero_count=int(np.sum(magnitude<=EPS)),near_zero_cutoff=EPS,max_phase_change_deg=phase_error)


def distributions(x):
    return dict(min=float(x.min()),mean=float(x.mean()),median=float(np.median(x)),max=float(x.max()),
                positive=int(np.count_nonzero(x>1e-12)),negative=int(np.count_nonzero(x < -1e-12)),
                unchanged=int(np.count_nonzero(abs(x)<=1e-12)),equal_weight_count=int(x.size))


def compute_baseline(parent):
    spec=parent['details']['phase_power_locus']
    f,s,names=read_snp(path_for(spec['board_s6p']),6)
    if list(names.values())!=['P1','P2','P3','P4','P5','P6']:
        raise ValueError("Expected the registered P1/P2 external, P3/P4 A, P5/P6 B ports")
    j,=np.flatnonzero(np.isclose(f,3.5,rtol=0,atol=1e-12))
    core=np.asarray(s)[j]
    volts=np.arange(10,1281)/100
    chip=series_impedance(path_for(spec['part']),[3.5]).item()
    ga,gb=bias_reflections(volts,volts,3.5,chip,spec['diode_model'])
    ua,ra=phase_only(ga,volts)
    ub,rb=phase_only(gb,volts)
    bank=path_for(spec['native_bank'])
    ds=[path_for(name) for name in spec['ads_datasets']]
    original_read=read_native(bank,ds)
    with np.load(bank,allow_pickle=False) as stored:
        nf,=np.flatnonzero(np.isclose(stored['frequency_ghz'],3.5,rtol=0,atol=1e-12))
        native_s=stored['matrices'][:,:,nf]
        a,b=stored['a_v'],stored['b_v']
    ia,ib=np.rint(a*100).astype(int)-10,np.rint(b*100).astype(int)-10
    np.testing.assert_allclose(volts[ia],a,rtol=0,atol=1e-12)
    np.testing.assert_allclose(volts[ib],b,rtol=0,atol=1e-12)
    fixed_rows=[]
    result={}
    outputs={}
    for name,a_ref,b_ref in zip(MODES,(ga,ua,ga,ua),(gb,gb,ub,ub),strict=True):
        wave=np.empty((len(volts),len(volts)),dtype=complex)
        reflected=np.empty_like(wave)
        accounts=np.empty(wave.shape+(len(CHANNELS),))
        max_abs_disconnected=dict(A=0.,B=0.)
        for start in range(0,len(volts),32):
            sl=slice(start,start+32)
            al,bl=np.broadcast_arrays(a_ref[sl,None],b_ref[None,:])
            loads=np.stack((al,al,bl,bl),axis=-1)
            ledger=incident_ledger(core,loads)
            wave[sl]=ledger['transmission']
            reflected[sl]=ledger['reflected_wave']
            dissip=ledger['load']
            accounts[sl]=np.stack((ledger['reflection'],ledger['output'],dissip[...,:2].sum(-1),
                                    dissip[...,2:].sum(-1),ledger['printed']),axis=-1)
            for side,half,disabled in [('A',slice(0,2),a_ref is ua),('B',slice(2,4),b_ref is ub)]:
                if disabled:
                    max_abs_disconnected[side]=max(max_abs_disconnected[side],float(np.max(abs(dissip[...,half]))))
        if max(max_abs_disconnected.values())>1e-10:
            raise ValueError("Lossless load absorbed nonzero net power")
        closure=float(np.max(abs(accounts.sum(axis=-1)-1)))
        power=abs(wave)**2
        np.testing.assert_allclose(power,accounts[:,:,1],rtol=0,atol=1e-12)
        if closure>1e-10 or not np.isfinite(wave).all() or np.min(abs(wave))<1e-13:
            raise ValueError("Unresolved power/phase signal")
        if name=='original':
            max_s21=float(np.max(abs(wave[ia,ib]-native_s[...,1,0])))
            max_s11=float(np.max(abs(reflected[ia,ib]-native_s[...,0,0])))
            max_s11_power=float(np.max(abs(accounts[ia,ib,0]-abs(native_s[...,0,0])**2)))
            if max(max_s21,max_s11,max_s11_power)>2e-7:
                raise ValueError("Unmodified control differs from native ADS")
        outputs[name]=power
        delta=power-outputs['original']
        arcs={}
        for threshold in THRESHOLDS:
            gap=circular_gap(np.angle(wave,deg=True),power,threshold)
            if gap['arc'] is not None:
                for side in ('start','end'):
                    ai,bi=np.unravel_index(gap['arc'][side+'_flat_index'],power.shape)
                    gap['arc'][side+'_bias_v']=[float(volts[ai]),float(volts[bi])]
            arcs[f'{threshold:.2f}']=gap
        ai,bi=np.unravel_index(np.argmax(power),power.shape)
        point=dict(zip(CHANNELS,map(float,accounts[ai,bi])))
        means=dict(zip(CHANNELS,map(float,accounts.mean(axis=(0,1)))))
        for tier,code in np.ndindex(ia.shape):
            fixed_rows.append(dict(mode=name,tier=('low','high')[tier],code=code,frequency_mhz=3500,
                      a_v=float(a[tier,code]),b_v=float(b[tier,code]),delta_output_vs_same_code_w=float(delta[ia[tier,code],ib[tier,code]]),
                      s11_real=float(reflected[ia[tier,code],ib[tier,code]].real),s11_imag=float(reflected[ia[tier,code],ib[tier,code]].imag),
                      **dict(zip(CHANNELS,map(float,accounts[ia[tier,code],ib[tier,code]])))))
        result[name]=dict(finite_grid_states=int(wave.size),maximum_power_ratio=float(power.max()),max_bias_v=[float(volts[ai]),float(volts[bi])],
                     power_ledger_at_own_max_w=point,mean_grid_ledger_w=means,max_power_closure_error_w=closure,
                     lossless_port_max_abs_net_absorption_w={key:max_abs_disconnected[key] for key,disabled
                                                            in [('A',a_ref is ua),('B',b_ref is ub)] if disabled},
                     circular_gaps=arcs,same_grid_point_output_delta_w=distributions(delta),
                     same_code_output_delta_w={k:distributions(delta[ia[t],ib[t]]) for t,k in enumerate(('low','high'))})
    interaction=outputs['both_lossless']-outputs['only_A_lossless']-outputs['only_B_lossless']+outputs['original']
    examples={}
    for code in [2,64]:
        examples[str(code)]=[row for row in fixed_rows if row['code']==code]
    summary=dict(notice=NOTICE,classification='Counterfactual circuit-level sensitivity; native ADS control only, '
                 'modified terminations are single-frequency mathematical boundary conditions.',
                 frequency_ghz=3.5,voltage_domain_v=[.1,12.8,.01],incident_w=1.0,port_reference_ohm=50,
                 phase_normalization=dict(A=ra,B=rb),native_control=dict(**original_read,fixed_center_codes=256,
                     max_abs_S21_complex_error=max_s21,max_abs_S11_complex_error=max_s11,max_abs_input_reflected_power_error_w=max_s11_power),
                 modes=result,interaction_output_w=distributions(interaction),
                 same_code_examples=examples,scope='The net terminal loads include the complete A/B networks. '
                 'Changing either reflection magnitude changes all waves, including S11. A/B factorial contrasts do not isolate physical component heat.')
    return summary,fixed_rows


def replay(card,parent):
    spec=card['details']['termination_loss_ablation']
    summary,rows=compute_baseline(parent)
    with path_for(spec['fixed_rows']).open(encoding='utf8',newline='') as f:
        for observed,archived in zip(rows,csv.DictReader(f),strict=True):
            if observed.keys()!=archived.keys() or observed['mode']!=archived['mode'] or observed['tier']!=archived['tier']:
                raise ValueError("Different fixed code ordering")
            for key,val in observed.items():
                if key not in ('mode','tier') and abs(float(archived[key])-val)>1e-11:
                    raise ValueError("Archived same-code ledger differs")
    summary['fixed_code_csv']=spec['fixed_rows']
    return dict(case_id=card['id'],observed=summary,evidence=card['details']['files'])
