"""Recompute competing P1 shunt candidates' circular gaps on one frozen board voltage grid."""
import json

import numpy as np
from hub.rag.corpus import NOTICE,digest,path_for
from tools.hfss.hfss_evidence import read_snp
from .ads_board_replay import read_native
from .circular_power_gaps import THRESHOLDS,circular_gap
from .dual_hybrid_fixed_shunt import series_impedance
from .phase_power_locus import CASE_ID as BASE_ID,transmission

CASE_ID='dual35-method-p1-shunt-circular-gaps'


def capacitor_y(path,freq):
    head=path.read_text('ascii')
    if 'Measured in Series Mode Connection' not in head or '# Hz S RI R 50' not in head:
        raise ValueError("Expected the manufacturer's 50 ohm complex series-connected two-port")
    f,matrices,_=read_snp(path,2)
    if freq<min(f) or freq>max(f):
        raise ValueError("Frequency outside manufacturer data")
    matrices=np.array(matrices)
    mat=np.array([[np.interp(freq,f,matrices[:,i,j]) for j in range(2)] for i in range(2)])
    short=mat[0,0]-mat[0,1]*mat[1,0]/(1+mat[1,1])
    y=(1-short)/(50*(1+short))
    if not np.isfinite(y) or y.real<-1e-7 or y.imag<=0:
        raise ValueError("Unexpected capacitor admittance at 3.5 GHz")
    return y


def replay(card,baseline):
    spec=card['details']['p1_circular_gap_comparison']
    if baseline['id']!=BASE_ID:
        raise ValueError("Unexpected reference board")
    base=baseline['details']['phase_power_locus']
    core_ref=path_for(base['board_s6p'])
    f,s,ports=read_snp(core_ref,6)
    i,=np.flatnonzero(np.isclose(f,3.5,rtol=0,atol=1e-12))
    if list(ports.values())!=['P1','P2','P3','P4','P5','P6']:
        raise ValueError("Unexpected board ports")
    cfg=json.loads(path_for(spec['native_manifest']).read_bytes())
    source=json.loads(path_for(spec['m3']).read_bytes())
    if (digest(core_ref)!=cfg['board_s6p']['sha256'] or cfg['actual_ads_sweeps']!=2
            or cfg['m3_screen']['sha256']!=digest(path_for(spec['m3']))):
        raise ValueError("Candidate manifest differs from this board or M3 screen")
    large=json.loads(path_for(spec['pair_result']).read_bytes())
    small=json.loads(path_for(spec['small_result']).read_bytes())
    expected={k:item['thresholds'] for k,item in large['cases'].items()}
    expected.update({item['part']:item['thresholds'] for item in small['candidates']})
    control='through'
    selected=cfg['selected_key']
    if len(expected)!=9 or not {control,selected}<=expected.keys() or set(spec['capacitors'])!=set(expected)-{control}:
        raise ValueError("Expected the through reference and eight distinct capacitor models")
    native={}
    for key,bank_ref,ds_refs in [(control,base['native_bank'],base['ads_datasets']),
                                 (selected,spec['candidate_bank'],spec['candidate_datasets'])]:
        bank=path_for(bank_ref)
        ds=[path_for(p) for p in ds_refs]
        if key==selected:
            variant=cfg['variants'][key]
            if digest(bank)!=variant['matrices']['sha256'] or [digest(d) for d in ds]!=[t['dataset']['sha256'] for t in variant['tiers']]:
                raise ValueError("Native candidate sources changed")
        native[key]=dict(check=read_native(bank,ds),bank=bank)
    g=series_impedance(path_for(base['part']),[3.5]).item()
    v=np.arange(10,1281)/100
    r,t=transmission(np.asarray(s)[i],v,v,3.5,g,base['diode_model'],with_reflection=True)
    stated={row['key']:row for row in source['cases']}
    result={}
    for key in [control,*sorted(spec['capacitors'],key=lambda k:stated[k]['nominal_pF'])]:
        if key==control:
            wave=t
        else:
            chip=path_for(spec['capacitors'][key])
            if digest(chip)!=stated[key]['sha256']:
                raise ValueError("Capacitor model differs from the M3 screen")
            y=capacitor_y(chip,3.5)
            reflection=-50*y/(2+50*y)
            wave=t*(2/(2+50*y))/(1-reflection*r)
        if not np.isfinite(wave).all() or np.min(abs(wave))<1e-13 or np.max(abs(wave))>1+1e-5:
            raise ValueError("Undefined phase or nonpassive output")
        power=abs(wave)**2
        phase=np.angle(wave,deg=True)
        evaluated={}
        for threshold in THRESHOLDS:
            level=f'{threshold:.2f}'
            gap=circular_gap(phase,power,threshold)
            reference=expected[key][level]
            if (gap['status']!=reference['status'] or gap['hits']!=reference['hits']
                    or abs(gap['max_gap_deg']-reference['max_gap_deg'])>1e-8):
                raise ValueError("Recomputed circular gap differs from its independent record")
            delta=0. if key==control else gap['max_gap_deg']-result[control]['thresholds'][level]['max_gap_deg']
            evaluated[level]=dict(**gap,delta_gap_vs_through_deg=delta)
        data=dict(nominal_pf=stated[key]['nominal_pF'],thresholds=evaluated,grid_points=int(power.size),
                  fixed_phase_gate_from_M3=stated[key]['phase_gate'],both_gaps_smaller=all(
                    evaluated[k]['delta_gap_vs_through_deg']<-1e-10 for k in ('0.30','0.55')))
        if key in native:
            with np.load(native[key]['bank'],allow_pickle=False) as n:
                a,b=n['a_v'],n['b_v']
                ia,ib=np.rint(100*a).astype(int)-10,np.rint(100*b).astype(int)-10
                np.testing.assert_allclose(v[ia],a,rtol=0,atol=1e-12)
                np.testing.assert_allclose(v[ib],b,rtol=0,atol=1e-12)
                j,=np.flatnonzero(np.isclose(n['frequency_ghz'],3.5,atol=1e-12,rtol=0))
                diff=float(np.max(abs(wave[ia,ib]-n['matrices'][:,:,j,1,0])))
            if diff>2e-7:
                raise ValueError("Recomputed wave differs from native fixed codes")
            data['native_fixed_codes']=dict(**native[key]['check'],center_count=256,max_center_complex_error=diff)
        result[key]=data
    return dict(case_id=card['id'],observed=dict(notice=NOTICE,frequency_ghz=3.5,cases=result,
                both_phase_eligible_gaps_improved=[k for k,data in result.items() if data['fixed_phase_gate_from_M3'] and data['both_gaps_smaller']],
                companion_input_bound=spec['input_bound'],scope='Power threshold is inclusive. Positive width change means a larger empty arc. '
                'The baseline and 0.70 pF have native ADS fixed-command sweeps. The other capacitors have analytic screens on the same HFSS board six-port.'),
                evidence=card['details']['files'])
