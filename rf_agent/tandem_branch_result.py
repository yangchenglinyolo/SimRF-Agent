"""Report two ordered, directly solved bias changes without assigning a path-independent cause."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .tandem_intervention import conditional_share
from .rlc_overlap_screen import replay as overlap_forecast
from .native_adaptive_history import verified_history,check_solver_matrices
from tools.hfss.hfss_evidence import read_snp,require_convergence,require_passive_reciprocal,require_linear_grid


def path_metrics(frequency,s21):
    z=np.asarray(s21);freq=np.asarray(frequency)
    if (freq.ndim!=1 or np.any(np.diff(freq)<=0) or z.shape!=(3,len(freq)) or not np.isfinite(z).all()
            or np.any(abs(z)<1e-12)):raise ValueError('Expected three comparable nonzero transmission traces')
    a,h,b=z
    phase=lambda x,y:np.angle(y*x.conj(),deg=True)
    d0,d1=h-a,b-h
    return dict(mhz=np.rint(freq*1000).astype(int).tolist(),A0_first_step_deg=phase(a,h).tolist(),
                A1_after_A0_step_deg=phase(h,b).tolist(),total_step_deg=phase(a,b).tolist(),A0_first_share=conditional_share(a,h,b).tolist(),
                A0_change_abs=abs(d0).tolist(),A1_change_abs=abs(d1).tolist(),net_change_abs=abs(b-a).tolist(),power=(abs(z)**2).tolist())


def phase_insertion(path):
    """Compare inserting one fixed hardware command with retaining the original ordered step."""
    first=np.array(path['A0_first_step_deg']);second=np.array(path['A1_after_A0_step_deg'])
    total=np.array(path['total_step_deg']);f=np.array(path['mhz'])
    # Both parts must advance on the same positive phase lift as the original codebook.
    ordered=(first>=0)&(second>=0)&(total>=0)&np.isclose(first+second,total,rtol=0,atol=1e-8)
    peak=np.maximum(abs(first),abs(second))
    return dict(ordered_points=int(ordered.sum()),qualifying_mhz=f[ordered&(peak<=7)].tolist(),
                original_max_step_deg=float(abs(total).max()),inserted_max_step_deg=float(peak.max()),
                reversed_mhz=f[(first<0)|(second<0)].tolist(),first_min_deg=float(first.min()),second_min_deg=float(second.min()))


def replay(case):
    d=case['details'];spec=d['tandem_branch_split'];runs=d['native_runs']
    if len(runs)!=3 or len(spec['states'])!=3:raise ValueError('Three ordered native states required')
    band=[];direct=[];history=[];sources=[];configs=[];gates=[]
    for run,rec in zip(runs,spec['states'],strict=True):
        cfg=json.loads(path_for(run['configuration']).read_bytes());configs.append(cfg)
        gate=json.loads(path_for(run['readback']).read_bytes());gates.append(gate)
        session=json.loads(path_for(run['log']).read_bytes())
        if (gate['gate']!='PASS' or case['file_sha256'][run['project']]!=session['final_sha256'] or session['errors'] or
            session['source_sha256']!=gate['source_sha256']):raise ValueError('Native solve differs from physical release')
        require_convergence(path_for(run['convergence']),target=.01,require_current=True)
        for p,count,store in [(run['export'],51,band),(rec['direct'],3,direct)]:
            f,s,n=read_snp(path_for(p),2)
            if n!={1:'P1',2:'P2'}:raise ValueError('Physical reference planes changed')
            require_linear_grid(f,3.4,3.6,count);require_passive_reciprocal(s);store.append(np.asarray(s)[:,1,0])
        h=verified_history(path_for(rec['pass_report']),path_for(run['convergence']),s[0],3.4)
        check_solver_matrices([path_for(v) for v in rec['matrices']],h,3.4);history.append(h[-3:,1,0])
        sources.append(dict(project=run['project'],export=run['export'],direct=rec['direct']))
    a,h,b=configs
    for key in ('board','lands','b_v','parent_sha256'):
        if a[key]!=b[key] or a[key]!=h[key]:raise ValueError('Changed controls: '+key)
    for key in ('images','outer','contacts','ports'):
        if not gates[0][key]==gates[1][key]==gates[2][key]:raise ValueError('Different physical build: '+key)
    if (h['bias_A0_V']!=b['a_v'] or h['bias_A1_V']!=a['a_v'] or h['curves']!=a['curves']
         or h['curves_A0']!=b['curves'] or b['code']!=a['code']+1):raise ValueError('Hybrid bias assignment')
    for tag,site in gates[0]['roles'].items():
        mid=gates[1]['roles'][tag];end=gates[2]['roles'][tag]
        values=dict(site['values'])
        if tag in ('ALoad0A0','ALoad1A0'):
            values.update(Resistance='pwl(DtcRAhi,Freq)',Capacitance='pwl(DtcCAhi,Freq)')
        if dict(site,values=values)!=mid or end!=site:raise ValueError('Changed boundary '+tag)
    m=path_metrics([3.4,3.5,3.6],direct);whole=path_metrics(np.linspace(3.4,3.6,51),band)
    h0,hm,h1=history
    mixed=conditional_share(h0[:,None,None],hm[None,:,None],h1[None,None,:])
    with np.load(path_for(spec['ads_bank']),allow_pickle=False) as archive:
        if not np.array_equal(archive['controls'],[[a['a_v'],a['a_v']],[b['a_v'],a['a_v']],[a['a_v'],b['a_v']],[b['a_v'],b['a_v']]]):
            raise ValueError('Different four-control ADS study')
        pred=path_metrics(archive['f'],archive['s'][[0,1,3],:,1,0])
    band_diff=np.max(abs(np.array(band)[:,[0,25,50]]-np.array(direct)),axis=1)
    primary=m['A0_first_share'][0]
    settled='A0_first' if mixed.min()>.5 else ('A1_after_A0' if mixed.max()<.5 else 'unresolved_by_last_passes')
    ol=spec['overlap'];held=json.loads(path_for(ol['frozen']).read_bytes());pins=case['file_sha256']
    timing=json.loads(path_for(runs[1]['log']).read_bytes())
    if (held['receipt_sha256']!=pins[ol['receipt']] or held['method_sha256']!=pins[ol['method']]
            or held['mixed_release_sha256']!=pins[runs[1]['release']] or not timing['solve_start']<=held['frozen_at']<timing['solve_end']):
        raise ValueError('Mixed-state forecast was not pinned before the native export')
    forecast=json.loads(path_for(ol['receipt']).read_bytes())['prediction']
    fresh=overlap_forecast(dict(id=spec['terminal_case'],details=dict(tandem_terminal_audit=ol['source'],native_runs=[runs[0],runs[2]])))['prediction']
    if fresh['selected_model']!=forecast['selected_model'] or fresh['frequency_mhz']!=whole['mhz']:
        raise ValueError('Forecast selection or held-out sweep changed')
    checks=[]
    for row,expected in zip(forecast['rows'],fresh['rows'],strict=True):
        if row['model']!=expected['model']:raise ValueError('Sheet hypothesis changed')
        np.testing.assert_allclose(row['mixed_s21_ri'],expected['mixed_s21_ri'],rtol=0,atol=1e-10)
        parts=np.array(row['mixed_s21_ri']);z=parts[:,0]+1j*parts[:,1]
        error=abs(z-band[1])
        checks.append(dict(model=row['model'],impedance_scale=row['scale'],complex_S21_abs_error=error.tolist(),
                           held_out_rms=float(np.mean(error**2)**.5),direct_abs_error=abs(z[[0,25,50]]-direct[1]).tolist(),
                           calibration_error=row['training_code8_center_error'],known_code9_rms=row['code9_rms_s21_error']))
    return dict(case_id=case['id'],observed=dict(band=whole,direct=m,decision_mhz=3400,phase_insertion=phase_insertion(whole),
                        larger_conditional_change=settled,primary_A0_share=primary,
                        independent_mesh_resolution=dict(
                            checked_mhz=[3400], raw_only_mhz=[3500,3600],
                            A0_direction="unresolved", A1_positive_tail_checked_mhz=[3400] if np.all(np.angle(h1[:,None]*hm[None,:].conj())>0) else [],
                            phase_insertion_status="nominal_only", uniformity_status="one_pair_only"),
                        last_three_share_range=[float(mixed.min()),float(mixed.max())],tail_combinations=mixed.size,
                        sweep_direct_max_abs_S21=band_diff.tolist()),evidence=sources,
                prediction=dict(notice='电路级预测，未经 HFSS 验证',ads=pred,held_out_sheet_models=checks,preselected_sheet_model=forecast['selected_model']),
                scope='The magnitude ordering refers only to the 3400 MHz independent-mesh tail comparison and this control order. At 3500 and 3600 MHz the direct phase values are nominal observations without a frequency-specific mesh comparison. One code pair does not establish codebook monotonicity or uniformity.')

