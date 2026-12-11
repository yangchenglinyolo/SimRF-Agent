"""Separate matched two-port power changes and rank single-branch feed experiments."""
import numpy as np
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_loadfeed import LEVELS, criteria, gains
from .dual_hybrid_shunt_valleys import read
from hub.rag.corpus import path_for

def power_balance(middle, high):
    """High-minus-middle output, with separate contributions from reflection and unobserved power."""
    matrix=np.asarray([middle,high])
    if matrix.ndim!=4 or matrix.shape[2:]!=(2,2) or not np.isfinite(matrix).all():
        raise ValueError('Need two matched-port complex matrices on the same frequency grid')
    reflected=abs(matrix[:,:,0,0])**2
    out=abs(matrix[:,:,1,0])**2
    residual=1-reflected-out
    if residual.min() < -1e-6:raise ValueError('Output and reflection exceed the available incident power')
    reflection_term=reflected[0]-reflected[1]
    residual_term=residual[0]-residual[1]
    np.testing.assert_allclose(out[1]-out[0],reflection_term+residual_term,rtol=0,atol=1e-12)
    return [dict(margin=float(b-a),reflection_term=float(t),residual_term=float(u),
                 middle=dict(reflected=float(reflected[0,i]),output=float(a),residual=float(residual[0,i])),
                 high=dict(reflected=float(reflected[1,i]),output=float(b),residual=float(residual[1,i])))
            for i,(a,b,t,u) in enumerate(zip(out[0],out[1],reflection_term,residual_term))]

def channels(case, outcome):
    if outcome['case_id']!=case['id']:raise ValueError('Incorrect paired control')
    rows=outcome['observed']['rows'];freqs=[row['mhz'] for row in rows]
    modes={}
    for mode in ('original','trial'):
        rr={r['level']:r for r in case['details']['native_runs'] if r['mode']==mode}
        values=power_balance(*(direct_matrix(path_for(rr[k]['export']),freqs) for k in ('middle','high')))
        for freq,row,saved in zip(freqs,values,rows):
            np.testing.assert_allclose(row['margin'],saved[mode],rtol=0,atol=1e-12)
            row['mhz']=freq
        modes[mode]=values
    return dict(case_id=case['id'],evidence=outcome['evidence'],observed=dict(channels=modes,
        residual_scope='Power unaccounted for at the matched external ports. This includes dissipation and radiation.'))

def rank_single_feed(case,prior,hardware,field):
    conf=case['details'];ads=read(conf['single_feed_ads']);budget=read(conf['port_budget'])
    if budget['case_id']!=prior['id'] or hardware['id']!=prior['details']['reference_case'] or field['id']!=conf['load_power_case']:
        raise ValueError('Mismatched prior physical studies')
    source=read(conf['branch_evidence'])
    if source['case_id']!=field['id']:raise ValueError('Invalid branch diagnostic')
    diagnostic=[v for v in source['observed']['contrasts'] if v['mode']=='original' and v['mhz']==3276]
    contrast,=diagnostic
    anchor_row,=[v for v in budget['observed']['channels']['original'] if v['mhz']==contrast['mhz']]
    if not contrast['sign_agrees'] or min(contrast['upper'],contrast['lower'])<=0:
        raise ValueError('The matched-port and intact-field observations fail to support a load-branch intervention')
    np.testing.assert_allclose(contrast['direct_residual'],-anchor_row['residual_term'],atol=1e-6,rtol=0)
    freqs=np.arange(3100,3901,4);center=100
    np.testing.assert_allclose(ads['frequency_ghz'],freqs/1000,atol=1e-10,rtol=0)
    lookup={(r['side'],r['delta_mm'],r['level']):r for r in ads['rows']}
    expected=[('control',0)]+[(s,d) for s in ('upper','lower') for d in (-1.,-.5,.5,1.)]
    if len(ads['rows'])!=len(expected)*3 or set(lookup)!={(s,d,k) for s,d in expected for k in LEVELS}:raise ValueError('Incomplete candidate data')
    ctl={r['level']:r for r in hardware['details']['native_runs']}
    baseline=np.array([direct_matrix(path_for(ctl[k]['baseline']['full_export']),freqs)[:,1,0] for k in LEVELS])
    obs=budget['observed']['channels'];focus=[i for i in range(len(obs['original'])) if obs['original'][i]['mhz']<3300]
    idx=[list(freqs).index(obs['original'][i]['mhz']) for i in focus]
    anchor=np.array([obs['original'][i]['margin'] for i in focus])
    def circuit(side,delta):
        response=[]
        for k in LEVELS:
            row=lookup[side,delta,k]
            if (row['arm']!=ctl[k]['arm'] or case['file_sha256'][row['dataset']]!=row['sha256'] or case['file_sha256'][row['netlist']]!=row['netlist_sha256']):
                raise ValueError('ADS circuit hashes or command changed')
            z=np.asarray(row['s21_ri'])
            if z.shape!=(201,2) or not np.isfinite(z).all():raise ValueError('Malformed ADS complex transfer')
            transfer=z[:,0]+1j*z[:,1]
            np.testing.assert_allclose(abs(transfer)**2,row['power'],atol=1e-11,rtol=0)
            response.append(transfer)
        return np.asarray(response)
    prev=circuit('control',0);p0=abs(baseline)**2;old=criteria(p0)
    ranking=[]
    for side,delta in expected[1:]:
        new=circuit(side,delta);change=abs(new)**2-abs(prev)**2
        shift=gains(old,criteria(p0+change))
        predicted=anchor+change[2,idx]-change[1,idx]
        minimum_gain=float(min(predicted)-min(anchor))
        phase=float(max(abs(np.angle(new[:,center]*prev[:,center].conj(),deg=True))))
        ranking.append(dict(side=side,delta_mm=delta,gains=shift,worst_direct_margin_gain=minimum_gain,
                            weakest_gain=min(minimum_gain,*shift.values()),max_center_phase_change_deg=phase))
    pick=max(ranking,key=lambda r:(r['weakest_gain'],r['worst_direct_margin_gain'],-r['max_center_phase_change_deg']))
    plan=dict(test='change_one_absorber_feed',side=pick['side'],delta_mm=pick['delta_mm'],reference_mm=2,trial_mm=2+pick['delta_mm'],code=119,
              arms=[dict(level=k,arm=ctl[k]['arm'],b_v=v) for k,v in zip(LEVELS,(.5,4.2,6))],field_mhz=[3248,3276,3500],adapt_mhz=3316,
              frequency_mhz=sorted({3100,3900,3384,3500,3316,*[r['mhz'] for r in obs['original']]}),
              criterion='Check original and moved high-minus-middle minima on common directly solved frequencies; preserve center middle error, worst low error and high floor. Record fixed-code center phase and all changed copper, sheet and via coordinates.')
    return dict(case_id=case['id'],evidence=[dict(hardware=hardware['id'],power=prior['id'],branch_fields=source['case_id'],ads=conf['single_feed_ads'])],
                observed=dict(reference=old,branch_contrast=contrast,original_direct_margin=anchor.tolist(),frequencies_mhz=freqs[idx].tolist()),prediction=dict(notice=ads['notice'],ranking=ranking),proposal=plan)
