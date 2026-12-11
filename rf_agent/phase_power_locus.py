"""Audit a single-frequency two-bias transmission locus against native ADS fixed-command samples."""
import csv
import json

import numpy as np

from hub.rag.corpus import NOTICE, digest, path_for
from tools.hfss.hfss_evidence import read_snp
from .ads_board_replay import read_native
from .dual_hybrid_fixed_shunt import series_impedance
from .dual_hybrid_states import loaded
from .mxd_loads import impedances

CASE_ID = 'dual35-method-board01-phase-power-locus'


def bias_reflections(va, vb, freq, chip, model):
    """Reflection coefficients of the complete A and B terminations at the board reference planes."""
    w = 2*np.pi*freq
    def diode(voltage):
        c = model['cj0'] / (1 + voltage/model['vj'])**model['m']
        junction = model['rs'] + 1000/(1j*w*c)
        return 1j*w*model['ls'] + 1/(1/junction + 1j*w*model['cp']/1000)
    def gamma(z):
        return (z-50)/(z+50)
    za = gamma(diode(va))
    line0,line1,_ = impedances(freq,za,za,phase_l1_nh=2.1,phase_l2_nh=.82)
    ga = gamma(1/(1/line0+1/line1))
    gb = gamma(50+1/(1/diode(vb)+1/chip))
    return ga, gb


def transmission(core, va, vb, freq, chip, model, *, with_reflection=False):
    """Evaluate A/B bias combinations with matched external ports and both terminated B devices."""
    ga,gb = bias_reflections(va,vb,freq,chip,model)
    wave = np.empty((len(va),len(vb)),dtype=complex)
    reflected = np.empty_like(wave) if with_reflection else None
    for start in range(0,len(va),40):
        window = slice(start,start+40)
        response = loaded(core,ga[window,None],gb[None,:])
        wave[window] = response[...,1,0]
        if with_reflection:
            reflected[window] = response[...,0,0]
    if not np.isfinite(wave).all() or np.min(abs(wave))<1e-13 or np.max(abs(wave))>1.00001:
        raise ValueError("Unresolved or non-passive locus")
    return (reflected,wave) if with_reflection else wave


def contiguous_ranges(mask,step):
    spans = []
    for i,active in enumerate(mask):
        if active:
            if spans and spans[-1][1] == i*step:
                spans[-1][1] += step
            else:
                spans.append([i*step,(i+1)*step])
    return spans


def replay(card, *, audit_gaps=False):
    spec = card['details']['phase_power_locus']
    record = json.loads(path_for(spec['locus']).read_bytes())
    for sha,file in spec['source_by_sha256'].items():
        if digest(path_for(file)) != sha:
            raise ValueError("Locus source fingerprint differs")
    if not set(record['input_sha256'].values()) <= set(spec['source_by_sha256']):
        raise ValueError("Locus input was omitted")
    grid = record['grid']
    if (record['notice']!=NOTICE or record['frequency_ghz']!=3.5 or grid['a_v']!=[.1,12.8,.01]
            or grid['b_v']!=grid['a_v'] or grid['count_per_axis']!=1271 or grid['bin_width_deg']!=5):
        raise ValueError("Registered voltage grid or frequency differs")
    freq = record['frequency_ghz']
    ff, matrix, labels = read_snp(path_for(spec['board_s6p']),6)
    if list(labels.values()) != ['P1','P2','P3','P4','P5','P6']:
        raise ValueError("Different board port mapping")
    center, = np.flatnonzero(np.isclose(ff,freq,rtol=0,atol=1e-12))
    core = np.asarray(matrix)[center]
    chip = series_impedance(path_for(spec['part']),[freq]).item()
    volts = np.arange(10,1281)/100
    wave = transmission(core,volts,volts,freq,chip,spec['diode_model'])
    power = abs(wave)**2
    angle = np.mod(np.angle(wave,deg=True),360)
    step = grid['bin_width_deg']
    sectors = (angle/step).astype(int)
    if digest(path_for(spec['phase_bins']))!=record['files']['phase_bins']['sha256']:
        raise ValueError("Wrong phase occupancy table")
    with path_for(spec['phase_bins']).open(encoding='utf8',newline='') as data:
        bins = list(csv.DictReader(data))
    thresholds = (.30,.55,.90)
    maxima = []
    if len(bins)!=360//step or wave.size!=grid['joint_commands'] or wave.size!=record['finite_command_counts']:
        raise ValueError("Incomplete recorded angle sectors or voltage grid")
    for k,row in enumerate(bins):
        selected = np.flatnonzero(sectors.ravel()==k)
        if (not selected.size or int(row['start_deg'])!=k*step or int(row['end_deg'])!=(k+1)*step
                or int(row['commands'])!=selected.size):
            raise ValueError("Locus phase membership differs")
        ratios = power.ravel()[selected]
        i,j = np.unravel_index(selected[ratios.argmax()],power.shape)
        maxima.append(float(power[i,j]))
        fields = ('min_power_ratio','max_power_ratio','phase_of_max_deg','va_v_of_max','vb_v_of_max')
        np.testing.assert_allclose([ratios.min(), power[i,j], angle[i,j], volts[i], volts[j]],
                                   [float(row[f]) for f in fields], atol=2e-9, rtol=0)
        if any(np.count_nonzero(ratios>=t)!=int(row[f'commands_ge_{int(t*100)}pct']) for t in thresholds):
            raise ValueError("Locus threshold occupancy differs")
    hit = {}
    for threshold in thresholds:
        present = np.asarray(maxima)>=threshold
        hit[f'{threshold:.2f}']=dict(hit_bins=int(present.sum()),hit_ranges_deg=contiguous_ranges(present,step),
                                    miss_ranges_deg=contiguous_ranges(~present,step))
    if hit!=record['threshold_hit_summary']:
        raise ValueError("Saved threshold occupancy differs")
    datasets = [path_for(name) for name in spec['ads_datasets']]
    bank = path_for(spec['native_bank'])
    native = read_native(bank,datasets)
    with np.load(bank,allow_pickle=False) as values:
        native_center, = np.flatnonzero(np.isclose(values['frequency_ghz'],freq,rtol=0,atol=1e-12))
        s21 = values['matrices'][:,:,native_center,1,0]
        a,b = values['a_v'],values['b_v']
    if a.shape!=(2,128) or b.shape!=(2,128) or not np.all(b==b[:,:1]):
        raise ValueError("The audited commands require the registered constant B per tier")
    ia, ib = np.rint(a*100).astype(int)-10, np.rint(b*100).astype(int)-10
    np.testing.assert_allclose(volts[ia],a,atol=1e-12,rtol=0)
    np.testing.assert_allclose(volts[ib],b,atol=1e-12,rtol=0)
    error = np.max(abs(wave[ia,ib]-s21),axis=1)
    if np.any(error>2e-7):
        raise ValueError("Grid does not reproduce both native fixed-command sweeps")
    np.testing.assert_allclose(error,record['max_abs_S21_vs_native_ADS_by_tier'],rtol=0,atol=4e-13)
    if digest(path_for(spec['fixed_codes'])) != record['files']['fixed_codes']['sha256']:
        raise ValueError("Wrong historical commands")
    with path_for(spec['fixed_codes']).open(encoding='utf8',newline='') as fp:
        for command, row in zip(np.ndindex(2,128), csv.DictReader(fp),strict=True):
            tier,code=command
            if row['tier']!=('low','high')[tier] or int(row['code'])!=code:
                raise ValueError("Fixed code order differs")
            np.testing.assert_allclose([float(row[x]) for x in ('va_v','vb_v','s21_real','s21_imag','phase_deg','power_ratio')],
                [a[tier,code],b[tier,code],s21[command].real,s21[command].imag,
                 np.mod(np.angle(s21[command],deg=True),360),abs(s21[command])**2],rtol=0,atol=2e-10)
    weakest, strongest = int(np.argmin(maxima)), int(np.argmax(maxima))
    for idx,key in ((weakest,'worst_angle_bin'),(strongest,'global_maximum')):
        if record[key]['start_deg']!=idx*step or abs(record[key]['max_power_ratio']-maxima[idx])>2e-10:
            raise ValueError("Recorded extremum differs")
    observed=dict(notice=NOTICE,frequency_ghz=freq,recomputed_joint_commands=int(wave.size),phase_bins_recomputed=len(bins),
                  native_readback=native,fixed_center_commands_verified=256,max_abs_S21_error_by_tier=error.tolist(),
                  threshold_hit_summary=hit,worst_angle_bin=record['worst_angle_bin'],global_maximum=record['global_maximum'],
                  scope=record['scope'],source_paper=card['details']['publication'])
    if audit_gaps:
        from .circular_power_gaps import audit
        with np.load(bank,allow_pickle=False) as values:
            observed['circular_gap_audit']=audit(wave,volts,values['matrices'][...,1,0],values['frequency_ghz'])
    return dict(case_id=card['id'],observed=observed,evidence=card['details']['files'])
