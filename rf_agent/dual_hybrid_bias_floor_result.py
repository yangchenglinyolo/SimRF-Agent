"""Replay a fixed-voltage interior probe on the same loaded dual hybrid and two native meshes."""
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_bias_floor import choose
from .dual_hybrid_interstage import resolved_change
from .dual_hybrid_loadfeed_result import summarize
from .dual_hybrid_point_audit import direct_matrix
from .native_field_storage import require_full_field_points

def read(key):
    return json.loads(path_for(key).read_bytes())

def assess(case, parent):
    fields = case['details']
    form = fields['fixed_shunt_bias_study']
    selected = read(form)
    q = selected['proposal']
    run, = fields['native_runs']
    control = {r['level']:r for r in parent['details']['native_runs']}
    original = control['low']
    pins = case['file_sha256']
    g, session, release = [read(run[k]) for k in ('readback','log','release')]
    old = read(original['readback'])
    direct = q['direct_mhz']
    grid = list(range(3100,3901,4))
    if (parent['id'] != fields['reference_case'] or set(control) != {'low','middle','high'}
        or q['test'] != 'probe_interior_b_voltage' or run['arm'] != original['arm']
        or (q['code'],q['a_v'],q['reference_b_v']) != (119,12,.5)
        or release['decision']['selected_action'] != 'test_interior_low_bias' or not release['decision']['token']
        or release['plan'] != q or not g['pass'] or not old['pass'] or session['errors']
        or (g['bias_v'],g['fixed_part']) != (q['bias_v'],q['part']) or old['part'] != q['part']
        or not release['released_at']<=g['checked_at']<=session['solve_start']<=session['direct_end']<=session['solve_end']
        or release['parent_sha256'] != parent['file_sha256'][original['presolve']]
        or g['presolve_sha256'] != pins[run['presolve']] or session['final_sha256'] != pins[run['project']]
        or g['lines'] != old['lines'] or g['radiation_faces'] != old['radiation_faces'] or g['contact'] != old['contact']
        or g['points_per_dataset'] != len(q['frequency_ghz'])):
        raise ValueError('Different board, command, M4 release or native session')
    expected = {pins[form],*(pins[k] for k in fields['ads'].values()),*(parent['file_sha256'][r['direct']] for r in control.values()),parent['file_sha256'][original['export']],release['parent_sha256']}
    if expected-set(release['inputs'].values()) or selected['inputs'].items()-release['inputs'].items():
        raise ValueError('Missing pre-solve inputs')
    before,after = [path_for(r['presolve']).read_bytes().decode('latin1') for r in (original,run)]
    if native_board(before) != native_board(after):
        raise ValueError('Changed native copper or external ports')
    require_full_field_points(after,'Spot',direct)
    for key,name in [('rp','DtcRB'),('cp','DtcCB')]:
        readback = np.loadtxt(path_for(run[key]),skiprows=1)
        np.testing.assert_allclose(readback,np.column_stack((q['frequency_ghz'],q[name])),atol=1e-8,rtol=1e-8)
    for key,target in [('direct_conv',.01),('convergence',.02)]:
        require_convergence(path_for(run[key]),target=target,require_current=True)
    if ('Interpolating sweep converged and is passive' not in path_for(run['profile']).read_text(errors='replace')
        or 'Discrete HFSS Frequency Sweep' not in path_for(run['direct_prof']).read_text(errors='replace')):
        raise ValueError('Missing native sweep profile')
    levels = ('low','middle','high')
    spot = np.array([direct_matrix(path_for(control[k]['direct']),direct) for k in levels])
    full = np.array([direct_matrix(path_for(control[k]['export']),grid) for k in levels])
    trial = direct_matrix(path_for(run['export']),grid)
    trial_spot = direct_matrix(path_for(run['direct']),direct)
    with np.load(path_for(fields['ads']['matrix'])) as archive:
        replay = choose(archive['volts'],archive['ghz'],archive['s'],q['anchor_volts'],(abs(spot[:,direct.index(3500),1,0])**2).tolist())
    if replay['bias_v'] != q['bias_v']:
        raise ValueError('Command cannot be reproduced from frozen screening data')
    for key in ('native_anchor_power','ads_anchor_power'):
        np.testing.assert_allclose(q[key],replay[key],rtol=0,atol=1e-12)
    original_power = abs(full[:,:,1,0])**2
    trial_power = original_power.copy()
    trial_power[0] = abs(trial[:,1,0])**2
    target = q['low_target']
    def metrics(power):
        result = summarize(power,grid)
        error = abs(power[0]-target)
        result.update(worst_low_error=float(max(error)),worst_low_mhz=grid[int(np.argmax(error))],
                      center_error=float(error[grid.index(3500)]),center_mid_minus_low=float(result['center'][1]-result['center'][0]))
        return result
    points = []
    for i,mhz in enumerate(direct):
        j = grid.index(mhz)
        a,b = float(abs(spot[0,i,1,0])**2), float(abs(trial_spot[i,1,0])**2)
        full_gain = abs(original_power[0,j]-target)-abs(trial_power[0,j]-target)
        gain = resolved_change(float(full_gain),abs(a-target)-abs(b-target))
        points.append(dict(mhz=mhz,reference=a,probe=b,change=gain))
    center = grid.index(3500)
    phase = float(np.angle(trial[center,1,0]*full[0,center,1,0].conj(),deg=True))
    a,b = metrics(original_power),metrics(trial_power)
    observed = dict(reference_bias_v=q['reference_b_v'],probe_bias_v=q['bias_v'],reference=a,probe=b,
                    center_phase_shift_deg=phase,target=target,direct=points,
                    center_direction=next(r['change']['direction'] for r in points if r['mhz']==3500),
                    native_center_brackets_target=bool((a['center'][0]-target)*(b['center'][0]-target)<0))
    evidence = [{k:r[k] for k in ('project','export','direct','presolve')} for r in [original,run,control['middle'],control['high']]]
    return dict(case_id=case['id'],observed=observed,evidence=evidence)
