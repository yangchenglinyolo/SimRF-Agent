"""Empirical complex S21 variation and the phase and power changes it can resolve."""
import json

import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp
from .native_adaptive_history import check_solver_matrices, verified_history


def disk(samples):
    values = np.asarray(samples, dtype=complex)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Three finite consecutive native pass values required")
    center = values[-1]
    magnitude = abs(center)
    radius = float(max(abs(values - center)))
    half = None if radius >= magnitude else float(np.rad2deg(np.arcsin(radius / magnitude)))
    return dict(center=[float(center.real), float(center.imag)], radius=radius, half_phase_deg=half,
                power=[float(max(0., magnitude - radius) ** 2), float((magnitude + radius) ** 2)])


def check_limits(lower, upper, limit):
    """Classification on one signed phase lift, with a strict lower and inclusive upper limit."""
    if not np.isfinite([lower, upper, limit]).all() or lower > upper or not 0 < limit < 180:
        raise ValueError("Unordered phase interval or invalid positive step limit")
    if lower > 0 and upper <= limit:
        return "within"
    if upper <= 0 or lower > limit:
        return "outside"
    return "unresolved"


def compare_disks(first, second, limit):
    a, b = (complex(*v['center']) for v in (first, second))
    power = [second['power'][0] - first['power'][1], second['power'][1] - first['power'][0]]
    step = float(np.angle(b * a.conjugate(), deg=True)) if a != 0 and b != 0 else None
    result = dict(step_deg=step, phase_deg=None, phase_status='disk_contains_zero', step_limit='unresolved',
                  change_power=abs(b)**2-abs(a)**2, change_power_interval=power)
    if first['half_phase_deg'] is None or second['half_phase_deg'] is None:
        return result
    half = first['half_phase_deg'] + second['half_phase_deg']
    lo, hi = step - half, step + half
    if lo <= -180 or hi >= 180:
        # Every possible lift lies outside (0,limit] if both sides of the cut miss it.
        outside = (hi >= 180 and lo > limit) or (lo <= -180 and lo + 360 > limit and hi <= 0)
        result.update(phase_status='crosses_phase_cut', step_limit='outside' if outside else 'unresolved')
    else:
        result.update(phase_deg=[lo, hi], phase_status='single_lift', step_limit=check_limits(lo, hi, limit))
    return result


def _read_history(run, record, frequency, matrices_key):
    f, matrices, ports = read_snp(path_for(record['direct']), 2)
    if f.count(frequency) != 1 or ports != {1:'P1', 2:'P2'}:
        raise ValueError("Missing adaptive-frequency S2P anchor or wrong ports")
    history = verified_history(path_for(record['pass_report']), path_for(run['convergence']),
                               matrices[f.index(frequency)], frequency)
    check_solver_matrices([path_for(p) for p in record[matrices_key]], history, frequency)
    values = history[:, 1, 0]
    row = disk(values[-3:])
    checks = []
    for i in range(3, len(values)):
        prior = disk(values[i-3:i])
        distance = float(abs(values[i] - values[i-1]))
        checks.append(dict(pass_number=i+1, radius=prior['radius'], distance=distance, inside=distance <= prior['radius']))
    row.update(tail=[[float(v.real), float(v.imag)] for v in values[-3:]], next_pass_checks=checks)
    return row


def score_repeat(disks, first, second, limit=7.):
    values = np.array([first, second], dtype=complex)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Two finite repeat observations required")
    checks = []
    for value, row in zip(values, disks, strict=True):
        distance = float(abs(value - complex(*row['center'])))
        checks.append(dict(distance=distance, radius=row['radius'], inside=distance <= row['radius']))
    expected = compare_disks(*disks, limit)
    observed = compare_disks(*(disk(np.full(3, v)) for v in values), limit)
    def contains(interval, value):
        return interval[0] <= value <= interval[1] if interval is not None and value is not None else None
    return dict(commands=checks, step_deg=observed['step_deg'], power_change=observed['change_power'],
                within_phase_interval=contains(expected['phase_deg'], observed['step_deg']),
                within_power_interval=contains(expected['change_power_interval'], observed['change_power']))


def replay(method, resolve, *, fine=False):
    from .paired_phase_evidence import replay as verify_pair
    from .tandem_branch_result import replay as verify_order
    from .tandem_high_result import replay as verify_high
    spec = method['details']['adaptive_disk_review']
    original, high, shared = [resolve(spec[k]) for k in ('ordered', 'high', 'coarse')]
    verify_order(original)
    verify_high(high)
    verify_pair(shared)
    low = original['details']
    records = low['tandem_branch_split']['states']
    states = [_read_history(run, state, 3.4, 'matrices') for run, state in zip(low['native_runs'], records, strict=True)]
    h = high['details']
    high_run, = h['native_runs']
    high_state = _read_history(high_run, h['tandem_high_probe'], 3.6, 'pass_files')
    measured = shared['details']
    first, last = measured['paired_phase_mesh']['endpoints'][0]
    pair = {r['arm']:r for r in measured['native_runs']}
    refs = [low['native_runs'][idx] for idx in (0, 2)]
    evidence = []
    z = []
    for run, ref in zip([pair[first], pair[last]], refs, strict=True):
        if json.loads(path_for(run['configuration']).read_bytes()) != json.loads(path_for(ref['configuration']).read_bytes()):
            raise ValueError("Different physical bias or device configuration")
        f, matrix, ports = read_snp(path_for(run['direct']), 2)
        if f.count(3.4) != 1 or ports != {1:'P1', 2:'P2'}:
            raise ValueError("Wrong common-mesh direct measurement")
        z.append(matrix[f.index(3.4)][1][0])
        evidence.append(dict(project=run['project'], direct=run['direct']))
    for run, state in [*zip(low['native_runs'], records, strict=True), (high_run,h['tandem_high_probe'])]:
        evidence.append(dict(project=run['project'], direct=state['direct'], passes=state['pass_report']))
    pairs = {name:compare_disks(states[i], states[j], 7.) for name, i, j in
             [('A0_first',0,1), ('A1_after_A0',1,2), ('original_8_to_9',0,2)]}
    result = dict(case_id=method['id'], observed=dict(ordered_mhz=3400, ordered_states=states, contrasts=pairs,
                high_mhz=3600, high_state=high_state, coarse_repeat=score_repeat([states[0],states[2]], *z)),
                evidence=evidence, scope="Empirical last-three-pass complex S21 disks at each model's adaptive frequency. "
                "The disks have no stated probability or guaranteed error coverage. The coarse same-bias repeat is retrospective.")
    if 'registration' not in spec and not fine:
        return result
    from hub.rag.corpus import digest
    from .dual_hybrid_interstage import same_observations
    plan = json.loads(path_for(spec['registration']).read_bytes())
    if (plan['case_ids'] != {k:spec[k] for k in ('ordered','high','coarse')} or plan['arms'] != ['F8R','F9']
            or plan['mhz'] != 3400 or plan['method_sha256'] != digest(path_for(method['source']))
            or not same_observations(plan['registered_total'], pairs['original_8_to_9'])
            or not same_observations(plan['endpoint_disks'], [states[0],states[2]])):
        raise ValueError("The empirical intervals differ from their registration")
    result['evidence'].append(spec['registration'])
    if fine:
        finer = resolve(plan['receiver_case'])
        verify_pair(finer)
        native = finer['details']
        if native['paired_phase_mesh']['endpoints'][-1] != plan['arms']:
            raise ValueError("Expected the registered finer receiver pair")
        by_arm = {r['arm']:r for r in native['native_runs']}
        values = []
        for key, ref in zip(plan['arms'], refs, strict=True):
            run = by_arm[key]
            release = json.loads(path_for(run['release']).read_bytes())
            if (plan['registered_at'] >= release['released_at']
                    or digest(path_for(run['configuration'])) != plan['command_sha256'][key]
                    or plan['command_sha256'][key] != digest(path_for(ref['configuration']))):
                raise ValueError("The repeat has a different command or predates registration")
            f, matrix, ports = read_snp(path_for(run['direct']), 2)
            if ports != {1:'P1',2:'P2'} or f.count(3.4) != 1:
                raise ValueError("Wrong fine receiver ports or frequency")
            values.append(matrix[f.index(3.4)][1][0])
            result['evidence'].append({k:run[k] for k in ('project','direct','release','mesh_identity')})
        result['observed']['fine_repeat'] = score_repeat([states[0],states[2]], *values)
    return result
