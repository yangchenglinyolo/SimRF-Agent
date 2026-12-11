"""Locate measured power limits while keeping each physical command fixed."""
import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp, require_passive_reciprocal
from .bypass_power_balance import fractions


def sampled_matrices(path, mhz):
    ghz, matrix, ports = read_snp(path_for(path), 2)
    hz = np.asarray(ghz) * 1e9
    requested = np.asarray(mhz) * 10**6
    positions = np.searchsorted(np.rint(hz).astype(np.int64), requested)
    if (ports != {1:'P1', 2:'P2'} or not np.all(np.diff(hz)>0) or np.any(positions>=len(hz))
            or not np.allclose(hz[positions], requested, rtol=0, atol=.1)):
        raise ValueError('Both physical ports and all requested frequencies must match the export')
    require_passive_reciprocal(matrix)
    return np.asarray(matrix)[positions]


def power_limits(mhz, codes, matrices, target):
    """Compare the best fixed floor with an upper bound at a single common frequency."""
    f, commands = np.asarray(mhz), np.asarray(codes)
    if (f.ndim!=1 or not f.size or not np.all(np.diff(f)>0) or commands.ndim!=1 or not commands.size
            or not np.all(np.diff(commands)>0) or np.shape(matrices)!=(len(commands),len(f),2,2)
            or not 0<target<=1):
        raise ValueError('Expected ordered frequencies, distinct ordered commands and a high power target')
    balance = fractions(matrices)
    power = balance[:,:,0]
    ceiling = power.max(axis=0)
    worst = int(ceiling.argmin())
    floors = power.min(axis=1)
    best = float(floors.max())

    def state(row, col):
        t,r,u = balance[row,col]
        return dict(code=int(commands[row]),mhz=int(f[col]),power=float(t),reflected=float(r),unreturned=float(u))

    return dict(mhz=f.tolist(), high_codes=commands.tolist(), ceiling=ceiling.tolist(),
                limiting_states=[state(i,worst) for i in np.flatnonzero(abs(power[:,worst]-ceiling[worst])<=1e-12)],
                fixed_floor=best, best_fixed_states=[state(i,int(power[i].argmin()))
                    for i in np.flatnonzero(abs(floors-best)<=1e-12)],
                fixed_floors={str(int(c)):float(v) for c,v in zip(commands,floors,strict=True)},
                all_tested_below_target_mhz=f[ceiling<target-1e-12].tolist())


def review(row, sources, target):
    mhz = np.asarray(row['mhz'])
    low_states, high_states = sources
    codes = sorted(high_states)
    high = np.stack([sampled_matrices(high_states[c]['export'],mhz) for c in codes])
    common = set.intersection(*(set(high_states[c]['exact_sample_hz']) for c in codes))
    actual = np.flatnonzero(np.isin(mhz*10**6,list(common)))
    if not len(actual):
        raise ValueError('The high states have no common matrix frequency')
    sampled = power_limits(mhz,codes,high,target)
    shared = power_limits(mhz[actual],codes,high[:,actual],target)
    # Retain the center-calibrated command as the control. Each alternative below is one fixed measured state.
    contrasts = []
    for item in row['rows']:
        if item['calibrated'] is None:
            continue
        low_code = item['low_code']
        low = sampled_matrices(low_states[low_code]['export'],mhz)[:,1,0]
        for winner in sampled['best_fixed_states']:
            code = winner['code']
            z = high[codes.index(code),:,1,0]
            valid = (abs(low)>=1e-10) & (abs(z)>=1e-10)
            shift = abs(np.angle(z*low.conjugate(),deg=True))
            indices = np.flatnonzero(valid)
            k = int(indices[shift[indices].argmax()]) if len(indices) else None
            selected = item['calibrated']
            paired_knots = set(low_states[low_code]['exact_sample_hz']) & set(high_states[code]['exact_sample_hz'])
            selected_angles = [abs(v) for v in selected['switch_deg'] if v is not None]
            contrasts.append(dict(low_code=low_code,center_selected_high=selected['high_code'],
                selected_power_floor=selected['band_min_high'],selected_worst_deg=max(selected_angles,default=None),
                selected_undefined_mhz=selected['undefined_phase_mhz'],
                power_control_code=code,power_control_worst_deg=float(shift[k]) if k is not None else None,
                power_control_worst_mhz=int(mhz[k]) if k is not None else None,
                power_control_worst_is_shared_matrix=int(mhz[k])*10**6 in paired_knots if k is not None else False,
                undefined_mhz=mhz[~valid].tolist()))
    return dict(sweep=sampled,common_matrices=shared,rows=contrasts)


def archived(result):
    groups = [{},{}]
    for e in result['evidence']:
        groups[result['power_tiers'].index(e['tier'])][e['code']] = e
    return dict(case_id=result['case_id'],target_high=result['preferred_power'][1],
                **review(result,groups,result['preferred_power'][1]),evidence=result['evidence'],
                scope='Fixed measured commands and 50-ohm ports. The ceiling bounds this finite high-tier set. '
                'The unreturned fraction includes all power absent from the two port waves.')


def midpoint(result, low, high):
    output = []
    for i,row in enumerate(result['rows']):
        groups = []
        for card in (low,high):
            detail=card['details']
            spec=detail['heldout_phase_transfer']
            runs={r['arm']:r for r in detail['native_runs']}
            groups.append({code:dict(export=runs[arm]['direct'],exact_sample_hz=[f*10**6 for f in row['mhz']])
                for code,arm in zip(spec['codes'],spec['endpoints'][i],strict=True)})
        output.append(dict(mesh=row['mesh'],**review(row,groups,row['preferred_power'][1])))
    return dict(case_id=high['id'],target_high=result['rows'][0]['preferred_power'][1],rows=output,
                evidence=result['evidence'],scope='Codes 63 and 64 only. Both meshes at the eleven registered direct frequencies.')
