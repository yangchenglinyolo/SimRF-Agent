"""Quantify the amplitude and phase errors of a center-calibrated discrete power control."""
import json
from collections import defaultdict

import numpy as np

from hub.rag.corpus import path_for
from .dual_hybrid import network
from .dual_hybrid_coverage import from_case


def resolution(mhz, s21, tiers, requested, center=3500, calibration_power=None):
    """Choose the nearest measured power at center and keep that command at every frequency."""
    f = np.asarray(mhz)
    z = np.asarray(s21)
    lo, hi = requested
    if (f.ndim != 1 or not len(f) or np.any(np.diff(f) <= 0) or np.count_nonzero(f == center) != 1
            or not 0 <= lo < hi <= 1 or not tiers or len(set(tiers)) != len(tiers)
            or z.shape != (len(tiers), len(f)) or not np.isfinite(z).all()):
        raise ValueError("Expected ordered samples, unique physical tiers and an increasing power interval")
    ic = int(np.flatnonzero(f == center)[0])
    power = np.abs(z) ** 2
    if np.max(power) > 1.00001:
        raise ValueError("Passive power transmission exceeds unity")
    # Equal center powers select the first supplied tier. A midpoint belongs to its lower-power tier.
    calibration = power[:, ic] if calibration_power is None else np.asarray(calibration_power)
    if calibration.shape != (len(tiers),) or not np.isfinite(calibration).all() or np.min(calibration) < 0:
        raise ValueError("The frozen calibration must have one finite power per tier")
    levels, rows = np.unique(calibration, return_index=True)
    cuts = (levels[1:] + levels[:-1]) / 2
    first = int(np.searchsorted(cuts, lo, side="left"))
    last = int(np.searchsorted(cuts, hi, side="left"))
    cells = []
    errors = []
    targets = []
    for i in range(first, last + 1):
        a = max(lo, cuts[i - 1]) if i else lo
        b = min(hi, cuts[i]) if i < len(cuts) else hi
        row = rows[i]
        # The supremum on each cell occurs at one of its edges, including a one-sided limit.
        edge_errors = np.abs(power[row] - np.array([[a], [b]]))
        index = np.argmax(edge_errors, axis=0)
        targets.append(np.where(index, b, a))
        errors.append(edge_errors[index, np.arange(len(f))])
        cells.append(dict(tier=tiers[row], lower=float(a), upper=float(b), includes_lower=i == first,
                          center_power=float(levels[i])))
    errors = np.asarray(errors)
    targets = np.asarray(targets)
    used = rows[first:last + 1]
    def witness(columns):
        i, j = np.unravel_index(np.argmax(errors[:, columns]), (len(cells), len(columns)))
        j = columns[j]
        p = float(targets[i, j])
        cell = cells[i]
        return dict(mhz=int(f[j]), tier=cell['tier'], requested=p, measured=float(power[used[i], j]),
                    error=float(errors[i, j]), one_sided_limit=p == cell['lower'] and not cell['includes_lower'])
    # Report phase separately from the adjacent phase-code step specification.
    max_phase = None
    if np.all(np.abs(z[used]) > 1e-12):
        peak = -1.
        for k, i in enumerate(used):
            phases = np.abs(np.angle(z[used[k:]] * z[i].conj(), deg=True))
            m, j = np.unravel_index(phases.argmax(), phases.shape)
            if phases[m, j] > peak:
                peak = float(phases[m, j])
                max_phase = dict(degrees=peak, mhz=int(f[j]), tiers=[tiers[i], tiers[used[k+m]]])
    deficit = np.maximum(hi - power.max(axis=0), 0.)
    j = int(np.argmax(deficit))
    return dict(cells=cells, center=witness([ic]), worst=witness(np.arange(len(f))),
                worst_by_frequency=errors.max(axis=0).tolist(), max_phase_between_used_tiers=max_phase,
                high_target_necessary_shortfall=dict(mhz=int(f[j]), shortfall=float(deficit[j]),
                                                     greatest_available_power=float(power[:, j].max())),
                endpoint_power=[power[used[0]].tolist(), power[used[-1]].tolist()])


def replay(case, requested, band):
    if 'codebook' not in case['details']:
        raise ValueError("This review requires directly solved physical states and their frozen multi-tier codebook")
    verified = from_case(case)
    book = json.loads(path_for(case['details']['codebook']).read_bytes())
    labels = sorted(range(len(book['rows'])), key=lambda i: book['rows'][i]['target_power'])
    if band[0] >= band[1] or not band[0] <= 3500 <= band[1]:
        raise ValueError("Select a solved observation band containing the calibration frequency")
    traces = defaultdict(dict)
    for source in verified['evidence']:
        command = book['states'][source['arm']]
        f, matrix = network(path_for(source['export']), 2)
        mhz = np.rint(f * 1000).astype(int)
        if not np.isin(band, mhz).all():
            raise ValueError("Both band endpoints must be present in the native exports")
        keep = (mhz >= band[0]) & (mhz <= band[1])
        code, tier = command['code'], command['power_row']
        if tier in traces[code]:
            raise ValueError("Duplicate physical command for one code and tier")
        traces[code][tier] = matrix[keep, 1, 0]
    rows = []
    for code, wave in sorted(traces.items()):
        if set(wave) == set(labels):
            rows.append(dict(code=code, **resolution(mhz[keep], [wave[i] for i in labels], labels, requested)))
    return dict(case_id=case['id'], power_interval=list(requested), mhz=mhz[keep].tolist(), rows=rows,
                measured_tiers={str(code): sorted(wave) for code, wave in sorted(traces.items())},
                expected_codes=len(book['rows'][0]['ca_pf']), expected_tiers=len(labels), evidence=verified['evidence'],
                scope="Matched 50-ohm P2. Only codes with every physical tier are scored. Nearest power at 3.5 GHz "
                      "is frozen across the sampled band. No interpolation between physical power commands.")
