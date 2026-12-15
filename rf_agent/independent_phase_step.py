"""Compare signed two-command steps at independently solved frequencies of a frozen fit."""
from pathlib import Path

import numpy as np

from .phase_metrology import signed_step
from tools.hfss.hfss_evidence import read_snp, require_passive_reciprocal


def _samples(path, project):
    path = Path(path)
    headers = [line.split(':', 1)[1].strip() for line in path.read_text('utf-8-sig').splitlines()
               if line.lstrip('! ').startswith('File:') and line.startswith('!')]
    if headers != [Path(project).as_posix()]:
        raise ValueError('Touchstone file belongs to a different HFSS project')
    ghz, matrix, ports = read_snp(path, 2)
    if ports != {1: 'P1', 2: 'P2'}:
        raise ValueError('Expected the physical P1 and P2 port order')
    require_passive_reciprocal(matrix)
    frequencies = np.array(ghz) * 1e9
    hz = np.rint(frequencies).astype('int64')
    if not np.allclose(frequencies, hz, rtol=0, atol=.1) or len(hz) != len(set(hz)):
        raise ValueError('Invalid Touchstone frequency grid')
    return dict(zip(hz, np.asarray(matrix)[:, 1, 0], strict=True))


def compare_step(frequencies_hz, endpoints):
    """Each endpoint supplies its original fit, held-out direct S2P, and solver-profile support."""
    selected = list(frequencies_hz)
    if len(endpoints) != 2 or not selected or len(set(selected)) != len(selected):
        raise ValueError('Two states and distinct comparison frequencies are required')
    fits, solved = [], []
    for arm in endpoints:
        if set(selected) & set(arm['basis_hz']) or not set(selected) <= set(arm['new_solves_hz']):
            raise ValueError('A requested frequency is fitted, reused, or missing a matrix solve')
        for curves, kind in ((fits, 'fit'), (solved, 'direct')):
            values = _samples(arm[kind], arm[kind+'_project'])
            if not set(selected) <= values.keys():
                raise ValueError('Requested frequency absent from the export')
            curves.append(np.array([values[f] for f in selected]))
    fit_step, direct_step = signed_step(*fits), signed_step(*solved)
    offsets = signed_step(np.asarray(fits), np.asarray(solved))
    delta = direct_step - fit_step
    if np.max(np.abs([fit_step, direct_step])) >= 90 or not np.allclose(
            delta, offsets[1] - offsets[0], rtol=0, atol=1e-9):
        raise ValueError('Adjacent phase lift or signed differential identity is ambiguous')
    return [dict(hz=int(f), fit_deg=float(fit_step[i]), direct_deg=float(direct_step[i]),
                 direct_minus_fit_deg=float(delta[i]), direct_within_limits=bool(0 < direct_step[i] <= 7),
                 fit_within_limits=bool(0 < fit_step[i] <= 7),
                 state_phase_direct_minus_fit_deg=offsets[:, i].tolist(),
                 direct_power_ratio=[float(abs(s[i])**2) for s in solved])
            for i, f in enumerate(selected)]
