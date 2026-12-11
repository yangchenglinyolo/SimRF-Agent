"""Read the six-terminal geometry receipt and replay the printed bridge's solver exports."""
import json
import re
from pathlib import Path

import numpy as np
from tools.hfss.hfss_common import sha256_file
from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal, require_convergence


def verify_presolve(folder):
    folder = Path(folder)
    layout = json.loads((folder / 'board.json').read_bytes())
    check = json.loads((folder / 'readback.json').read_bytes())
    model = folder / 'presolve.aedt'
    if sha256_file(model) != check['source_sha256'] or check['parent_sha256'] != layout['parent_sha256']:
        raise ValueError('Physical board or retained coupon differs')
    if len(set(check['exterior_faces'])) != 6 or check['job_ram_percent'] != 55:
        raise ValueError('Radiation enclosure or job configuration differs')
    for name, digest in check['images'].items():
        if sha256_file(folder / (name + '.png')) != digest:
            raise ValueError('Geometry view differs: ' + name)
    for part in layout['additions']:
        np.testing.assert_allclose(check['actual'][part['name']], part['bounds'], atol=1e-8, rtol=0)
    raw = model.read_text('latin1')
    for term in layout['terminals']:
        name = term['port']
        block = raw.rsplit("$begin '" + name + "'", 1)[-1].split("$end '" + name + "'", 1)[0]
        if any(t not in block for t in ("BoundType='Lumped Port'", "UseIntLine=true", "RenormImp='50ohm'", "DoDeembed=false")):
            raise ValueError('Boundary readback differs: ' + name)
        endpoints = [[float(v) for v in re.findall(axis + r"Position='([-+.\deE]+)(?:mm)?'", block)] for axis in 'XYZ']
        x, y = term['xy']
        np.testing.assert_allclose(endpoints, [[x, x], [y, y], [-.7445, .0175]], atol=1e-8, rtol=0)
        contact = check['contacts'][name]
        if len(set(contact['faces'])) != 2 or abs(contact['area_each_mm2'] - term['width'] * .035) > 1e-9:
            raise ValueError('Copper contact differs: ' + name)
    return check


def assess(model, band, direct, convergence, ads, session):
    solved = json.loads(Path(session).read_bytes())
    if solved['errors'] or sha256_file(model) != solved['final_sha256']:
        raise ValueError('Solved six-port differs')
    conv = require_convergence(convergence, target=.02, require_current=True)
    f, s, ports = read_snp(Path(band), 6)
    fd, sd, dp = read_snp(Path(direct), 6)
    fa, sa, ap = read_snp(Path(ads), 6)
    roles = ['A_input', 'B_output', 'A_load_0', 'A_load_1', 'B_load_0', 'B_load_1']
    if ports != {i: 'P' + str(i) for i in range(1, 7)} or dp != ports or list(ap.values()) != roles:
        raise ValueError('Six-port reference plane order differs')
    for grid, count in [(f, 51), (fd, 3), (fa, 51)]:
        require_linear_grid(grid, 3.4, 3.6, count)
    for data in [s, sd]:
        require_passive_reciprocal(data)
    s, sd, sa = map(np.asarray, (s, sd, sa))
    ids = [0, 25, 50]
    diff = abs(sd - sa[ids])
    i, row, col = map(int, np.unravel_index(diff.argmax(), diff.shape))
    observed = dict(convergence=conv, frequency_ghz=list(f), roles=roles,
                    band_direct_max_abs=float(abs(s[ids] - sd).max()),
                    p1_db=(20 * np.log10(np.maximum(abs(s[:, :, 0]), 1e-16))).T.tolist(),
                    common_ground=True)
    diagnostic = dict(max_abs=float(diff.max()), ports=[row + 1, col + 1], mhz=round(fd[i] * 1000),
                      agrees_with_screen=bool(diff.max() <= .1))
    return dict(observed=observed, comparison=diagnostic)


def replay(case):
    from hub.rag.corpus import path_for
    from .dual_hybrid_coupled_screen import replay as replay_ads
    details = case['details']
    entry = details['tandem_board_six']
    run = details['native_runs'][0]
    result = assess(*(path_for(name) for name in (run['project'], run['export'], entry['direct'],
                                                  run['convergence'], entry['ads'], run['log'])))
    sub = json.loads(path_for(entry['substitution']).read_bytes())
    if sub['imported_sha256'] != sha256_file(path_for(run['export'])):
        raise ValueError('ADS loads refer to a different six-port')
    return dict(case_id=case['id'], **result, prediction=replay_ads(case)['prediction'],
                evidence=[run['project'], run['export'], entry['direct'], entry['ads'], entry['substitution']],
                scope='HFSS covers both bridges, their interconnect and four load feeds. Packaged devices are loaded in ADS.')


def transfer_contributions(reference, observed, load_gamma):
    """Attribute the complex loaded S21 difference to reciprocal pairs of six-port elements."""
    ref, obs = map(np.asarray, (reference, observed))
    g = np.diag(np.asarray(load_gamma))
    if ref.shape != (6, 6) or obs.shape != ref.shape or g.shape != (4, 4):
        raise ValueError('Expected two six-ports and four load terminations')

    def factors(s):
        load = np.linalg.solve(np.eye(4) - g @ s[2:, 2:], g)
        left = np.r_[0, 1, s[1, 2:] @ load]
        right = np.r_[1, 0, load @ s[2:, 0]]
        return left, right, s[1] @ right

    l0, r0, z0 = factors(ref)
    l1, r1, z1 = factors(obs)
    parts = (obs - ref) * (np.outer(l1, r0) + np.outer(l0, r1)) / 2
    delta = z1 - z0
    np.testing.assert_allclose(parts.sum(), delta, rtol=1e-10, atol=1e-12)
    pairs = []
    for i, j in zip(*np.triu_indices(6)):
        v = parts[i, j] if i == j else parts[i, j] + parts[j, i]
        pairs.append(dict(ports=[int(i+1), int(j+1)], magnitude=float(abs(v)), ri=[float(v.real), float(v.imag)]))
    return dict(delta_ri=[float(delta.real), float(delta.imag)], pairs=sorted(pairs, key=lambda p: -p['magnitude']))


def diagnose(case):
    from hub.rag.corpus import path_for
    details = case['details']
    record = details['tandem_board_six']
    _, obs, _ = read_snp(path_for(details['native_runs'][0]['export']), 6)
    _, ref, _ = read_snp(path_for(record['ads']), 6)
    study = json.loads(path_for(record['substitution']).read_bytes())
    metric = study['rows']['board']['metrics']
    command = metric['limiting_codes']
    with np.load(path_for(details['coupled_comparison'][-1]['curves']), allow_pickle=False) as bank:
        y = bank['board']
        ref_y = bank['control']
        freq = np.rint(bank['f'] * 1000).astype(int)
        steps = np.angle(y[:, 1:] * y[:, :-1].conj(), deg=True)
        level, code, k = np.unravel_index(abs(steps).argmax(), steps.shape)
        if int(freq[k]) != metric['limiting_mhz'] or list(command) != [code, code + 1]:
            raise ValueError('ADS bottleneck differs from raw fixed commands')
        sites = []
        for c in command:
            g = bank['terminations'][level, c, k]
            v = transfer_contributions(ref[k], obs[k], g)
            np.testing.assert_allclose(complex(*v['delta_ri']), y[level, c, k]-ref_y[level, c, k], atol=2e-7, rtol=0)
            sites.append(dict(code=c, a_v=study['a_v'][level][c], **v))
    probe = dict(variable='A reverse-bias command', a_v=[s['a_v'] for s in sites], b_v=study['b_v'][level],
                 codes=command, frequency_mhz=int(freq[k]), physical_parent=details['native_runs'][0]['project'],
                 observable='Signed phase increment of exported S21 at the two codes, with the original source and load reference impedances.',
                 inputs_held_fixed=['printed geometry', 'four load networks and ground layout', 'B reverse bias', 'external 50-ohm reference planes'])
    return dict(case_id=case['id'], prediction=dict(notice=study['notice'], mhz=int(freq[k]), level=int(level),
                codes=command, signed_step_deg=float(steps[level,code,k]), sites=sites), proposal=probe,
                scope='Exact complex difference between two six-port models at the same loaded commands. Pair attribution is a model diagnostic.')

