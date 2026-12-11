"""Screen a single loaded bridge arm and check its complete native geometry against the parent."""
import json
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import network
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_interstage import validate_load_lines

def verify_geometry(before, after, width):
    reference, p0 = native_board(before)
    candidate, p1 = native_board(after)
    if set(reference) != set(candidate) or p0 != p1 or 'BOuter' not in reference:
        raise ValueError('Primitive inventory or external reference planes differ')
    for name, box in reference.items():
        expected = box.copy()
        if name == 'BOuter':
            if not np.isclose(box['XSize'], 1.7, atol=1e-7, rtol=0):
                raise ValueError('Baseline BOuter width differs')
            expected['XPosition'] -= (width - box['XSize']) / 2
            expected['XSize'] = width
        if expected.keys() != candidate[name].keys() or any(abs(candidate[name][p]-v)>1e-7 for p,v in expected.items()):
            raise ValueError('Unexpected geometry on '+name)
    validate_load_lines(before, after, 0)

def propose(card):
    details = card['details']
    pins = card['file_sha256']
    screen = json.loads(path_for(details['outer_width_ads']).read_bytes())
    bank = {(r['width_mm'], r['level']): r for r in screen['rows']}
    widths = [1.6, 1.7, 1.8]
    roles = ['low', 'middle', 'high']
    if len(screen['rows']) != 9 or set(bank) != {(w, r) for w in widths for r in roles} or screen['reference_lb_nh'] != 1.2:
        raise ValueError('Incomplete one-arm screen')
    q = json.loads(path_for(details['order_discrete']).read_bytes())['proposal']
    field = json.loads(path_for(details['order_fields']).read_bytes())
    if {(r['level'], r['mhz']) for r in field['records']} != {(r,m) for r in roles for m in (q['adapt_mhz'], q['center_mhz'])}:
        raise ValueError('Missing intact-board field control')
    references = []
    by_role = {r['level']:r for r in details['native_runs']}
    for role in roles:
        r = by_role[role]
        f, s = network(path_for(r['parent_export']),2)
        np.testing.assert_allclose(screen['frequency_ghz'],f,rtol=0,atol=1e-9)
        references.append(abs(s[:,1,0])**2)
        for w in widths:
            row = bank[w,role]
            if row['arm'] != r['arm'] or any(pins.get(row[k]) != row[h] for k,h in [('dataset','sha256'),('netlist','netlist_sha256')]):
                raise ValueError('Loaded ADS or native reference changed')
    reference = np.array(references)
    def powers(w):
        a = np.array([bank[w,r]['power'] for r in roles])
        if a.shape!=(3,len(f)) or not np.isfinite(a).all():
            raise ValueError('Incomplete circuit frequency sweep')
        return a
    center = list(np.rint(1000*f).astype(int)).index(q['center_mhz'])
    scores = []
    for width in (widths[0], widths[2]):
        est = reference + powers(width) - powers(1.7)
        scores.append(dict(width_mm=width, worst_margin=float(min(est[2]-est[1])), center_error=float(abs(est[1,center]-10**-.5))))
    chosen = max(scores,key=lambda s:(s['worst_margin'],-s['center_error']))
    evidence = [{k: by_role[r][k] for k in ('arm','parent_project','parent_export','project','export')} for r in roles]
    return dict(case_id=card['id'], evidence=evidence,
        observed=dict(worst_margin=float(min(reference[2]-reference[1])),center_middle_power=float(reference[1,center]),code=q['code']),
        prediction=dict(notice=screen['notice'],ranking=scores),
        proposal=dict(parameter='BOuter.XSize', reference_mm=1.7, width_mm=chosen['width_mm'],code=q['code'],arms=q['arms'],
            frequency_mhz=q['frequency_mhz'],adapt_mhz=q['adapt_mhz'],field_mhz=q['field_mhz'],
            criterion='Improve worst band ordering margin while retaining center middle target error, high-state floor and low-state accuracy. Compare the local ordering direction on independent direct point solutions.'))
