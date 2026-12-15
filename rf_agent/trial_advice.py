"""Session-local, replayable HFSS comparisons. No search, submission or score changes."""
from itertools import combinations
import math
from pathlib import Path

from . import m1_m4_tools as m4
from .episodic_memory import _extract_single_param_sensitivities
from .field_diagnostics import archive, load_json, number


def rank_options(candidates, remaining, seen):
    """Count separable pairs of supplied hypotheses per requested solve."""
    ranked = []
    for c in candidates:
        cost = c.get('cost', 1)
        value = c['value_mm']
        if cost < 1 or cost > remaining or not math.isclose(value*10, round(value*10), abs_tol=1e-8, rel_tol=0):
            continue
        if (c['parameter'], round(value, 1)) in seen:
            continue
        votes = c['predictions'].values()
        pairs = sum(a != b for a,b in combinations(votes, 2))
        ranked.append(dict(c, cost=cost, separated_pairs=pairs, pairs_per_solve=pairs/cost))
    return sorted(ranked, key=lambda item: -item['pairs_per_solve'])


def _read(root, device):
    ev = load_json(root, 'evidence.json')
    geo = load_json(root, 'geometry_ir.json')
    spec = m4.M4_NON_ARRAY_DEVICES[device]
    if (geo != ev['geometry_ir'] or geo['topology'] != spec['topology'] or geo['units'] != 'mm'
            or not geo.get('substrate') or not geo.get('parameters')):
        raise ValueError('Geometry or topology mismatch')
    for k in ('model_path', 'touchstone_path'):
        if Path(ev[k]).resolve().parent != root:
            raise ValueError('Evidence outside selected archive')
    gate = m4.m1_validity_gate(archive_dir=root, device_id=device, require_3d_audit=False)
    checks = gate['model_validity']['checks']
    if (gate['gate_verdict'] not in ('VALID_PASS','VALID_PASS_UNAUDITED','VALID_FAIL','VALID_FAIL_UNAUDITED')
            or checks['convergence_gate'] != 'PASS' or checks['sha256_integrity'] != 'PASS'):
        raise ValueError('No verified converged data')
    sc = gate['spec_compliance']
    limits, margins = {}, {}
    for row in sc['metrics']:
        name, actual, target = row['metric'], row['worst_value'], row['threshold']
        if not number(actual) or not number(target) or type(row['passed']) is not bool or name in limits:
            raise ValueError('Unknown or duplicate metric')
        limits[name] = (target, row['unit'])
        margins[name] = abs(actual-target) * (1 if row['passed'] else -1)
    if not margins or sc.get('unknown_metrics'):
        raise ValueError('Incomplete metrics')
    context = (geo['topology'], geo['substrate'], geo['revision'], geo['grid_mm'], sc['evaluation_band_ghz'], limits)
    return dict(params=geo['parameters'], margins=margins, context=context, verdict=gate['gate_verdict'],
                evidence=dict(gate['artifacts'], geometry_sha256=m4.sha256_file(root/'geometry_ir.json')))


def advise(policy, device_id, archive_dir, trial_archive_dirs=(), candidates=(), remaining_solves=None):
    roots = [archive(policy, p) for p in (archive_dir, *trial_archive_dirs)]
    nodes, skipped = [], []
    for i, root in enumerate(roots):
        try:
            node = _read(root, device_id)
            if i and (node['context'] != nodes[0]['context'] or node['params'].keys() != nodes[0]['params'].keys()):
                raise ValueError('Different geometry controls, material or evaluation protocol')
        except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
            skipped.append(dict(index=i, reason=str(exc)[:140]))
            if not i:
                return dict(status='INSUFFICIENT_EVIDENCE', skipped=skipped, suggestions=[])
            continue
        nodes.append(dict(node, index=i))
    base = nodes[0]
    keys = list(base['params'])
    editable = {p for p in keys if p.endswith('_mm') and number(base['params'][p])}
    pairs, seen = [], {(p,round(base['params'][p], 8)) for p in editable}
    for a, b in combinations(nodes, 2):
        changed = [p for p in keys if a['params'][p] != b['params'][p]]
        if len(changed) != 1 or changed[0] not in editable:
            continue
        p = changed[0]
        lo, hi = a['params'][p], b['params'][p]
        if not number(lo) or not number(hi) or abs(hi-lo) < 1e-6:
            continue
        if a is base:
            seen.add((p, round(hi, 8)))
        slopes, _ = _extract_single_param_sensitivities([a,b], [p], list(a['margins']), grid_mm=.1, min_delta_param=1e-6)
        if p in slopes:
            pairs.append(dict(indices=[a['index'], b['index']], parameter=p, values_mm=[lo,hi],
                              margin_slope_per_mm={k:v['latest_slope_per_mm'] for k,v in slopes[p].items()},
                              lost_constraints=[k for k,v in a['margins'].items() if v>=0>b['margins'][k]]))
    options = [c for c in candidates if c['parameter'] in editable]
    ranked = rank_options(options, remaining_solves or 0, seen)
    for option in ranked:
        related = [i for i,pair in enumerate(pairs) if pair['parameter'] == option['parameter'] and pair['indices'][0] == 0]
        option['baseline_pair_indices'] = related
        option['previously_lost_constraints'] = sorted({k for i in related for k in pairs[i]['lost_constraints']})
    # Lack of progress is a reason to offer a diagnostic, never to block dispatch.
    stagnant = len(nodes) >= 3 and all(
        all(n['margins'][k] <= base['margins'][k] for k in base['margins'] if base['margins'][k] < 0)
        for n in nodes[-2:]) and any(v < 0 for v in base['margins'].values())
    return dict(status='ADVISORY_ONLY', automatic_submission=False, remaining_solves=remaining_solves,
                evidence=[dict(index=n['index'], verdict=n['verdict'], **n['evidence']) for n in nodes],
                skipped=skipped, controlled_pairs=pairs, limits=base['context'][-1],
                comparisons='Local signed margin slopes only. No extrapolation or acceptance decision.',
                suggestions=ranked, candidate_status='候选，未经 HFSS 验证',
                no_solve_options=['inspect limiting frequencies','compare saved fields'] if stagnant or not ranked else [])
