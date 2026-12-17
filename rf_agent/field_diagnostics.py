"""Read-only HFSS field diagnostics. Never score a design from sampled fields."""
import json
import math
import re
from pathlib import Path

from .m1_m4_tools import sha256_file, validate_archive_dir_in_runs
from .tool_policy import unique_object

CONDITIONS = ('quantity', 'frequency_ghz', 'solution', 'excitation', 'termination', 'normalization', 'component')


def archive(policy, path):
    root = validate_archive_dir_in_runs(path)
    if policy.readable_runs is not None:
        from .m1_m4_tools import ROOT
        parts = root.relative_to((ROOT / 'runs/rf_agent').resolve()).parts
        if len(parts) not in (1, 2):
            raise ValueError('Not a scoped run directory')
        policy.require_run(root.name, 'archive_dir', device=parts[0] if len(parts) == 2 else 'branchline')
    return root


def load_json(root, filename):
    p = root / filename
    if p.resolve().parent != root or p.is_symlink() or p.stat().st_size > 16_000_000:
        raise ValueError('Invalid archive member')
    return json.loads(p.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_object)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def read_samples(root):
    data = load_json(root, 'field_samples.json')
    if not isinstance(data, dict) or any(not data.get(k) for k in CONDITIONS):
        raise ValueError('Missing sampling conditions')
    freq = data['frequency_ghz']
    if not number(freq) or freq <= 0 or data['component'] not in ('x','y','z') or data['quantity'] not in ('E','H','Jsurf'):
        raise ValueError('Invalid field quantity, frequency or component')
    for key, suffix in [('model', r'.+\.aedt'), ('touchstone', r'.+\.s[1-9]\d*p')]:
        name = data.get(key)
        if not isinstance(name, str) or Path(name).name != name or not re.fullmatch(suffix, name, re.I):
            raise ValueError('Expected local model and Touchstone names')
        p = root / name
        if p.is_symlink() or p.resolve().parent != root or sha256_file(p) != data.get(key + '_sha256'):
            raise ValueError('Field evidence mismatch: ' + key)
    points = {}
    for row in data.get('samples', []):
        xyz = tuple(row['xyz_mm'])
        m, phase = row['magnitude'], row['phase_deg']
        if (len(xyz) != 3 or not all(map(number, xyz)) or xyz in points or not number(m)
                or m < 0 or (phase is not None and not number(phase))):
            raise ValueError('Invalid or duplicate sample')
        points[xyz] = (m, phase if m else None)
    if not points:
        raise ValueError('Empty field samples')
    return data, points


def summarize_current_path_diagnosis(conditions, baseline_pts, current_pts, highlights, *, is_compare: bool):
    """Build a crisp diagnostic-only summary of peak current/field locations and compare shifts."""
    cur_items = sorted(current_pts.items(), key=lambda kv: float(kv[1][0]), reverse=True)
    nonzero = sum(1 for _, (mag, _) in cur_items if float(mag) > 0.0)
    peak_xyz, (peak_mag, _peak_phase) = cur_items[0]
    out = {
        "diagnostic_only": True,
        "quantity": conditions["quantity"],
        "component": conditions["component"],
        "frequency_ghz": conditions["frequency_ghz"],
        "nonzero_samples": int(nonzero),
        "total_samples": int(len(cur_items)),
        "peak_xyz_mm": list(peak_xyz),
        "peak_magnitude": round(float(peak_mag), 6),
    }
    if not is_compare:
        out["summary"] = (
            f"{conditions['quantity']}_{conditions['component']} at {conditions['frequency_ghz']} GHz: "
            f"{nonzero}/{len(cur_items)} non-zero probes; peak {out['peak_magnitude']} at {out['peak_xyz_mm']} mm."
        )
        return out

    base_items = sorted(baseline_pts.items(), key=lambda kv: float(kv[1][0]), reverse=True)
    base_peak_mag = float(base_items[0][1][0])
    peak_ratio = round(float(peak_mag) / base_peak_mag, 4) if base_peak_mag > 1e-12 else None
    top_hi = highlights[0] if highlights else {}
    max_delta_mag = float(top_hi.get("delta_magnitude") or 0.0)
    max_delta_xyz = list(top_hi.get("xyz_mm") or peak_xyz)
    abs_dphases = [abs(float(h["delta_phase_deg"])) for h in highlights if h.get("delta_phase_deg") is not None]
    max_abs_dphase = round(max(abs_dphases), 2) if abs_dphases else None
    ref_scale = max(base_peak_mag, float(peak_mag), 1e-12)
    rel_delta = abs(max_delta_mag) / ref_scale
    if rel_delta >= 0.05:
        shift_pattern = "current_redistribution_increased" if max_delta_mag > 0 else "current_redistribution_reduced"
    elif max_abs_dphase is not None and max_abs_dphase >= 15.0:
        shift_pattern = "phase_shift_dominant"
    else:
        shift_pattern = "minimal_change"

    out.update(
        baseline_peak_magnitude=round(base_peak_mag, 6),
        current_peak_magnitude=round(float(peak_mag), 6),
        peak_ratio=peak_ratio,
        max_delta_magnitude=round(max_delta_mag, 6),
        max_delta_xyz_mm=max_delta_xyz,
        max_abs_delta_phase_deg=max_abs_dphase,
        shift_pattern=shift_pattern,
        summary=(
            f"{conditions['quantity']}_{conditions['component']} comparison at {conditions['frequency_ghz']} GHz: "
            f"pattern={shift_pattern}, max_delta={round(max_delta_mag, 6)} at {max_delta_xyz} mm, "
            f"max|dphase|={max_abs_dphase} deg ({nonzero}/{len(cur_items)} non-zero)."
        ),
    )
    return out


def inspect_fields(policy, archive_dir, compare_dir=None, limit=5):
    roots = [archive(policy, path) for path in (archive_dir, compare_dir) if path is not None]
    missing = [str(p) for p in roots if not (p / 'field_samples.json').is_file()]
    if missing:
        return dict(status='NEEDS_EXPORT', missing=missing, action='export_samples on saved HFSS fields; no automatic solve')
    try:
        records = [read_samples(root) for root in roots]
    except (KeyError, TypeError, OverflowError, OSError, ValueError) as exc:
        return dict(status='INVALID_EVIDENCE', reason=str(exc)[:180])
    meta, baseline = records[0]
    other, current = records[-1]
    conflicts = [k for k in CONDITIONS if meta[k] != other[k]]
    if baseline.keys() != current.keys():
        conflicts.append('xyz_mm')
    if conflicts:
        return dict(status='NOT_COMPARABLE', mismatch=conflicts)
    changes = []
    for xyz, (mag, phase) in current.items():
        before, prev = baseline[xyz]
        item = dict(xyz_mm=xyz, magnitude=mag, phase_deg=phase)
        if compare_dir:
            item.update(baseline_magnitude=before, delta_magnitude=mag-before,
                        delta_phase_deg=None if phase is None or prev is None else (phase-prev+180)%360-180)
        changes.append(item)
    changes.sort(key=lambda x: abs(x.get('delta_magnitude', x['magnitude'])), reverse=True)
    conditions = {k: meta[k] for k in CONDITIONS}
    diagnosis = summarize_current_path_diagnosis(conditions, baseline, current, changes, is_compare=bool(compare_dir))
    return dict(status='DIAGNOSTIC_ONLY', conditions=conditions,
                count=len(current), magnitude_scale=[0, max(v[0] for _, pts in records for v in pts.values())],
                highlights=changes[:limit], current_path_diagnosis=diagnosis,
                evidence=[dict(archive_dir=str(p), samples_sha256=sha256_file(p/'field_samples.json'),
                    **{k: data[k] for k in ('model','touchstone','model_sha256','touchstone_sha256')})
                    for p, (data, _) in zip(roots, records)])


def plot_fields(archive_dir, compare_dir=None, plane='xy'):
    """Return a Matplotlib figure. The caller chooses whether and where to save it."""
    from matplotlib.figure import Figure
    from .tool_policy import host_policy
    policy = host_policy(read_only=True)
    check = inspect_fields(policy, archive_dir, compare_dir)
    if check['status'] != 'DIAGNOSTIC_ONLY':
        raise ValueError(str(check))
    if plane not in ('xy', 'xz', 'yz'):
        raise ValueError('Select xy, xz or yz')
    indices = ['xyz'.index(k) for k in plane]
    info = check['conditions']
    scale = check['magnitude_scale'][1] or 1
    rows = check['evidence']
    fig = Figure(figsize=(10, 4 * len(rows)), layout='constrained')
    axes = fig.subplots(len(rows), 2, squeeze=False)
    for n, entry in enumerate(rows):
        root = Path(entry['archive_dir'])
        _, points = read_samples(root)
        if sha256_file(root/'field_samples.json') != entry['samples_sha256']:
            raise ValueError('Samples changed during inspection')
        if len({xyz[3-sum(indices)] for xyz in points}) != 1:
            raise ValueError('Choose a plane containing the sampled slice')
        xy = [[p[i] for p in points] for i in indices]
        for j, (title, cmap, lo, hi) in enumerate([
                ('Magnitude', 'viridis', 0, scale), (info['component']+' phase (deg)', 'twilight', -180, 180)]):
            ax = axes[n, j]
            values = [v[j] if j == 0 else ((v[j]+180)%360-180 if v[j] is not None else float('nan'))
                      for v in points.values()]
            plot = ax.scatter(*xy, c=values, cmap=cmap, vmin=lo, vmax=hi, s=18)
            ax.set(title=f'{root.name} / {title}', xlabel=plane[0]+' (mm)', ylabel=plane[1]+' (mm)', aspect='equal')
            fig.colorbar(plot, ax=ax)
    fig.suptitle(f"{info['quantity']} at {info['frequency_ghz']} GHz | sampled points only")
    return fig
