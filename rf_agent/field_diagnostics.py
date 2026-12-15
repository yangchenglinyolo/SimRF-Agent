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
    return dict(status='DIAGNOSTIC_ONLY', conditions={k: meta[k] for k in CONDITIONS},
                count=len(current), magnitude_scale=[0, max(v[0] for _, pts in records for v in pts.values())],
                highlights=changes[:limit], evidence=[dict(archive_dir=str(p), samples_sha256=sha256_file(p/'field_samples.json'),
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
