"""Strict, solver-independent evidence checks shared by local and server runs."""
from __future__ import annotations

import cmath
import functools
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path: Path, payload: dict, *, ensure_ascii: bool = False) -> None:
    """Write JSON atomically. Escape non-ASCII for AEDT macros that use a legacy locale."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Invalid numerical evidence must not be emitted as non-standard JSON.
    text = json.dumps(payload, ensure_ascii=ensure_ascii, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def require_convergence(path: Path, target: float = .02, passes: int = 2, *, require_current=False) -> dict:
    text = Path(path).read_text(encoding='utf-8-sig')
    # Only the final adaptive block can certify the current run.
    starts = list(re.finditer(r'^\s*Target\s*:', text, re.M | re.I))
    if not starts:
        raise ValueError('missing convergence target')
    block = text[starts[-1].start():]
    def last(pattern):
        values = re.findall(pattern, block, re.M | re.I)
        if not values:
            raise ValueError('incomplete convergence evidence: ' + pattern)
        return values[-1]
    declared = float(last(r'^\s*Target\s*:\s*([\d.eE+-]+)'))
    required = int(last(r'^\s*Target Consecutive Passes\s*:\s*(\d+)'))
    achieved = int(last(r'^\s*Current Consecutive Passes\s*:\s*(\d+)'))
    converged = last(r'^\s*Converged\s*:\s*(\w+)').lower()
    if not math.isfinite(declared) or declared <= 0 or declared > target + 1e-12:
        raise ValueError('convergence target exceeds frozen tolerance')
    if converged != 'yes' or required < passes or achieved < required:
        raise ValueError('HFSS did not reach the required consecutive converged passes')
    current = re.findall(r'^[ \t]*Current[ \t]*:[ \t]*(\S+)', block, re.M | re.I)
    if require_current or current:
        if not current or not math.isfinite(delta := float(current[-1])) or not 0 <= delta <= declared + 1e-12:
            raise ValueError('current Delta S is missing or exceeds the recorded convergence target')
    return {'target': declared, 'required_passes': required, 'achieved_passes': achieved}


def require_grid(freqs, lo, hi, min_points, required=(), max_gap=None):
    values = [float(f) for f in freqs]
    if len(values) < min_points or any(not math.isfinite(f) or f <= 0 for f in values):
        raise ValueError('missing or non-finite frequency samples')
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError('frequency grid is not strictly increasing')
    if values[0] > lo + 1e-8 or values[-1] < hi - 1e-8:
        raise ValueError('frequency grid does not cover the required band')
    for f in required:
        if not any(abs(v - f) <= 1e-8 for v in values):
            raise ValueError(f'missing required frequency {f} GHz')
    if max_gap is not None and any(b-a > max_gap + 1e-8 for a,b in zip(values, values[1:])):
        raise ValueError('frequency grid contains a gap')


def require_linear_grid(freqs, lo, hi, points):
    """Require every point from a frozen linear-count GHz sweep."""
    if points < 2 or len(freqs) != points or any(
        not math.isclose(f, lo + (hi - lo) * index / (points - 1), rel_tol=0, abs_tol=1e-8)
        for index, f in enumerate(freqs)
    ):
        raise ValueError('frequency grid differs from the frozen linear-count sweep')


def require_hfss_variation(path, expected_mm):
    """Bind a Touchstone export or native convergence report to its solved dimensions."""
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    number = r'([-+eE.\d]+)'
    if path.suffix.lower() == '.prop':
        variation = re.findall(r'^DesignVariation[ \t]*:[ \t]*([^\r\n]*)', text, re.M)
        if len(variation) != 1:
            raise ValueError(f'{path.name}: expected one solved geometry variation')
        entries = re.findall(rf"(\w+)='{number}mm'", variation[0])
    else:
        entries = re.findall(rf'^![ \t]+(\w+)[ \t]*=[ \t]*{number}mm[ \t]*$', text, re.M)
    values = {}
    for name, value in entries:
        if name in expected_mm:
            if name in values:
                raise ValueError(f'{path.name}: duplicate native dimension {name}')
            values[name] = float(value)
    if any(name not in values or not math.isclose(values[name], wanted, rel_tol=0, abs_tol=1e-8)
           for name, wanted in expected_mm.items()):
        raise ValueError(f'{path.name}: HFSS variation differs from the solved geometry')


def require_passive_reciprocal(values):
    """Check every complex matrix in a passive reciprocal HFSS export."""
    import numpy as np

    matrix = np.asarray(values)
    sigma = float(np.linalg.svd(matrix, compute_uv=False).max())
    reciprocity = float(np.abs(matrix - matrix.swapaxes(1, 2)).max())
    if not (math.isfinite(sigma) and sigma <= 1.005 and math.isfinite(reciprocity) and reciprocity <= .001):
        raise ValueError('HFSS export exceeds its passivity or reciprocity tolerance')
    return sigma, reciprocity


def read_snp(path: Path, ports: int):
    """Traditional full S matrix; reject unsupported or ambiguous options."""
    unit, fmt, impedance = 'GHZ', 'MA', 50.
    tokens, names = [], {}
    options_seen = False
    for raw in Path(path).read_text(encoding='utf-8-sig').splitlines():
        match = re.match(r'\s*!\s*Port\[(\d+)\]\s*=\s*(\S+)', raw)
        if match:
            number = int(match[1])
            if number in names:
                raise ValueError('duplicate port name index')
            names[number] = match[2]
        line = raw.split('!', 1)[0].strip()
        if not line:
            continue
        if line.startswith('['):
            raise ValueError('Touchstone 2.x keywords are unsupported')
        if line.startswith('#'):
            if options_seen or tokens:
                raise ValueError('multiple or misplaced option lines')
            parts = line[1:].upper().split()
            if len(parts) != 5 or parts[1] != 'S' or parts[3] != 'R':
                raise ValueError('expected explicit frequency/S/format/R options')
            unit, _, fmt, _, resistance = parts
            if unit not in {'HZ','KHZ','MHZ','GHZ'} or fmt not in {'MA','DB','RI'}:
                raise ValueError('unsupported Touchstone options')
            impedance = float(resistance)
            if not math.isfinite(impedance) or abs(impedance-50) > 1e-8:
                raise ValueError('reference impedance must be 50 ohm')
            options_seen = True
            continue
        tokens.extend(float(v.replace('D','E').replace('d','e')) for v in line.split())
    per = 1 + 2*ports*ports
    if not options_seen or not tokens or len(tokens) % per:
        raise ValueError('missing options or incomplete Touchstone matrix')
    if any(not math.isfinite(v) for v in tokens):
        raise ValueError('non-finite Touchstone values')
    freqs, matrices = [], []
    scale = {'HZ':1e-9,'KHZ':1e-6,'MHZ':1e-3,'GHZ':1}[unit]
    for offset in range(0,len(tokens),per):
        block = tokens[offset:offset+per]
        freqs.append(block[0]*scale)
        matrix = [[0j]*ports for _ in range(ports)]
        indices = [(i,j) for j in range(ports) for i in range(ports)] if ports == 2 else [(i,j) for i in range(ports) for j in range(ports)]
        for k,(i,j) in enumerate(indices):
            a,b = block[1+2*k:3+2*k]
            if fmt == 'MA' and a < 0:
                raise ValueError('negative magnitude')
            value = complex(a,b) if fmt == 'RI' else cmath.rect(a if fmt=='MA' else 10**(a/20), math.radians(b))
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                raise ValueError('non-finite complex S parameter')
            matrix[i][j] = value
        matrices.append(matrix)
    require_grid(freqs, freqs[0], freqs[-1], 1)
    return freqs, matrices, names


def persisted_evaluation(function):
    """Persist every verdict including early INVALID and unexpected data errors."""
    @functools.wraps(function)
    def wrapper(run_dir, *args, **kwargs):
        run_dir = Path(run_dir)
        try:
            result = function(run_dir, *args, **kwargs)
            # Preflight serialization catches a hidden NaN before replacing a verdict.
            json.dumps(result, allow_nan=False)
        except Exception as exc:
            result = {'run_dir':str(run_dir),'status':'INVALID','reason':f'{type(exc).__name__}: {exc}', 'checks':{}}
        result['evaluator_version'] = 'strict_evidence_20261028'
        result['evaluated_at_utc'] = datetime.now(timezone.utc).isoformat()
        # 任务卡文件名随器件不同（a1_element_/a2_subarray_...），用后缀匹配，
        # 否则 a2 的冻结卡不会进入证据哈希清单。
        result['input_sha256'] = {
            str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(run_dir.iterdir())
            if p.is_file() and (p.suffix.lower() in {'.s1p','.s4p','.s8p','.s29p','.csv','.prop'} or p.name in {'design_variables.json','run_summary.json'} or p.name.endswith('_task_card.json'))
        }
        atomic_json(run_dir/'evaluation.json',result)
        return result
    return wrapper


def acceptance_data(run_dir: Path, stem: str, ports: int, order=None):
    """Merge wide/discrete sweeps, using discrete data at duplicate frequencies."""
    import numpy as np
    run_dir = Path(run_dir)
    summary = json.loads((run_dir/'run_summary.json').read_text(encoding='utf-8'))
    if not all(summary.get(k) is True for k in ('solved','setup_solved_flag','sweep_solved','acceptance_solved')):
        raise ValueError('wide and acceptance solve flags must all be true')
    require_convergence(run_dir/'convergence.prop')
    datasets=[]
    for suffix in ('', '_acceptance'):
        path=run_dir/f'{stem}{suffix}.s{ports}p'
        freq,s,names=read_snp(path,ports)
        require_grid(freq, 3.325 if suffix else 2.5, 3.675 if suffix else 4.5,
                     51 if suffix else 201, required=(3.325,3.5,3.675) if suffix else (),
                     max_gap=.007 if suffix else .01)
        if suffix and (abs(freq[0]-3.325)>1e-8 or abs(freq[-1]-3.675)>1e-8):
            raise ValueError('acceptance grid endpoints do not match task')
        key='acceptance_touchstone_sha256' if suffix else 'touchstone_sha256'
        expected=summary.get(key)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError('Touchstone hash differs from run summary')
        if order is not None:
            file_order=[names.get(i+1) for i in range(ports)]
            if sorted(v for v in file_order if v is not None) != sorted(order):
                raise ValueError('missing or conflicting named port map')
            permutation=[file_order.index(name) for name in order]
            s=[[[m[i][j] for j in permutation] for i in permutation] for m in s]
        elif names and [names.get(i+1) for i in range(ports)] != [f'P{i+1}' for i in range(ports)]:
            raise ValueError('unexpected port ordering')
        datasets.append((freq,s))
    merged={round(f,10):(f,m) for freq,s in datasets for f,m in zip(freq,s)}
    items=[merged[k] for k in sorted(merged)]
    return np.asarray([v[0] for v in items]), np.asarray([v[1] for v in items])
