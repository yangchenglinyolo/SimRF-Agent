"""Independent stdlib checks for the separate SRF metric implementations.

Does not import the main metric implementation or hfss_evidence parser.
"""
import functools
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def cli_verdict(function):
    @functools.wraps(function)
    def wrapped():
        try:
            return function()
        except Exception as exc:
            result={'status':'INVALID','reason':f'{type(exc).__name__}: {exc}',
                    'implementation':'independent strict evidence and metric check'}
            if '--run-dir' in sys.argv:
                run=Path(sys.argv[sys.argv.index('--run-dir')+1])
                run.mkdir(parents=True,exist_ok=True)
                (run/'independent_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(json.dumps(result))
            return 1
    return wrapped


def load_acceptance(run, stem, ports, parser, expected_names):
    run=Path(run)
    summary=json.loads((run/'run_summary.json').read_text(encoding='utf-8'))
    for key in ('solved','setup_solved_flag','sweep_solved','acceptance_solved'):
        if summary.get(key) is not True:
            raise ValueError('missing independent solve evidence: '+key)
    conv=(run/'convergence.prop').read_text(encoding='utf-8')
    # Parse the final adaptive block independently of the main evaluator.
    blocks=re.split(r'(?im)^\s*Target\s*:',conv)
    if len(blocks)<2:raise ValueError('missing convergence target')
    block=blocks[-1]
    target=float(re.match(r'\s*([\d.eE+-]+)',block)[1])
    yes=re.findall(r'(?im)^\s*Converged\s*:\s*(\w+)',block)
    required=re.findall(r'(?im)^\s*Target Consecutive Passes\s*:\s*(\d+)',block)
    actual=re.findall(r'(?im)^\s*Current Consecutive Passes\s*:\s*(\d+)',block)
    if not math.isfinite(target) or not 0<target<=.020000000001 or not yes or yes[-1].lower()!='yes' or not required or not actual or int(required[-1])<2 or int(actual[-1])<int(required[-1]):
        raise ValueError('independent convergence check failed')
    merged={}
    for suffix in ('','_acceptance'):
        path=run/f'{stem}{suffix}.s{ports}p'
        lines=path.read_text(encoding='utf-8-sig').splitlines()
        options=[ln.split('!',1)[0].strip()[1:].upper().split() for ln in lines if ln.lstrip().startswith('#')]
        if len(options)!=1:raise ValueError('ambiguous Touchstone options')
        opt=options[0]
        if len(opt)!=5 or opt[0] not in ('HZ','KHZ','MHZ','GHZ') or opt[1]!='S' or opt[2] not in ('MA','DB','RI') or opt[3]!='R' or float(opt[4])!=50:
            raise ValueError('unsupported independent Touchstone options')
        if any(ln.lstrip().startswith('[') for ln in lines):raise ValueError('unsupported Touchstone keywords')
        names={int(m[1]):m[2] for ln in lines if (m:=re.match(r'\s*!\s*Port\[(\d+)\]\s*=\s*(\S+)',ln))}
        order=[names.get(i+1) for i in range(ports)]
        if None in order or sorted(order)!=sorted(expected_names):
            raise ValueError('independent port name map invalid')
        parsed=parser(path)
        freqs,matrices=parsed[:2]
        lo,hi=(3.325,3.675) if suffix else (2.5,4.5)
        step=.007 if suffix else .01
        if len(freqs)<(51 if suffix else 201) or freqs[0]>lo+1e-8 or freqs[-1]<hi-1e-8:
            raise ValueError('independent frequency band incomplete')
        if any(not math.isfinite(f) or f<=0 for f in freqs) or any(not 0<b-a<=step+1e-8 for a,b in zip(freqs,freqs[1:])):
            raise ValueError('independent frequency grid invalid')
        if suffix and (abs(freqs[0]-lo)>1e-8 or abs(freqs[-1]-hi)>1e-8 or any(min(abs(f-t) for f in freqs)>1e-8 for t in (lo,3.5,hi))):
            raise ValueError('independent acceptance targets missing')
        key='acceptance_touchstone_sha256' if suffix else 'touchstone_sha256'
        if summary.get(key) and hashlib.sha256(path.read_bytes()).hexdigest()!=summary[key]:
            raise ValueError('independent data hash mismatch')
        permutation=[order.index(name) for name in expected_names]
        for f,matrix in zip(freqs,matrices):
            if len(matrix)!=ports or any(len(row)!=ports for row in matrix) or any(not math.isfinite(v.real) or not math.isfinite(v.imag) for row in matrix for v in row):
                raise ValueError('independent S matrix invalid')
            merged[round(f,10)]=(f,[[matrix[i][j] for j in permutation] for i in permutation])
    values=[merged[k] for k in sorted(merged)]
    return [v[0] for v in values],[v[1] for v in values],{i+1:name for i,name in enumerate(expected_names)}
