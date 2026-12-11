"""Distinguish HFSS matrix solves, reused frequency solutions and interpolation support points."""
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

from tools.hfss.hfss_evidence import read_snp


def _hz(value, unit):
    result = Decimal(value) * {'GHz':10**9, 'MHz':10**6, 'kHz':1000, 'Hz':1}[unit]
    if result != result.to_integral_value():
        raise ValueError("Non-integer frequency in the solver record")
    return int(result)


_FREQ = r'([0-9]+(?:\.[0-9]+)?)\s*(GHz|MHz|kHz|Hz)'
_SECTION = re.compile(r'^\s*Solution - (\S+)\s+(Discrete|Interpolating) HFSS Frequency Sweep,', re.M)


def scan(profile, index):
    """Cross-check the human-readable profile against the AEDT solution index for one design variation."""
    text = Path(profile).read_text(errors='strict')
    raw = Path(index).read_text(errors='strict')
    if 'Status: Normal Completion' not in text:
        raise ValueError("Native solver profile is incomplete")
    blocks = {}
    for match in re.finditer(r"\$begin '(SolutionBlock\d+)'(.*?)\$end '\1'", raw, re.S):
        body = match.group(2)
        name = re.search(r"SolutionName='([^']+)'", body)
        if name is None:
            continue
        if name[1] in blocks:
            raise ValueError("Ambiguous solution index across variations")
        blocks[name[1]] = body
    sections = list(_SECTION.finditer(text))
    if not sections:
        raise ValueError("No completed frequency sweep in the profile")
    result = {}
    for j, section in enumerate(sections):
        name, kind = section.groups()
        if name in result or name not in blocks:
            raise ValueError("Unmatched sweep name")
        body = text[section.end():sections[j+1].start() if j+1<len(sections) else len(text)]
        native = blocks[name]
        grid = re.search(r'^\s*Frequencies\(([^)]+)\)', native, re.M)
        if grid is None:
            raise ValueError("Missing native output grid")
        output = [int(x.strip()) for x in grid[1].split(',')]
        if output != sorted(set(output)):
            raise ValueError("Unexpected repeated or unsorted export frequencies")
        matches = list(re.finditer(r'^\s*Frequency - ' + _FREQ + r'\s+', body, re.M))
        fresh = []
        for n,match in enumerate(matches):
            activity=body[match.end():matches[n+1].start() if n+1<len(matches) else len(body)]
            if not re.search(r'^\s*Matrix Solve\s+',activity,re.M) or not re.search(r'^\s*Matrix Assembly\s+',activity,re.M):
                raise ValueError("Frequency did not record matrix assembly and solve")
            fresh.append(_hz(*match.groups()))
        usage = re.search(r"\$begin 'SolverUsage'(.*?)\$end 'SolverUsage'",native,re.S)
        usage_map = re.search(r'IDDblMap\(([^)]+)\)',usage[1]) if usage else None
        indexed = [int(x.strip()) for x in usage_map[1].split(',')[1::2]] if usage_map else []
        if sorted(indexed)!=sorted(fresh):
            raise ValueError("Frequency solves disagree with the AEDT solver-usage map")
        reused = [_hz(v,u) for v,u in re.findall(r'Frequency:\s*'+_FREQ+r' has already been solved',body)]
        basis = [(int(k),_hz(v,u)) for k,v,u in re.findall(r'Basis Element #\s*(\d+), Frequency:\s*'+_FREQ,body)]
        if kind=='Interpolating':
            if (not basis or [n for n,_ in basis]!=list(range(1,len(basis)+1))
                    or len(set(f for _,f in basis))!=len(basis) or set(f for _,f in basis)!=set(fresh+reused)
                    or 'Interpolating sweep converged and is passive' not in body):
                raise ValueError("Incomplete interpolating basis history")
        elif set(output)!=set(fresh+reused) or basis:
            raise ValueError("Discrete export has an unaccounted frequency")
        result[name]=dict(kind=kind,output_hz=output,new_solves_hz=sorted(fresh),
                          reused_hz=sorted(set(reused)),basis_hz=[f for _,f in basis])
    return result


def compare_exports(profile, index, sweep, signals, model):
    """Read only matching Touchstone exports and compare each discrete observation to the native fit."""
    record=scan(profile,index)
    def read(name):
        path=Path(signals[name])
        header=path.read_text('utf-8-sig').splitlines()[:12]
        if not any(line.startswith('!') and line[1:].strip().startswith('File:') and
                   line.split(':',1)[1].strip().replace(chr(92),'/')==model for line in header):
            raise ValueError("Different native AEDT export")
        f,s,ports=read_snp(path,2)
        if ports!={1:'P1',2:'P2'} or np.max(np.abs(np.asarray(f)*1e9-record[name]['output_hz']))>.1:
            raise ValueError("Native port order or Touchstone frequencies differ")
        return dict(zip(record[name]['output_hz'],np.asarray(s)[:,1,0],strict=True))
    fit=read(sweep)
    if record[sweep]['kind']!='Interpolating':
        raise ValueError("A converged band interpolation is required")
    basis=set(record[sweep]['basis_hz'])
    rows=[]
    for name in signals:
        if name==sweep:
            continue
        if record[name]['kind']!='Discrete':
            raise ValueError("Expected a discrete comparison")
        for f,z in read(name).items():
            if f not in fit or min(abs(z),abs(fit[f]))<1e-10:
                raise ValueError("Missing comparison frequency or undefined phase")
            rows.append(dict(hz=f,sweep=name,new_solve=f in record[name]['new_solves_hz'],in_basis=f in basis,
                             phase_direct_minus_fit_deg=float(np.angle(z*fit[f].conjugate(),deg=True)),
                             complex_discrepancy=float(abs(z-fit[f]))))
    distinct=sorted({r['hz'] for r in rows})
    return dict(sweeps=record, comparisons=rows, direct_hz=distinct,
                independent_interpolation_checks_hz=sorted(set(distinct)-basis))
