"""Match complete named-port Touchstone matrices to HFSS solver records at interpolation knots."""
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

from tools.hfss.hfss_evidence import read_snp
from .hfss_sweep_support import _FREQ, _SECTION, _hz, scan


def _solution_block(index, sweep):
    index = Path(index)
    blocks = re.findall(r"\$begin '(SolutionBlock\d+)'(.*?)\$end '\1'", index.read_text(), re.S)
    selected = [data for _, data in blocks if re.search(r"(?m)^\s*SolutionName='" + re.escape(sweep) + r"'\s*$", data)]
    if len(selected) != 1:
        raise ValueError("Expected one solved sweep with the requested name")
    return selected[0]


def matrix_file(index, sweep):
    """Identify an unambiguous completed matrix file for a single solved variation."""
    index=Path(index)
    files = re.findall(r"\bM\(VID=\d+, Ver=\d+, File='([^']+)'\)", _solution_block(index,sweep))
    if len(files) != 1 or re.fullmatch(r"DV\d+_SOL\d+_M\d+_V\d+\.sd", files[0]) is None:
        raise ValueError("Missing or ambiguous matrix file")
    return index.parent / (index.stem + '.results') / files[0]


def _integer_hz(value):
    hz=Decimal(value.strip())
    if not hz.is_finite() or abs(hz-hz.to_integral_value())>Decimal('.001'):
        raise ValueError("Native frequency cannot be identified on the integer Hz grid")
    return int(hz.to_integral_value())


def _at_50_ohms(s, impedances):
    """Convert HFSS traveling voltage waves to a common real 50-ohm wave reference."""
    z=np.asarray(impedances)
    if z.shape!=(len(s),) or not np.isfinite(z).all() or np.any(z.real<=0):
        raise ValueError("Invalid native modal reference impedance")
    if np.all(z==50):
        return s
    identity=np.eye(len(z))
    root=np.sqrt(z)[:,None]
    voltage=root*(identity+s)
    current=(identity-s)/root
    return np.linalg.solve((voltage+50*current).T,(voltage-50*current).T).T


def basis_matrices(path, sweep, expected, port_names=('P1','P2'), solution_type='HfssInterpolatingSweep'):
    """Read the initial and appended basis frequencies in their actual solver order."""
    raw = Path(path).read_text('latin1')
    if f"SolutionType='{solution_type}'" not in raw or f"Name='{sweep}'" not in raw:
        raise ValueError("Unexpected solver matrix sweep")
    if len(set(port_names)) != len(port_names) or not port_names:
        raise ValueError("Expected unique named physical ports")
    wanted = [(name, str(i)) for i,name in enumerate(port_names)]
    if re.findall(r"ParameterName='([^']+)'[^\n]*?MatrixIndex=(\d+)", raw) != wanted:
        raise ValueError("Unexpected physical port order")
    data = re.findall(r"\$begin '(DataPoint|freq)'(.*?)\$end '\1'", raw, re.S)
    result = {}
    for _, body in data:
        freq = re.findall(r'(?m)^\s*Frequency=([-+\d.eE]+)\s*$', body)
        matrix = re.findall(r"\$begin 'SMatrix'(.*?)\$end 'SMatrix'", body, re.S)
        if len(freq) != 1 or len(matrix) != 1 or _integer_hz(freq[0]) in result:
            raise ValueError("Duplicate or missing native basis matrix")
        rows = re.findall(r"\$begin '(r\d+)'(.*?)\$end '\1'", matrix[0], re.S)
        if [name for name,_ in rows] != ['r'+str(i) for i in range(len(port_names))]:
            raise ValueError("Unexpected number or order of native matrix rows")
        values = []
        for _, row in rows:
            cells = re.findall(r"c\(([-+\d.eE]+),\s*([-+\d.eE]+)\)", row)
            if len(cells) != len(port_names):
                raise ValueError("Unexpected number of complex entries per native row")
            values.append([complex(float(x), float(y)) for x,y in cells])
        impedance=re.findall(r"\$begin 'PortImpedance'(.*?)\$end 'PortImpedance'",body,re.S)
        if len(impedance)!=1:
            raise ValueError("Missing native reference impedances")
        sizes=re.findall(r'(?m)^\s*Block(\d+)_Size=(\d+)\s*$',impedance[0])
        if sizes!=[(str(i),'1') for i in range(len(port_names))]:
            raise ValueError("Coupled or ambiguous port reference block")
        entries=re.findall(r"c\(([-+\d.eE]+),\s*([-+\d.eE]+)\)",impedance[0])
        result[_integer_hz(freq[0])]=_at_50_ohms(np.asarray(values),[complex(float(x),float(y)) for x,y in entries])
    if (expected is not None and list(result)!=list(expected)) or not result or not np.isfinite(list(result.values())).all():
        raise ValueError("Stored matrices disagree with the completed basis history")
    return result


def _touchstone(path):
    suffix=re.fullmatch(r'\.s(\d+)p',Path(path).suffix.lower())
    if not suffix:
        raise ValueError("Expected a Touchstone .sNp file")
    count=int(suffix[1])
    freq, s, names = read_snp(path, count)
    if set(names)!=set(range(1,count+1)):
        raise ValueError("Incomplete Touchstone port inventory")
    hz=np.asarray(freq)*1e9
    grid=np.rint(hz).astype(np.int64).tolist()
    if np.max(abs(hz-grid))>.1 or grid!=sorted(set(grid)) or not np.isfinite(s).all():
        raise ValueError("Unexpected frequency grid or matrix values")
    return [names[i] for i in range(1,count+1)],dict(zip(grid,np.asarray(s),strict=True))


def verify_export(profile, index, stored_file, native_export, direct_export, sweep='Band'):
    history = scan(profile, index)[sweep]
    if Path(stored_file).name != matrix_file(index,sweep).name:
        raise ValueError("Matrix filename disagrees with solved project index")
    ports, selected = _touchstone(native_export)
    other_ports, anchor = _touchstone(direct_export)
    native = basis_matrices(stored_file, sweep, history['basis_hz'], ports)
    if ports != other_ports or set(selected) != set(native) or not anchor.keys() <= selected.keys():
        raise ValueError("Native Touchstone lacks the requested basis frequencies or discrete anchors")
    err = max(float(np.max(abs(s-native[f]))) for f,s in selected.items())
    anchor_error = max(float(np.max(abs(s-selected[f]))) for f,s in anchor.items())
    if max(err,anchor_error)>1e-9:
        raise ValueError(f"Touchstone differs from solved complex matrices or direct anchors ({err}, {anchor_error})")
    return selected, dict(count=len(selected), discrete_anchor_hz=sorted(anchor), matrix_max_error=err,
                          anchor_max_error=anchor_error)


def audit_sweep_export(project, index, profile, sweep, exported, *, original_project=None):
    """Count sampled frequencies that carry an exact solved matrix for this specific export."""
    project,index,exported=map(Path,(project,index,exported))
    if index.parent.resolve()!=project.with_suffix('.aedtresults').resolve() or not project.is_file():
        raise ValueError("The design solution index must belong to the original project")
    header=exported.read_text('utf-8-sig').splitlines()[:20]
    def field(name):
        values=[line.split(':',1)[1].strip() for line in header if line.lstrip('! ').startswith(name+':')]
        if len(values)!=1:
            raise ValueError("Missing or ambiguous native Touchstone header field "+name)
        return values[0]
    origin=Path(original_project) if original_project else project
    if origin.name!=project.name or Path(field('File')).resolve()!=origin.resolve() or field('Design')!=index.stem:
        raise ValueError("The export and the design solution index refer to different sources")
    ports, output=_touchstone(exported)
    block=_solution_block(index,sweep)
    grid=re.search(r'^\s*Frequencies\(([^)]+)\)',block,re.M)
    if grid is None or list(output)!=[_integer_hz(v) for v in grid[1].split(',')]:
        raise ValueError("Touchstone differs from the native output grid")
    text=Path(profile).read_text()
    if 'Status: Normal Completion' not in text:
        raise ValueError("Incomplete native sweep")
    fast=re.search(r"(?m)^\s*Solution\s+"+re.escape(sweep)+r"\s+Fast Sweep\s*$",text)
    expected=None
    discrete=False
    if fast:
        body=text[fast.end():].split('Simulation Summary',1)[0]
        reduced=re.search(r'Matrix Solve[^\n]*Reduced matrix size:\s*(\d+)',body)
        if 'SolutionType=4' not in block or not reduced or 'Matrix Assembly' not in body:
            raise ValueError("Missing fast-sweep reduced-system solve")
    else:
        sections=list(_SECTION.finditer(text))
        matches=[i for i,v in enumerate(sections) if v[1]==sweep]
        if len(matches)!=1:
            raise ValueError("Ambiguous or unsupported sweep type")
        i=matches[0]
        discrete=sections[i][2]=='Discrete'
        type_code=6 if discrete else 5
        if not re.search(r'(?m)^\s*SolutionType='+str(type_code)+r'\s*$',block):
            raise ValueError("Solver type differs between native profile and index")
        body=text[sections[i].end():sections[i+1].start() if i+1<len(sections) else None]
        basis=re.findall(r'Basis Element #\s*(\d+), Frequency:\s*'+_FREQ,body)
        expected=[_hz(v,u) for _,v,u in basis]
        frequencies=list(re.finditer(r'^\s*Frequency - '+_FREQ+r'\s+',body,re.M))
        fresh=[]
        for j,match in enumerate(frequencies):
            work=body[match.end():frequencies[j+1].start() if j+1<len(frequencies) else None]
            if not all(re.search(r'^\s*'+label+r'\s+',work,re.M) for label in ('Matrix Assembly','Matrix Solve')):
                raise ValueError("Missing finite-element matrix solve")
            fresh.append(_hz(*match.groups()))
        usage=re.search(r"\$begin 'SolverUsage'(.*?)\$end 'SolverUsage'",block,re.S)
        mapping=re.search(r'IDDblMap\(([^)]+)\)',usage[1]) if usage else None
        indexed=[] if mapping is None else [_integer_hz(x) for x in mapping[1].split(',')[1::2]]
        reused=[_hz(v,u) for v,u in re.findall(r'Frequency:\s*'+_FREQ+r' has already been solved',body)]
        if sorted(indexed)!=sorted(fresh):
            raise ValueError("Native new-solve map and matrix-solve log differ")
        if discrete:
            if basis or set(output)!=set(fresh+reused):
                raise ValueError("Discrete output frequencies are not accounted for")
            expected=None
        elif (not expected or [int(k) for k,_,_ in basis]!=list(range(1,len(basis)+1))
                or set(expected)!=set(fresh+reused) or 'Interpolating sweep converged and is passive' not in body):
            raise ValueError("Basis frequencies disagree with the native profile or solution index")
    stored=matrix_file(index,sweep)
    matrices=basis_matrices(stored,sweep,expected,ports,'DiscreteSweep' if discrete else 'HfssInterpolatingSweep')
    if discrete and matrices.keys()!=output.keys():
        raise ValueError("Discrete export and stored matrix frequencies differ")
    matched=sorted(output.keys() & matrices.keys())
    if not matched:
        raise ValueError("No shared frequency to check")
    err=max(float(np.max(abs(output[f]-matrices[f]))) for f in matched)
    if err>1e-9:
        raise ValueError(f"Band export differs from the native solved matrix at a knot ({err})")
    record=dict(ports=ports,samples=len(output),sweep_type='fast' if fast else ('discrete' if discrete else 'interpolating'),
                stored_matrices=len(matrices),sampled_matrix_hz=matched,max_matrix_error=err,stored_file=str(stored))
    if fast:
        record['reduced_matrix_size']=int(reduced[1])
    elif discrete:
        record.update(new_matrix_solves=len(fresh),reused_frequencies=len(set(reused)))
    else:
        record.update(solved_knots=len(matrices),sampled_knots_hz=matched,
                      unsampled_knots_hz=sorted(matrices.keys()-output.keys()),interpolated_samples=len(output)-len(matched))
    return record
