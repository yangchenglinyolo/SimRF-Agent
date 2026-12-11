"""Extract validated adaptive-pass matrices from an HFSS native report at one frequency."""
import csv
import re

import numpy as np


def verified_history(report, convergence, final_matrix, frequency_ghz):
    """Require all completed passes, consistent port order and the same final complex S matrix."""
    log = convergence.read_text()
    match = re.search(r"(?m)^Completed\s*:\s*(\d+)\s*$", log)
    if not match or not re.search(r"(?m)^Converged\s*:\s*Yes\s*$", log):
        raise ValueError("No converged, completed adaptive-pass history")
    count = int(match[1])
    headers = ["Freq [GHz]", "Pass []"]
    headers += [f"{part}(S(P{i},P{j})) []" for j in (1,2) for i in (1,2) for part in ("re","im")]
    with report.open(encoding="utf-8-sig",newline="") as src:
        reader = csv.reader(src)
        if next(reader,None) != headers:
            raise ValueError("Unexpected adaptive-report frequency, port order or component headings")
        raw = np.array(list(reader),dtype=float)
    if (raw.ndim!=2 or raw.shape[1]!=10 or len(raw)<count or count<2
            or not np.allclose(raw[:,0], frequency_ghz, rtol=0, atol=1e-9)
            or not np.array_equal(raw[:,1],np.arange(1,len(raw)+1))
            or not np.isfinite(raw[:count,2:]).all() or not np.isnan(raw[count:,2:]).all()):
        raise ValueError("Incomplete or ambiguous sequence of adaptive passes")
    values = raw[:count,2::2]+1j*raw[:count,3::2]
    matrices = values.reshape(-1,2,2).transpose(0,2,1)
    if np.shape(final_matrix)!=(2,2) or not np.allclose(matrices[-1],final_matrix,rtol=0,atol=1e-10):
        raise ValueError("Adaptive report final pass differs from the exported Touchstone")
    return matrices


def last_pass_comparison(first, second, count=3):
    """Return signed intercode steps for all tail pairings, without interpreting them as error bounds."""
    if (type(count) is not int or count<2 or any(np.ndim(m)!=3 or m.shape[1:]!=(2,2) or len(m)<count for m in (first,second))):
        raise ValueError("Insufficient adjacent-code network matrices")
    a,b = (m[-count:,1,0] for m in (first,second))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(abs(a).min(),abs(b).min())<1e-12:
        raise ValueError("Undefined adaptive-pass transfer phase")
    return np.angle(b[:,None]*a[None,:].conj(),deg=True)


def adaptive_solver_files(results, count):
    """Locate one solver matrix per adaptive pass, independent of AEDT's variation ID."""
    paths = []
    for index in range(1, count + 1):
        candidates = [path for path in results.glob(f"*_SOL*_M{index}_V*.sd")
                      if re.fullmatch(rf"DV\d+_SOL\d+_M{index}_V\d+\.sd", path.name)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one solver matrix for adaptive pass {index}, found {len(candidates)}")
        paths.append(candidates[0])
    return paths


def read_solver_matrices(paths, frequency_ghz):
    """Return the ordered native two-port matrices at the specified adaptive frequency."""
    if not paths:
        raise ValueError("Missing pass-indexed solver files")
    values=[]
    for index,path in enumerate(paths,1):
        raw=path.read_text(encoding="latin1")
        passes=re.findall(r"(?m)^\s*AdaptivePass=(\d+)[ \t]*$",raw)
        frequencies=re.findall(r"(?m)^\s*Frequency=([-+.\deE]+)[ \t]*$",raw)
        blocks=re.findall(r"\$begin 'SMatrix'(.*?)\$end 'SMatrix'",raw,re.S)
        if passes!=[str(index)] or len(frequencies)!=1 or abs(float(frequencies[0])-frequency_ghz*1e9)>.01 or len(blocks)!=1:
            raise ValueError("Native solver pass or frequency mismatch")
        pairs=re.findall(r"c\(([-+.\deE]+),\s*([-+.\deE]+)\)",blocks[0])
        if len(pairs)!=4:
            raise ValueError("Expected four complex solver matrix entries")
        saved=np.array([complex(float(re),float(im)) for re,im in pairs]).reshape(2,2)
        if not np.isfinite(saved).all():
            raise ValueError("Invalid native solver matrix")
        values.append(saved)
    return np.stack(values)


def check_solver_matrices(paths, report, frequency_ghz):
    """Match every native two-port matrix to its pass, frequency and report row."""
    if len(paths)!=len(report) or len(paths)==0:
        raise ValueError("Missing pass-indexed solver files")
    values=read_solver_matrices(paths,frequency_ghz)
    for index,(saved,matrix) in enumerate(zip(values,report,strict=True),1):
        if not np.allclose(saved,matrix,rtol=0,atol=1e-9):
            raise ValueError(f"Stored solver matrix differs on pass {index}")
    return float(abs(values-np.asarray(report)).max())
