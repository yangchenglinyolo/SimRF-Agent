"""Audit an immutable amplitude/phase codebook using directly loaded HFSS states."""
import json
from collections import defaultdict

import numpy as np

from .circular_power_gaps import angular_intervals

from hub.rag.corpus import path_for
from .dual_hybrid import network


def trajectory(codes, values, count, direction=-1):
    """Unwrap in command order. Sparse trajectories cannot certify the missing codes."""
    codes = np.asarray(codes)
    values = np.asarray(values)
    if (direction not in (-1,1) or count < 2 or codes.ndim != 1 or values.shape != codes.shape or len(codes) == 0
            or np.any(np.diff(codes) <= 0) or codes[0] < 0 or codes[-1] >= count
            or not np.all(np.isfinite(values))):
        raise ValueError("Invalid ordered phase samples")
    power = abs(values)**2
    result = dict(codes=codes.tolist(), sampled=len(codes), total=count,
                  power_min=float(power.min()), power_max=float(power.max()),
                  complete=len(codes)==count, sampled_span_deg=None,
                  largest_observed_step_deg=None, reversed_steps=None)
    if len(codes)>1 and np.min(abs(values))>1e-12:
        angle = np.rad2deg(np.unwrap(np.angle(values)))
        steps = np.diff(angle)
        result["largest_observed_step_deg"] = float(np.max(abs(steps)))
        # Require endpoints and at least four intervals across a nominal 380-degree arc.
        # A wrapped increment alone can never rule out extra rotations between sparse samples.
        if (codes[0]==0 and codes[-1]==count-1 and max(np.diff(codes))<=int(np.ceil((count-1)/4))
                and np.max(abs(steps))<150):
            result.update(sampled_span_deg=float(angle[-1]-angle[0]), reversed_steps=int((direction*steps < 0).sum()))
    return result


def centered_interval(freq, mask, index):
    if not mask[index]:
        return None
    lo=hi=index
    while lo>0 and mask[lo-1]:
        lo-=1
    while hi+1<len(mask) and mask[hi+1]:
        hi+=1
    return [float(freq[lo]),float(freq[hi])]


def from_case(case):
    details=case["details"]
    if "device_codebook" in details:
        from .dual_hybrid_phase_arc import coverage
        return coverage(case)
    manifest=details.get("codebook")
    if not manifest or manifest not in case["file_sha256"]:
        raise ValueError("A fingerprinted phase and power codebook is required")
    book=json.loads(path_for(manifest).read_bytes())
    rows=defaultdict(list)
    evidence=[]
    for run in details["native_runs"]:
        if run["arm"]==details.get("fixture"):
            continue
        config=run["configuration"]
        if any(p not in case["file_sha256"] for p in (config, run["export"], run["project"], run["profile"])):
            raise ValueError("State or native evidence missing from source lock")
        if "Interpolating sweep converged and is passive" not in path_for(run["profile"]).read_text(errors="replace"):
            raise ValueError("The native frequency sweep is not confirmed as converged")
        state=json.loads(path_for(config).read_bytes())
        expected=book["states"][run["arm"]]
        reuse=book.get("native_aliases",{}).get(run["arm"])
        if reuse and (case["file_sha256"][run["project"]]!=reuse["project_sha256"]
                      or case["file_sha256"][run["export"]]!=reuse["export_sha256"]):
            raise ValueError("Reused state's native evidence changed")
        if any(state.get(key)!=value for key,value in expected.items() if not reuse or key!="code") or state["design"]!=run["design"]:
            raise ValueError("Solved component values differ from the declared state")
        row,code=expected["power_row"],expected["code"]
        if book["rows"][row]["ca_pf"][code]!=state["ca_pf"]:
            raise ValueError("Phase capacitance disagrees with the command")
        b=book["rows"][row]["cb_pf"]
        if (b[code] if isinstance(b,list) else b)!=state["cb_pf"]:
            raise ValueError("Power capacitance disagrees with the command")
        freq,matrix=network(path_for(run["export"]),2)
        rows[row].append((code,matrix[:,1,0]))
        evidence.append({k:run[k] for k in ("arm","configuration","project","export")})
    if not rows:
        raise ValueError("The codebook has no verified directly loaded states")
    out=[]
    center_by_code=defaultdict(list)
    span_masks=[]
    for row,entries in sorted(rows.items()):
        commands=book["rows"][row]
        entries.sort(key=lambda pair:pair[0])
        codes=[code for code,_ in entries]
        signal=np.array([s for _,s in entries])
        count=len(commands["ca_pf"])
        center=int(np.argmin(abs(freq-3.5)))
        if abs(freq[center]-3.5)>1e-8:
            raise ValueError("Registered center is absent")
        for code,z in zip(codes,signal[:,center]):
            center_by_code[code].append(complex(z))
        metrics=[trajectory(codes,signal[:,i],count) for i in range(len(freq))]
        spans=[abs(m["sampled_span_deg"]) for m in metrics if m["sampled_span_deg"] is not None]
        good=np.array([m["sampled_span_deg"] is not None and abs(m["sampled_span_deg"])>=370
                       and m["reversed_steps"]==0 for m in metrics])
        span_masks.append(good)
        out.append(dict(power_command=commands["target_power"],row=row,center=metrics[center],
                        band_power_min=min(m["power_min"] for m in metrics),band_power_max=max(m["power_max"] for m in metrics),
                        frequencies_with_sampled_span=len(spans),min_abs_sampled_band_span_deg=min(spans) if spans else None,
                        center_connected_sampled_span_ge370_ghz=centered_interval(freq,good,center)))
    common=[]
    for code,values in sorted(center_by_code.items()):
        if len(values)!=len(book["rows"]):
            continue
        angles=np.sort(np.angle(values,deg=True)%360)
        largest_gap=np.max(angular_intervals(angles))
        powers=abs(np.asarray(values))**2
        common.append(dict(code=code,power_min=float(min(powers)),power_max=float(max(powers)),
                           phase_spread_deg=float(360-largest_gap) if min(powers)>1e-24 else None))
    return dict(case_id=case["id"],reference_ohm=50,definition="Pout/Pincident=abs(S21)**2 with matched P2",
                frequency_ghz=[float(freq[0]),float(freq[-1])],center_ghz=3.5,rows=out,
                common_center_codes=common,evidence=evidence,
                five_row_center_connected_sampled_span_ge370_ghz=centered_interval(freq,np.all(span_masks,axis=0),center)
                if len(rows)==len(book["rows"]) else None)
