"""Plan and audit an ordered phase-bias experiment with fixed absorber loading."""
import json
from pathlib import Path, PureWindowsPath
import numpy as np
from hub.rag.corpus import path_for

from .dual_hybrid import NOTICE
from .dual_hybrid_bias_band import verified_band


def interval_probes(first, last, largest_step):
    """Use quarter points as well as a midpoint for an interval near the unwrap boundary."""
    if last-first<2:
        return []
    middle=(first+last)//2
    if largest_step>=150 and last-first>=6:
        return sorted({(first+middle)//2,middle,(middle+last)//2})
    return [middle]


def select_codes(signal, anchor, max_gap=32, max_excursion=55.0):
    """Preserve bias order, phase curvature and the lowest-power center sample."""
    signal = np.asarray(signal)
    if (signal.shape != (128,) or not np.isfinite(signal).all() or not 0 <= anchor < len(signal)
            or max_gap<1 or not 0<max_excursion<180):
        raise ValueError("Expected 128 finite ordered complex states and an anchor")
    if min(abs(signal)) < 1e-10:
        raise ValueError("The calibrated sweep intersects a phase singularity")
    phase = np.rad2deg(np.unwrap(np.angle(signal)))
    if np.max(abs(np.diff(phase)))>max_excursion:
        raise ValueError("A single control increment exceeds the planned unwrap margin")
    codes = {0, 127, int(anchor), int(np.argmin(abs(signal)))}
    for first, last in zip(sorted(codes), sorted(codes)[1:]):
        start = first
        for j in range(first + 1, last + 1):
            if j - start > max_gap or np.ptp(phase[start:j + 1]) > max_excursion:
                codes.add(j - 1)
                start = j - 1
    return sorted(codes)


def propose(case, control_cases):
    grid, freq, bias, raw, controls, anchor, fixture = verified_band(case, control_cases)
    row, direct, anchor_code = anchor
    center = int(np.argmin(abs(freq - 3.5)))
    calibrated = raw + (direct - raw[anchor_code])
    trace = calibrated[:, center]
    codes = select_codes(trace, anchor_code)
    signed = float(np.rad2deg(np.unwrap(np.angle(trace)))[[0, -1]] @ [-1., 1.])
    proposal = dict(status="candidate", notice=NOTICE, anchor=row["arm"], anchor_code=int(anchor_code),
                    fixed_b_v=grid["fixed_b_v"], parameter="state_a", bias_v=bias.tolist(), direct_codes=codes,
                    center_ghz=float(freq[center]), expected_direction=int(np.sign(signed)),
                    selection="Endpoints, native anchor and minimum center power. Maximum 32 codes or 55 degrees per sampled interval.")
    return dict(case_id=case["id"], observed=dict(anchor=row, control_count=len(controls)), proposal=proposal,
                evidence=[fixture]+[v[0]["evidence"] for v in controls],
                calibration=dict(notice=NOTICE, holdout_count=len(controls)-1, frequency_ghz=[float(freq[0]),float(freq[-1])]))


def coverage(case):
    from .dual_hybrid import network
    from .dual_hybrid_devices import _loaded
    from .dual_hybrid_coverage import trajectory, centered_interval
    details, pins = case["details"], case["file_sha256"]
    manifest, receipt = (details["device_codebook"][k] for k in ("manifest", "proposal"))
    if any(p not in pins for p in (manifest, receipt)):
        raise ValueError("Missing released command table or M3 proposal")
    book = json.loads(path_for(manifest).read_bytes())
    q = json.loads(path_for(receipt).read_bytes())["proposal"]
    phase_parent=details["device_codebook"].get("phase_inductance_parent")
    if phase_parent:
        from .dual_hybrid_absorber_l import native_board
        if (q.get("parameter")!="la2_nh" or book["native_aliases"] or not book.get("new_phase_inductance")
                or any(p not in pins for p in phase_parent)):
            raise ValueError("Missing original board or incorrect phase-inductance release")
        old_board=native_board(path_for(phase_parent[0]).read_text("ascii",errors="replace"))
    bias = np.asarray(q["bias_v"])
    if (book["proposal_sha256"]!=pins[receipt] or book["bias_v"]!=q["bias_v"] or bias.shape!=(128,)
            or not np.all(np.isfinite(bias)) or not np.all(np.diff(bias)>0) or book["direction"]!=q["expected_direction"]
            or book["fixed_b_v"]!=q["fixed_b_v"] or book["center_ghz"]!=q["center_ghz"]):
        raise ValueError("Released ordered bias table changed")
    released_codes=list(q["direct_codes"])
    followups={}
    refinement_files=details["device_codebook"].get("refinements", [])
    if len(refinement_files)!=len(book.get("refinement_sha256", [])):
        raise ValueError("Command refinement declarations differ from the frozen manifest")
    for follow, expected_hash in zip(refinement_files, book.get("refinement_sha256", []), strict=True):
        if not phase_parent or pins.get(follow)!=expected_hash:
            raise ValueError("Missing the signed feedback that selected the additional phase commands")
        prior=json.loads(path_for(follow).read_bytes())
        extra=prior["proposal"]
        mids=extra["direct_codes"]
        pairs=prior["paired"]
        intervals=pairs["center_intervals_exceeding_quarter_turn"]+pairs.get("center_intervals_requiring_direction_check",pairs["center_intervals_with_reverse_step"])
        neighbors=set(zip(released_codes[:-1], released_codes[1:]))
        expected_mids=sorted({code for r in intervals for code in interval_probes(
            r["first"],r["last"],r.get("largest_phase_step_deg",0))})
        if (prior.get("tool")!="rf_dual_hybrid_coverage" or extra["test"]!="resolve_center_command_intervals"
                or extra["parent_codes"]!=released_codes or extra["bias_v"]!=q["bias_v"]
                or extra["center_ghz"]!=q["center_ghz"] or extra["la2_nh"]!=q["new_nh"]
                or q["fixed_b_v"] not in (extra["high_b_v"],extra["low_b_v"])
                or any((r["first"],r["last"]) not in neighbors for r in intervals)
                or mids!=expected_mids or not mids or any(c in released_codes or not 0<c<127 for c in mids)):
            raise ValueError("Phase refinement differs from its observed parent intervals")
        followups.update({code:expected_hash for code in mids})
        released_codes=sorted(released_codes+mids)
    states=[]; reference=None
    for run in details["native_runs"]:
        arm=run["arm"]; code=book["codes"][arm]; row=_loaded(case,run)
        if row["control"]!=[bias[code],q["fixed_b_v"]]:
            raise ValueError("Solved bias differs from registered command")
        frozen=[row[k] for k in ("sources","geometry","fixed","part","source_kind","absorber_side_sha256")]
        if reference is None:reference=frozen
        if frozen!=reference:raise ValueError("Absorber, model, geometry or fixed components changed")
        alias=book["native_aliases"].get(arm)
        config=json.loads(path_for(run["configuration"]).read_bytes())
        if phase_parent:
            folder=Path(run["project"]).parent
            readback=json.loads(path_for(run["readback"]).read_bytes())
            release=json.loads(path_for((folder/"release.json").as_posix()).read_bytes())
            required={pins[receipt],pins[phase_parent[1]],pins[phase_parent[2]]}
            if code in followups:
                required.add(followups[code])
            if (row["fixed"]!=[50.,2.2,q["new_nh"],1.2] or config["parent"]!=q["anchor"]
                    or readback["physical_la2_nh"]!=q["new_nh"] or not required.issubset(release["inputs"].values())
                    or native_board(path_for((folder/"presolve.aedt").as_posix()).read_text("ascii",errors="replace"))!=old_board):
                raise ValueError("Changed phase branch, board geometry, ports or released proposal")
            spec_digest=release["inputs"][config["dataset_spec"]]
            matches=[p for p,h in pins.items() if h==spec_digest and Path(p).name==PureWindowsPath(config["dataset_spec"]).name]
            if len(matches)!=1:raise ValueError("Missing phase-side device curve")
            extra=json.loads(path_for(matches[0]).read_bytes())["additional_series_l_nh"]
            got=[l[3] for l in row["boundary_loads"] if l[0] in ("LoadA01","LoadA11")]
            if len(got)!=2 or not np.allclose(got+readback["la2_series_readback_nh"],q["new_nh"]+extra,rtol=0,atol=1e-9):
                raise ValueError("Two changed phase-side sheets did not read back correctly")
        if alias:
            if (arm!=q["anchor"] or code!=q["anchor_code"] or pins[run["project"]]!=alias["project_sha256"]
                    or pins[run["export"]]!=alias["export_sha256"]):raise ValueError("Native anchor was replaced")
        elif config["code"]!=code:
            raise ValueError("Native and frozen codes disagree")
        freq,matrix=network(path_for(run["export"]),2)
        states.append((code,row,matrix[:,1,0]))
    states.sort(key=lambda t:t[0]); codes=[v[0] for v in states]
    if codes!=released_codes or (q["anchor_code"] not in codes if phase_parent else q["anchor"] not in book["native_aliases"]):
        raise ValueError("At least one released command lacks independent direct evidence")
    z=np.array([v[2] for v in states]);center=int(np.argmin(abs(freq-q["center_ghz"])))
    metrics=[trajectory(codes,signal,len(bias),direction=book["direction"]) for signal in z.T]
    good=[m["sampled_span_deg"] is not None and abs(m["sampled_span_deg"])>=370 and m["reversed_steps"]==0 for m in metrics]
    indices=[0,center,len(freq)-1]
    row=dict(center=metrics[center], reference_frequencies=[dict(frequency_ghz=float(freq[i]),**metrics[i]) for i in indices],
             center_connected_sampled_span_ge370_ghz=centered_interval(freq,good,center), fixed_b_v=q["fixed_b_v"],
             commands=[dict(code=i,bias_v=float(bias[i]),power=r["power"],phase_deg=r["phase_deg"],arm=r["arm"]) for i,r,_ in states])
    if phase_parent:
        reaches380=[m["sampled_span_deg"] is not None and m["sampled_span_deg"]*book["direction"]>=380 and m["reversed_steps"]==0 for m in metrics]
        low=int(np.argmin(abs(z[:,center])))
        row["center_minimum_command"]=dict(code=codes[low],bias_v=float(bias[codes[low]]),arm=states[low][1]["arm"])
        row["center_connected_sampled_span_ge380_ghz"]=centered_interval(freq,reaches380,center)
    return dict(case_id=case["id"], center_ghz=q["center_ghz"], reference_ohm=50, rows=[row],
                definition="Matched P2, power=abs(S21)**2; phase unwrapped in ascending command order among direct states",
                evidence=[v[1]["evidence"] for v in states])
