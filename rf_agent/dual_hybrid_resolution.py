"""Check a band-wide intervention against the same native comparison at two adaptive tolerances."""
import json
from pathlib import Path,PureWindowsPath
from hub.rag.corpus import path_for
from .dual_hybrid_devices import _loaded


def assess(standard,fine,target,phase_limit,phase_reference=None):
    """The observed tolerance shift is an empirical resolution check; it is not a mesh error bound."""
    def power_errors(row):
        return (abs(row["power"] - target), max(abs(p - target) for p in row["band_power_range"]))

    coarse_anchor, coarse_candidate = map(power_errors, standard)
    fine_anchor, fine_candidate = map(power_errors, fine)
    coarse_gain = [a - b for a, b in zip(coarse_anchor, coarse_candidate)]
    fine_gain = [a - b for a, b in zip(fine_anchor, fine_candidate)]
    shifts = [max(abs(a - refined_a), abs(b - refined_b))
              for a, refined_a, b, refined_b in zip(coarse_anchor, fine_anchor, coarse_candidate, fine_candidate)]
    phases = [(new["phase_deg"] - old["phase_deg"] + 180) % 360 - 180 for old,new in (standard,fine)]
    reference_phases = phases if phase_reference is None else [
        (new["phase_deg"] - phase_reference + 180) % 360 - 180 for _,new in (standard,fine)]
    phase_passes = [abs(p) <= phase_limit and abs(q) <= phase_limit for p,q in zip(phases,reference_phases)]
    gains = list(zip(coarse_gain, fine_gain, shifts))
    if not any(phase_passes):
        outcome="phase_limit_exceeded"
    elif any(max(coarse, refined) < -shift for coarse, refined, shift in gains):
        outcome="resolved_degradation"
    elif all(phase_passes) and all(min(coarse, refined) > shift for coarse, refined, shift in gains):
        outcome="resolved_joint_improvement"
    else:
        outcome="unresolved"
    return dict(outcome=outcome,standard_gains=coarse_gain,fine_gains=fine_gain,
                maximum_individual_tolerance_shift=shifts,phase_changes_deg=phases,reference_phase_errors_deg=reference_phases,
                metric_order=["center_absolute_power_error","worst_band_absolute_power_error"])


def from_case(case,parent):
    d=case["details"];protocol=d["adaptive_pairs"];pins=case["file_sha256"];roles={};evidence=[]
    if protocol["proposal"] not in pins:
        raise ValueError("Unregistered prospective phase-bias trial")
    q=json.loads(path_for(protocol["proposal"]).read_bytes())["proposal"]
    for source,run in [(parent,r) for r in parent["details"]["native_runs"] if r["arm"]==q["anchor"]]+[(case,r) for r in d["native_runs"]]:
        row=_loaded(source,run)
        state=json.loads(path_for(run["configuration"]).read_bytes())
        gate=json.loads(path_for(run["readback"]).read_bytes())
        role="standard_anchor" if source is parent else state["role"]
        required_tol=.01 if role.startswith("fine_") else .02
        pre=Path(run["project"]).with_name("presolve.aedt").as_posix()
        if pre not in source["file_sha256"] or ("MaxDeltaS=%.2f\n"%required_tol).encode() not in path_for(pre).read_bytes().replace(b"\r\n",b"\n"):
            raise ValueError("Adaptive solver setting differs from the preregistered tolerance")
        if source is case:
            release=Path(run["project"]).with_name("release.json").as_posix()
            if release not in pins or state["max_delta_s"]!=required_tol or gate["max_delta_s"]!=required_tol:
                raise ValueError("Unverified adaptive release or readback")
            hashes=[v for p,v in json.loads(path_for(release).read_bytes())["inputs"].items() if PureWindowsPath(p).name==state["proposal_file"]]
            if hashes!=[pins[protocol["proposal"]]]:raise ValueError("M4 released a different M3 bias proposal")
        if role in roles or row["control"]!=[q["old_bias_v"] if role.endswith("anchor") else q["new_bias_v"],q["fixed_b_v"]]:
            raise ValueError("Duplicate control or changed bias")
        roles[role]=row;evidence.append(row["evidence"])
    if set(roles)!={"standard_anchor","fine_anchor","standard_candidate","fine_candidate"}:
        raise ValueError("The paired adaptive control is incomplete")
    base=roles["standard_anchor"]
    for row in roles.values():
        if any(row[k]!=base[k] for k in ("geometry","part","sources","fixed","absorber_side_sha256")):
            raise ValueError("Adaptive comparison changed the fixed absorber or board")
    for what in ("candidate","anchor"):
        if roles["standard_"+what]["curve_sha256"]!=roles["fine_"+what]["curve_sha256"]:
            raise ValueError("Component curves changed between adaptive controls")
    result=assess((base,roles["standard_candidate"]),(roles["fine_anchor"],roles["fine_candidate"]),
                  q["target_power"],q["phase_limit_deg"],q["phase_reference_deg"])
    return dict(case_id=case["id"],observed=dict(states=roles,resolution=result),proposal=None,evidence=evidence)
