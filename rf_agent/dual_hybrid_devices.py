"""Compare fixed-bias loaded-board HFSS runs using registered component sources."""
import json
from hashlib import sha256
from pathlib import Path, PureWindowsPath

import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import db, network


def supports(case):
    details = case["details"]
    if details.get("device_trial") or details.get("component_models"):
        return True
    runs = details.get("native_runs", [])
    if (not runs or "dual_hybrid" in details or "codebook" in details
            or not any(p.lower().endswith(".s1p") for p in details.get("files", []))):
        return False
    config = runs[0].get("configuration")
    if config not in case["file_sha256"]:
        return False
    return {"state_a", "state_b", "dataset_spec", "la1_nh", "la2_nh", "lb_nh"}.issubset(
        json.loads(path_for(config).read_bytes()))


def fixture_metrics(matrix):
    """Both matched bridges, ordered ports as recorded in the six-port CAD."""
    pairs = np.stack([matrix[:, 2:4, 0], matrix[:, 4:6, 1]], axis=1)
    u, v = pairs[:, :, 0], pairs[:, :, 1]
    if np.any(abs(u * v) == 0):
        raise ValueError("Quadrature or balance undefined at a transmission null")
    wanted = abs((u + 1j * v) / np.sqrt(2))**2
    balance = db(u / v)
    error = np.angle(-1j * u / v, deg=True)
    return dict(worst_wanted_power=float(wanted.min()), worst_balance_db=float(abs(balance).max()),
                worst_quad_error_deg=float(abs(error).max()))


def _read(case, run, ports):
    pins = case["file_sha256"]
    evidence = {key: run[key] for key in ("project", "export", "configuration", "log", "readback", "convergence", "profile")}
    if any(path not in pins for path in evidence.values()):
        raise ValueError("A native artifact is missing from the source lock")
    state, log, gate = [json.loads(path_for(run[key]).read_bytes()) for key in ("configuration", "log", "readback")]
    presolve = Path(run["project"]).with_name("presolve.aedt").as_posix()
    if (state["design"] != run["arm"] or log["design"] != run["arm"] or log["errors"] or not gate["pass"]
            or not gate["checked_at"] <= log["solve_start"] <= log["solve_end"]
            or gate["presolve_sha256"] != log["presolve_sha256"] or pins.get(presolve) != log["presolve_sha256"]
            or pins[run["project"]] != log["final_sha256"]):
        raise ValueError("Native project or same-session readback differs from release")
    require_convergence(path_for(run["convergence"]), require_current=True)
    if "Interpolating sweep converged and is passive" not in path_for(run["profile"]).read_text(errors="replace"):
        raise ValueError("Sweep convergence missing")
    if ports == 10:
        from .dual_hybrid_fixture import read_fixture
        freq, matrix = read_fixture(path_for(run["export"]))
    else:
        freq, matrix = network(path_for(run["export"]), ports)
    return state, gate, freq, matrix, evidence


def _loaded(case, run):
    state, gate, freq, matrix, evidence = _read(case, run, 2)
    sources = gate["source_sha256"]
    if not sources or not set(sources.values()).issubset(case["file_sha256"].values()):
        raise ValueError("Component sources missing from the source lock")
    release = Path(run["project"]).with_name("release.json").as_posix()
    if release not in case["file_sha256"]:
        raise ValueError("The component-curve release is missing")
    spec_digest = json.loads(path_for(release).read_bytes())["inputs"][state["dataset_spec"]]
    spec_name = PureWindowsPath(state["dataset_spec"]).name
    candidates = [p for p, digest in case["file_sha256"].items() if digest == spec_digest and Path(p).name == spec_name]
    if len(candidates) != 1:
        raise ValueError("The released device-curve specification has no unique archived copy")
    curve = json.loads(path_for(candidates[0]).read_bytes())
    if curve["source_sha256"] != sources or gate["dataset_points"] != len(curve["frequency_ghz"]):
        raise ValueError("Native boundary readback differs from the released device inputs")
    control = [state["state_a"], state["state_b"]]
    if control != gate.get("control_pair", gate.get("file_indices")) or state.get("part", gate["device"]) != gate["device"]:
        raise ValueError("Control inputs or part differ from readback")
    kind = gate.get("source_kind")
    if kind is None and all(Path(p).suffix.lower() == ".s1p" for p in sources):
        kind = "measured_s1p"
    if kind not in ("measured_s1p", "vendor_equivalent") or state.get("source_kind", kind) != kind:
        raise ValueError("Device provenance missing or inconsistent")
    dims = {}
    for key, field, default in (("arm_mm","common_arm_mm",12.5), ("horizontal_width_mm","horizontal_width_mm",2.8),
                               ("vertical_arm_mm","vertical_arm_mm",None)):
        if key in state and state[key] != gate.get(field):
            raise ValueError("Geometry disagrees with native readback: " + key)
        dims[key] = state.get(key, default)
    if "vertical_width_mm" in state:
        widths=gate["vertical_width_readback_mm"]
        if len(widths)!=4 or not np.allclose(widths,state["vertical_width_mm"],atol=1e-7,rtol=0):
            raise ValueError("Vertical linewidth was not confirmed on all four native arms")
        dims["vertical_width_mm"]=state["vertical_width_mm"]
    if "stage_width_mm" in state:
        widths=state["stage_width_mm"]
        readback=gate.get("vertical_width_readback_mm",[])
        if len(widths)!=2 or len(readback)!=4 or not np.allclose(readback,np.repeat(widths,2),rtol=0,atol=1e-7):
            raise ValueError("Independent stage widths differ from the four native copper faces")
        dims["stage_width_mm"]=widths
    center = int(np.argmin(abs(freq - 3.5)))
    transfer = matrix[:, 1, 0]
    power = abs(transfer)**2
    phase_side = [curve[k] for k in ("frequency_ghz", "DtcRA", "DtcCA")] + [
        r for r in sorted(gate["loads"]) if r[0].startswith("LoadA")]
    absorber_side = [curve[k] for k in ("frequency_ghz","DtcRB","DtcCB")] + [
        r for r in sorted(gate["loads"]) if r[0].startswith(("LoadR","LoadB"))]
    return dict(arm=run["arm"], parent=state.get("parent"), part=gate["device"], source_kind=kind,
                control=control, sources=sorted(sources.values()), geometry=dims,
                curve_sha256=spec_digest, boundary_loads=sorted(gate["loads"]),
                phase_side_sha256=sha256(json.dumps(phase_side, separators=(",",":")).encode()).hexdigest(),
                absorber_side_sha256=sha256(json.dumps(absorber_side, separators=(",",":")).encode()).hexdigest(),
                fixed=[state[k] for k in ("r_ohm", "la1_nh", "la2_nh", "lb_nh")],
                power=float(power[center]), phase_deg=float(np.angle(transfer[center], deg=True)),
                s11_db=float(db(matrix[center,0,0])), s22_db=float(db(matrix[center,1,1])),
                band_power_range=[float(power.min()),float(power.max())], evidence=evidence)


def compare(before, after):
    if any(before[k] != after[k] for k in ("part", "source_kind", "control", "fixed", "sources", "curve_sha256", "boundary_loads")):
        raise ValueError("Geometry comparison changed the controls or component source")
    geometries=[dict(row["geometry"]) for row in (before,after)]
    if any("stage_width_mm" in dims for dims in geometries):
        from .dual_hybrid_linewidth import stage_copper
        copper=[]
        for row,dims in zip((before,after),geometries,strict=True):
            path=Path(row["evidence"]["project"]).with_name("presolve.aedt").as_posix()
            widths,solid=stage_copper(path)
            common=dims.pop("vertical_width_mm",1.7)
            if widths!=dims.pop("stage_width_mm",[common,common]):
                raise ValueError("Native and configured stage widths differ")
            dims["vertical_width_a_mm"],dims["vertical_width_b_mm"]=widths
            copper.append(solid)
        if copper[0]!=copper[1]:
            raise ValueError("Another solid changed in a single-stage loaded linewidth comparison")
    elif any("vertical_width_mm" in dims for dims in geometries):
        from .dual_hybrid_linewidth import vertical_copper
        copper=[]
        for row,dims in zip((before,after), geometries):
            path=Path(row["evidence"]["project"]).with_name("presolve.aedt").as_posix()
            width,solid=vertical_copper(path)
            if width!=dims.get("vertical_width_mm",width):
                raise ValueError("Source CAD and vertical linewidth differ")
            dims["vertical_width_mm"]=width;copper.append(solid)
        if geometries[0]["vertical_width_mm"]!=geometries[1]["vertical_width_mm"] and copper[0]!=copper[1]:
            raise ValueError("Another solid changed in the loaded linewidth pair")
    changed = [k for k,v in geometries[0].items() if v != geometries[1][k]]
    if len(changed) != 1:
        raise ValueError("Geometry comparison requires one changed dimension")
    key = changed[0]
    def dimension(geometry):
        value = geometry[key]
        return geometry["arm_mm"] if key == "vertical_arm_mm" and value is None else value
    comparison=dict(parameter=key, before=before["arm"], after=after["arm"], old_mm=dimension(geometries[0]),
                new_mm=dimension(geometries[1]), delta_power=after["power"]-before["power"],
                delta_phase_deg=(after["phase_deg"]-before["phase_deg"]+180)%360-180,
                evidence=[before["evidence"], after["evidence"]])
    if key in ("vertical_width_mm","vertical_width_a_mm","vertical_width_b_mm"):
        budgets=[]
        for row in (before,after):
            freq,s=network(path_for(row["evidence"]["export"]),2)
            power,reflection=abs(s[:,1,0])**2,abs(s[:,0,0])**2
            center=int(np.argmin(abs(freq-3.5)))
            sample=[]
            for i in (0,center,len(freq)-1):
                sample.append(dict(frequency_ghz=float(freq[i]),output=float(power[i]),reflected=float(reflection[i]),
                                   unaccounted_at_external_ports=float(1-power[i]-reflection[i])))
            budgets.append(dict(arm=row["arm"],peak_output_ghz=float(freq[np.argmax(power)]),samples=sample))
        comparison["external_power"]=budgets
    return comparison


def from_case(case, parents, attenuation_db, phase_deg):
    rows = [_loaded(case, run) for run in case["details"]["native_runs"]]
    refs = {row["arm"]: row for row in rows}
    requested = {row["parent"] for row in rows if row["parent"]} - refs.keys()
    for parent in parents:
        for run in parent["details"]["native_runs"]:
            if run["arm"] in requested:
                refs[run["arm"]] = _loaded(parent, run)
    comparator = compare_absorber_bias if case["details"].get("control_intervention")=="state_b" else compare
    comparisons = [comparator(refs[row["parent"]], row) for row in rows if row["parent"]]
    if comparator is compare_absorber_bias:
        for comparison in comparisons:
            assessment = assess_bias_trial(case, refs[comparison["before"]], refs[comparison["after"]])
            comparison["preregistered_trial"] = assessment
    for row in rows:
        if phase_deg is not None:
            row["phase_error_deg"] = (row["phase_deg"]-phase_deg+180)%360-180
        if attenuation_db is not None:
            row["power_error"] = row["power"] - 10**(-attenuation_db/10)
    fixtures = []
    for run in case["details"].get("bridge_fixtures", []):
        _, _, _, network_data, evidence = _read(case, run, 6)
        fixtures.append(dict(arm=run["arm"], **fixture_metrics(network_data), evidence=evidence))
    return dict(case_id=case["id"], observed=dict(states=rows, comparisons=comparisons, matched_fixtures=fixtures,
                center_ghz=3.5, reference_ohm=50, ordered_phase_span_deg=None),
                proposal=None, evidence=[r["evidence"] for r in rows]+[r["evidence"] for r in fixtures])


def compare_absorber_bias(before, after):
    fields = ("part","source_kind","sources","geometry","fixed","phase_side_sha256")
    if (any(before[k]!=after[k] for k in fields) or before["control"][0]!=after["control"][0]
            or before["control"][1]==after["control"][1]):
        raise ValueError("Absorber-bias comparison requires the same board, phase setting and component model")
    return dict(parameter="state_b",before=before["arm"],after=after["arm"],old_bias_v=before["control"][1],
                new_bias_v=after["control"][1],delta_power=after["power"]-before["power"],
                delta_phase_deg=(after["phase_deg"]-before["phase_deg"]+180)%360-180,
                evidence=[before["evidence"],after["evidence"]])


def assess_bias_trial(case, before, after):
    """Bind a directly observed outcome to the M3 receipt actually released by M4."""
    files = case["file_sha256"]
    config = json.loads(path_for(after["evidence"]["configuration"]).read_bytes())
    release_file = Path(after["evidence"]["project"]).with_name("release.json").as_posix()
    if release_file not in files:
        raise ValueError("Missing registered M4 release")
    release = json.loads(path_for(release_file).read_bytes())
    name = config["proposal_file"]
    pinned = [v for k,v in release["inputs"].items() if PureWindowsPath(k).name == name]
    matches = [p for p,h in files.items() if Path(p).name == name and h in pinned]
    if len(matches)!=1 or len(pinned)!=1:
        raise ValueError("Missing unique archived M3 receipt bound to the native release")
    receipt = json.loads(path_for(matches[0]).read_bytes())
    q = receipt["proposal"]
    if (receipt["tool"]!="rf_dual_hybrid_feedback" or q["anchor"]!=before["arm"]
            or q["old_bias_v"]!=before["control"][1] or q["new_bias_v"]!=after["control"][1]
            or q["fixed_a_v"]!=after["control"][0]):
        raise ValueError("Native controls differ from the registered M3 proposal")
    target = q["target_power"]
    baseline_error = abs(before["power"]-target)
    if not np.isclose(q["baseline_abs_error"],baseline_error,atol=1e-12,rtol=0):
        raise ValueError("Registered baseline power differs from its direct export")
    actual_error = abs(after["power"]-target)
    phase_error = None
    agrees = actual_error < baseline_error
    if "phase_reference_deg" in q:
        phase_error = (after["phase_deg"]-q["phase_reference_deg"]+180)%360-180
        agrees = agrees and abs(phase_error)<=q["phase_limit_deg"]
    return dict(target_power=target,baseline_abs_error=baseline_error,observed_abs_error=actual_error,
                reference_phase_error_deg=phase_error,worst_band_power_error=max(abs(p-target) for p in after["band_power_range"]),
                central_power_prediction_residual=after["power"]-q["predicted_power"],
                outcome="agrees" if agrees else "other",receipt=matches[0],release=release_file)
