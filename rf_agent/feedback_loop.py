"""Diagnose and test single-parameter interventions on solved branch-line couplers."""
import argparse
import cmath
import copy
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from phase0.scripts.compute_s4p_metrics import db, evaluate, parse_s4p

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs" / "rf_agent"
PROTOCOL = ROOT / "phase0/evaluation_protocol.json"
F0 = 3.5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def solve_candidate(solve, ir, run_id, trace, journal, *, parent_run=None, proposal=None):
    """Persist the request before dispatch and bind the result to that request."""
    attempt = {"candidate_run": run_id, "geometry_ir": copy.deepcopy(ir), "parent_run": parent_run,
               "kind": "seed" if parent_run is None else "repair", "status": "dispatching"}
    if proposal is not None:
        attempt["proposal"] = copy.deepcopy(proposal)
    trace["attempts"].append(attempt)
    save(journal, trace)
    try:
        report = solve(ir, run_id)
        if report["run_id"] != run_id or report["geometry_ir"] != attempt["geometry_ir"]:
            raise ValueError("HFSS verdict belongs to a different candidate or geometry")
        artifacts = report.get("artifacts") or {
            key: {"path": report[f"{key}_path"], "sha256": report[f"{key}_sha256"]}
            for key in ("model", "touchstone") if f"{key}_path" in report and f"{key}_sha256" in report
        }
        attempt.update(status="hfss_verified", artifacts=artifacts)
    except Exception as error:
        attempt.update(status="invalid_or_failed", error=f"{type(error).__name__}: {error}")
        trace.update(status="error", error=attempt["error"])
        raise
    finally:
        save(journal, trace)
    return report


def curve_features(touchstone):
    """Compute curves from the measured sweep, keeping the signed P2/P3 convention."""
    freqs, matrices, _ = parse_s4p(touchstone)
    rows = []
    for f, m in zip(freqs, matrices):
        if not (0.8 * F0 <= f <= 1.2 * F0):
            continue
        s21, s31 = m[1][0], m[2][0]
        if not s21 or not s31:
            continue
        rows.append({"frequency_ghz": f, "return_loss_db": -db(m[0][0]),
                     "isolation_db": min(-db(m[3][0]), -db(m[1][2])),
                     "signed_split_db": db(s21 / s31),
                     "signed_quadrature_deg": math.degrees(cmath.phase(s21 / s31))})
    center = min(rows, key=lambda r: abs(r["frequency_ghz"] - F0))
    if not math.isclose(center["frequency_ghz"], F0, abs_tol=1e-7):
        raise ValueError("Missing center frequency for diagnosis")
    match = max(rows, key=lambda r: r["return_loss_db"])["frequency_ghz"]
    isolated = max(rows, key=lambda r: r["isolation_db"])["frequency_ghz"]
    equal = min(rows, key=lambda r: abs(r["signed_split_db"]))["frequency_ghz"]
    return {"center": center, "match_valley_ghz": match, "peak_isolation_ghz": isolated,
            "closest_equal_split_ghz": equal, "feature_center_ghz": statistics.median([match,isolated,equal]),
            "feature_search_ghz": [rows[0]["frequency_ghz"],rows[-1]["frequency_ghz"]],
            "port_convention": "P1 input, P2 through, P3 coupled, P4 isolated; phase=arg(S21/S31)"}


def inspect_run(run_dir, *, strict_native_results=False):
    """Reopen one builder archive and evaluate only verified HFSS artifacts."""
    from .builder import _convergence, validate_ir

    folder = Path(run_dir).resolve(strict=True)
    evidence, ir_path = read_json(folder / "evidence.json"), folder / "geometry_ir.json"
    ir = read_json(ir_path)
    validate_ir(ir)
    if (evidence["status"] != "SOLVED" or evidence["run_id"] != folder.name
            or evidence["geometry_ir"] != ir):
        raise ValueError("The run identity, revision or solve status is invalid")
    pair = {}
    for key, suffix in (("model", ".aedt"), ("touchstone", ".s4p")):
        p = Path(evidence[f"{key}_path"]).resolve(strict=True)
        if p.parent != folder or p.suffix.lower() != suffix or digest(p) != evidence[f"{key}_sha256"]:
            raise ValueError(f"Archive {key} path or digest mismatch")
        pair[f"{key}_path"], pair[f"{key}_sha256"] = str(p), evidence[f"{key}_sha256"]
    if digest(ir_path) != evidence["geometry_ir_sha256"]:
        raise ValueError("Geometry archive does not match the solved revision")
    manifest = read_json(folder / "publication_manifest.json")
    files = manifest["files"]
    required = {"coupler.aedt", "coupler.s4p", "geometry_ir.json", "preflight.json",
                "run_summary.json", "convergence.prop", "metrics.json"}
    native_results = Path(pair["model_path"]).with_suffix(".aedtresults")
    if (not required <= files.keys() or manifest.get("native_results_present") is not True
            or (strict_native_results and not native_results.is_dir())):
        raise ValueError("Incomplete HFSS publication manifest")
    for name, expected in files.items():
        artifact = (folder / name).resolve(strict=True)
        if Path(name).name != name or artifact.parent != folder or digest(artifact) != expected:
            raise ValueError("Published HFSS artifact digest mismatch: " + name)
    preflight = read_json(folder / "preflight.json")
    roles = {"P1": "input", "P2": "through", "P3": "coupled", "P4": "isolated"}
    if (preflight != evidence["preflight"] or preflight.get("aedt_validation") is not True
            or preflight.get("port_roles") != roles or preflight["grid_mm"] != .1
            or any(preflight["ports"][p]["role"] != role or preflight["ports"][p]["reference_ohm"] != 50
                   for p, role in roles.items())):
        raise ValueError("Pre-solve proof or declared port roles differ")
    native_model = preflight.get("native_model")
    if native_model is not None and (
        native_model.get("status") != "PASS" or not native_model.get("checks")
        or not all(check.get("passed") is True for check in native_model["checks"])
    ):
        raise ValueError("Native model did not pass the recorded pre-solve checks")
    summary = read_json(folder / "run_summary.json")
    if (not all(summary.get(k) is True for k in ("solved", "setup_solved_flag", "sweep_solved"))
            or summary["design_payload"] != ir or summary["project_sha256"] != pair["model_sha256"]
            or summary["touchstone_sha256"] != pair["touchstone_sha256"]):
        raise ValueError("Native solve summary does not match the archived project and export")
    if _convergence(folder / "convergence.prop") != evidence["convergence"]:
        raise ValueError("Native adaptive convergence differs from the archived evidence")
    s4p = Path(pair["touchstone_path"])
    text = s4p.read_text(encoding="utf-8-sig")
    ports = re.findall(r"^!\s*Port\[(\d+)\]\s*=\s*([^\s]+)", text, re.M | re.I)
    if ports != [(str(n), f"P{n}") for n in range(1,5)]:
        raise ValueError("S4P port order must match P1 through P4")
    protocol = read_json(PROTOCOL)
    metrics = evaluate(s4p, tuple(protocol["frequency"]["target_band"]))
    limits = protocol["metrics"]
    if ({row["metric"] for row in metrics["metrics"]} != limits.keys() or
            any(row["threshold"] != limits[row["metric"]]["threshold"] or
                row["unit"] != limits[row["metric"]]["unit"] for row in metrics["metrics"])):
        raise ValueError("RF evaluator thresholds or units differ from the frozen protocol")
    if metrics["format"] != protocol["s_parameters"]["format"]:
        raise ValueError("S4P format differs from the frozen protocol")
    saved = read_json(folder / "metrics.json")
    if any(metrics[key] != saved[key] for key in
           ("metrics", "pvs", "all_constraints_passed", "format", "frequency_points", "frequency_range_ghz")):
        raise ValueError("Stored RF metrics disagree with fresh S4P evaluation")
    sweep = preflight["sweep"]
    if (metrics["frequency_range_ghz"] != [sweep["start_ghz"], sweep["stop_ghz"]]
            or metrics["frequency_points"] != sweep["points"]):
        raise ValueError("S4P does not match the native scheduled sweep")
    return {"run_id": folder.name, "run_dir": str(folder), "geometry_ir": ir,
            "protocol": protocol["protocol_id"], "protocol_sha256": digest(PROTOCOL),
            "evidence": pair, "metrics": metrics["metrics"], "pvs": metrics["pvs"],
            "passed": metrics["all_constraints_passed"], "features": curve_features(s4p)}


def propose_repair(snapshot, excluded=()):
    """Select a directional diagnostic intervention from the current HFSS feedback."""
    features, ir = snapshot["features"], snapshot["geometry_ir"]
    center = features["center"]
    if not 0 < center["signed_quadrature_deg"] < 180:
        raise ValueError("Unexpected signed quadrature; verify physical port mapping before tuning")
    failures = [r for r in snapshot["metrics"] if not r["passed"]]
    if not failures:
        return None
    offset = features["feature_center_ghz"] - F0
    split = center["signed_split_db"]
    names = ["arm_length_mm", "series_width_mm"] if abs(offset) >= .05 else ["series_width_mm", "arm_length_mm"]
    names = [name for name in names if name not in excluded]
    if not names:
        return None
    param = names[0]
    old = ir["parameters"][param]
    if param == "arm_length_mm":
        delta = max(-1.3, min(1.3, old * offset / F0))
        if abs(delta) < .1:
            # Probe toward the worse band edge when the three center markers coincide.
            direction = 1 if statistics.median(r["worst_frequency_ghz"] for r in failures) < F0 else -1
            delta = .1 * direction
        hypothesis = "electrical_length_detuning"
        prediction = "Increasing arm length shifts the matching valley downward; decreasing length shifts it upward."
    else:
        delta = (.2 if split < 0 else -.2)
        hypothesis = "branch_admittance_ratio"
        prediction = "The through/coupled signed imbalance should move toward zero at the reference frequency."
    new = round(old + delta, 1)
    return {"parameter":param, "old_mm":old, "new_mm":new, "hypothesis":hypothesis,
            "competing_hypothesis":("branch_admittance_ratio" if param == "arm_length_mm" else "electrical_length_detuning"),
            "status":"candidate", "expected_response":prediction, "baseline_evidence": snapshot["evidence"],
            "features_used":features, "violated_constraints":failures}


def changed_ir(ir, parameter, value, revision):
    out = copy.deepcopy(ir)
    out["revision"] = revision
    out["parameters"][parameter] = value
    return out


def repair_options(snapshot, excluded=(), bounds_mm=None):
    """Give an external decision-maker only vetted, single-dimension candidates."""
    preferred = propose_repair(snapshot, excluded)
    if preferred is None:
        return []
    alternative = propose_repair(snapshot, {*excluded, preferred["parameter"]})
    options = [preferred, *([alternative] if alternative is not None else [])]
    if bounds_mm is None:
        return options
    kept = []
    for option in options:
        if option["parameter"] not in bounds_mm:
            continue
        low, high = bounds_mm[option["parameter"]]
        if not low <= option["old_mm"] <= high or any(round(x, 1) != x for x in (low, high)):
            raise ValueError("The numerical bounds must contain the incumbent and lie on its grid")
        option["new_mm"] = max(low, min(high, option["new_mm"]))
        if option["new_mm"] != option["old_mm"]:
            kept.append(option)
    return kept


def newly_failed_metrics(before, after):
    """List previously passing hard metrics that the candidate now fails."""
    if before.keys() != after.keys():
        raise ValueError("Cannot compare different hard metrics")
    return [name for name, passed in after.items() if before[name] and not passed]


def compare(before, after):
    if before["protocol_sha256"] != after["protocol_sha256"]:
        raise ValueError("Cannot compare runs under different protocols")
    prior = {r["metric"]:r for r in before["metrics"]}
    lost = newly_failed_metrics(
        {name: row["passed"] for name, row in prior.items()},
        {row["metric"]: row["passed"] for row in after["metrics"]},
    )
    delta = after["pvs"] - before["pvs"]
    return {"decision":"accept" if delta > 1e-6 and not lost else "rollback",
            "delta_pvs":delta, "newly_failed_metrics":lost,
            "violation_delta":{r["metric"]:r["violation"] - prior[r["metric"]]["violation"] for r in after["metrics"]}}


def verify_intervention(before, after, candidate):
    parameter = candidate["parameter"]
    prior = before["geometry_ir"]["parameters"]
    if (parameter not in prior or prior[parameter] != candidate["old_mm"]
            or prior[parameter] == candidate["new_mm"]):
        raise ValueError("Intervention must name the previous value and change one dimension")
    wanted = changed_ir(before["geometry_ir"],parameter,candidate["new_mm"],
                        after["geometry_ir"]["revision"])
    if (before["geometry_ir"]["revision"] >= after["geometry_ir"]["revision"]
            or after["geometry_ir"] != wanted or before["run_dir"] == after["run_dir"]
            or before["evidence"]["touchstone_sha256"] == after["evidence"]["touchstone_sha256"]):
        raise ValueError("Fresh solved single-parameter intervention required")


def _tested_response(before, after, proposal, comparison):
    if "metric_expected_to_improve" in proposal:
        metric = proposal["metric_expected_to_improve"]
        delta = comparison["violation_delta"].get(metric)
        return {"delta_pvs": comparison["delta_pvs"], "newly_failed_metrics": comparison["newly_failed_metrics"],
                "metric": metric, "delta_violation": delta, "direction_supported": delta < 0 if delta is not None else None}
    old, new = before["features"], after["features"]
    if proposal["parameter"] == "arm_length_mm":
        shift = new["match_valley_ghz"] - old["match_valley_ghz"]
        return {"delta_match_ghz": shift, "direction_supported": shift * (proposal["new_mm"] - proposal["old_mm"]) < 0}
    delta = abs(new["center"]["signed_split_db"]) - abs(old["center"]["signed_split_db"])
    return {"delta_abs_center_imbalance_db": delta, "direction_supported": delta < 0}


def verify_trajectory(journal):
    """Replay acceptance and rollback decisions from each archived HFSS export."""
    trace = read_json(Path(journal))
    if trace["status"] != "completed":
        raise ValueError("The feedback run did not complete")
    current = inspect_run(trace["baseline"]["run_dir"])
    if current != trace["baseline"]:
        raise ValueError("Archived baseline observation differs from the trajectory")
    n_fault = n_repair = n_accepted = 0
    for event in trace["events"]:
        if event["parent_run"] != current["run_id"] or event["status"] != "hfss_verified":
            raise ValueError("Incorrect active revision or unverified intervention")
        candidate = inspect_run(event["result"]["run_dir"])
        if candidate != event["result"] or candidate["run_id"] != event["run_id"]:
            raise ValueError("HFSS result no longer matches the saved observation")
        verify_intervention(current, candidate, event["proposal"])
        decision = compare(current, candidate)
        if decision != event["comparison"]:
            raise ValueError("Decision disagrees with fresh, full-band evaluation")
        if event["type"] == "controlled_fault":
            if n_fault or n_repair or not event["fault_observed"] or decision["delta_pvs"] >= -1e-6:
                raise ValueError("Controlled degradation was not demonstrated")
            n_fault += 1
            current = candidate
        elif event["type"] == "repair":
            if event.get("tested_response") != _tested_response(current, candidate, event["proposal"], decision):
                raise ValueError("Recorded physical response disagrees with the HFSS curves")
            n_repair += 1
            if decision["decision"] == "accept":
                current = candidate
                n_accepted += 1
        else:
            raise ValueError("Unknown trajectory event")
    if (n_fault != trace["fault_solves"] or n_repair != trace["repair_solves"]
            or n_repair > trace["max_repair_solves"] or n_accepted != trace["accepted_repairs"]
            or current["run_id"] != trace["current_run"] or current["passed"] != trace["all_constraints_passed"]):
        raise ValueError("Final selected model, status or number of solves is inconsistent")
    return {"verified": True, "workflow_id": trace["workflow_id"], "accepted_repairs": n_accepted,
            "repair_solves": n_repair, "fault_solves": n_fault, "current_run": current["run_id"],
            "evidence": current["evidence"], "all_constraints_passed": current["passed"]}


def run_feedback(baseline_dir, workflow_id, *, max_repairs=2, controlled_fault=False,
                 archive_root=ARCHIVE, work_root=Path("C:/hfss_work/rfa"), choose_repair=None, bounds_mm=None,
                 calibrated=False):
    """Archive each proposal before solving and commit a new current run only on acceptance."""
    from rf_agent.builder import build_and_solve, validate_ir
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,30}", workflow_id)
            or type(max_repairs) is not int or max_repairs < 0):
        raise ValueError("Invalid workflow id or negative solve budget")
    current = inspect_run(baseline_dir)
    options_for_run = repair_options
    if calibrated:
        from .synthesis import calibrated_options
        options_for_run = calibrated_options
    archive = Path(archive_root).resolve()
    from rf_agent.records import register_run
    if archive == ARCHIVE.resolve():
        register_run(baseline_dir)
    directory = archive / "feedback" / workflow_id
    directory.mkdir(parents=True, exist_ok=False)
    journal = directory / "trajectory.json"
    trace = {"schema":"rf_feedback_trajectory.v1", "workflow_id": workflow_id,
             "baseline":current, "current_run":current["run_id"], "events":[], "skipped_proposals":[],
             "max_repair_solves":max_repairs, "repair_solves":0, "fault_solves":0,
             "acceptance_rule":"delta_pvs > 1e-6 and every previously satisfied constraint remains satisfied",
             "status":"running"}
    if calibrated:
        trace["repair_policy"] = "hfss_calibrated_single_dimension_v1"
        trace["feedback_loop_sha256"] = digest(Path(__file__))
        trace["synthesis_sha256"] = digest(Path(__file__).with_name("synthesis.py"))
    if bounds_mm is not None:
        trace["bounds_mm"] = bounds_mm
    save(journal, trace)
    excluded = set()
    revision = current["geometry_ir"]["revision"]

    def solve_one(kind, patch, run_id):
        nonlocal revision
        revision += 1
        ir = changed_ir(current["geometry_ir"],patch["parameter"],patch["new_mm"],revision)
        validate_ir(ir)
        if (archive/run_id).exists():
            raise FileExistsError(archive/run_id)
        event = {"type":kind,"parent_run":current["run_id"],"run_id":run_id,
                 "proposal":patch,"status":"solving"}
        trace["events"].append(event)
        trace["fault_solves" if kind=="controlled_fault" else "repair_solves"] += 1
        save(journal, trace)
        build_and_solve(ir,run_id,archive_root=archive,work_root=Path(work_root))
        result = inspect_run(archive/run_id)
        verify_intervention(current,result,patch)
        if archive == ARCHIVE.resolve():
            register_run(archive/run_id)
        event.update(status="hfss_verified",result=result,comparison=compare(current,result))
        save(journal, trace)
        return event, result

    try:
        if controlled_fault:
            old = current["geometry_ir"]["parameters"]["arm_length_mm"]
            # Deliberately pull the feature center away from target; verify effect by solving.
            delta = -.9 if current["features"]["feature_center_ghz"] >= F0 else .9
            fault = {"parameter":"arm_length_mm","old_mm":old,"new_mm":round(old + delta,1),
                     "status":"candidate","expected_response":"lower full-band PVS"}
            event, faulty = solve_one("controlled_fault",fault,workflow_id+"_fault")
            degraded = faulty["pvs"] < current["pvs"] - 1e-6
            event["fault_observed"] = degraded
            if not degraded:
                trace["status"]="injection_not_confirmed"
                save(journal,trace)
                return trace
            current = faulty
            trace["current_run"] = faulty["run_id"]
            save(journal,trace)
        for index in range(1,max_repairs+1):
            options = options_for_run(current, excluded, bounds_mm)
            valid = []
            for option in options:
                try:
                    trial = changed_ir(current["geometry_ir"], option["parameter"], option["new_mm"], revision + 1)
                    validate_ir(trial)
                except ValueError as error:
                    trace["skipped_proposals"].append({"parent_run": current["run_id"], "proposal": option,
                                                      "reason": str(error)})
                    save(journal, trace)
                else:
                    valid.append(option)
            options = valid
            if not options:
                break
            if choose_repair is None:
                proposal = options[0]
            else:
                choice = choose_repair(copy.deepcopy(current), copy.deepcopy(options))
                candidates = {option["parameter"]: option for option in options}
                if choice not in candidates:
                    raise ValueError("Requested intervention is not in this run's physical proposal set")
                proposal = candidates[choice]
            event, result = solve_one("repair",proposal,workflow_id+f"_r{index}")
            key = proposal["parameter"]
            event["tested_response"] = _tested_response(current, result, proposal, event["comparison"])
            if event["comparison"]["decision"]=="accept":
                current=result
                excluded.clear()
            else:
                excluded.add(key)
            trace["current_run"]=current["run_id"]
            save(journal,trace)
        trace.update(status="completed", all_constraints_passed=current["passed"],
                     accepted_repairs=sum(e.get("comparison",{}).get("decision")=="accept"
                                          for e in trace["events"] if e["type"]=="repair"))
    except Exception as error:
        trace.update(status="error",error=f"{type(error).__name__}: {error}")
        if trace["events"] and trace["events"][-1]["status"]=="solving":
            trace["events"][-1]["status"]="invalid_or_failed"
        raise
    finally:
        save(journal,trace)
    return trace


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--workflow-id",required=True)
    parser.add_argument("--max-repairs",type=int,default=2)
    parser.add_argument("--controlled-fault",action="store_true")
    parser.add_argument("--archive-root",type=Path,default=ARCHIVE)
    args=parser.parse_args()
    trace=run_feedback(args.baseline,args.workflow_id,max_repairs=args.max_repairs,
                       controlled_fault=args.controlled_fault,archive_root=args.archive_root)
    print(json.dumps({k:trace[k] for k in ("workflow_id","status","current_run","repair_solves","fault_solves")}))
    return 0 if trace["status"]=="completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
