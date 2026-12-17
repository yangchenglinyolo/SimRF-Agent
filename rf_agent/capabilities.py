"""RF tool definitions and execution shared by CLI, DSH and MCP."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Callable
import uuid

from jsonschema import Draft202012Validator
import numpy as np

from . import builder, device_families, feedback_loop, general_rf_tools, jobs, m1_m4_tools, web_data
from .conversation import MAX_MESSAGE_CHARS, MAX_TURNS
from .trial_advice import advise
from .field_diagnostics import inspect_fields
from .field_job import submit as submit_field_export
from .tool_policy import ID, ToolError, ToolPolicy, host_policy, unique_object


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


_CASE_ID = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$(?![\s\S])"}
_ID = {"type": "string", "pattern": rf"^{ID}$(?![\s\S])"}
_DIM = {"type": "number", "exclusiveMinimum": 0, "maximum": 45, "description": "Millimetres on the 0.1 mm grid."}
_FREQUENCY = {"type": "number", "exclusiveMinimum": 0, "description": "Center frequency in GHz."}
_GEOMETRY = {"oneOf": [_object({
    "design_id": _ID, "revision": {"type": "integer", "minimum": 1},
    "topology": {"const": topology}, "units": {"const": "mm"},
    "parameters": _object({key: _FREQUENCY if key == "center_frequency_ghz" else _DIM for key in keys}, keys),
}, ("design_id", "revision", "topology", "units", "parameters")) for topology,keys in device_families.LAYOUTS.values()]}
_KEY = dict(_ID, description="Reuse this ID for the identical submission in the same write scope.")
_DEVICE = {"type": "string", "enum": list(device_families.FAMILIES)}
_NATIVE = {"type": "string", "enum": [key for key, spec in device_families.FAMILIES.items() if spec.get("native_build")]}
_M4_DEVICE = {"type": "string", "enum": list(m1_m4_tools.M4_DEVICE_ORDER)}
# Geometry IR validation follows LAYOUTS registration, independent of whether the
# family has a fixed-template HFSS builder (e.g. quarter_wave_transformer).
_native_topologies = {device_families.LAYOUTS[device][0] for device in _NATIVE["enum"]}
_BUILD_GEOMETRY = {"oneOf": [entry for entry in _GEOMETRY["oneOf"]
                             if entry["properties"]["topology"]["const"] in _native_topologies]}
_GEOMETRY_DEVICE = {"type": "string", "enum": list(device_families.LAYOUTS)}
_POSITIVE = {"type": "number", "exclusiveMinimum": 0}
_COUNT = {"type": "integer", "minimum": 0, "maximum": 999999999}
_CALIBRATIONS = {"type": "array", "minItems": 1, "maxItems": 64, "uniqueItems": True, "items": _ID}
_MESSAGE = {"type": "string", "minLength": 1, "maxLength": MAX_MESSAGE_CHARS}
_DIALOGUE_STATE = _object({"turns": {"type": "array", "maxItems": MAX_TURNS, "items": _MESSAGE}}, ("turns",))
_JOB = {"id": {"type": "string"}, "state": {"enum": ["queued", "running", "completed", "failed", "timed_out", "interrupted"]}}
_STAGE_ID = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,31}$(?![\s\S])"}
_REPO_PATH = {"type": "string", "minLength": 1, "maxLength": 240}
_STAGE_STATUS = {"plan_id": {"type": "string"}, "complete": {"type": "boolean"}, "stages": {"type": "array"},
                 "solves_used": {"type": "integer"}, "solve_budget": {"type": "integer"}}
_STAGE_REPORT = {"stage": {"type": "string"}, "state": {"type": "string"}}
_MAX_INPUT = 32 * 1024


@dataclass(frozen=True)
class Tool:
    description: str
    input_schema: dict
    handler: Callable
    output_fields: dict
    write_roots: tuple = ()
    solve_cost: Callable | None = None
    output_schema_override: dict | None = None
    # The handler writes or queues by itself and returns the tool result, instead of (kind, payload).
    self_submitting: bool = False

    @property
    def output_schema(self):
        if self.output_schema_override is not None:
            return deepcopy(self.output_schema_override)
        return {"type": "object", "properties": self.output_fields, "required": list(self.output_fields)}


def _job_output(job, *, include_result=True):
    output = {k: job[k] for k in ("id", "kind", "state", "submitted", "started", "finished", "message",
                                  "job_dir", "result_path", "result_sha256")}
    if job.get("agent_version") is not None:
        output["agent_version"] = job["agent_version"]
    if job["state"] in jobs.FAILURES:
        code = {"failed": "JOB_FAILED", "timed_out": "JOB_TIMED_OUT", "interrupted": "JOB_INTERRUPTED"}[job["state"]]
        output["job_error"] = ToolError(code, "The RF job did not complete. See the job log.").error
    if job["state"] != "completed" or not include_result:
        return output
    path = Path(job["result_path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != job["result_sha256"]:
        raise ValueError("The job result no longer matches its recorded SHA-256")
    result = json.loads(raw)
    if job["kind"] == "field_export":
        dest = (builder.ARCHIVE / job["id"]).resolve()
        expected_src = job["payload"].get("run_id") or job["payload"].get("archive_dir")
        if (Path(result["archive_dir"]).resolve() != dest or result["source_run"] != expected_src
                or result["field_sha256"] != m1_m4_tools.sha256_file(dest / "field_samples.json")):
            raise ValueError("Field export receipt does not match archived data")
        output.update(result)
    elif job["kind"] == "build":
        if result["run_id"] != job["id"]:
            raise ValueError("Native build receipt refers to a different run")
        verified = feedback_loop.inspect_run(builder.ARCHIVE / job["id"])
        if any(result[k] != verified["evidence"][k] for k in
               ("model_path", "touchstone_path", "model_sha256", "touchstone_sha256")):
            raise ValueError("Native build receipt differs from the verified archive")
        output.update(run_id=verified["run_id"], all_constraints_passed=verified["passed"],
                      evidence=verified["evidence"])
    elif job["kind"] in jobs.NATIVE_DEVICE_JOBS:
        device = job["kind"]
        report = device_families.inspect_device(device, result["run_id"])
        if (
            result.get("device") != device
            or report["passed"] is not result["all_constraints_passed"]
            or any(Path(result[key]).resolve() != Path(report[field]).resolve()
                   for key, field in (("model", "model_path"), ("touchstone", "touchstone_path")))
        ):
            raise ValueError("Device evaluation and archived job result disagree")
        output.update(result, device=device, delivery_passed=report["passed"])
    elif job["kind"] == "a_short_match":
        from .a_short_match import receipt
        expected = receipt(Path(job["job_dir"]), job["payload"]["stub_length_mm"])
        if result != expected:
            raise ValueError("A_short matching evidence changed after completion")
        output.update(result)
    elif job["kind"] in ("m4_reproduce", "m4_trial"):
        if result.get("device_id") != job["payload"].get("device_id"):
            raise ValueError("M4 reproduction/trial receipt refers to a different device")
        arch = Path(result["archive_dir"]).resolve()
        ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))
        if any(result.get(k) != ev.get(k) for k in ("model_path", "touchstone_path", "model_sha256", "touchstone_sha256")):
            raise ValueError("M4 job receipt disagrees with archived evidence.json")
        output.update(result)
    elif job["kind"] == "m4_audit_3d":
        if result.get("device_id") != job["payload"].get("device_id"):
            raise ValueError("M4 3D audit receipt refers to a different device")
        output.update(device_id=result.get("device_id"), audit_3d=result)
        if isinstance(result.get("visual_self_check"), dict):
            output["visual_self_check"] = result["visual_self_check"]
    elif job["kind"] == "model_audit":
        checks = result["checks"]
        output.update(run_id=result["run_id"], model_audit={
            **{k: result.get(k) for k in ("status", "report_path", "artifacts", "views", "error")},
            "passed_checks": sum(bool(c["passed"]) for c in checks), "total_checks": len(checks),
            "failed_checks": [c for c in checks if not c["passed"]]})
    elif job["kind"] in ("repair", "standalone"):
        journal = builder.ARCHIVE / "feedback" / job["id"] / "trajectory.json"
        audit = result.pop("model_audit", None)
        if result != json.loads(journal.read_bytes()):
            raise ValueError("Job result and archived trajectory disagree")
        verified = feedback_loop.verify_trajectory(journal)
        output.update(run_id=verified["current_run"], all_constraints_passed=verified["all_constraints_passed"],
                      repair_solves=verified["repair_solves"], evidence=verified["evidence"],
                      trajectory_path=str(journal), decisions=[{
                          "parent_run": e["parent_run"], "candidate_run": e["run_id"],
                          "proposal": {k: e["proposal"][k] for k in ("parameter", "old_mm", "new_mm")},
                          "decision": e["comparison"]["decision"], "candidate_evidence": e["result"]["evidence"],
                      } for e in result["events"]])
        if audit is not None:
            if hashlib.sha256(Path(audit["report_path"]).read_bytes()).hexdigest() != audit["report_sha256"]:
                raise ValueError("The model audit report changed after delivery")
            output["model_audit"] = audit
            output["delivery_passed"] = verified["all_constraints_passed"] and audit["status"] == "PASS"
    elif job["kind"] == "design":
        workflow = result["workflow_id"]
        if not builder.SAFE_NAME.fullmatch(workflow):
            raise ValueError("Invalid design workflow identifier")
        journal = builder.ARCHIVE / "feedback" / workflow / "trajectory.json"
        if Path(result["trajectory_path"]).resolve() != journal.resolve():
            raise ValueError("Design result refers to a different feedback trajectory")
        verified = feedback_loop.verify_trajectory(journal)
        if (
            result["current_run"] != verified["current_run"]
            or result["current_evidence"] != verified["evidence"]
            or result["all_constraints_passed"] is not verified["all_constraints_passed"]
        ):
            raise ValueError("Design result differs from its verified feedback trajectory")
        output.update(run_id=verified["current_run"], all_constraints_passed=verified["all_constraints_passed"],
                      evidence=verified["evidence"])
    receipt = path.parent / 'case-learning.json'
    if receipt.is_file():
        output['case_learning'] = json.loads(receipt.read_bytes())
    return output


def _fail(code, message, field=None):
    return ToolError(code, message, field=field)


def _size(policy, **arguments):
    task = arguments.pop("task", None)
    if task is not None:
        if arguments:
            raise _fail("INVALID_INPUT", "Pass the original task alone or use explicit device parameters", "task")
        from . import short_archive
        if short_archive.matches(task):
            raise _fail("DEVICE_SPEC_REQUIRED", "A_short 项目归档诊断请使用 rf_design_turn", "task")
        try:
            arguments = device_families.sizing_request(task)
        except ValueError as exc:
            raise _fail("DEVICE_SPEC_REQUIRED", str(exc), "task") from exc
    if "device" not in arguments:
        raise _fail("INVALID_INPUT", "Supply the original task or a device", "device")
    load = "load_ohm" in arguments
    if load != (arguments["device"] in ("quarter_wave_transformer", "single_stub")):
        raise _fail("INVALID_INPUT", "load_ohm is required for two-port matching networks only", "load_ohm")
    try:
        result = device_families.size_device(**arguments, allow_archive=policy.readable_runs is None)
        if task is not None:
            result["request"] = {"task":task, "resolved_inputs":arguments}
        json.dumps(result, allow_nan=False)
    except ArithmeticError as exc:
        raise _fail("INVALID_INPUT", "Sizing inputs are outside the numerical range of the device model") from exc
    except ValueError as exc:
        if "Out of range float values" in str(exc):
            raise _fail("INVALID_INPUT", "Sizing inputs are outside the numerical range of the device model") from exc
        raise
    return result


def _design_turn(policy, message, state=None, job_id=None):
    from .open_dialogue import process_turn, wants_feedback
    job = _job_status(policy, job_id) if job_id and wants_feedback(message) else None
    feedback = _dialogue_feedback(policy, job_id, message, job=job) if job is not None else None
    turn = process_turn(message, state, allow_archive=policy.readable_runs is None, feedback=feedback)
    report = turn.get('archive_diagnosis')
    if job_id and report and report.get('matching_study'):
        if job is None:
            job = _job_status(policy, job_id)
        diagnostic_reply = turn['reply'] if turn.get('diagnostic_plan') else ''
        progress = {'queued': '已排队', 'running': '正在求解', 'failed': '已失败'}
        if job.get('kind') == 'a_short_match' and job.get('state') in progress:
            report['job_progress'] = {'id': job_id, 'state': job['state']}
            turn['reply'] = f"A_short 四端口匹配作业 {job_id} {progress[job['state']]}。"
        if (job.get('kind') == 'a_short_match' and job.get('status') == 'SOLVED'
                and job.get('source_model_sha256') == report['matching_study']['sha256']):
            report['verified_job'] = {key: job[key] for key in ('id', 'stub_length_mm', 'matching', 'convergence', 'touchstone_path', 'touchstone_sha256')}
            point = job['matching']
            loss = point['worst_return_loss_db']
            loss_text = f'{loss:.2f} dB' if loss is not None else '∞ dB'
            turn['reply'] = f"HFSS 已验证 {job['stub_length_mm']:g} mm，3.4 GHz 最差端口为 {point['worst_port']}，回损为 {loss_text}。"
            if job['stub_length_mm'] == report['matching_study']['nominal_mm']:
                report['baseline_status'] = 'VERIFIED_NOMINAL_SCAN_JOB'
        if diagnostic_reply and turn['reply'] != diagnostic_reply:
            turn['reply'] += '\n' + diagnostic_reply
    action = turn.pop("action", None)
    if action is not None:
        turn["stage"] = "ready_to_submit"
        turn["max_repairs"] = action["payload"]["max_repairs"]
        turn["reply"] += " 几何已准备就绪。有提交权限时，可将 geometry_ir 传入 rf_submit_design 的 geometry 字段。"
    return turn


def _dialogue_feedback(policy, job_id, message, *, job=None):
    from .open_dialogue import review_feedback
    if job is None:
        job = _job_status(policy, job_id)
    if job["state"] != "completed" or "run_id" not in job or job["kind"] == "model_audit":
        return None
    report = _get_run(policy, job["run_id"], job.get("device", "branchline"))
    return review_feedback(report, job, message)


def _geometry_family(geometry):
    return next(k for k,v in device_families.LAYOUTS.items() if v[0] == geometry["topology"])


def _validate_geometry(_policy, geometry=None, device=None):
    family = _geometry_family(geometry) if geometry is not None else (device or "branchline")
    if device is not None and device != family:
        raise _fail("INVALID_GEOMETRY", "Geometry topology and selected device disagree", "device")
    module = builder if family == "branchline" else device_families.native_module(family)
    if geometry is None:
        geometry = module.dimensioned_ir() if family == "wilkinson" else module.baseline_ir()
    try:
        module.validate_ir(geometry)
    except ValueError as exc:
        raise _fail("INVALID_GEOMETRY", str(exc), "geometry") from exc
    return {"status": "VALID_IR", "geometry_ir": geometry, "grid_mm": 0.1, "electrical_verdict": None}


def _reference_inputs(policy, reference, calibration, *, reference_field):
    policy.calibration_inputs(reference, calibration, reference_field=reference_field)
    if reference and calibration and reference not in calibration:
        raise _fail("INVALID_INPUT", "The calibration list must include the reference run", "calibration_run_ids")


def _synthesize(policy, run_id=None, calibration_run_ids=None):
    from .synthesis import candidate_from_run
    _reference_inputs(policy, run_id, calibration_run_ids, reference_field="run_id")
    return candidate_from_run(run_id, calibration_run_ids=calibration_run_ids)


def _get_run(policy, run_id, device="branchline"):
    policy.require_run(run_id, "run_id", device=device)
    try:
        if device != "branchline":
            return device_families.inspect_device(device, run_id)
        run = web_data.run_detail(run_id, include_history=policy.readable_runs is None)
    except ValueError as exc:
        raise _fail("EVIDENCE_REJECTED", str(exc)[:240], "run_id") from exc
    run.pop("curves")
    run["archive_root"] = str(builder.ROOT)
    geometry = run["geometry"]
    run["geometry_ir"] = {"design_id": run["design_id"], "revision": geometry["revision"],
                          "topology": geometry["topology"], "units": "mm", "parameters": geometry["parameters"]}
    run["model_status"] = "HFSS_SOLVED_AND_VERIFIED"
    return run


def _submit_a_short_match(policy, request_id, stub_length_mm=10):
    policy.require_run("A_stub_scan_20261115", "project")
    return "a_short_match", {"stub_length_mm": stub_length_mm}


def _submit_build(policy, geometry, request_id):
    _validate_geometry(policy, geometry)
    device = _geometry_family(geometry)
    if device != "branchline":
        return device, {"ir":geometry, "max_repairs":0}
    return "build", {"ir": geometry}


def _submit_design(policy, max_repairs, request_id, device=None, reference_run_id=None,
                   calibration_run_ids=None, geometry=None):
    payload = {"max_repairs": max_repairs}
    if geometry is not None:
        if reference_run_id is not None or calibration_run_ids is not None:
            raise _fail("INVALID_INPUT", "Choose either explicit geometry or archive-based synthesis", "geometry")
        _validate_geometry(policy, geometry, device)
        family = _geometry_family(geometry)
        payload["ir"] = geometry
        return "standalone" if family == "branchline" else family, payload
    device = device or "branchline"
    if device != "branchline":
        if reference_run_id is not None or calibration_run_ids is not None:
            raise _fail("INVALID_INPUT", "This device uses its own sizing and task specification",
                        "reference_run_id" if reference_run_id is not None else "calibration_run_ids")
        return device, payload
    _reference_inputs(policy, reference_run_id, calibration_run_ids, reference_field="reference_run_id")
    if reference_run_id is not None:
        payload["synthesis_run_id"] = reference_run_id
    if calibration_run_ids is not None:
        payload["calibration_run_ids"] = calibration_run_ids
    source_ids = calibration_run_ids or ([reference_run_id] if reference_run_id else [])
    for run_id in source_ids:
        web_data.archive_file(run_id, "report")
    return "standalone", payload


def _submit_audit(policy, run_id, request_id):
    policy.require_run(run_id, "run_id")
    web_data.archive_file(run_id, "report")
    return "model_audit", {"baseline_run_id": run_id}


def _submit_repair(policy, run_id, max_repairs, request_id, device="branchline"):
    policy.require_run(run_id, "run_id", device=device)
    if device != "branchline":
        device_families.inspect_device(device, run_id)
        return device, {"baseline_run_id":run_id, "max_repairs":max_repairs}
    web_data.archive_file(run_id, "report")
    return "repair", {"baseline_run_id": run_id, "max_repairs": max_repairs, "calibrated": True}


def _archive_touchstone(archive_dir):
    from .evidence_reliability import parse_touchstone
    arch = m1_m4_tools.validate_archive_dir_in_runs(archive_dir)
    files = [p for p in sorted(arch.glob("*.s*p")) if re.fullmatch(r".*\.s\d+p", p.name, re.I)]
    ev = arch / "evidence.json"
    if ev.is_file():
        named = json.loads(ev.read_text(encoding="utf-8-sig")).get("touchstone_path")
        if named and Path(named).is_file():
            files = [Path(named)]
    # Prefer the broadband export; an acceptance-only file may not cover the band edges.
    files.sort(key=lambda p: "acceptance" in p.name)
    if not files:
        raise _fail("ARTIFACT_NOT_FOUND", "No Touchstone file in the archive", "archive_dir")
    return arch, files[0], parse_touchstone(files[0])


def _tier1_card(policy, archive_dir, band_ghz, center_ghz, reflection_limit_db=-15.0, ports=None, eps_eff=2.9,
                parameters=None, locked=None, scale_locked=None, scale_origins=None, split_limit_db=0.3,
                include_port_side_match=True, allow_scaling=True, far_field_csv=None,
                device_length_mm=None, solved_samples=None, free_parameters=None, rounds_without_progress=0,
                monotonicity_conflict=False):
    from . import radiation_reduction, tier1_brief
    arch, ts_path, ts = _archive_touchstone(archive_dir)
    radiation = None
    if far_field_csv is not None:
        ff = m1_m4_tools.validate_archive_dir_in_runs(far_field_csv)
        if not ff.is_file():
            raise _fail("ARTIFACT_NOT_FOUND", "far_field_csv does not exist", "far_field_csv")
        radiation = radiation_reduction.radiation_brief(ff)
    context = {"device_length_mm": device_length_mm, "solved_samples": solved_samples,
               "free_parameters": free_parameters, "rounds_without_progress": rounds_without_progress,
               "monotonicity_conflict": monotonicity_conflict}
    try:
        card = tier1_brief.tier1_card(ts, band_ghz=band_ghz, center_ghz=center_ghz,
                                      reflection_limit_db=reflection_limit_db, ports=ports, eps_eff=eps_eff,
                                      parameters=parameters, locked=locked, scale_locked=scale_locked,
                                      scale_origins=scale_origins, split_limit_db=split_limit_db,
                                      include_port_side_match=include_port_side_match, allow_scaling=allow_scaling,
                                      radiation=radiation, tier2_context=context)
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc)[:480]) from exc
    card["touchstone_path"] = str(ts_path)
    card["archive_dir"] = str(arch)
    return card


def _radiation_brief(policy, far_field_csv, e_plane_phi_deg=0.0, h_plane_phi_deg=90.0, reflector_half_angle_deg=None):
    from . import radiation_reduction
    path = m1_m4_tools.validate_archive_dir_in_runs(far_field_csv)
    if not path.is_file():
        raise _fail("ARTIFACT_NOT_FOUND", "far_field_csv does not exist", "far_field_csv")
    try:
        return radiation_reduction.radiation_brief(path, e_plane_phi_deg=e_plane_phi_deg, h_plane_phi_deg=h_plane_phi_deg,
                                                   reflector_half_angle_deg=reflector_half_angle_deg)
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc)[:480]) from exc


def _frequency_scaling(policy, archive_dir, target_center_ghz, parameters, locked, limit_db=-10.0, grid_mm=0.1,
                       origins=None, allow_truncated=False):
    from . import frequency_scaling
    _arch, ts_path, ts = _archive_touchstone(archive_dir)
    try:
        out = frequency_scaling.propose_frequency_scaling(ts, parameters, target_center_ghz=target_center_ghz,
                                                          locked=locked, limit_db=limit_db, grid_mm=grid_mm,
                                                          origins=origins, allow_truncated=allow_truncated)
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc)[:480]) from exc
    out["touchstone_path"] = str(ts_path)
    return out


def _stage_error(exc):
    from .staged_build import StageLocked
    return _fail("STAGE_LOCKED" if isinstance(exc, StageLocked) else "INVALID_INPUT", str(exc)[:480])


def _stage_call(fn, *args, **kwargs):
    from .planar_candidate import PreflightError
    try:
        return fn(*args, **kwargs)
    except PreflightError as exc:
        raise _fail("PREFLIGHT_FAILED", str(exc)[:480], exc.rule) from exc
    except (jobs.RequestConflict, jobs.BudgetExceeded):
        raise
    except ValueError as exc:
        raise _stage_error(exc) from exc


def _stage_plan_create(policy, plan_id, solve_budget, stages, title=None):
    from . import staged_build
    return _stage_call(staged_build.create_plan, plan_id,
                       {"title": title or plan_id, "solve_budget": solve_budget, "stages": stages})


def _stage_status(policy, plan_id):
    from . import staged_build
    return _stage_call(staged_build.status, plan_id)


def _stage_submit(policy, plan_id, stage_id, request_id, geometry=None, candidate=None, rules=None,
                  structural_change=None, change_rationale=None, derived_from=None):
    from . import staged_build
    if (geometry is None) == (candidate is None) or (candidate is None) != (rules is None):
        raise _fail("INVALID_INPUT", "Pass either a native device geometry, or a planar candidate together with its rules")
    if geometry is not None:
        _validate_geometry(policy, geometry)
        kind, payload = _geometry_family(geometry), {"ir": geometry, "max_repairs": 0}
        if kind == "branchline":
            raise _fail("INVALID_INPUT", "Staged solves support the native divider, ring and transformer builders", "geometry")
    else:
        kind, payload = "planar_candidate", {"candidate": candidate, "rules": rules, "case_id": stage_id}
    out = _stage_call(
        staged_build.submit_stage,
        plan_id,
        stage_id,
        kind,
        payload,
        request_id,
        queue_budget=(policy.queue_scope, policy.solve_budget),
        structural_change=structural_change,
        change_rationale=change_rationale,
        derived_from=derived_from,
    )
    job = jobs.get_job(out["job_id"], tool_scope=policy.queue_scope)
    return {"id": job["id"], "state": job["state"], "stage": stage_id, "stale_downstream": out["stale_downstream"],
            "version": out.get("version"),
            "next_action": f"rf_job_status until completed, then rf_stage_settle for {stage_id}"}


def _stage_settle(policy, plan_id, stage_id):
    from . import staged_build
    return _stage_call(staged_build.settle_stage, plan_id, stage_id)


def _stage_register_external(policy, plan_id, stage_id, model, touchstone, convergence_file,
                             structural_change=None, change_rationale=None, derived_from=None):
    from . import staged_build
    return _stage_call(
        staged_build.register_external,
        plan_id,
        stage_id,
        model,
        touchstone,
        convergence_file,
        structural_change=structural_change,
        change_rationale=change_rationale,
        derived_from=derived_from,
    )


def _stage_gate_template(policy, template, band_ghz, *, center_ghz=None, length_mm=None, er=None,
                         target_ohm=50.0, return_loss_db=None, insertion_loss_db=None,
                         isolation_db=15.0, imbalance_db=0.3, phase_deg=5.0, excess_loss_db=0.5,
                         z0_tolerance_pct=5.0, ports=None, mutual_coupling_db=15.0,
                         active_reflection_db=10.0):
    from . import staged_build
    if not isinstance(band_ghz, list) or len(band_ghz) != 2 or float(band_ghz[0]) >= float(band_ghz[1]):
        raise _fail("INVALID_INPUT", "band_ghz must be [low_ghz, high_ghz] with low < high", "band_ghz")
    band = [float(band_ghz[0]), float(band_ghz[1])]
    if template == "line":
        if center_ghz is None or length_mm is None or er is None:
            raise _fail("INVALID_INPUT", "template='line' requires center_ghz, length_mm, and er", "template")
        gate = staged_build.line_gate(
            band, float(center_ghz), float(length_mm), float(er),
            target_ohm=float(target_ohm),
            return_loss_db=float(20.0 if return_loss_db is None else return_loss_db),
            z0_tolerance_pct=float(z0_tolerance_pct),
        )
        notes = "Required for 'line' stages; passes guided_wavelength_mm and z0_ohm_median to downstream handoff."
    elif template == "through":
        gate = staged_build.through_gate(
            band,
            return_loss_db=float(15.0 if return_loss_db is None else return_loss_db),
            insertion_loss_db=float(0.8 if insertion_loss_db is None else insertion_loss_db),
        )
        notes = "Recommended for 'sma_launch' and 'transition' stages."
    elif template == "divider":
        gate = staged_build.divider_gate(
            band,
            return_loss_db=float(15.0 if return_loss_db is None else return_loss_db),
            isolation_db=float(isolation_db),
            imbalance_db=float(imbalance_db),
            phase_deg=float(phase_deg),
            excess_loss_db=float(excess_loss_db),
        )
        notes = "Default gate for three-port equal in-phase divider 'unit'/'device' stages (P1 in, P2/P3 out)."
    elif template == "antenna_unit":
        gate = staged_build.antenna_unit_gate(
            band,
            return_loss_db=float(10.0 if return_loss_db is None else return_loss_db),
        )
        notes = "Default gate for single-port 'antenna_unit' or 'antenna_unit_mod' stages."
    elif template == "antenna_array":
        arr_ports = list(ports) if ports is not None else [1, 2]
        if len(arr_ports) < 2 or len(set(arr_ports)) != len(arr_ports):
            raise _fail("INVALID_INPUT", "template='antenna_array' requires at least 2 distinct port indices in ports", "ports")
        gate = staged_build.antenna_array_gate(
            band,
            [int(p) for p in arr_ports],
            return_loss_db=float(10.0 if return_loss_db is None else return_loss_db),
            mutual_coupling_db=float(mutual_coupling_db),
            active_reflection_db=float(active_reflection_db),
        )
        notes = "Default multi-port gate for 'antenna_array' stages (reflection_db + mutual_coupling_db + active_reflection_db)."
    else:
        raise _fail("INVALID_INPUT", f"Unsupported gate template: {template}", "template")
    return {"template": template, "gate": gate, "notes": notes}


def _stage_handoff(policy, plan_id, stage_id):
    from . import staged_build
    return _stage_call(staged_build.handoff, plan_id, stage_id)


def _stage_workflow_audit(policy, plan_id, require_structural_log=True):
    from . import staged_build
    return _stage_call(staged_build.audit_workflow, plan_id, require_structural_log=bool(require_structural_log))


_TERMINAL_JOB_STATES = ("completed", "failed", "timed_out", "interrupted", "canceled", "rejected")


def _job_status(policy, job_id, wait_seconds=0):
    scope = policy.queue_scope if policy.readable_runs is not None else None
    job = jobs.get_job(job_id, tool_scope=scope)
    if job is None:
        raise _fail("JOB_NOT_FOUND", "Unknown job ID in this tool scope", "job_id")
    wait_s = max(0, min(45, int(wait_seconds or 0)))
    deadline = time.monotonic() + wait_s
    while wait_s > 0 and job.get("state") not in _TERMINAL_JOB_STATES:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(2.0, rem))
        updated = jobs.get_job(job_id, tool_scope=scope)
        if updated is None:
            break
        job = updated
    try:
        return _job_output(job)
    except ValueError as exc:
        raise _fail("EVIDENCE_REJECTED", str(exc)[:240], "job_id") from exc


_BUILD_ROOTS = ("queue", "solver", "archive", "case_catalog")

def _list_runs(policy, device="branchline"):
    if device == "branchline":
        return web_data.bootstrap(policy.readable_runs)
    root = builder.ARCHIVE / device
    ids = sorted(p.parent.name for p in root.glob("*/evidence.json") if builder.SAFE_NAME.fullmatch(p.parent.name)
                 and not p.is_symlink() and not p.parent.is_symlink()
                 and (policy.readable_runs is None or f"{device}:{p.parent.name}" in policy.readable_runs))
    return {"device": device, "runs": [{"id": i} for i in ids]}

def _knowledge_query(policy, query, layer=None, topic=None, kind=None, limit=3):
    from .knowledge import query_cards
    if policy.readable_runs is not None:
        raise _fail('CASE_SCOPE_DENIED', 'The shared case catalog is unavailable in run-restricted sessions')
    return query_cards(query, layer=layer, status="published", topic=topic, kind=kind, limit=limit)


def _case_find(policy, query, topic=None):
    from .case_library import find
    if policy.readable_runs is not None:
        raise _fail('CASE_SCOPE_DENIED', 'The shared case catalog is unavailable in run-restricted sessions')
    return find(query, topic=topic) if topic is not None else find(query)


def _case_get(policy, case_id, *, include_methods=False, replay_intervention=False, audit_native_sweep=False,
              audit_loaded_power=False, audit_reflection_paths=False):
    from .case_library import get
    if policy.readable_runs is not None:
        raise _fail('CASE_SCOPE_DENIED', 'The shared case catalog is unavailable in run-restricted sessions')
    try:
        result = get(case_id, include_methods=include_methods)
        if replay_intervention:
            from .passive_intervention import replay
            result["intervention_replay"] = replay(result["case"])
        if audit_native_sweep:
            from .sweep_matrix_library import METHOD_ID, replay
            result['native_sweep_audit']=replay(result['case'],get(METHOD_ID,include_methods=True)['case'])
        if audit_loaded_power:
            from .loaded_port_delivery import replay
            result["loaded_port_power"] = replay(result["case"])
        if audit_reflection_paths:
            from .termination_contrast import METHOD_ID, replay
            result["reflection_paths"] = replay(result["case"], get(METHOD_ID, include_methods=True)["case"])
        return result
    except (ValueError, OSError) as exc:
        raise _fail('CASE_EVIDENCE_REJECTED', str(exc)[:240], 'case_id') from exc


def _tandem_coupon_plan(policy, case_id, model, fold_pitch_mm=5.4, check_board_launches=False):
    from hub.rag.corpus import path_for
    from .dual_hybrid_tandem import layout_from_ads
    card = _case_get(policy, case_id, include_methods=True)["case"]
    records = [r for r in card["details"].get("circuit_models", []) if r["name"] == model]
    if len(records) != 1 or records[0].get("port_roles") != ["Input","Isolated","Through","Coupled"] or records[0].get("reference_ohm") != 50:
        raise _fail("COUPLER_MODEL_MISSING", "Expected one registered four-port with the declared port order", "model")
    record = records[0]
    try:
        layout = layout_from_ads(path_for(record["netlist"]).read_text("utf-8"), fold_pitch_mm)
    except ValueError as exc:
        raise _fail("TANDEM_LAYOUT_INVALID", str(exc), "fold_pitch_mm") from exc
    result=dict(case_id=case_id, model=model, layout=layout, evidence=[record[k] for k in ("netlist","dataset","s4p")])
    if check_board_launches:
        from .tandem_coupon_evidence import printed_link_plan
        result["board_launches"]=printed_link_plan(layout)
    return result


def _dual_hybrid_feedback(policy, case_id, attenuation_db=None, phase_deg=None, paired=False, prioritize_transfer=False, audit_sweep=False, diagnose_load_power=False, power_code=None, power_mhz=None, table_variant=None, same_phase_power=None):
    from .dual_hybrid import from_case
    from . import dual_hybrid_devices
    card = _case_get(policy, case_id, include_methods=True)["case"]
    try:
        details = card["details"]
        if "state_block_power" in details:
            if any(x is not None for x in (table_variant, attenuation_db, phase_deg, same_phase_power)) or any((paired, prioritize_transfer, audit_sweep)):
                raise ValueError("Use a registered power_code and/or power_mhz for the state power ledger")
            from .state_block_power import replay
            return replay(card, power_code, power_mhz)
        if "dual_spdt" in details:
            if any(x is not None for x in (table_variant, attenuation_db, phase_deg, power_code, power_mhz, same_phase_power)) or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("Use the registered switch states, fixed commands and common phase reference")
            from .dual_spdt_feedback import replay
            return replay(card)
        if "external_attenuator" in details:
            if any(x is not None for x in (table_variant, attenuation_db, phase_deg, power_code, power_mhz)) or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("Use the registered QPC states and the optional same_phase_power target interval")
            from .external_attenuator_feedback import replay
            try:
                return replay(card, same_phase_power)
            except AssertionError as exc:
                raise ValueError("QPC state, inherited phase commands or native ADS data differ") from exc
        if "dual_rail_codebooks" in details:
            if any(x is not None for x in (attenuation_db, phase_deg, power_code, power_mhz)) or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("Use table_variant to select a registered fixed two-rail ADS table")
            from .dual_rail_codebooks import replay
            try:
                result = replay(card, table_variant)
                if same_phase_power is not None:
                    from .same_phase_power import replay_registered
                    result["observed"]["same_phase_power"] = replay_registered(result["observed"]["table"], same_phase_power)
                return result
            except AssertionError as exc:
                raise ValueError("Fixed rail voltages, native ADS samples or shared phase results differ") from exc
        if table_variant is not None or same_phase_power is not None:
            raise ValueError("Table selection and same-phase comparisons require a registered fixed ADS table")
        if "paired_tandem_power" in details or ("tandem_power_ledger" in details and paired and diagnose_load_power):
            from .paired_tandem_power import METHOD, PARENT, replay
            if attenuation_db is not None or phase_deg is not None or prioritize_transfer or audit_sweep:
                raise ValueError("Use the registered paired power ledger and matched ports")
            method = card if "paired_tandem_power" in details else _case_get(policy, METHOD, include_methods=True)["case"]
            parent = card if card["id"] == PARENT else _case_get(policy, PARENT, include_methods=True)["case"]
            try:
                return replay(method, parent, power_code, power_mhz)
            except AssertionError as exc:
                raise ValueError("Native ADS paired power replay differs from the fixed commands") from exc
        if power_code is not None or power_mhz is not None:
            raise ValueError("Power point selection requires the constant-B retimed paired power ledger")
        if "termination_loss_ablation" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep)):
                raise ValueError("Use the registered two-by-two termination loss control")
            from .phase_power_locus import CASE_ID
            from .termination_loss_ablation import replay
            parent = _case_get(policy, CASE_ID, include_methods=True)["case"]
            try:
                return replay(card,parent)
            except AssertionError as exc:
                raise ValueError("The termination loss counterfactual differs from its native control") from exc
        if "p1_circular_gap_comparison" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, diagnose_load_power)):
                raise ValueError("Use the registered capacitor candidates and power thresholds")
            from .phase_power_locus import CASE_ID
            from .p1_circular_comparison import replay
            parent = _case_get(policy, CASE_ID, include_methods=True)["case"]
            try:
                return replay(card,parent)
            except AssertionError as exc:
                raise ValueError("Capacitor comparison no longer matches the registered inputs") from exc
        if "phase_power_locus" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, diagnose_load_power)):
                raise ValueError("The finite locus replays the registered board, frequency and voltage lattice")
            from .phase_power_locus import replay
            try:
                return replay(card, audit_gaps=audit_sweep)
            except AssertionError as exc:
                raise ValueError("Native ADS samples or recorded sector census no longer agree") from exc
        if "ads_fixed_board_replay" in details or "ads_b_shunt_screen" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The fixed ADS table uses the registered commands, tiers and sweep")
            if "ads_b_shunt_screen" in details:
                from .ads_b_shunt_replay import replay
            else:
                from .ads_board_replay import replay
            try:
                return replay(card)
            except AssertionError as exc:
                raise ValueError("Native ADS replay differs from the frozen record") from exc
        if "loaded_sheet_reaction" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("Use the registered two drives and matched native boards for the sheet reaction check")
            from .sheet_reaction_case import replay
            return replay(card)
        if "fixed_command_field_change" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("Use the registered historical commands and excitation for the interstage field comparison")
            from .fixed_command_field_change import replay
            return replay(card)
        if 'paired_basis' in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The paired matrix comparison uses the recorded native bias and frequencies")
            from .paired_basis_evidence import replay
            return replay(card)
        if 'sweep_support' in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("This native sweep audit uses its original frequency samples and bias")
            from .sweep_support_evidence import replay
            return replay(card)
        if 'third_power_command' in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The registered third power command uses its fixed bias and frequency table")
            from .third_power_command import replay
            return replay(card)
        if "compact_power_diagnosis" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The voltage and length experiments use fixed registered controls")
            from .compact_power_diagnosis import replay
            return replay(card)
        if "compact_codebook" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The compact-board revision evaluates two fixed voltage tables over the registered band")
            from .compact_codebook_feedback import replay
            return replay(card)
        if "compact_crossing" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The crossing comparison uses the archived board, package and fixed table")
            from .compact_crossing_feedback import replay
            return replay(card)
        if "fixed_command_provenance" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The native coverage check uses the archived operating conditions")
            from .fixed_command_provenance import replay
            return replay(card)
        if "crossed_code0_loads" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The crossed load controls use the recorded code, loads and band")
            from .crossed_load_feedback import replay
            return replay(card)
        if "sheet_fixture_comparison" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The component reference-plane comparison uses frozen native controls")
            from .sheet_fixture_feedback import replay
            return replay(card)
        if "passive_load_screen" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The component comparison uses its registered loads and commands")
            from .passive_load_review import replay
            return replay(card)
        if "fixed_step_repair" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The quantized command audit replays a frozen table and frequency grid")
            from .fixed_step_feedback import replay
            return replay(card)
        if "switch_phase_review" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,diagnose_load_power)):
                raise ValueError("The switch-phase audit uses two registered physical commands")
            from .switch_phase_review import review,verify_midpoint
            spec=details["switch_phase_review"]
            if audit_sweep:
                return verify_midpoint(card,*[_case_get(policy,key)["case"] for key in spec["midpoint_cases"]])
            return review(card,_case_get(policy,spec["historical_case"])["case"],
                          _case_get(policy,spec["schedule_case"],include_methods=True)["case"])
        if "paired_bias_schedule" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The fixed-table replay uses the two registered voltage controls")
            from .bias_schedule_review import replay
            return replay(card)
        if "bias_slope_screen" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("This screen uses the registered fixed voltage tables and reciprocal baseline fields")
            from .bias_slope_review import replay
            return replay(card,_case_get(policy,details["bias_slope_screen"]["parent"])["case"])
        if "resistor_terminal_voltage" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The resistor-voltage replay uses the registered intact-board drive")
            from .resistor_terminal_voltage import replay
            parent=_case_get(policy,details["resistor_terminal_voltage"]["field_parent"])["case"]
            board=_case_get(policy,parent["details"]["load_site_flux"]["parent_case"])["case"]
            return replay(card,parent,board)
        if "load_site_flux" in details:
            if attenuation_db is not None or phase_deg is not None or any((prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The load-site field replay uses the registered high-command excitation")
            from .tandem_load_flux_evidence import replay
            return replay(card,_case_get(policy,details["load_site_flux"]["parent_case"])["case"], individual=paired)
        if "b_bias_field_control" in details:
            if prioritize_transfer and not any((paired,audit_sweep,diagnose_load_power)) and attenuation_db is None and phase_deg is None:
                from .b_bias_replay import prospective
                return prospective(card)
            if attenuation_db is not None or phase_deg is not None or any((prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The B-voltage field experiment replays its fixed 50-ohm controls")
            from .b_bias_replay import replay
            return replay(card, individual=paired)
        if "bias_discrimination" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The B-bias control uses its registered high-tier command")
            from .b_bias_diagnosis import propose
            return propose(card, _case_get(policy,details["bias_discrimination"]["reference_case"])["case"])
        if "ordered_mesh_phase" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The three ordered claims replay their registered bias path")
            from .ordered_phase_diagnosis import replay
            return replay(card)
        if diagnose_load_power and ("paired_phase_mesh" in details or "heldout_phase_transfer" in details):
            if any((paired, prioritize_transfer, audit_sweep)) or attenuation_db is not None or phase_deg is not None:
                raise ValueError("The port contrast uses the two registered fixed commands and matched ports")
            from .paired_command_power import port_feedback
            return port_feedback(card)
        if "heldout_phase_transfer" in details:
            spec = details["heldout_phase_transfer"]
            if paired and attenuation_db is None and phase_deg is None and not any((prioritize_transfer,audit_sweep,diagnose_load_power)):
                if spec["tier"]!=1 or spec["codes"]!=[63,64]:
                    raise ValueError("Joint power span is defined on the two registered original midpoint tiers")
                from .midpoint_power_span import replay
                return replay(_case_get(policy,"dual35-phase-transfer-t0-c063")["case"],card)
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("Held-out transfer uses the preregistered commands and both measured grids")
            from .phase_transfer import replay_holdout
            result = replay_holdout(card)
            from .phase_repeatability import check_limits
            measured = result["observed"]
            measured["step_limit_by_frequency"] = [
                {"mhz":mhz, "verdict":check_limits(a,b,7.)} for mhz,a,b in zip(measured["mhz"],
                 measured["empirical_lower_deg"], measured["empirical_upper_deg"], strict=True)]
            return result
        if "adaptive_disk_review" in details:
            if any((paired,prioritize_transfer,diagnose_load_power)) or attenuation_db is not None or phase_deg is not None:
                raise ValueError("The adaptive-history audit uses its registered frequencies and three-pass window")
            from .phase_repeatability import replay
            return replay(card, lambda key: _case_get(policy,key)["case"], fine=audit_sweep)
        if "adaptive_donor_repeat" in details:
            if any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)) or attenuation_db is not None or phase_deg is not None:
                raise ValueError("The fine donor repeats a single fixed command")
            from .mesh_donor_repeat import replay
            return replay(card)
        if "same_bias_mesh_transfer" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The two mesh comparisons use the same registered bias")
            from .same_bias_mesh_transfer import replay
            return replay(card)
        if "mesh_import_control" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep, diagnose_load_power)):
                raise ValueError("The stored mesh import uses its original source and receiver")
            from .volume_mesh_identity import replay_import
            return replay_import(card)
        if card.get("layer") == "L2" and not any(k in details for k in ("coupled_comparison","b_section_screen")):
            raise ValueError("This method has no registered ADS coupled-hybrid replay")
        if "paired_phase_mesh" in details:
            if attenuation_db is not None or phase_deg is not None or diagnose_load_power or sum((paired,prioritize_transfer,audit_sweep)) > 1:
                raise ValueError("The paired-mesh measurement replays its original fixed commands")
            from .paired_phase_evidence import replay
            baseline = replay(card)
            if paired:
                from .paired_command_power import replay as command_power
                return command_power(card,baseline)
            if audit_sweep:
                if baseline["observed"].get("resolution") != "one_mesh_only":
                    raise ValueError("Register ordered phase claims against the coarse endpoint pair")
                from .ordered_phase_diagnosis import register
                return register(card, baseline)
            if prioritize_transfer:
                from .phase_transfer import register
                return register(card, baseline)
            return baseline
        if "tandem_high_probe" in details:
            if prioritize_transfer and attenuation_db is None and phase_deg is None and not any((paired, audit_sweep, diagnose_load_power)):
                from .two_port_matching import replay
                return replay(card)
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, audit_sweep)):
                raise ValueError("The intact high-tier probe uses one preregistered command")
            if diagnose_load_power:
                from .tandem_power_distribution import replay
                return replay(card)
            from .tandem_high_result import replay
            return replay(card)
        if "common_input_matching" in details and audit_sweep and attenuation_db is None and phase_deg is None and not any((paired, prioritize_transfer, diagnose_load_power)):
            from .tandem_match_replay import audit
            return audit(card)
        if "tandem_branch_split" in details:
            if paired and audit_sweep and attenuation_db is None and phase_deg is None and not any((prioritize_transfer, diagnose_load_power)):
                from .ordered_phase_diagnosis import historical
                return historical(card)
            if prioritize_transfer and attenuation_db is None and phase_deg is None and not any((paired, audit_sweep, diagnose_load_power)):
                from .phase_metrology import propose
                return propose(card)
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,diagnose_load_power)):
                raise ValueError("The ordered split uses its three solved commands")
            if audit_sweep:
                from .tandem_branch_resolution import replay
            else:
                from .tandem_branch_result import replay
            return replay(card)
        if "tandem_terminal_audit" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,diagnose_load_power)) or (audit_sweep and prioritize_transfer):
                raise ValueError("The terminal audit uses its two registered control codes and reciprocal drives")
            if prioritize_transfer:
                from .phase_model_gate import propose
                return propose(card)
            if audit_sweep:
                from .rlc_overlap_screen import replay
                return replay(card)
            from .tandem_terminal_audit import replay
            return replay(card)
        if "loaded_tandem_step" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired, prioritize_transfer, diagnose_load_power)):
                raise ValueError("The loaded tandem probe uses its two registered voltage commands")
            if audit_sweep:
                from .tandem_step_fields import replay
            else:
                from .tandem_loaded_step import replay
            return replay(card)
        if "coupled_comparison" in details:
            if "tandem_board_six" in details and paired and audit_sweep and attenuation_db is None and phase_deg is None and not any((prioritize_transfer, diagnose_load_power)):
                from .phase_codebook_sampling import propose
                return propose(card)
            if "tandem_power_ledger" in details and prioritize_transfer and attenuation_db is None and phase_deg is None and not any((paired, audit_sweep, diagnose_load_power)):
                from .tandem_power_probe import propose
                return propose(card)
            if "tandem_power_ledger" in details and diagnose_load_power and attenuation_db is None and phase_deg is None and not any((paired,prioritize_transfer,audit_sweep)):
                from .tandem_power_ledger import power_record
                return power_record(card)
            if "tandem_board_six" in details and audit_sweep and attenuation_db is None and phase_deg is None and not any((paired,prioritize_transfer,diagnose_load_power)):
                from .tandem_board_evidence import diagnose, replay
                measured = replay(card)
                return {**diagnose(card), "observed": measured["observed"], "evidence": measured["evidence"]}
            if "tandem_coupon" in details and audit_sweep and attenuation_db is None and phase_deg is None and not any((paired,prioritize_transfer,diagnose_load_power)):
                from .tandem_coupon_evidence import propose_retiming
                return propose_retiming(card)
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The compared ADS candidates have fixed power commands")
            if "tandem_coupon" in details:
                from .tandem_coupon_evidence import replay
                return replay(card)
            if "tandem_board_six" in details:
                from .tandem_board_evidence import replay
                return replay(card)
            from .dual_hybrid_coupled_screen import replay
            return replay(card)
        if "b_section_screen" in details or "b_section_result" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The B topology comparison uses fixed command pairs on a matched outline")
            from .dual_hybrid_b_sections import propose, assess
            return propose(card) if "b_section_screen" in details else assess(card)
        if "power_input_bank" in details:
            if attenuation_db is not None or phase_deg is not None or any((paired,prioritize_transfer,audit_sweep,diagnose_load_power)):
                raise ValueError("The power-bound method replays the registered finite command banks")
            from .dual_hybrid_power_limits import replay_device_screen
            return replay_device_screen(card)
        if any(k in details for k in ("phase_priority_l1","phase_first_endpoints","phase_gap_search","gap_endpoint_plan","physical_topology","step_resize","step_probe_plan","edge_step_repeat","seven_topology_screen","seven_topology_probe","adjacent_field_exports","field_l1_screen","field_l1_trial")) and (
                attenuation_db is not None or phase_deg is not None or paired or prioritize_transfer or audit_sweep or diagnose_load_power):
            raise ValueError("The phase-first case uses its registered frequency band and fixed power commands")
        if "phase_priority_l1" in details:
            from .dual_hybrid_phase_priority import propose
            return propose(card)
        if "phase_gap_search" in details:
            from .dual_hybrid_phase_power_search import propose
            return propose(card)
        if "gap_endpoint_plan" in details:
            from .dual_hybrid_coupler_topology import topology_plan
            return topology_plan(card)
        if "physical_topology" in details:
            from .dual_hybrid_topology_result import assess
            return assess(card,_case_get(policy,details["reference_case"])["case"])
        if "step_resize" in details:
            from .dual_hybrid_step_probe import propose
            return propose(card)
        if "step_probe_plan" in details:
            from .dual_hybrid_step_probe import assess
            return assess(card,_case_get(policy,details["reference_case"])["case"])
        if "edge_step_repeat" in details:
            from .dual_hybrid_step_probe import reassess_edge
            return reassess_edge(card)
        if "seven_topology_screen" in details:
            from .dual_hybrid_topology_steps import propose
            return propose(card)
        if "seven_topology_probe" in details:
            from .dual_hybrid_topology_steps import replay
            return replay(card)
        if "adjacent_field_exports" in details:
            from .dual_hybrid_adjacent_fields import replay, compare_fields
            result = replay(card, _case_get(policy, details["reference_case"])["case"])
            if "comparand_field_case" in details:
                reference = _case_get(policy, details["comparand_field_case"])["case"]
                original = replay(reference, _case_get(policy, reference["details"]["reference_case"])["case"])
                result["field_contrast"] = compare_fields(original, result)
            return result
        if "field_l1_screen" in details:
            from .dual_hybrid_adjacent_fields import propose_inductance
            field_case = _case_get(policy, details["reference_case"])["case"]
            parent = _case_get(policy, field_case["details"]["reference_case"])["case"]
            return propose_inductance(card, field_case, parent)
        if "field_l1_trial" in details:
            from .dual_hybrid_adjacent_fields import assess_inductance
            return assess_inductance(card, _case_get(policy, details["reference_case"])["case"])
        if "phase_first_endpoints" in details:
            from .dual_hybrid_phase_priority import assess_endpoints
            return assess_endpoints(card, _case_get(policy,details["reference_case"])["case"])
        if diagnose_load_power and (not any(k in details for k in ("loadfeed_minimum","fixed_shunt_minima")) or audit_sweep):
            raise ValueError("Choose a verified two-board minimum audit to diagnose load power")
        if "fixed_shunt_minima" in details:
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Use the released common frequencies to replay the two minima")
            from .dual_hybrid_shunt_valleys import assess
            outcome = assess(card, _case_get(policy, details["reference_case"])["case"], compare_minima=audit_sweep)
            if diagnose_load_power:
                from .dual_hybrid_branch_power import channels
                return channels(card, outcome)
            return outcome
        if "high_floor_study" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("High-state floor replay uses the released points")
            from .dual_hybrid_high_floor import assess
            audit = _case_get(policy, details["reference_case"])["case"]
            parent = _case_get(policy, audit["details"]["reference_case"])["case"]
            hardware = _case_get(policy, parent["details"]["hardware_case"])["case"]
            return assess(card,audit,parent,hardware,_dual_hybrid_feedback(policy,audit["id"]))
        if "single_feed_extrema" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The extra frequencies are fixed by the measured extrema")
            from .dual_hybrid_missing_extrema import assess
            parent = _case_get(policy,details["reference_case"])["case"]
            initial = _dual_hybrid_feedback(policy,parent["id"])
            outcome=assess(card,parent,initial)
            if audit_sweep:
                from .dual_hybrid_high_floor import propose
                return propose(card,parent,_case_get(policy,parent["details"]["hardware_case"])["case"],outcome)
            return outcome
        if "single_feed_trial" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The single-feed comparison uses both released grids")
            from .dual_hybrid_single_feed_result import assess
            outcome = assess(card, _case_get(policy, details["reference_case"])["case"], _case_get(policy, details["hardware_case"])["case"])
            if audit_sweep:
                from .dual_hybrid_missing_extrema import propose
                return propose(card,outcome)
            return outcome
        if "single_feed_ads" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("Single-feed screening uses frozen controls")
            from .dual_hybrid_branch_power import rank_single_feed
            prior = _case_get(policy, details["reference_case"])["case"]
            return rank_single_feed(card, prior, _case_get(policy, prior["details"]["reference_case"])["case"], _case_get(policy, details["load_power_case"])["case"])
        if "fixed_shunt_bias_study" in details:
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The interior voltage probe uses the frozen phase code and controls")
            from .dual_hybrid_bias_floor_result import assess
            return assess(card, _case_get(policy, details["reference_case"])["case"])
        if "fixed_shunt_result" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The fixed part must be compared at all three original commands")
            if audit_sweep:
                from .dual_hybrid_shunt_valleys import propose
                return propose(card)
            from .dual_hybrid_fixed_shunt_result import assess
            return assess(card,_case_get(policy,details["reference_case"])["case"])
        if "fixed_shunt_ads" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("Component screening uses the original fixed biases")
            from .dual_hybrid_fixed_shunt import screen
            return screen(card,_case_get(policy,details["reference_case"])["case"])
        if "resistor_power_study" in details:
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The resistor power study uses the registered states and frequencies")
            from .dual_hybrid_load_power_result import assess
            return assess(card,_case_get(policy,details["reference_case"])["case"])
        if "loadfeed_minimum" in details:
            from .dual_hybrid_minimum import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The minimum-frequency check uses its original independent meshes")
            parent=_case_get(policy,details["reference_case"])["case"]
            verified=assess(card,parent,_case_get(policy,parent["details"]["reference_case"])["case"],power_budget=audit_sweep or diagnose_load_power)
            if diagnose_load_power:
                from .dual_hybrid_load_power import propose
                return propose(card,verified)
            return verified
        if "loadfeed_result" in details:
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The load-feed geometry comparison uses the same frozen commands")
            parent=_case_get(policy,details["reference_case"])["case"]
            if audit_sweep:
                from .dual_hybrid_minimum import propose
                return propose(card,parent)
            from .dual_hybrid_loadfeed_result import assess
            return assess(card,parent)
        if "branch_field_plan" in details:
            from .dual_hybrid_loadfeed import analyze
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The branch voltage experiment uses the registered reference planes and excitations")
            return analyze(card,_case_get(policy,details["geometry_case"])["case"],_case_get(policy,details["hardware_case"])["case"])
        if "outer_width_result" in details:
            from .dual_hybrid_outer_result import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The single-arm geometry result uses fixed voltages and reference planes")
            return assess(card, _case_get(policy, details["reference_case"])["case"])
        if "outer_width_ads" in details:
            from .dual_hybrid_outer import propose
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("Single-arm screening uses the frozen power commands")
            return propose(card)
        if "order_cross" in details:
            from .dual_hybrid_order_crossing import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The recovered crossing uses its fixed independent meshes")
            return assess(card, _case_get(policy, details["reference_case"])["case"])
        if "order_hardware" in details:
            from .dual_hybrid_order_hardware import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The physical inductance comparison uses three fixed levels")
            return assess(card, _case_get(policy, details["reference_case"])["case"])
        if "order_discrete" in details:
            from .dual_hybrid_order_direct import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The independent order comparison uses the released fixed voltages")
            return assess(card)
        if "corrected_middle_row" in details and audit_sweep:
            from .dual_hybrid_order_audit import propose
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The power-order audit uses the frozen three-level comparison")
            original = _case_get(policy, details["reference_case"])["case"]
            low = _case_get(policy, original["details"]["reference_case"])["case"]
            high = _case_get(policy, low["details"]["paired_high_case"])["case"]
            return propose(card, original, low, high)
        if "width_discrete" in details:
            from .dual_hybrid_width_discrete import assess
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The independent width study uses its fixed native frequency grid")
            return assess(card, _case_get(policy, details["width_case"])["case"],
                          _case_get(policy, details["reference_case"])["case"])
        if "b_transverse_screen" in details or "b_transverse_result" in details:
            from . import dual_hybrid_transverse
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("This transverse-width trial uses fixed biases and paired board controls")
            if audit_sweep:
                if "b_transverse_result" not in details:
                    raise ValueError("A sweep audit requires the solved pair of transverse linewidths")
                from .dual_hybrid_width_discrete import audit_limiting_points
                return audit_limiting_points(card)
            return dual_hybrid_transverse.screen(card) if "b_transverse_screen" in details else dual_hybrid_transverse.assess(card)
        if "frequency_mesh" in details:
            from .dual_hybrid_point_audit import assess_independent
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer or audit_sweep:
                raise ValueError("The independent adaptive study uses the registered high-state grid")
            return assess_independent(card, _case_get(policy, details["reference_case"])["case"])
        if "point_audit" in details and not audit_sweep:
            from .dual_hybrid_point_audit import assess
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The discrete sweep audit has fixed voltage and reference planes")
            return assess(card)
        if audit_sweep:
            from .dual_hybrid_point_audit import propose
            if "spacing_opposite" not in details or any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Sweep audit requires the completed opposite-spacing control")
            return propose(card,_case_get(policy, details["reference_case"])["case"])
        if "phase_inductance_grid" in details or "phase_inductance_pair" in details:
            from .dual_hybrid_phase_inductance import propose, pair_low
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The phase-inductance grid uses the registered high-state trajectory")
            return pair_low(card) if "phase_inductance_pair" in details else propose(card)
        if any(k in details for k in ("absorber_inductance_screen","absorber_inductance_trials","absorber_inductance_repeat")):
            from . import dual_hybrid_absorber_l as absorber
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The absorber inductance protocol uses two fixed diode biases")
            if "absorber_inductance_screen" in details:
                return absorber.propose(card)
            if "absorber_inductance_repeat" in details:
                return absorber.repeat(card)
            return absorber.assess(card)
        if "input_match_repeat" in details:
            from .dual_hybrid_input_match import repeat_result
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The mesh repeat uses the original equal-weight objective")
            return repeat_result(card,_case_get(policy,details["input_match_repeat"]["parent_case"])["case"])
        if "input_match_grid" in details or "input_match_trials" in details:
            from . import dual_hybrid_input_match as matching
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Input matching uses the frozen high and low controls")
            if "input_match_grid" in details:
                return matching.propose(card)
            return matching.assess(card,_case_get(policy,details["input_match_trials"]["parent_case"])["case"])
        if "spacing_opposite" in details:
            from .dual_hybrid_interstage import opposite
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Opposite spacing uses the preregistered control points")
            return opposite(card, _case_get(policy, details["reference_case"])["case"])
        if "bridge_spacing_study" in details:
            from .dual_hybrid_interstage import feedback, resolution
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Bridge spacing uses the two preregistered voltage controls")
            return resolution(card) if "spacing_resolution" in details else feedback(card)
        if "stage_absorber_study" in details:
            from .dual_hybrid_stage_power import feedback
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Stage absorber readouts use the registered high-state control")
            return feedback(card, _case_get(policy, details["control_case"])["case"])
        if "stage_loaded_study" in details:
            from .dual_hybrid_linewidth import stage_loaded_feedback
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Loaded stage trials use the two registered fixed biases")
            return stage_loaded_feedback(card)
        if "stage_width_study" in details:
            from .dual_hybrid_linewidth import stage_width_feedback
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Stage linewidth tests use fixed matched load ports")
            return stage_width_feedback(card)
        if "vertical_linewidth" in details:
            from .dual_hybrid_linewidth import from_case as linewidth_feedback
            if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The matched-fixture comparison uses the registered native ports")
            return linewidth_feedback(card)
        if "adaptive_pairs" in details:
            from .dual_hybrid_resolution import from_case as adaptive_feedback
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("Adaptive comparison uses the preregistered target from the released proposal")
            return adaptive_feedback(card, _case_get(policy,details["adaptive_pairs"]["control_case"])["case"])
        if "power_readout_cases" in details:
            from .dual_hybrid_power import from_case as power_budget
            if any(x is not None for x in (attenuation_db,phase_deg)) or paired or prioritize_transfer:
                raise ValueError("The absorber-power protocol measures fixed states and accepts only a case ID")
            return power_budget(card, [_case_get(policy,c)["case"] for c in details["power_readout_cases"]])
        if "bias_scan" in details:
            if details["bias_scan"].get("protocol") == "device_phase_arc":
                from .dual_hybrid_phase_arc import propose
                if any(x is not None for x in (attenuation_db, phase_deg)) or paired or prioritize_transfer:
                    raise ValueError("The ordered phase experiment uses the registered fixed absorber bias")
                family = details["bias_scan"]
                controls = [_case_get(policy, family[k])["case"] for k in ("control_case", "additional_controls_case")]
                return propose(card, controls)
            if attenuation_db is None or paired or prioritize_transfer:
                raise ValueError("This single-bias protocol requires an attenuation target and optionally a reference phase.")
            from .dual_hybrid_bias import from_case as bias_feedback
            controls = _case_get(policy, details["bias_scan"]["control_case"])["case"]
            if details["bias_scan"].get("protocol")=="phase_bias_band":
                from .dual_hybrid_bias_band import from_case as band_feedback
                additional = _case_get(policy, details["bias_scan"]["additional_controls_case"])["case"]
                return band_feedback(card, [controls,additional], attenuation_db, phase_deg)
            return bias_feedback(card, controls, attenuation_db, phase_deg)
        if dual_hybrid_devices.supports(card):
            if paired or prioritize_transfer:
                raise ValueError("Synthesis requires a calibrated load model. This case contains fixed device states.")
            parents = [_case_get(policy, name)["case"] for name in details.get("comparison_parents", [])]
            return dual_hybrid_devices.from_case(card, parents, attenuation_db, phase_deg)
        return from_case(card, attenuation_db, phase_deg, paired, prioritize_transfer)
    except (KeyError, ValueError, OSError) as exc:
        raise _fail("CASE_EVIDENCE_REJECTED", str(exc)[:240], "case_id") from exc


def _dual_hybrid_coverage(policy, case_id, intermediate_power=None, band_mhz=None, phase_goal_deg=None, preferred_power=None, phase_step_deg=None, power_resolution=False, calibrate_switch_phase=False, audit_high_power=False, audit_phase_gaps=False, audit_command_changes=False, coverage_only=False):
    from .dual_hybrid_coverage import from_case
    case = _case_get(policy, case_id)["case"]
    try:
        if coverage_only:
            if (phase_goal_deg is None or any((audit_phase_gaps, audit_command_changes, audit_high_power,
                                               power_resolution, calibrate_switch_phase))
                    or any(v is not None for v in (intermediate_power, preferred_power, band_mhz))
                    or not any(k in case["details"] for k in ("heldout_phase_transfer","paired_phase_mesh"))):
                raise ValueError("Coverage-only replay takes a fixed command case, a phase goal and an optional step reference")
            from .fixed_table_phase_span import replay_case
            return replay_case(case,phase_goal_deg,8. if phase_step_deg is None else phase_step_deg)
        if audit_command_changes:
            if (phase_step_deg is None or preferred_power is None or preferred_power[0]>=preferred_power[1]
                    or any((audit_phase_gaps,calibrate_switch_phase,power_resolution,audit_high_power))
                    or any(v is not None for v in (intermediate_power,phase_goal_deg,band_mhz))):
                raise ValueError("Specify the step ceiling and separate low/high power endpoints for the fixed-code edit bound")
            from .fixed_command_conflicts import replay
            details=case["details"]
            parent=_case_get(policy,details["reference_case"])["case"] if "winding_plan" in details else None
            return replay(case,phase_step_deg,preferred_power,parent)
        if audit_phase_gaps:
            if (phase_step_deg is None or phase_goal_deg is None or band_mhz is not None
                    or intermediate_power is not None
                    or any((power_resolution, calibrate_switch_phase, audit_high_power))):
                raise ValueError("The ordered-gap review requires phase_step_deg and phase_goal_deg on the recorded frequency grid")
            from .ordered_phase_gaps import review
            details = case["details"]
            endpoints = _case_get(policy, details["reference_case"])["case"] if "winding_plan" in details else None
            if preferred_power is not None:
                from . import frozen_phase_overlap
                if "paired_phase_mesh" in details:
                    return frozen_phase_overlap.original(case, phase_step_deg, phase_goal_deg, preferred_power)
                if "heldout_phase_transfer" in details:
                    return frozen_phase_overlap.holdout(case, phase_step_deg, phase_goal_deg, preferred_power)
                return frozen_phase_overlap.archived(case, phase_step_deg, phase_goal_deg, preferred_power, endpoints)
            return review(case, phase_step_deg, phase_goal_deg, endpoints)
        if calibrate_switch_phase or audit_high_power:
            if band_mhz is None or preferred_power is None or power_resolution or any(
                    v is not None for v in (phase_goal_deg,phase_step_deg,intermediate_power)):
                raise ValueError("Specify the band and two power targets for the fixed tier-switch comparison")
            from .tier_phase_calibration import METHOD_ID, archived, midpoint
            if case['details'].get('heldout_phase_transfer',{}).get('codes')==[63,64]:
                if case['details']['heldout_phase_transfer']['tier']!=1:
                    raise ValueError("Use the high-tier midpoint case after both tiers have been measured")
                low=_case_get(policy,'dual35-phase-transfer-t0-c063')['case']
                measured=midpoint(low,case,band_mhz,preferred_power)
                if audit_high_power:
                    from .high_tier_power import midpoint as power_limits
                    bounds=power_limits(measured,low,case)
                    return dict(measured,high_power=bounds) if calibrate_switch_phase else bounds
                return measured
            method=_case_get(policy,METHOD_ID,include_methods=True)['case']
            measured=archived(case,method,band_mhz,preferred_power)
            if audit_high_power:
                from .high_tier_power import archived as power_limits
                bounds=power_limits(measured)
                return dict(measured,high_power=bounds) if calibrate_switch_phase else bounds
            return measured
        if power_resolution:
            if preferred_power is None or band_mhz is None or any(v is not None for v in (phase_goal_deg, phase_step_deg, intermediate_power)):
                raise ValueError("Specify the requested power interval and the observation band for discrete power calibration")
            if preferred_power[0] >= preferred_power[1]:
                raise ValueError("The upper requested power must exceed the lower power")
            from .power_command_resolution import replay
            return replay(case, preferred_power, band_mhz)
        if phase_step_deg is not None:
            if intermediate_power is not None or band_mhz is not None:
                raise ValueError("Step review uses the registered codebook and its observation grid")
            if preferred_power is not None and phase_goal_deg is None:
                raise ValueError("Specify the shared phase goal for a joint phase and power review")
            details=case['details']
            if 'paired_phase_mesh' in details and preferred_power is not None:
                from .command_power_bracket import original_pair
                return original_pair(case,phase_step_deg,phase_goal_deg,preferred_power)
            if 'step_probe_plan' in details or 'edge_step_repeat' in details:
                if preferred_power is not None:
                    raise ValueError("These local step controls lack a registered pair of power rows")
                from .dual_hybrid_step_probe import local_step_limit
                source=_case_get(policy,details['reference_case'])['case'] if 'step_probe_plan' in details else None
                result=local_step_limit(case,phase_step_deg,source)
                result['common_goal_deg']=phase_goal_deg
                return result
            from .dual_hybrid_steps import review
            endpoints=_case_get(policy,case['details']['reference_case'])['case'] if 'winding_plan' in case['details'] else None
            return review(case,phase_step_deg,endpoints,phase_goal_deg,preferred_power)
        if 'step_probe_plan' in case['details'] and all(v is None for v in (intermediate_power,band_mhz,phase_goal_deg,preferred_power)):
            from .dual_hybrid_step_probe import assess
            x=assess(case,_case_get(policy,case['details']['reference_case'])['case'])
            worst=max(x['observed']['rows'],key=lambda r:r['max_step_deg'])
            return dict(case_id=case['id'],rows=x['observed']['rows'],evidence=x['evidence'],
                        proposal=dict(test='tight_adaptive_phase_pair',codes=worst['worst_pair'],adapt_mhz=worst['mhz'],
                                      max_delta_s=.01,direct_mhz=[r['mhz'] for r in x['observed']['rows']],
                                      original_step_deg=worst['max_step_deg']))
        if "phase_first_endpoints" in case["details"] and all(x is None for x in (intermediate_power,band_mhz,phase_goal_deg,preferred_power)):
            from .dual_hybrid_winding import plan
            return plan(case, _case_get(policy,case["details"]["reference_case"])["case"])
        if "winding_plan" in case["details"] and all(x is None for x in (intermediate_power,band_mhz,phase_goal_deg,preferred_power)):
            from .dual_hybrid_winding import assess
            d=case["details"]
            endpoints=_case_get(policy,d["reference_case"])["case"]
            screen=_case_get(policy,endpoints["details"]["reference_case"])["case"]
            return assess(case,endpoints,screen,_case_get(policy,d["fixture_case"])["case"],
                          _case_get(policy,screen["details"]["reference_case"])["case"])
        if (phase_goal_deg is None) != (preferred_power is None) or (phase_goal_deg is not None and band_mhz is None):
            raise ValueError("Phase-first assessment requires a solved band, phase goal and preferred power endpoints")
        if band_mhz is not None and ("corrected_middle_row" not in case["details"] or intermediate_power is not None):
            raise ValueError("A frequency window requires a verified corrected three-level codebook")
        if "middle_resolution" in case["details"] and intermediate_power is None:
            from .dual_hybrid_middle_resolution import assess
            revised=_case_get(policy,case["details"]["reference_case"])["case"]
            original=_case_get(policy,revised["details"]["reference_case"])["case"]
            return assess(case,revised,original)
        if "corrected_middle_row" in case["details"] and intermediate_power is None:
            from .dual_hybrid_power_correction import assess
            previous=_case_get(policy,case["details"]["reference_case"])["case"]
            low=_case_get(policy,previous["details"]["reference_case"])["case"]
            high=_case_get(policy,low["details"]["paired_high_case"])["case"]
            return assess(case,previous,low,high,band_mhz=band_mhz,phase_goal_deg=phase_goal_deg,preferred_power=preferred_power)
        if "intermediate_row" in case["details"] and intermediate_power is None:
            from .dual_hybrid_three_levels import assess
            low=_case_get(policy,case["details"]["reference_case"])["case"]
            high=_case_get(policy,low["details"]["paired_high_case"])["case"]
            return assess(case,low,high)
        if intermediate_power is not None and "paired_high_case" not in case["details"]:
            raise ValueError("Intermediate power requires paired high and low reference cases")
        if "paired_high_case" in case["details"]:
            from .dual_hybrid_phase_inductance import paired_coverage
            high=_case_get(policy,case["details"]["paired_high_case"])["case"]
            if intermediate_power is not None:
                from hub.rag.corpus import path_for
                from .dual_hybrid_power_row import plan
                import json
                receipt=case["details"]["device_codebook"]["proposal"]
                if receipt not in case["file_sha256"]:
                    raise ValueError("Missing source of the original low-power row")
                source=json.loads(path_for(receipt).read_bytes())["case_id"]
                return plan(case,high,_case_get(policy,source)["case"],intermediate_power)
            return paired_coverage(case,high)
        return from_case(case)
    except (KeyError, ValueError, OSError) as exc:
        raise _fail("CASE_EVIDENCE_REJECTED", str(exc)[:240], "case_id") from exc


_BLIND_SANDBOX_TOOLS = frozenset(
    {
        "rf_m1_validity_gate",
        "rf_m1_physics_reduce",
        "rf_m2_diagnose",
        "rf_task_decompose_plan_loop",
        "rf_m3_eval_audit",
        "rf_m3_coopt_propose",
        "rf_m4_realizability_gate",
        "rf_m4_submit_trial",
        "rf_m4_submit_audit_3d",
        "rf_job_status",
    }
)
_BLIND_BARE_TOOLS = frozenset({"rf_m4_submit_trial", "rf_job_status"})


def _blind_sandbox_active() -> bool:
    return os.environ.get("RF_BLIND_SANDBOX") == "1"


def _blind_bare_active() -> bool:
    return _blind_sandbox_active() and os.environ.get("RF_BLIND_BARE") == "1"


def _resolve_m4_archive_arg(policy, archive_dir, *, allow_blind_default: bool = False, allow_runs_root: bool = False):
    if archive_dir is None:
        if _blind_sandbox_active():
            if allow_blind_default:
                default_root = os.environ.get("RF_BLIND_CASE_ROOT", "").strip()
                if default_root:
                    try:
                        return m1_m4_tools.validate_archive_dir_in_runs(default_root)
                    except ValueError as exc:
                        raise _fail("INVALID_INPUT", str(exc), "archive_dir") from exc
            raise _fail("INVALID_INPUT", "archive_dir is required in blind sandbox mode", "archive_dir")
        return None
    if allow_runs_root and not _blind_sandbox_active():
        p = Path(archive_dir)
        if not p.is_absolute():
            p = m1_m4_tools.ROOT / p
        resolved = p.resolve()
        if not resolved.is_relative_to((m1_m4_tools.ROOT / "runs").resolve()):
            raise _fail("INVALID_INPUT", "archive_dir must reside under runs/", "archive_dir")
        return resolved
    try:
        return m1_m4_tools.validate_archive_dir_in_runs(archive_dir)
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc), "archive_dir") from exc


def _resolve_m4_trial_archives(policy, trial_archive_dirs):
    if trial_archive_dirs is None:
        return None
    return [str(_resolve_m4_archive_arg(policy, d)) for d in trial_archive_dirs]


def _m1_validity_gate(policy, device_id=None, archive_dir=None, max_delta_s=0.02, knowledge_notes=None,
                      custom_spec=None, require_3d_audit=True):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=False, allow_runs_root=(device_id is None))
    if device_id is None and resolved is None:
        raise _fail("INVALID_INPUT", "Provide device_id or archive_dir", "device_id")
    try:
        return m1_m4_tools.m1_validity_gate(
            device_id=device_id,
            archive_dir=resolved,
            max_delta_s=float(max_delta_s),
            knowledge_notes=knowledge_notes,
            require_3d_audit=bool(require_3d_audit),
            custom_spec=custom_spec,
        )
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc)[:240], "custom_spec" if custom_spec is not None else "archive_dir") from exc


def _diagnostic_options(verdict, device_id):
    # Discovery only. Never dispatch, consume budget or change gate results.
    if verdict in ("VALID_FAIL", "VALID_FAIL_UNAUDITED"):
        choices = ["inspect limiting frequency and reference planes"]
        if device_id in m1_m4_tools.M4_NON_ARRAY_DEVICES:
            choices.append("rf_m2_diagnose")
    elif verdict in ("VALID_PASS", "VALID_PASS_UNAUDITED"):
        choices = ["review archived evidence"]
    elif verdict == "VALID_SPEC_UNKNOWN":
        choices = ["supply a spec for evaluation"]
    else:
        choices = ["inspect model checks and convergence"]
    return {"optional": True, "choices": choices}


def _trial_digest(policy, job_id=None, archive_dir=None, device_id=None, custom_spec=None, require_3d_audit=None, include_options=False):
    if job_id is None and archive_dir is None:
        raise _fail("INVALID_INPUT", "Provide at least one of job_id or archive_dir", "job_id")
    scope = policy.queue_scope if policy.readable_runs is not None else None
    job_raw = None
    job_summary = None
    if job_id is not None:
        job_raw = jobs.get_job(job_id, tool_scope=scope)
        job_summary = _job_status(policy, job_id, wait_seconds=0)
        if device_id is None and isinstance((job_raw or {}).get("payload"), dict):
            cand_dev = job_raw["payload"].get("device_id")
            if cand_dev in m1_m4_tools.M4_NON_ARRAY_DEVICES:
                device_id = cand_dev
        if job_summary["state"] != "completed":
            return {
                "job_id": job_id,
                "job_state": job_summary["state"],
                "agent_version": job_summary.get("agent_version"),
                "device_id": device_id,
                "archive_dir": archive_dir,
                "gate_verdict": None,
                "ready_for_acceptance": False,
                "layers": None,
                "failing_metrics": [],
                "tightest_metric": None,
                "artifacts": None,
                "next_action": (
                    f"Call rf_job_status(job_id='{job_id}', wait_seconds=30) until completed."
                    if job_summary["state"] in ("queued", "running")
                    else f"Job {job_id} ended with state={job_summary['state']}; inspect {job_summary.get('job_dir')} stderr.log."
                ),
            }
        if archive_dir is None:
            if isinstance(job_summary.get("archive_dir"), str):
                archive_dir = job_summary["archive_dir"]
            elif isinstance(job_summary.get("touchstone_path"), str):
                archive_dir = str(Path(job_summary["touchstone_path"]).resolve().parent)
            elif isinstance(job_summary.get("touchstone"), str):
                archive_dir = str(Path(job_summary["touchstone"]).resolve().parent)
            elif isinstance((job_summary.get("evidence") or {}).get("touchstone_path"), str):
                archive_dir = str(Path(job_summary["evidence"]["touchstone_path"]).resolve().parent)
            elif isinstance(job_summary.get("attempts"), list) and job_summary["attempts"]:
                ts_att = (((job_summary["attempts"][-1] or {}).get("artifacts") or {}).get("touchstone") or {}).get("path")
                if isinstance(ts_att, str):
                    archive_dir = str(Path(ts_att).resolve().parent)
            if archive_dir is None:
                archive_dir = job_summary.get("job_dir")

    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=False, allow_runs_root=True)
    if device_id is None and resolved is None:
        raise _fail("INVALID_INPUT", "Could not infer archive_dir from job result; pass archive_dir explicitly", "archive_dir")
    eff_req_3d = bool(require_3d_audit) if require_3d_audit is not None else bool(device_id)
    try:
        m1 = m1_m4_tools.m1_validity_gate(
            device_id=device_id,
            archive_dir=resolved,
            require_3d_audit=eff_req_3d,
            custom_spec=custom_spec,
        )
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc)[:240], "custom_spec" if custom_spec is not None else "archive_dir") from exc

    sc = m1.get("spec_compliance") or {}
    mv = m1.get("model_validity") or {}
    pc = m1.get("physical_consistency") or {}
    diag = m1.get("engineering_diagnostics") or {}
    arts = m1.get("artifacts") or {}
    verdict = m1.get("gate_verdict")
    if verdict == "VALID_PASS":
        next_act = "All 3 M1 layers passed; proceed to delivery or rf_m4_submit_audit_3d if not yet audited."
    elif verdict == "VALID_PASS_UNAUDITED":
        next_act = "M1 pass (3D audit skipped); run 3D audit before final delivery if required."
    elif verdict == "VALID_FAIL" or verdict == "VALID_FAIL_UNAUDITED":
        next_act = f"Fix failing metrics {sc.get('failing_metrics') or []} (tightest={diag.get('tightest_metric')})."
    elif verdict == "VALID_SPEC_UNKNOWN":
        next_act = "Physical & model checks passed, but spec_compliance is UNKNOWN; supply device_id or custom_spec."
    else:
        next_act = f"Gate blocked ({verdict}): inspect model_validity={mv.get('checks')} and physical_consistency."
    return {
        "job_id": job_id,
        "job_state": job_summary["state"] if job_summary else None,
        "agent_version": (job_summary or {}).get("agent_version"),
        "device_id": device_id,
        "archive_dir": m1.get("archive_dir"),
        "gate_verdict": verdict,
        "ready_for_acceptance": bool(m1.get("ready_for_acceptance")),
        "layers": {
            "model_validity": mv.get("status"),
            "physical_consistency": pc.get("status"),
            "spec_compliance": sc.get("status"),
        },
        "pvs": sc.get("pvs"),
        "all_constraints_passed": sc.get("all_constraints_passed"),
        "failing_metrics": list(sc.get("failing_metrics") or []),
        "tightest_metric": diag.get("tightest_metric"),
        "derived": sc.get("derived"),
        "artifacts": {
            "model_path": arts.get("model_path"),
            "touchstone_path": arts.get("touchstone_path"),
            "model_sha256": arts.get("model_sha256"),
            "touchstone_sha256": arts.get("touchstone_sha256"),
        },
        "next_action": next_act,
        **({"options": _diagnostic_options(verdict, device_id)} if include_options else {}),
    }


def _m1_physics_reduce(policy, device_id=None, archive_dir=None, array_archive_dir=None, eps_eff=2.5, s11_limit_db=None, include_raw_tools=False):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    resolved_arr = _resolve_m4_archive_arg(policy, array_archive_dir) if array_archive_dir is not None else None
    try:
        return m1_m4_tools.m1_physics_reduce(
            device_id=device_id,
            archive_dir=resolved,
            array_archive_dir=resolved_arr,
            eps_eff=float(eps_eff),
            s11_limit_db=(float(s11_limit_db) if s11_limit_db is not None else None),
            include_raw_tools=bool(include_raw_tools),
        )
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc), "archive_dir") from exc


def _m2_diagnose(policy, device_id, archive_dir=None, solve_budget=5, solves_used=1, controlled_comparisons=None, trial_archive_dirs=None, causal_chains=None, expected_signs=None, zero_cost_actions=None):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    resolved_trials = _resolve_m4_trial_archives(policy, trial_archive_dirs)
    return m1_m4_tools.m2_diagnose(
        device_id=device_id,
        archive_dir=resolved,
        solve_budget=int(solve_budget),
        solves_used=int(solves_used),
        controlled_comparisons=controlled_comparisons,
        trial_archive_dirs=resolved_trials,
        causal_chains=causal_chains,
        expected_signs=expected_signs,
        zero_cost_actions=zero_cost_actions,
    )


def _m2_task_plan_loop(policy, device_id, archive_dir=None, trial_archive_dirs=None, solve_budget=3, solves_used=None, objective=None):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    resolved_trials = _resolve_m4_trial_archives(policy, trial_archive_dirs)
    try:
        return m1_m4_tools.m2_task_plan_loop(
            device_id=device_id,
            archive_dir=resolved,
            trial_archive_dirs=resolved_trials,
            solve_budget=int(solve_budget),
            solves_used=(int(solves_used) if solves_used is not None else None),
            objective=objective,
        )
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc), "archive_dir") from exc


def _m3_coopt_propose(
    policy,
    device_id=None,
    archive_dir=None,
    method="port_extension",
    trial_archive_dirs=None,
    eps_eff=2.5,
    s11_limit_db=-10.0,
    space_mapping_args=None,
    internal_port_args=None,
    gp_args=None,
):
    resolved = _resolve_m4_archive_arg(
        policy,
        archive_dir,
        allow_blind_default=(method in ("port_extension", "srft", "internal_port", "jacobian_svd")),
    )
    resolved_trials = _resolve_m4_trial_archives(policy, trial_archive_dirs)
    if resolved_trials is None and method == "jacobian_svd" and _blind_sandbox_active():
        trial_root_s = os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip()
        if trial_root_s:
            tr_root = Path(trial_root_s)
            if not tr_root.is_absolute():
                tr_root = m1_m4_tools.ROOT / tr_root
            if tr_root.is_dir():
                discovered = [
                    str(d.resolve())
                    for d in sorted(tr_root.iterdir(), key=lambda p: p.stat().st_mtime)
                    if d.is_dir() and (d / "evidence.json").is_file() and (d / "design_variables.json").is_file()
                ]
                if discovered:
                    resolved_trials = discovered[:8]
    try:
        return m1_m4_tools.m3_coopt_propose(
            device_id=device_id,
            archive_dir=resolved,
            method=method,
            trial_archive_dirs=resolved_trials,
            eps_eff=float(eps_eff),
            s11_limit_db=float(s11_limit_db),
            space_mapping_args=space_mapping_args,
            internal_port_args=internal_port_args,
            gp_args=gp_args,
        )
    except ValueError as exc:
        raise _fail("INVALID_INPUT", str(exc), "method") from exc


def _m4_realizability_gate(
    policy,
    device_id=None,
    archive_dir=None,
    params=None,
    lumped_elements=None,
    presolve_checks=None,
    constraint_graph=None,
    min_trace_mm=None,
    min_gap_mm=None,
    q_eff=45.0,
    tol_pct=0.03,
):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    try:
        return m1_m4_tools.m4_realizability_check(
            device_id=device_id,
            archive_dir=resolved,
            params=params,
            lumped_elements=lumped_elements,
            presolve_checks=presolve_checks,
            constraint_graph=constraint_graph,
            min_trace_mm=float(min_trace_mm) if min_trace_mm is not None else None,
            min_gap_mm=float(min_gap_mm) if min_gap_mm is not None else None,
            q_eff=float(q_eff),
            tol_pct=float(tol_pct),
        )
    except (ValueError, TypeError) as exc:
        raise _fail("INVALID_INPUT", str(exc)[:240], "archive_dir") from exc


def _m3_eval_audit(policy, device_id, claims, archive_dir=None, solve_budget=5, solves_used=1, require_provenance=True, trial_archive_dirs=None):
    resolved = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    resolved_trials = _resolve_m4_trial_archives(policy, trial_archive_dirs)
    return m1_m4_tools.m3_eval_audit(
        device_id=device_id,
        archive_dir=resolved,
        claims=claims,
        solve_budget=int(solve_budget),
        solves_used=int(solves_used),
        require_provenance=bool(require_provenance),
        trial_archive_dirs=resolved_trials,
    )


def _m4_list_devices(policy, archive_scope=None):
    arch_root = (builder.ARCHIVE / archive_scope) if archive_scope else None
    return m1_m4_tools.m4_list_devices(archive_root=arch_root)


def _submit_m4_reproduce(policy, device_id, request_id, force_resolve=False, archive_scope=None):
    payload = {"device_id": device_id, "force_resolve": bool(force_resolve)}
    if archive_scope is not None:
        payload["archive_scope"] = archive_scope
    return "m4_reproduce", payload


def _capture_blind_sandbox_env() -> dict[str, str] | None:
    if not _blind_sandbox_active():
        return None
    m1_m4_tools._blind_allowed_roots()
    env = {
        "RF_BLIND_SANDBOX": "1",
        "RF_BLIND_CASE_ROOT": os.environ.get("RF_BLIND_CASE_ROOT", "").strip(),
        "RF_BLIND_TRIAL_ROOT": os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip(),
    }
    for opt_k in ("RF_AUTO_PRUNE_AEDTRESULTS", "RF_SOLVER_WORK_DIR"):
        opt_v = os.environ.get(opt_k, "").strip()
        if opt_v:
            env[opt_k] = opt_v
    return env


def _submit_m4_audit_3d(policy, device_id=None, request_id=None, archive_scope=None, archive_dir=None):
    import re as _re
    if device_id is None and archive_dir is None:
        raise _fail("INVALID_INPUT", "Provide device_id or archive_dir for 3D audit", "archive_dir")
    if archive_dir is not None or _blind_sandbox_active():
        arch = _resolve_m4_archive_arg(policy, archive_dir, allow_blind_default=True)
    else:
        arch_root = (builder.ARCHIVE / archive_scope) if archive_scope else m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT
        arch = arch_root / device_id
    has_aedt = (bool(device_id) and (arch / f"{device_id}.aedt").is_file()) or bool(list(arch.glob("*.aedt")))
    if not has_aedt:
        raise _fail("ARTIFACT_NOT_FOUND", f"No archived .aedt for {device_id or arch.name} in {arch}", "archive_dir" if device_id is None else "device_id")
    payload = {"archive_dir": str(arch.resolve())}
    if device_id is not None:
        payload["device_id"] = device_id
    if archive_scope is not None:
        payload["archive_scope"] = archive_scope
    if _blind_sandbox_active():
        trial_env = os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip()
        if trial_env:
            scoped_root = Path(trial_env)
            if not scoped_root.is_absolute():
                scoped_root = m1_m4_tools.ROOT / scoped_root
            scoped_root = scoped_root.resolve()
        elif policy.scope:
            safe_scope = _re.sub(r"[^A-Za-z0-9_-]", "_", str(policy.scope))[:24]
            scoped_root = (m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / safe_scope).resolve()
        else:
            raise _fail("INVALID_INPUT", "RF_BLIND_TRIAL_ROOT or write scope is required for 3D audit in blind sandbox mode", "archive_dir")
        payload["output_dir"] = str((scoped_root / "audit" / arch.name).resolve())
        payload["blind_sandbox_env"] = _capture_blind_sandbox_env()
    else:
        payload["output_dir"] = str((arch / "audit_3d").resolve())
    return "m4_audit_3d", payload


def _submit_m4_trial(policy, device_id, trial_name, parameter_overrides, base_archive_dir=None, archive_dir=None,
                     request_id=None, structural_change=None, change_rationale=None):
    raw_base = base_archive_dir if base_archive_dir is not None else archive_dir
    base_arch = _resolve_m4_archive_arg(policy, raw_base, allow_blind_default=True)
    if base_arch is None:
        raise _fail("INVALID_INPUT", "base_archive_dir is required", "base_archive_dir")
    safe_trial = str(trial_name)
    if len(safe_trial) > 40:
        safe_trial = f"{safe_trial[:31]}_{hashlib.sha1(safe_trial.encode('utf-8')).hexdigest()[:8]}"
    try:
        m1_m4_tools.validate_m4_trial_params(device_id, base_arch, parameter_overrides)
    except FileNotFoundError as exc:
        raise _fail("ARTIFACT_NOT_FOUND", str(exc)[:240], "base_archive_dir") from exc
    except ValueError as exc:
        raise _fail("INVALID_GEOMETRY", str(exc)[:240], "parameter_overrides") from exc
    payload = {
        "device_id": device_id,
        "base_archive_dir": str(base_arch),
        "trial_name": safe_trial,
        "parameter_overrides": {str(k): float(v) for k, v in parameter_overrides.items()},
    }
    if structural_change is not None:
        cleaned_sc = [str(x).strip() for x in structural_change if str(x).strip()]
        if cleaned_sc:
            payload["structural_change"] = cleaned_sc
    if isinstance(change_rationale, str) and change_rationale.strip():
        payload["change_rationale"] = change_rationale.strip()
    if policy.scope:
        import re as _re
        safe_scope = _re.sub(r"[^A-Za-z0-9_-]", "_", str(policy.scope))[:24]
        if safe_scope:
            payload["archive_scope"] = safe_scope
    if _blind_sandbox_active():
        payload["blind_sandbox_env"] = _capture_blind_sandbox_env()
    return "m4_trial", payload


# Each entry is the contract, handler and policy metadata for one tool.
_TRIAL_CHOICE = _object({
    "name": {"type":"string", "minLength":1, "maxLength":80},
    "parameter": {"type":"string", "minLength":1, "maxLength":80},
    "value_mm": {"type":"number", "minimum":-10000, "maximum":10000},
    "cost": {"type":"integer", "minimum":1, "maximum":50},
    "predictions": {"type":"object", "minProperties":2, "maxProperties":12,
                    "additionalProperties":{"type":"integer", "enum":[-1,0,1]},
                    "description":"Hypothesis to predicted direction for a common observable (-1, 0, 1)."},
}, ("name", "parameter", "value_mm", "predictions"))

_TOOLS = {
    "rf_trial_advice": Tool(
        "Optional read-only memory over explicitly named M4 archives. Compares verified one-variable pairs. Optionally rank user-proposed alternatives by hypothesis separation per solve. Does not select, submit or change acceptance.",
        _object({"device_id": _M4_DEVICE,
                 "archive_dir": {"type":"string", "minLength":1, "maxLength":240},
                 "trial_archive_dirs": {"type":"array", "maxItems":8, "uniqueItems":True,
                                        "items":{"type":"string", "minLength":1,"maxLength":240}},
                 "remaining_solves": {"type":"integer", "minimum":0, "maximum":50},
                 "candidates": {"type":"array", "maxItems":12, "items":_TRIAL_CHOICE}},
                ("device_id","archive_dir")), advise, {"status": {"type":"string"}}),
    "rf_field_export": Tool(
        "Optional queued postprocessing of a saved native job copy or archive_dir (.aedt + .aedtresults). One matched excitation at 1 W, 0 deg. No solve. Pass completed archive_dir to rf_field_compare.",
        _object({"run_id": {"type": "string", "pattern": "^j_[0-9a-f]{18}$"},
                 "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240, "description": "Archived run directory with saved .aedtresults (alternative to run_id)."},
                 "request_id": _ID,
                 "quantity": {"type":"string", "enum": ["E", "H", "Jsurf"]}, "solution": {"type":"string", "maxLength":128},
                 "frequency_ghz": _FREQUENCY, "excitation": {"type":"string", "maxLength":64},
                 "component": {"type":"string", "enum":["x","y","z"]},
                 "points_mm": {"type":"array", "minItems":1,"maxItems":512,
                               "items":{"type":"array", "items":{"type":"number"}, "minItems":3,"maxItems":3}}},
                ("request_id","quantity","solution","frequency_ghz","excitation","component")),
        submit_field_export, _JOB, ("queue","solver","archive"), lambda args: 0),
    "rf_field_compare": Tool(
        "Optional, read-only. Inspect saved field_samples.json or compare two HFSS samples on identical coordinates. No solve or acceptance decision.",
        _object({"archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
                 "compare_dir": {"type": "string", "minLength": 1, "maxLength": 240},
                 "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, ("archive_dir",)),
        inspect_fields, {"status": {"type": "string"}}),
    "rf_m4_list_devices": Tool(
        "M4 non-array complex/mmWave/IEEE device catalog (exact 9 devices; arrays excluded) with live HFSS reproduction and 3D audit status.",
        _object({"archive_scope": _ID}),
        _m4_list_devices,
        {"module": {"type": "string"}, "total_devices": {"type": "integer"}, "devices": {"type": "array"}, "excluded_array_devices": {"type": "array"}},
    ),
    "rf_m1_validity_gate": Tool(
        "M1 Three-Layer Failure Understanding Gate: strictly separates model_validity, physical_consistency, and spec_compliance with fact_id anchors and interpretive-only knowledge notes. Supports generic/staged archives via archive_dir + optional custom_spec (no device_id required).",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "max_delta_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.2},
            "knowledge_notes": {"type": "array", "maxItems": 20, "items": _MESSAGE},
            "custom_spec": {
                "type": "object",
                "description": "Optional stage_gates-compatible spec {band_ghz, center_ghz, checks: [...]} when device_id is omitted.",
            },
            "require_3d_audit": {"type": "boolean"},
        }, ()),
        _m1_validity_gate,
        {
            "module": {"type": "string"}, "device_id": {"type": ["string", "null"]},
            "gate_verdict": {"type": "string"}, "ready_for_acceptance": {"type": "boolean"},
            "model_validity": {"type": "object"}, "physical_consistency": {"type": "object"},
            "spec_compliance": {"type": "object"}, "evidence_facts": {"type": "array"},
        },
    ),
    "rf_trial_digest": Tool(
        "Set include_options=true for optional follow-ups. One-shot read-only post-solve digest: merges rf_job_status + rf_m1_validity_gate (with optional custom_spec) into a compact <3KB verdict, tightest metric, SHA-256 artifacts, and next_action.",
        _object({
            "include_options": {"type": "boolean"},
            "job_id": {"type": "string", "pattern": r"^j_[0-9a-f]{18}$(?![\s\S])"},
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "device_id": _M4_DEVICE,
            "custom_spec": {"type": "object"},
            "require_3d_audit": {"type": "boolean"},
        }, ()),
        _trial_digest,
        {
            "gate_verdict": {"type": ["string", "null"]},
            "ready_for_acceptance": {"type": "boolean"},
            "layers": {"type": ["object", "null"]},
            "failing_metrics": {"type": "array"},
            "next_action": {"type": "string"},
        },
    ),
    "rf_m2_diagnose": Tool(
        "M2 Predict-Then-Test Diagnostic Loop (Hypothesize -> Register Predictions -> Verify Deterministically -> Select Discriminating Test under fixed solve_budget). Pass trial_archive_dirs to machine-verify parameter changes and S-parameter deltas against baseline archive_dir.",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "solve_budget": {"type": "integer", "minimum": 0, "maximum": 50},
            "solves_used": {"type": "integer", "minimum": 0, "maximum": 50},
            "controlled_comparisons": {"type": "array", "maxItems": 20, "items": {"type": "object"}},
            "trial_archive_dirs": {"type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 1, "maxLength": 240}},
            "causal_chains": {"type": "array", "maxItems": 20, "items": {"type": "object"}},
            "expected_signs": {"type": "object"},
            "zero_cost_actions": {"type": "array", "maxItems": 20, "items": {"type": "object"}},
        }, ("device_id",)),
        _m2_diagnose,
        {
            "module": {"type": "string"}, "device_id": {"type": "string"}, "m1_gate_verdict": {"type": "string"},
            "hypotheses": {"type": "array"}, "registered_predictions": {"type": "array"},
            "deterministic_verification": {"type": "array"}, "surviving_hypotheses": {"type": "array"},
            "unresolved_hypotheses": {"type": "array"}, "uniqueness_proven": {"type": "boolean"},
            "discriminating_test_selection": {"type": "object"}, "budget": {"type": "object"},
            "archive_comparisons": {"type": "array"}, "m4_routing": {"type": "object"},
        },
    ),
    "rf_task_decompose_plan_loop": Tool(
        "Zero-cost RF Task Decomposition, Budgeted Plan & Closed-Loop State Controller: decomposes M1/physics failures into prioritized RF subtasks (validity gate -> orthogonal/coupled tuning), emits a budgeted execution plan, and tracks verified PVS trajectory, AGENTS.md §6 stagnation detection, and exact next loop action.",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "trial_archive_dirs": {"type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 1, "maxLength": 240}},
            "solve_budget": {"type": "integer", "minimum": 0, "maximum": 50},
            "solves_used": {"type": "integer", "minimum": 0, "maximum": 50},
            "objective": {"type": "string", "minLength": 1, "maxLength": 500},
        }, ("device_id",)),
        _m2_task_plan_loop,
        {
            "module": {"type": "string"},
            "device_id": {"type": "string"},
            "m1_gate_verdict": {"type": "string"},
            "physics_status": {"type": "string"},
            "hfss_evidence_grounded": {"type": "boolean"},
            "advisory_only": {"type": "boolean"},
            "decomposition": {"type": "object"},
            "plan": {"type": "object"},
            "loop": {"type": "object"},
        },
    ),
    "rf_m3_eval_audit": Tool(
        "M3 Bounded Revision & Atomic Causal Claim Audit: checks atomic causal claims against M1 fact_ids, optional trial_archive_dirs comparisons, and .aedt/.sNp provenance into Supported, Contradicted, or Not Addressed.",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "claims": {
                "type": "array", "maxItems": 32,
                "items": _object({
                    "claim_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "claim_text": _MESSAGE,
                    "cited_evidence_ids": {"type": "array", "maxItems": 20, "items": {"type": "string", "minLength": 1, "maxLength": 32}},
                    "causal_target": {"type": "string", "minLength": 1, "maxLength": 128},
                    "controlled_comparison": {"type": "boolean"},
                }, ("claim_id", "claim_text", "cited_evidence_ids", "causal_target")),
            },
            "solve_budget": {"type": "integer", "minimum": 0, "maximum": 50},
            "solves_used": {"type": "integer", "minimum": 0, "maximum": 50},
            "require_provenance": {"type": "boolean"},
            "trial_archive_dirs": {"type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 1, "maxLength": 240}},
        }, ("device_id", "claims")),
        _m3_eval_audit,
        {
            "module": {"type": "string"}, "device_id": {"type": "string"}, "m1_gate_verdict": {"type": "string"},
            "bounded_revision_check": {"type": "object"}, "total_claims": {"type": "integer"},
            "label_counts": {"type": "object"}, "claims": {"type": "array"},
            "archive_comparisons": {"type": "array"},
        },
    ),
    "rf_m1_physics_reduce": Tool(
        "M1 Zero-Cost First-Principle Physics & Math Reduction Toolbox (Tools 1-22 compressed into symptom_to_action + scalar digest by default; pass include_raw_tools=true for verbose raw payloads).",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240, "description": "Optional in blind sandbox (defaults to case root)."},
            "array_archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "eps_eff": {"type": "number", "exclusiveMinimum": 0, "maximum": 30},
            "s11_limit_db": {"type": "number", "minimum": -60, "maximum": 0},
            "include_raw_tools": {"type": "boolean", "description": "Default false compresses Tools 1-22 into symptom_to_action and compressed_summary; set true only to inspect full raw sub-tool dicts."},
        }, ()),
        _m1_physics_reduce,
        {
            "module": {"type": "string"}, "warm_start_length_scale_hint": {"type": "number"},
            "first_principle_symptoms": {"type": "array"}, "symptom_to_action": {"type": "array"},
            "compressed_summary": {"type": "object"}, "compression_stats": {"type": "object"},
        },
        output_schema_override={
            "type": "object",
            "properties": {
                "module": {"type": "string"},
                "device_id": {"type": ["string", "null"]},
                "archive_dir": {"type": ["string", "null"]},
                "model_path": {"type": ["string", "null"]},
                "touchstone_path": {"type": ["string", "null"]},
                "n_ports": {"type": "integer"},
                "target_center_ghz": {"type": "number"},
                "observed_center_ghz": {"type": "number"},
                "warm_start_length_scale_hint": {"type": "number"},
                "scale_hint_applicable": {"type": "boolean"},
                "multi_band": {"type": "boolean"},
                "matched_band_analysis": {"type": "object"},
                "band_checkpoints": {"type": "array"},
                "per_port_worst_rl_db": {"type": "object"},
                "first_principle_symptoms": {"type": "array"},
                "symptom_to_action": {"type": "array"},
                "compressed_summary": {"type": "object"},
                "compression_stats": {"type": "object"},
                "dissipation_svd": {"type": "object"},
                "symmetry_eigenmodes": {"type": "object"},
                "group_delay_dispersion": {"type": "object"},
                "bode_fano": {"type": "object"},
                "impedance_and_notch": {"type": "object"},
                "tdr_impulse": {"type": "object"},
                "cma": {"type": "object"},
                "vector_fitting": {"type": "object"},
                "coupling_matrix": {"type": "object"},
                "active_tarc": {"type": "object"},
                "kramers_kronig": {"type": "object"},
                "rollett_stability": {"type": "object"},
                "srf_cascade": {"type": "object"},
            },
            "required": [
                "module", "warm_start_length_scale_hint", "first_principle_symptoms",
                "symptom_to_action", "compressed_summary", "compression_stats",
            ],
        },
    ),
    "rf_m3_coopt_propose": Tool(
        "M3 Fast Circuit/Surrogate Co-Optimization Candidate Advisor. Prerequisites by method: "
        "'port_extension' and 'srft' require only archive_dir (optional eps_eff, s11_limit_db); "
        "'jacobian_svd' requires device_id, archive_dir, and trial_archive_dirs (solved trials); "
        "'space_mapping' requires space_mapping_args={x_fine_history, x_coarse_history, x_coarse_opt}; "
        "'internal_port' requires archive_dir and internal_port_args={external_ports, internal_ports, candidate_terminations}; "
        "'co_kriging' requires gp_args={x_fine, y_fine, x_candidates}. "
        "Outputs candidate predictions explicitly flagged unverified_by_hfss.",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "method": {"type": "string", "enum": ["port_extension", "space_mapping", "internal_port", "srft", "co_kriging", "jacobian_svd"]},
            "trial_archive_dirs": {
                "type": "array", "maxItems": 8, "items": {"type": "string", "minLength": 1, "maxLength": 240},
                "description": "Required for method='jacobian_svd': list of solved trial archive paths.",
            },
            "eps_eff": {"type": "number", "exclusiveMinimum": 0, "maximum": 30},
            "s11_limit_db": {"type": "number", "minimum": -60, "maximum": 0},
            "space_mapping_args": _object({
                "x_fine_history": {"type": "array", "minItems": 1},
                "x_coarse_history": {"type": "array", "minItems": 1},
                "x_coarse_opt": {"type": "array", "minItems": 1},
                "bounds": {"type": "array"},
                "trust_radius": _POSITIVE,
            }, ("x_fine_history", "x_coarse_history", "x_coarse_opt")),
            "internal_port_args": _object({
                "external_ports": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0}},
                "internal_ports": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0}},
                "candidate_terminations": {"type": "array", "minItems": 1, "items": {"type": "object"}},
            }, ("external_ports", "internal_ports", "candidate_terminations")),
            "gp_args": _object({
                "x_fine": {"type": "array", "minItems": 1},
                "y_fine": {"type": "array", "minItems": 1},
                "x_candidates": {"type": "array", "minItems": 1},
                "x_coarse": {"type": "array", "minItems": 1},
                "y_coarse": {"type": "array", "minItems": 1},
                "length_scale": _POSITIVE,
                "noise": {"type": "number", "minimum": 0},
            }, ("x_fine", "y_fine", "x_candidates")),
        }, ("method",)),
        _m3_coopt_propose,
        {"tool": {"type": "string"}, "circuit_level_prediction_unverified_by_hfss": {"type": "boolean"}, "status": {"type": "string"}},
        output_schema_override={
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "circuit_level_prediction_unverified_by_hfss": {"type": "boolean"},
                "status": {"type": "string"},
                "eps_eff": {"type": "number"},
                "baseline_worst_s11_db": {"type": "number"},
                "predicted_worst_s11_db": {"type": "number"},
                "predicted_improvement_db": {"type": "number"},
                "predicted_meets_limit": {"type": "boolean"},
                "recommended_port_extension": {"type": "object"},
                "candidates_evaluated": {"type": "integer"},
                "next_x_fine": {"type": "array"},
                "external_ports": {"type": "array"},
                "internal_ports": {"type": "array"},
                "best_termination": {"type": ["object", "null"]},
                "ranked_terminations": {"type": "array"},
                "topology": {"type": "string"},
                "predicted_min_tpg": {"type": "number"},
                "baseline_min_tpg": {"type": "number"},
                "best_candidate_idx": {"type": "integer"},
                "predictions": {"type": "array"},
                "effective_rank": {"type": "integer"},
                "null_space_directions": {"type": "array"},
                "available": {"type": "boolean"},
            },
            "required": ["tool", "circuit_level_prediction_unverified_by_hfss", "status"],
        },
    ),
    "rf_m4_realizability_gate": Tool(
        "Pre-solve Advisory L4 Realizability & Dual-Loop Candidate Preflight Gate (advisory-only before submitting new HFSS solves; does NOT replace or veto M1 acceptance of an already-solved HFSS archive): validates DFM limits, finite-Q insertion loss, Monte Carlo tolerance yield, Bode-Fano bounds, Shapely constraint-graph 3 invariants, and pre-solve EM formulas (Hammerstad-Jensen, port cutoff, lambda_0/4 airbox, lambda_g/10 via pitch).",
        _object({
            "device_id": _M4_DEVICE,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "params": {"type": "object"},
            "lumped_elements": {"type": "array", "maxItems": 40, "items": {"type": "object"}},
            "presolve_checks": _object({
                "eps_r": _POSITIVE,
                "h_mm": _POSITIVE,
                "z0_ohm": _POSITIVE,
                "actual_w_mm": _POSITIVE,
                "f_min_ghz": _POSITIVE,
                "f_max_ghz": _POSITIVE,
                "band_ghz": {"type": "array", "minItems": 2, "maxItems": 2, "items": _POSITIVE},
                "target_center_ghz": _POSITIVE,
                "grid_mm": _POSITIVE,
                "wave_port_w_mm": _POSITIVE,
                "airbox_dist_mm": _POSITIVE,
                "via_pitch_mm": _POSITIVE,
            }, ()),
            "constraint_graph": {
                "type": "object",
                "description": "Optional Shapely invariant inputs: {nodes: {name: [x0,y0,x1,y1]}, conn_edges: [[u,v]], substrate_bbox: [x0,y0,x1,y1]}.",
            },
            "min_trace_mm": {"type": "number", "exclusiveMinimum": 0, "maximum": 10},
            "min_gap_mm": {"type": "number", "exclusiveMinimum": 0, "maximum": 10},
            "q_eff": {"type": "number", "exclusiveMinimum": 0, "maximum": 5000},
            "tol_pct": {"type": "number", "minimum": 0, "maximum": 0.5},
        }, ()),
        _m4_realizability_gate,
        {"tool": {"type": "string"}, "allow_hfss_outer_loop": {"type": "boolean"}, "l4_realizability": {"type": "object"}},
    ),
    "rf_m4_submit_reproduce": Tool(
        "Queue native parametric HFSS 2026.1 reproduction and M1 evidence archival for one of the 9 M4 non-array devices.",
        _object({
            "device_id": _M4_DEVICE,
            "request_id": _KEY,
            "force_resolve": {"type": "boolean"},
            "archive_scope": _ID,
        }, ("device_id", "request_id")),
        _submit_m4_reproduce, _JOB, ("queue", "archive", "solver"), lambda args: 1,
    ),
    "rf_m4_submit_audit_3d": Tool(
        "Queue independent headless HFSS 2026.1 3D geometry/mesh/solve_inside/variable/4-view multimodal self-check audit for an archived .aedt device or archive_dir (no new solve).",
        _object({
            "device_id": _M4_DEVICE,
            "request_id": _KEY,
            "archive_scope": _ID,
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240, "description": "Archived run directory with .aedt (can be used without device_id)."},
        }, ()),
        _submit_m4_audit_3d, _JOB, ("queue", "archive", "solver", "audit"), lambda args: 0,
    ),
    "rf_m4_submit_trial": Tool(
        "Modify geometry/design parameters starting from a base archive (snapped to device grid_mm, Shapely pre-checked) and queue 1 real HFSS 2026.1 solve.",
        _object({
            "device_id": _M4_DEVICE,
            "base_archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
            "archive_dir": {"type": "string", "minLength": 1, "maxLength": 240, "description": "Alias for base_archive_dir."},
            "trial_name": {
                "type": "string",
                "pattern": r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$(?![\s\S])",
                "description": "1..64 ASCII chars [A-Za-z0-9_-]",
            },
            "parameter_overrides": {
                "type": "object", "minProperties": 1, "maxProperties": 24,
                "additionalProperties": {
                    "type": "number", "exclusiveMinimum": 0, "maximum": 2000,
                    "description": "Positive finite value (mm <= 200; ohm <= 2000).",
                },
            },
            "structural_change": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 240}, "maxItems": 12},
            "change_rationale": {"type": "string", "minLength": 1, "maxLength": 400},
            "request_id": _KEY,
        }, ("device_id", "trial_name", "parameter_overrides")),
        _submit_m4_trial, _JOB, ("queue", "solver", "archive"), lambda args: 1,
    ),
    "rf_dual_hybrid_coverage": Tool(
        "Replay the solved HFSS states of a center-frozen command table. Measure sampled phase winding, "
        "power ordering and phase overlap. Use paired reference cases to propose missing codes or an "
        "intermediate power row. Replay bias corrections and independent mesh checks across the band.",
        _object({
            "case_id": _CASE_ID,
            "power_resolution": {"type": "boolean", "description": "Calibrate the nearest physical power command once at 3500 MHz. Evaluate worst power tracking error and phase changes across all used tiers, with preferred_power and band_mhz."},
            "coverage_only": {"type":"boolean","description":"Measure phase span on consecutive frozen commands at native direct points without requiring uniform spacing or using phase_step_deg as a pass criterion."},
            "audit_phase_gaps": {"type":"boolean","description":"Enumerate possible positive phase travel between frozen code anchors. Add preferred_power to check overlapping phase ranges on common port references, discrete same-code tier switches and power ratios."},
            "audit_command_changes": {"type":"boolean","description":"Bound the number of measured fixed commands that must change across the same frequencies to remove positive-step or power-endpoint conflicts. Use with phase_step_deg and preferred_power. Keeps the original role of intermediate tiers."},
            "calibrate_switch_phase": {"type":"boolean","description":"Select the nearest measured high-tier phase at 3500 MHz for each low-tier code. Hold the high command fixed across band_mhz and report phase displacement and preferred_power endpoint coverage against the unchanged lookup."},
            "audit_high_power": {"type":"boolean","description":"Compare the best fixed high-tier power floor with the strongest measured command at the limiting frequency. Check common native matrix frequencies, reflected and unreturned power and the switch phase of each fixed control against the center lookup. Supply band_mhz and preferred_power."},
            "band_mhz": {"type": "array", "minItems": 2, "maxItems": 2,
                         "items": {"type": "integer"},
                         "description": "Inclusive solved endpoints in MHz bracketing 3500. Replay the corrected three-level table without changing codes."},
            "phase_step_deg": {"type":"number","exclusiveMinimum":0,"maximum":180,
                               "description":"Inclusive maximum absolute adjacent phase step in degrees. Use with phase_goal_deg for joint verification of the fixed two-level command grid. A local mesh repeat or sparse code sequence can establish individual violations."},
            "phase_goal_deg": {"type":"number","exclusiveMinimum":0,"maximum":720,
                               "description":"Required overlap of the middle and high power commands, in degrees."},
            "preferred_power": {"type":"array","minItems":2,"maxItems":2,
                                "items":{"type":"number","exclusiveMinimum":0,"maximum":1},
                                "description":"Lower and upper output/input power ratios. With phase_step_deg and phase_goal_deg, check both endpoints at each identical frozen code and report missing measurements."},
            "intermediate_power": {
                "type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1,
                "description": "Target output-to-incident power ratio at the center frequency. "
                               "Requires a paired reference case spanning that power at each sampled code.",
            },
        }, ("case_id",)),
        _dual_hybrid_coverage,
        {"rows": {"type": "array"}, "evidence": {"type": "array"}},
    ),
    "rf_dual_hybrid_feedback": Tool("Use verified dual-hybrid HFSS controls and fixed-bias ADS scans to propose physical changes. Replay matching, phase-branch inductance and absorber trials. Compare matched and loaded linewidth effects, audit readout-port and interstage-spacing trials, and recover branch voltages and return currents from stored complex fields. Compare adjacent commands on matched signal and ground cuts, replay finite component power limits, and check inductance changes against directly solved parent boards. Replay published ADS method cards for coupled-line, tandem and Lange alternatives on frozen phase commands. Open the original ADS datasets to replay a registered HFSS-board fixed-table sweep and its shared phase reference.",
                                   _object({"case_id": _CASE_ID, "attenuation_db": {"type": "number", "minimum": 0, "maximum": 100},
                                            "phase_deg": {"type": "number", "minimum": -360, "maximum": 360},
                                            "paired": {"type": "boolean", "description": "On a paired-mesh phase case, return the absolute power of both fixed commands and signed power ripple. With audit_sweep on the printed tandem six-port, rank adjacent commands. On the original ordered split, the same combination compares the two increments across the archived adaptive passes. On synthesis cases, add a fixed-resistor two-capacitor state."},
                                            "same_phase_power": {"type":"object","additionalProperties":False,"properties":{
                                                "target_interval_deg":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number"}},
                                                "max_error_deg":{"type":"number","minimum":0}},
                                                "description":"Compare high-minus-low power at every nearest-code switching interval and isolated tie. Omit options to use the registered common interval; optional inclusive tolerance bounds both phase errors."},
                                            "table_variant": {"type":"string","enum":["center_only","three_anchor","step_repair"],"description":"Select the registered two-rail codebook by its design frequencies, with all other frequencies held out."},
                                            "power_code": {"type":"integer", "minimum":0, "maximum":127, "description":"Fixed command for the retimed paired power ledger; supply together with power_mhz."},
                                            "power_mhz": {"type":"integer", "minimum":3400, "maximum":3600, "multipleOf":4, "description":"Registered paired power sample in MHz."},
                                            "diagnose_load_power": {"type":"boolean","description":"Plan a matched four-port resistor readout and same-drive intact-field check at verified power-order minima. On a two-mesh adjacent-command case, compare matched-port power and complex input impedance at 3.50 and 3.60 GHz."},
                                            "audit_sweep": {"type":"boolean","description":"For the dual-bias phase-power locus, compute rotation-invariant empty angle arcs at power thresholds and recover actual ordered steps from native ADS. Audit limiting frequencies. For load-feed trials select both sweep minima and neighboring samples. After the direct check, separate the reflected and residual contributions to the power margin. For transverse widths compare port power and input impedance. For spacing select discrete frequencies and field controls. On a tandem terminal-voltage audit, predict a held-out branch command using impedance scales derived from the saved copper overlap."},
                                            "prioritize_transfer": {"type":"boolean", "description":"On a loaded high-tier power case, evaluate a bilateral lossless matching bound. On the first shared-mesh phase case, preregister holdout predictions. On other synthesis and power cases, prioritize center transmission, isolate a phase branch or select the weakest high-tier command."}}, ("case_id",)), _dual_hybrid_feedback,
                                   {"observed": {"type": "object"}, "evidence": {"type": "array"}}),
    "rf_plan_tandem_coupon": Tool("Map a registered tandem ADS netlist to two physical folded copper nets, check clearances and preserve all four port reference planes.",
                              _object({"case_id": _MESSAGE, "model": _MESSAGE, "check_board_launches":{"type":"boolean"},
                                       "fold_pitch_mm":{"type":"number","exclusiveMinimum":0}}, ("case_id","model")), _tandem_coupon_plan,
                              {"layout":{"type":"object"},"evidence":{"type":"array"}}),
    "rf_query_knowledge": Tool(
        "Search published RF knowledge by layer, type or topic. Returns verified source references and applicability.",
        _object({"query": _MESSAGE, "layer": {"type": "string", "enum": ["L1", "L2", "L3", "L4"]},
                 "topic": {"type": "string", "enum": ["ads", "passive_rf", "rf_methods"]},
                 "kind": {"type": "string", "minLength": 1, "maxLength": 64},
                 "limit": {"type": "integer", "minimum": 1, "maximum": 50}}, ("query",)),
        _knowledge_query, {"cards": {"type": "array"}, "match_status": {"type": "string"}}),
    "rf_find_cases": Tool("Find published L3 RF cases by topology, symptom or prior correction.",
                          _object({"query": _MESSAGE, "topic": {"type": "string", "enum": ["passive_rf"]}}, ("query",)), _case_find, {"cases": {"type": "array"}}),
    "rf_get_case": Tool("Read a published case and verify its source artifacts. For the seven chapter 9 passive families, replay_intervention compares sampled reflection against the registered baseline. audit_native_sweep checks the archived frequency grid and full 50-ohm matrices against the solver records for the designated run.",
                        _object({"case_id": {"type": "string", "minLength": 1, "maxLength": 128},
                                 "replay_intervention": {"type": "boolean"},
                                 "audit_loaded_power": {"type":"boolean","description":"Reconstruct per-port delivered power with P1 incident, port 2 at 100 ohms and all other loads matched, across the archived passive-family arms."},
                                 "audit_reflection_paths": {"type":"boolean","description":"Compare a geometry revision at 50 and 100 ohms using native full matrices. Separate input reflection, load return and their interference; bracket a load where the change reverses."},
                                 "audit_native_sweep": {"type":"boolean","description":"Replay the chapter 9 case's native matrix and Touchstone comparison, including frequency provenance and conversion to 50 ohms."}}, ("case_id",)),
                        _case_get, {"case": {"type": "object"}}),
    "rf_list_devices": Tool("List RF families, port roles and supported operations.", _object({}),
                            lambda policy: device_families.catalog(), {"devices": {"type": "array"}}),
    "rf_design_turn": Tool("Pass the user's original RF design message verbatim, including '继续', plus the previous returned state. "
                           "Returns confirmed requirements, unresolved fields, a candidate or Geometry IR, and a suggested next action. "
                           "When reviewing a completed job, pass its job_id for verified evidence. "
                           "This tool queues nothing. For an explicit solve with ready_to_submit, pass its geometry_ir and max_repairs to rf_submit_design.",
                           _object({"message": _MESSAGE, "state": _DIALOGUE_STATE, "job_id": _ID}, ("message",)), _design_turn,
                           {"stage": {"type": "string"}, "reply": {"type": "string"}, "state": _DIALOGUE_STATE}),
    "rf_size_device": Tool("Calculate candidate dimensions. With a user's sizing request, copy the original text into task alone. Alternatively supply device and structured parameters.",
                           _object({"task":{"type":"string","minLength":1,"maxLength":1200}, "device": _DEVICE,
                                    "f0_ghz": _POSITIVE, "reference_ohm": _POSITIVE, "height_mm": _POSITIVE,
                                    "er": {"type": "number", "minimum": 1}, "load_ohm": _POSITIVE}),
                           _size, {"status": {"const": "CANDIDATE"}}),
    "rf_list_runs": Tool("List HFSS runs for the selected device available to this session.", _object({"device":_NATIVE}),
                         _list_runs, {"runs": {"type": "array"}}),
    "rf_get_run": Tool("Read verified HFSS evidence and full-band constraints.",
                       _object({"run_id": _ID, "device": _NATIVE}, ("run_id",)),
                       _get_run, {"passed": {"type": "boolean"}, "metrics": {"type": "array"}}),
    "rf_synthesize_geometry": Tool("Synthesize a grid-aligned candidate from HFSS reference data. "
                                   "Circuit-level prediction, requires a new HFSS solve.",
                                   _object({"run_id": _ID, "calibration_run_ids": _CALIBRATIONS}), _synthesize,
                                   {"status": {"const": "CANDIDATE"}, "geometry_ir": {"type": "object"}}),
    "rf_validate_geometry": Tool("Check Geometry IR without solving. Omit geometry for the reference IR.",
                                 _object({"geometry": _GEOMETRY, "device":_GEOMETRY_DEVICE}), _validate_geometry, {"status": {"const": "VALID_IR"}}),
    "rf_submit_a_short_match": Tool("Queue one A_short four-port solve for worst return loss at 3.4 GHz.",
        _object({"request_id": _KEY, "stub_length_mm": {"type": "number", "minimum": 8, "maximum": 12,
                 "multipleOf": 0.5, "default": 10}}, ("request_id",)),
        _submit_a_short_match, _JOB, ("queue", "solver"), lambda args: 1),
    "rf_submit_build": Tool("Queue one native build and full-wave solve for the supplied device geometry.",
                            _object({"geometry": _BUILD_GEOMETRY, "request_id": _KEY}, ("geometry", "request_id")),
                            _submit_build, _JOB, _BUILD_ROOTS, lambda args: 1),
    "rf_submit_design": Tool("Queue one initial solve plus max_repairs. Pass geometry to build exactly the "
                             "previously previewed Geometry IR, or let the selected device synthesize its seed.",
                             _object({"device": _NATIVE, "reference_run_id": _ID, "calibration_run_ids": _CALIBRATIONS,
                                      "geometry": _BUILD_GEOMETRY, "max_repairs": _COUNT, "request_id": _KEY},
                                     ("max_repairs", "request_id")),
                             _submit_design, _JOB, (*_BUILD_ROOTS, "audit"), lambda args: 1 + args["max_repairs"]),
    "rf_submit_model_audit": Tool("Queue an independent native geometry audit using a verified AEDT; no new solve.",
                                  _object({"run_id": _ID, "request_id": _KEY}, ("run_id", "request_id")),
                                  _submit_audit, _JOB, ("queue", "solver", "audit"), lambda args: 0),
    "rf_submit_repair": Tool("Queue a verified archive repair. Zero budget only re-evaluates the archive.",
                             _object({"run_id": _ID, "device": _NATIVE, "max_repairs": _COUNT, "request_id": _KEY},
                                     ("run_id", "max_repairs", "request_id")),
                             _submit_repair, _JOB, _BUILD_ROOTS, lambda args: args["max_repairs"]),
    "rf_tier1_card": Tool(
        "Default zero-cost card after every HFSS solve: passivity and reciprocity, contiguous matched band and in-band "
        "worst value per port, normalised impedance z=r+jx at the worst and centre samples with a direction, detuning "
        "with a constrained scaling candidate, a single-section port-side match candidate, optional far-field summary, "
        "and which Tier-2 tools (TDR, Jacobian SVD, Bode-Fano, L3 fields) are open with the reason. "
        "Band edges must be exported samples. Predictions are circuit level.",
        _object({"archive_dir": {"type": "string", "minLength": 1, "maxLength": 240},
                 "band_ghz": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                 "center_ghz": _POSITIVE, "reflection_limit_db": {"type": "number", "minimum": -60, "maximum": 0},
                 "ports": {"type": "array", "items": {"type": "integer", "minimum": 1}, "uniqueItems": True},
                 "eps_eff": {"type": "number", "minimum": 1, "maximum": 30},
                 "parameters": {"type": "object", "additionalProperties": {"type": "number"}},
                 "locked": {"type": "array", "items": {"type": "string"}},
                 "scale_locked": {"type": "array", "items": {"type": "string"}},
                 "scale_origins": {"type": "object", "additionalProperties": {"type": "number"}},
                 "split_limit_db": {"type": "number", "exclusiveMinimum": 0},
                 "include_port_side_match": {"type": "boolean"},
                 "allow_scaling": {"type": "boolean"},
                 "far_field_csv": {"type": "string", "minLength": 1, "maxLength": 240},
                 "device_length_mm": _POSITIVE, "solved_samples": {"type": "integer", "minimum": 0},
                 "free_parameters": {"type": "integer", "minimum": 0},
                 "rounds_without_progress": {"type": "integer", "minimum": 0},
                 "monotonicity_conflict": {"type": "boolean"}},
                ("archive_dir", "band_ghz", "center_ghz")),
        _tier1_card, {"validity": {"type": "object"}, "next_actions": {"type": "array"}}),
    "rf_radiation_brief": Tool(
        "Far-field summary from an exported HFSS CSV at one frequency: -3/-10 dB beamwidths, beam peak and centre "
        "offset, E/H symmetry, front-to-back ratio over a 30 deg back cone, radiation efficiency, and optional "
        "reflector spillover/illumination efficiency for a given half angle.",
        _object({"far_field_csv": {"type": "string", "minLength": 1, "maxLength": 240},
                 "e_plane_phi_deg": {"type": "number"}, "h_plane_phi_deg": {"type": "number"},
                 "reflector_half_angle_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 90}},
                ("far_field_csv",)),
        _radiation_brief, {"beam": {"type": "object"}}),
    "rf_frequency_scaling": Tool(
        "Constrained Maxwell frequency scaling: from the contiguous matched run belonging to the target band "
        "(withholding candidates when clipped at sweep edges unless allow_truncated=true), scale every "
        "parameter not listed in locked (substrate height, 50 ohm width, connector or screw positions) by "
        "f_observed/f_target and snap to the grid. Returns a candidate for a new HFSS solve.",
        _object({"archive_dir": {"type": "string", "minLength": 1, "maxLength": 240}, "target_center_ghz": _POSITIVE,
                 "parameters": {"type": "object", "additionalProperties": {"type": "number"}, "minProperties": 1},
                 "locked": {"type": "array", "items": {"type": "string"}},
                 "limit_db": {"type": "number", "minimum": -60, "maximum": 0},
                 "grid_mm": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                 "origins": {"type": "object", "additionalProperties": {"type": "number"}},
                 "allow_truncated": {"type": "boolean"}},
                ("archive_dir", "target_center_ghz", "parameters", "locked")),
        _frequency_scaling, {"status": {"type": "string"}}),
    "rf_stage_plan_create": Tool(
        "Freeze a bottom-up staged build plan: line -> unit -> device (dividers/couplers) or antenna_unit -> "
        "antenna_unit_mod -> antenna_array (antennas), with sma_launch and transition stages verified on their own "
        "before a device_with_sma or stacked_device. Each stage has a gate and opens only after prerequisites pass on HFSS.",
        _object({"plan_id": _STAGE_ID, "title": {"type": "string", "maxLength": 120},
                 "solve_budget": {"type": "integer", "minimum": 1, "maximum": 50},
                 "stages": {"type": "array", "minItems": 1, "maxItems": 16, "items": _object({
                     "id": _STAGE_ID, "kind": {"enum": ["line", "unit", "device", "sma_launch", "transition",
                                                        "device_with_sma", "stacked_device",
                                                        "antenna_unit", "antenna_unit_mod", "antenna_array"]},
                     "requires": {"type": "array", "items": _STAGE_ID, "uniqueItems": True},
                     "gate": {"type": "object"}, "note": {"type": "string", "maxLength": 240}},
                     ("id", "kind", "gate"))}},
                ("plan_id", "solve_budget", "stages")),
        _stage_plan_create, _STAGE_STATUS, ("staged",), lambda args: 0, self_submitting=True),
    "rf_stage_status": Tool("Read a staged plan: state of every stage, what blocks it, solves used, and the next action.",
                            _object({"plan_id": _STAGE_ID}, ("plan_id",)), _stage_status, _STAGE_STATUS),
    "rf_stage_submit": Tool(
        "Queue one HFSS solve for an open stage and append a versioned design/structural changelog entry. "
        "Pass a native device geometry, or a planar trace candidate with its frozen rules. Refused with STAGE_LOCKED while prerequisites fail.",
        _object({"plan_id": _STAGE_ID, "stage_id": _STAGE_ID, "request_id": _KEY, "geometry": _BUILD_GEOMETRY,
                 "candidate": {"type": "object"}, "rules": {"type": "object"},
                 "structural_change": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 240}, "maxItems": 12},
                 "change_rationale": {"type": "string", "maxLength": 400},
                 "derived_from": {"type": "array", "maxItems": 12, "items": _object({
                     "stage": _STAGE_ID,
                     "key": {"type": "string", "minLength": 1, "maxLength": 64},
                     "value_used": {"type": "number"},
                     "tol_pct": {"type": "number", "minimum": 0, "maximum": 100},
                 }, ("stage", "key", "value_used"))}},
                ("plan_id", "stage_id", "request_id")),
        _stage_submit, {**_JOB, "stage": {"type": "string"}, "next_action": {"type": "string"}},
        ("queue", "solver", "staged"), lambda args: 1, self_submitting=True),
    "rf_stage_settle": Tool(
        "After the stage's job completes: verify the archived model and Touchstone hashes and convergence, apply the "
        "gate on exported band samples, and report which stages open.",
        _object({"plan_id": _STAGE_ID, "stage_id": _STAGE_ID}, ("plan_id", "stage_id")),
        _stage_settle, _STAGE_REPORT, ("staged",), lambda args: 0, self_submitting=True),
    "rf_stage_register_external": Tool(
        "Gate an open stage on an external project (SMA launch, antenna unit, modified element, array, transition) "
        "and log its versioned structural change entry.",
        _object({"plan_id": _STAGE_ID, "stage_id": _STAGE_ID, "model": _REPO_PATH, "touchstone": _REPO_PATH,
                 "convergence_file": _REPO_PATH,
                 "structural_change": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 240}, "maxItems": 12},
                 "change_rationale": {"type": "string", "maxLength": 400},
                 "derived_from": {"type": "array", "maxItems": 12, "items": _object({
                     "stage": _STAGE_ID,
                     "key": {"type": "string", "minLength": 1, "maxLength": 64},
                     "value_used": {"type": "number"},
                     "tol_pct": {"type": "number", "minimum": 0, "maximum": 100},
                 }, ("stage", "key", "value_used"))}},
                ("plan_id", "stage_id", "model", "touchstone", "convergence_file")),
        _stage_register_external, _STAGE_REPORT, ("staged",), lambda args: 0, self_submitting=True),
    "rf_stage_gate_template": Tool(
        "Return a ready-to-use stage gate JSON template for 'line', 'through', 'divider', 'antenna_unit', or 'antenna_array'.",
        _object({
            "template": {"type": "string", "enum": ["line", "through", "divider", "antenna_unit", "antenna_array"]},
            "band_ghz": {"type": "array", "minItems": 2, "maxItems": 2, "items": _POSITIVE},
            "center_ghz": _POSITIVE,
            "length_mm": _POSITIVE,
            "er": {"type": "number", "minimum": 1},
            "target_ohm": _POSITIVE,
            "return_loss_db": _POSITIVE,
            "insertion_loss_db": _POSITIVE,
            "isolation_db": _POSITIVE,
            "imbalance_db": _POSITIVE,
            "phase_deg": _POSITIVE,
            "excess_loss_db": _POSITIVE,
            "z0_tolerance_pct": _POSITIVE,
            "ports": {"type": "array", "minItems": 2, "maxItems": 64, "items": {"type": "integer", "minimum": 1}},
            "mutual_coupling_db": _POSITIVE,
            "active_reflection_db": _POSITIVE,
        }, ("template", "band_ghz")),
        _stage_gate_template,
        {"template": {"type": "string"}, "gate": {"type": "object"}, "notes": {"type": "string"}},
    ),
    "rf_stage_handoff": Tool(
        "Quantities a passed stage hands on, e.g. the extracted Z0, effective permittivity and guided wavelength of a "
        "verified line, with the model and Touchstone they came from.",
        _object({"plan_id": _STAGE_ID, "stage_id": _STAGE_ID}, ("plan_id", "stage_id")),
        _stage_handoff, {"stage": {"type": "string"}, "derived": {"type": "object"}}),
    "rf_stage_workflow_audit": Tool(
        "Audit a staged design plan for bottom-up prerequisite ordering, no premature downstream submissions, "
        "complete version/structural change logs (design_changelog.jsonl / DESIGN_CHANGELOG.md), and HFSS evidence.",
        _object({"plan_id": _STAGE_ID, "require_structural_log": {"type": "boolean"}}, ("plan_id",)),
        _stage_workflow_audit,
        {"plan_id": {"type": "string"}, "passed": {"type": "boolean"}, "checks": {"type": "array"},
         "failed_checks": {"type": "array"}, "changelog_count": {"type": "integer"}}),
    "rf_job_status": Tool(
        "Read a job without changing its state. Pass wait_seconds (e.g. 30, max 45) to wait for a running HFSS solve/audit instead of empty polling. A completed job may fail RF constraints.",
        _object({
            "job_id": {"type": "string", "pattern": r"^j_[0-9a-f]{18}$(?![\s\S])"},
            "wait_seconds": {"type": "integer", "minimum": 0, "maximum": 45},
        }, ("job_id",)),
        _job_status,
        _JOB,
    ),
    "rf_design_assist": Tool(
        "Optional fused read-only RF design assistant. Actions & payload keys: "
        "(1) action='microstrip': {freq_ghz, z0_ohm (number or list) | width_mm/widths_mm | (z0e_ohm,z0o_ohm) | (length_mm,freqs_ghz), optional er,h_mm,t_mm,tand}; "
        "(2) action='preflight': {board_mm:[xmin,ymin,xmax,ymax], traces:[{name,width_mm,points}], ports:[{name,axis:'X'|'Y',x,y,width}], optional vias,resistors,lc} OR PlanarGraphIR {components,connections,ports}; "
        "(3) action='compile_topology': PlanarGraphIR ({components,connections,ports,vias?,via_fences?,resistors?,attach_sma_connectors?,substrate}) OR Solid3DIR ({name,ops,ports,fillet_edges_mm}) OR {template:'branchline'|'wilkinson'|'wilkinson_1to4'|'wilkinson_unequal'|'siw_bpf'|'coupled_line_bpf'|'hairpin_bpf'|'wr34_hplane_tee'|'waveguide_iris_filter', ...params} (2D/2.5D/3D STEP compiler, optional attach_sma_connectors/render_3d); "
        "(4) action='prescreen': 1D {n_ports:2..6, start_ghz, stop_ghz, points, elements:[...], optional bands, sweep, optimize}, 2.5D {geometry:{board_mm,traces,ports,...}, start_ghz, stop_ghz, points, optional substrate, bands, optimize:true|{max_evals}}, OR analytical initial-value synthesis {synthesize:'dual_band_unequal_wilkinson'|'dual_band_stub_unequal', f1_ghz, f2_ghz, power_ratio_p3_over_p2, optional variant, substrate, bands, include_geometry, prescreen_25d}; "
        "(5) action='diagnose': {touchstone_path|artifact_id, bands:[{name,band_ghz:[lo,hi],...gates}]} (active-trial HFSS Touchstone readout with isolation dips & physical alerts); "
        "(6) action='calibrate': {touchstone_path|artifact_id, geometry, bands, optional substrate} (HFSS-calibrated 2.5D Space-Mapping surrogate & candidate geometry sensitivity advice). "
        "Circuit/extrapolation outputs are advisory only, never HFSS verified.",
        _object({
            "action": {"type": "string", "enum": ["microstrip", "preflight", "compile_topology", "prescreen", "diagnose", "calibrate"]},
            "payload": {"type": "object"},
        }, ("action", "payload")),
        general_rf_tools.handle_design_assist,
        {"action": {"type": "string"}, "status": {"type": "string"}},
    ),
}


def tool_specs(policy=None, *, catalog=False):
    policy = ToolPolicy() if policy is None else policy
    blind = _blind_sandbox_active()
    bare = _blind_bare_active()
    result = []
    for name, tool in _TOOLS.items():
        if bare and name not in _BLIND_BARE_TOOLS:
            continue
        if not bare and blind and name not in _BLIND_SANDBOX_TOOLS:
            continue
        allowed = not tool.write_roots or policy.can_submit
        if catalog or allowed:
            item = {"name": name, "description": tool.description, "inputSchema": deepcopy(tool.input_schema),
                    "outputSchema": deepcopy(tool.output_schema)}
            if catalog:
                item.update(writeRoots=list(tool.write_roots), enabled=allowed)
            result.append(item)
    return result


def _normalize_lossless_json(obj):
    """Canonicalize negative zero (-0.0 -> 0.0) and numpy/tuple values for strict lossless JSON hosts."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return 0.0 if val == 0.0 else val
    if isinstance(obj, dict):
        return {k: _normalize_lossless_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_lossless_json(v) for v in obj]
    return obj


def invoke(name, arguments, *, policy=None):
    policy = ToolPolicy() if policy is None else policy
    if not isinstance(name, str) or name not in _TOOLS:
        raise _fail("UNKNOWN_TOOL", "Unknown RF tool", "name")
    if _blind_bare_active() and name not in _BLIND_BARE_TOOLS:
        raise _fail("RF_TOOL_SANDBOX_DENIED", f"Tool {name} is disabled inside bare blind ablation", "name")
    if _blind_sandbox_active() and name not in _BLIND_SANDBOX_TOOLS:
        raise _fail("RF_TOOL_SANDBOX_DENIED", f"Tool {name} is disabled inside blind sandbox", "name")
    tool = _TOOLS[name]
    if tool.write_roots and not policy.can_submit:
        raise _fail("RF_JOB_WRITE_DENIED", "The host has not authorized RF job submission")
    try:
        encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise _fail("INVALID_INPUT", "Arguments must be finite JSON values") from exc
    if len(encoded) > _MAX_INPUT:
        raise _fail("INVALID_INPUT", "Tool input exceeds 32 KiB")
    error = next(Draft202012Validator(tool.input_schema).iter_errors(arguments), None)
    if error is not None:
        raise _fail("INVALID_INPUT", error.message[:240], error.json_path)
    args = dict(arguments)
    for prop_name, schema in tool.input_schema["properties"].items():
        if prop_name in args and schema.get("type") == "integer":
            args[prop_name] = int(args[prop_name])
    if "geometry" in args:
        args["geometry"] = dict(args["geometry"], revision=int(args["geometry"]["revision"]))
    if tool.write_roots:
        solves = tool.solve_cost(args)
        if solves > policy.solve_budget:
            raise _fail("SOLVE_BUDGET_EXCEEDED", "Requested solves exceed the host budget", "max_repairs" if "max_repairs" in args else None)
    if tool.write_roots and tool.self_submitting:
        try:
            result = tool.handler(policy, **args)
        except jobs.RequestConflict as exc:
            raise _fail("REQUEST_ID_CONFLICT", str(exc), "request_id") from exc
        except jobs.BudgetExceeded as exc:
            raise _fail("SOLVE_BUDGET_EXCEEDED", str(exc)) from exc
    elif tool.write_roots:
        req_id = args.get("request_id") or f"req_{uuid.uuid4().hex[:12]}"
        kind, payload = tool.handler(policy, **args)
        try:
            submit_kwargs = {"request_id": req_id, "tool_budget": (policy.queue_scope, policy.solve_budget, solves)}
            if kind in ("m4_reproduce", "m4_trial"):
                submit_kwargs["timeout_s"] = 3600
            job = jobs.submit_job(kind, payload, **submit_kwargs)
        except jobs.RequestConflict as exc:
            raise _fail("REQUEST_ID_CONFLICT", str(exc), "request_id") from exc
        except jobs.BudgetExceeded as exc:
            raise _fail("SOLVE_BUDGET_EXCEEDED", str(exc)) from exc
        result = _job_output(job, include_result=False)
    else:
        result = tool.handler(policy, **args)
    result = _normalize_lossless_json(result)
    if not Draft202012Validator(tool.output_schema).is_valid(result):
        raise _fail("INVALID_RESULT", "The backend result does not satisfy the RF tool schema")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise _fail("INVALID_RESULT", "The backend returned a value outside the JSON result contract") from exc
    return result


def error_details(exc):
    if isinstance(exc, ToolError):
        return exc.error
    if isinstance(exc, FileNotFoundError):
        code, message = "ARTIFACT_NOT_FOUND", "The requested RF archive or result could not be found"
    elif isinstance(exc, sqlite3.OperationalError):
        return ToolError("QUEUE_UNAVAILABLE", "The RF queue is unavailable", retryable=True).error
    elif isinstance(exc, ValueError):
        code, message = "RF_INPUT_OR_EVIDENCE_REJECTED", str(exc)[:240]
    else:
        logging.exception("RF tool operation failed")
        code, message = "RF_INTERNAL_ERROR", "RF operation failed; see the host log"
    return ToolError(code, message).error


def tool_response(name, args, *, policy):
    try:
        return {"ok": True, "result": invoke(name, args, policy=policy)}
    except Exception as exc:
        return {"ok": False, "error": error_details(exc)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--catalog", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--read-only", action="store_true", help="Restrict this invocation to reading and calculation")
    parser.add_argument("command", nargs="?", choices=["list", "call"])
    parser.add_argument("name", nargs="?")
    opts = parser.parse_args(argv)
    try:
        policy = host_policy(read_only=opts.read_only)
        if opts.list or opts.catalog or opts.command == "list":
            print(json.dumps(tool_specs(policy, catalog=opts.catalog), ensure_ascii=True, allow_nan=False))
            return 0
        raw = sys.stdin.buffer.read(_MAX_INPUT + 1)
        if len(raw) > _MAX_INPUT:
            raise _fail("INVALID_INPUT", "Tool input exceeds 32 KiB")
        try:
            args = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object) if raw.strip() else {}
        except (ValueError, RecursionError) as exc:
            raise _fail("INVALID_INPUT", "Expected UTF-8 JSON with unique fields") from exc
        if opts.command == "call":
            name = opts.name
        else:
            if not isinstance(args, dict) or set(args) != {"name", "arguments"}:
                raise _fail("INVALID_INPUT", "Expected an object with name and arguments")
            name, args = args["name"], args["arguments"]
        response = tool_response(name, args, policy=policy)
    except Exception as exc:
        response = {"ok": False, "error": error_details(exc)}
    print(json.dumps(response, ensure_ascii=True, allow_nan=False))
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
