#!/usr/bin/env python3
"""Validate a registered HFSS run and recompute its feedback from the checked evidence."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

from compute_s4p_metrics import evaluate

PHASE0 = Path(__file__).resolve().parents[1]
ROOT = PHASE0.parent


class EvidenceError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise EvidenceError(code, message)


def read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    # JSON decoders may accept NaN or silently overflow an exponent to infinity.
    json.dumps(value, allow_nan=False)
    require(isinstance(value, dict), "INVALID_RECORD", f"{path.name}: object required")
    return value


def within(root: Path, name: str) -> Path:
    relative = Path(name)
    path = (root / relative).resolve()
    require(not relative.anchor and ".." not in relative.parts and path.is_relative_to(root.resolve()),
            "INVALID_PATH", "expected a relative path inside the registered dataset")
    return path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_schema(name: str, value: dict) -> None:
    try:
        from jsonschema import Draft202012Validator, FormatChecker
        from referencing import Registry, Resource
    except ImportError as exc:
        raise EvidenceError("DEPENDENCY_MISSING", "install phase0/requirements.txt in the tool interpreter") from exc
    schema = read(PHASE0 / "schemas" / f"{name}.schema.json")
    common = Resource.from_contents(read(PHASE0 / "schemas/common.schema.json"))
    registry = Registry().with_resource(urljoin(schema["$id"], "common.schema.json"), common)
    validator = Draft202012Validator(schema, registry=registry, format_checker=FormatChecker())
    error = next(validator.iter_errors(value), None)
    if error:
        raise EvidenceError("SCHEMA_INVALID", f"{name} {error.json_path}: {error.message}")


def checked_artifact(root: Path, item: dict, kind: str, suffix: str) -> Path:
    path = within(root, item["path"])
    require(path.suffix.lower() == suffix, "INVALID_PATH", f"{kind}: expected {suffix}")
    require(path.is_file(), f"{kind}_MISSING", item["path"])
    require(sha256(path) == item["sha256"], f"{kind}_HASH_MISMATCH", item["path"])
    return path


def check_protocol(design: dict, protocol: dict) -> None:
    band = protocol["frequency"]["target_band"]
    require(design["device_type"] == "branch_line_coupler" and
            design["evaluation_protocol_id"] == protocol["protocol_id"] and
            design["frequency_bands_ghz"] == [band], "PROTOCOL_MISMATCH", "device, band or protocol differs")
    expected = [{
        "metric": name, "operator": metric["direction"], "threshold": metric["threshold"],
        "unit": metric["unit"], "frequency_band_ghz": band, "evaluation": "worst_over_band",
    } for name, metric in protocol["metrics"].items()]
    by_name = lambda row: row["metric"]
    require(sorted(design["constraints"], key=by_name) == sorted(expected, key=by_name),
            "PROTOCOL_MISMATCH", "constraint set differs from frozen protocol")


def compute_report(design: dict, geometry: dict, result: dict, root: Path = ROOT) -> dict:
    for name, obj in (("DesignSpec", design), ("GeometrySpec", geometry), ("SimulationResult", result)):
        check_schema(name, obj)
        require(obj["data_origin"] == obj["provenance"]["source_kind"] == "fullwave_simulation",
                "SOURCE_MISMATCH", name)
    require(design["id"] == design["design_id"] == geometry["design_id"] == result["design_id"] and
            design["geometry_id"] == geometry["id"] == result["geometry_id"], "OBJECT_LINK_MISMATCH",
            "design and geometry references do not identify the same revision")
    protocol = read(PHASE0 / "evaluation_protocol.json")
    check_protocol(design, protocol)
    execution = result.get("execution", {})
    require(result["status"] == "completed" and result["mesh_convergence"] == "passed" and
            execution.get("solver_status") == "CONVERGED" and execution.get("data_validity") == "VALID",
            "SOLVE_INVALID", "completed, valid, converged HFSS run required")

    order = protocol["s_parameters"]["port_order"]
    ports = [{"port": i, "name": f"P{i}", "role": protocol["branchline_port_roles"][str(i)],
              "reference_ohm": protocol["s_parameters"]["reference_impedance_ohm"]} for i in order]
    require(design["ports"] == geometry["ports"] == result["ports"] == ports and
            execution.get("port_order") == order, "PORT_MAPPING_MISMATCH", "port names, roles, order or impedance differ")
    model, data = result["model_artifact"], result["touchstone"]
    model_path = checked_artifact(root, model, "MODEL", ".aedt")
    s4p = checked_artifact(root, data, "TOUCHSTONE", ".s4p")
    for obj in (design, geometry, result):
        prov = obj["provenance"]
        require((prov["project_path"], prov["project_sha256"]) == (model["path"], model["sha256"]),
                "MODEL_MISMATCH", "object provenance refers to another model")
    prov = result["provenance"]
    require((prov["data_path"], prov["data_sha256"]) == (data["path"], data["sha256"]),
            "TOUCHSTONE_MISMATCH", "result provenance refers to another export")
    for obj in (design, geometry):
        source = obj["provenance"]
        checked_artifact(root, {"path": source["data_path"], "sha256": source["data_sha256"]}, "SOURCE", ".json")

    # The seed HFSS archive provides independent solve evidence and design revision.
    summary = read(model_path.with_name("run_summary.json"))
    job = read(model_path.with_name("simulation_job.json"))
    payload = summary["design_payload"]
    require(summary["solved"] is True and summary["sweep_solved"] is True and
            summary["project_sha256"] == model["sha256"] and summary["touchstone_sha256"] == data["sha256"] and
            job["solver_status"] == "CONVERGED" and job["data_validity"] == "VALID" and
            job["solver_version"] == result["solver_version"] and job["backend"] == result["solver"] == "HFSS",
            "SOLVE_EVIDENCE_MISMATCH", "artifacts or solver metadata differ from the archived HFSS job")
    require(payload["design_id"] == design["id"] and payload["revision"] == geometry["revision"] and
            payload["topology"] == geometry["topology"], "MODEL_VERSION_MISMATCH", "geometry revision differs from HFSS run")
    substrate = payload["substrate"]
    solved_stackup = {
        "name": substrate["name"], "relative_permittivity": substrate["permittivity"],
        "loss_tangent": substrate["loss_tangent"], "thickness_mm": substrate["height_mm"],
        "copper_thickness_mm": substrate["copper_thickness_mm"],
    }
    require(design["substrate"] == solved_stackup and
            execution.get("copper_thickness_mm") == solved_stackup["copper_thickness_mm"],
            "MODEL_VERSION_MISMATCH", "design substrate or conductor thickness differs from HFSS run")
    archived_dimensions = payload["dimensions_mm"]
    parameter_map = {"series_arm_width": "series_arm_width_mm", "shunt_arm_width": "shunt_arm_width_mm",
                     "quarter_wave_length": "quarter_wave_length_mm", "port_feed_width": "port_feed_width_mm",
                     "series_arm_impedance": "series_arm_ohm", "shunt_arm_impedance": "shunt_arm_ohm"}
    require(set(geometry["parameters"]) == set(parameter_map) and all(
        geometry["parameters"][key]["value"] == archived_dimensions[field] and
        geometry["parameters"][key]["unit"] == field.rsplit("_", 1)[1]
        for key, field in parameter_map.items()), "MODEL_VERSION_MISMATCH", "dimensions differ from the solved model")
    require(all(payload["ports"][port["name"]]["role"] == port["role"] for port in ports),
            "PORT_MAPPING_MISMATCH", "port role differs from the solved model")
    source_ports = re.findall(r"^!\s*Port\[(\d+)\]\s*=\s*(\S+)\s*$", s4p.read_text(encoding="utf-8-sig"), re.M)
    require(source_ports == [(str(i), f"P{i}") for i in order], "PORT_MAPPING_MISMATCH",
            "port identifiers differ from HFSS Touchstone export")
    try:
        values = evaluate(s4p, tuple(protocol["frequency"]["target_band"]))
    except ValueError as exc:
        raise EvidenceError("INVALID_TOUCHSTONE", str(exc)) from exc
    require(values["frequency_points"] == result["frequency_points"] and
            values["frequency_range_ghz"] == result["frequency_range_ghz"] and
            values["format"] == design["units"]["s_parameter_format"] == protocol["s_parameters"]["format"],
            "SWEEP_MISMATCH", "export differs from declared sweep or representation")
    report = {
        "schema_version": result["schema_version"], "id": result["id"] + "__computed_feedback",
        "data_origin": result["data_origin"], "design_id": design["id"], "geometry_id": geometry["id"],
        "result_id": result["id"], "verified_by": "computed_from_touchstone", "metric_protocol": protocol["protocol_id"],
        "metrics": values["metrics"], "pvs": values["pvs"], "all_constraints_passed": values["all_constraints_passed"],
        "diagnoses": [], "proposed_actions": [], "provenance": dict(prov),
    }
    check_schema("FeedbackReport", report)
    return report


def verify_feedback(stored: dict, computed: dict) -> None:
    check_schema("FeedbackReport", stored)
    for field in ("design_id", "geometry_id", "result_id", "data_origin", "metric_protocol",
                  "verified_by", "all_constraints_passed", "provenance"):
        require(stored.get(field) == computed[field], "FEEDBACK_MISMATCH", field)
    require("pvs" in stored and math.isclose(stored["pvs"], computed["pvs"], rel_tol=1e-12, abs_tol=1e-12),
            "FEEDBACK_MISMATCH", "pvs")
    actual = sorted(stored["metrics"], key=lambda item: item["metric"])
    expected = sorted(computed["metrics"], key=lambda item: item["metric"])
    require(len(actual) == len(expected), "FEEDBACK_MISMATCH", "metric count")
    for left, right in zip(actual, expected):
        for field in ("metric", "threshold", "unit", "passed"):
            require(left[field] == right[field], "FEEDBACK_MISMATCH", field)
        for field in ("worst_value", "worst_frequency_ghz", "violation"):
            require(math.isclose(left[field], right[field], rel_tol=1e-9, abs_tol=1e-9), "FEEDBACK_MISMATCH", field)


def verify_trajectory(trajectory: dict, result: dict) -> None:
    require(trajectory["design_id"] == result["design_id"] and trajectory["baseline_result_id"] == result["id"],
            "TRAJECTORY_INVALID", "baseline link")
    events = trajectory["events"]
    require([e["type"] for e in events] == ["baseline_hfss_result", "controlled_fault", "repair_proposal"] and
            len({e.get("event_id") for e in events if e.get("event_id")}) == 3,
            "TRAJECTORY_INVALID", "seed trajectory requires three distinct ordered events")
    baseline, fault, repair = events
    require(baseline["result_id"] == result["id"] and baseline["status"] == "observed" and
            fault["status"] == "defined" and fault.get("fault_id") and fault.get("fault") and
            repair["status"] == "candidate" and repair.get("action") and
            repair["verification_status"] == "pending_hfss_resolve",
            "TRAJECTORY_INVALID", "seed trajectory documents a candidate repair awaiting HFSS")


def main() -> None:
    for entry in read(PHASE0 / "dataset_manifest.json")["records"]:
        def record(key):
            return read(within(PHASE0, entry[key]))
        result = record("simulation_result")
        computed = compute_report(record("design_spec"), record("geometry_spec"), result)
        verify_feedback(record("feedback_report"), computed)
        verify_trajectory(record("trajectory"), result)
        print(f"PASS {entry['case_id']}: four schemas, object links, HFSS sources, both hashes, recomputed feedback; trajectory pending HFSS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"FAIL: {exc}") from exc
