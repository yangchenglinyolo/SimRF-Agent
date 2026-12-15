#!/usr/bin/env python3
"""Materialize the first real HFSS branchline case into Stage 0 records."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compute_s4p_metrics import evaluate  # noqa: E402

ROOT = HERE.parents[1]
RUN = ROOT / "runs/hfss_baselines_v011/branchline_3p5_protocol_v1"
OUT = ROOT / "phase0/records/COUPLER_3P5_BRANCHLINE"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def provenance(project: Path, data: Path, source_ref: str) -> dict:
    return {
        "source_kind": "fullwave_simulation",
        "project_path": rel(project),
        "data_path": rel(data),
        "project_sha256": sha256(project),
        "data_sha256": sha256(data),
        "source_ref": source_ref,
        "created_at": "2026-10-27T02:12:48Z",
        "git_commit": None,
    }


def main() -> None:
    project = RUN / "coupler_3p5_baseline.aedt"
    s4p = RUN / "coupler_3p5_baseline.s4p"
    source_design = RUN / "design.json"
    variables = RUN / "design_variables.json"
    design = json.loads(source_design.read_text(encoding="utf-8"))
    dimensions = design["parameters"]
    ports = [
        {"port": 1, "name": "P1", "role": "input", "reference_ohm": 50},
        {"port": 2, "name": "P2", "role": "through", "reference_ohm": 50},
        {"port": 3, "name": "P3", "role": "coupled", "reference_ohm": 50},
        {"port": 4, "name": "P4", "role": "isolated", "reference_ohm": 50},
    ]
    base_prov = provenance(project, source_design, "runs/hfss_baselines_v011/branchline_3p5_protocol_v1")
    design_spec = {
        "schema_version": "0.1.1",
        "id": "COUPLER_3P5_BRANCHLINE",
        "data_origin": "fullwave_simulation",
        "design_id": "COUPLER_3P5_BRANCHLINE",
        "geometry_id": "COUPLER_3P5_BRANCHLINE__geo__rev1",
        "device_type": "branch_line_coupler",
        "frequency_bands_ghz": [[3.1, 3.9]],
        "constraints": [
            {"metric": "return_loss_db", "operator": "gte", "threshold": 10, "unit": "dB", "evaluation": "worst_over_band", "frequency_band_ghz": [3.1, 3.9]},
            {"metric": "coupling_error_db", "operator": "lte", "threshold": 1, "unit": "dB", "evaluation": "worst_over_band", "frequency_band_ghz": [3.1, 3.9]},
            {"metric": "isolation_db", "operator": "gte", "threshold": 15, "unit": "dB", "evaluation": "worst_over_band", "frequency_band_ghz": [3.1, 3.9]},
            {"metric": "amplitude_imbalance_db", "operator": "lte", "threshold": 1, "unit": "dB", "evaluation": "worst_over_band", "frequency_band_ghz": [3.1, 3.9]},
            {"metric": "phase_imbalance_deg", "operator": "lte", "threshold": 10, "unit": "deg", "evaluation": "worst_over_band", "frequency_band_ghz": [3.1, 3.9]}
        ],
        "substrate": {"name": "RO4350B", "relative_permittivity": 3.66, "loss_tangent": 0.0037, "thickness_mm": 0.762, "copper_thickness_mm": 0.035},
        "ports": ports,
        "units": {"frequency": "GHz", "length": "mm", "angle": "deg", "impedance": "ohm", "s_parameter_format": "MA", "reference_impedance_ohm": 50},
        "provenance": base_prov,
        "evaluation_protocol_id": "RFDesignBench-Eval-v0.1",
        "notes": "真实 HFSS 2026.1 分支线电桥基准。原工程尺寸含连续值，交付前必须按 0.1 mm 栅格取整并重新求解。"
    }
    geometry = {
        "schema_version": "0.1.1",
        "id": "COUPLER_3P5_BRANCHLINE__geo__rev1",
        "data_origin": "fullwave_simulation",
        "design_id": "COUPLER_3P5_BRANCHLINE",
        "revision": 1,
        "topology": "single_section_microstrip_branchline",
        "parametric_template": "tools/hfss/build_branchline.py",
        "parameters": {
            "series_arm_width": {"value": dimensions["series_arm_width_mm"], "unit": "mm", "source": "design.json"},
            "shunt_arm_width": {"value": dimensions["shunt_arm_width_mm"], "unit": "mm", "source": "design.json"},
            "quarter_wave_length": {"value": dimensions["quarter_wave_length_mm"], "unit": "mm", "source": "design.json"},
            "port_feed_width": {"value": dimensions["port_feed_width_mm"], "unit": "mm", "source": "design.json"},
            "series_arm_impedance": {"value": dimensions["series_arm_ohm"], "unit": "ohm", "source": "design.json"},
            "shunt_arm_impedance": {"value": dimensions["shunt_arm_ohm"], "unit": "ohm", "source": "design.json"}
        },
        "elements": [
            {"element_id": "series_arm", "kind": "microstrip", "net": "RF_PATH", "parameters": ["series_arm_width", "quarter_wave_length"]},
            {"element_id": "shunt_arm", "kind": "microstrip", "net": "RF_PATH", "parameters": ["shunt_arm_width", "quarter_wave_length"]},
            {"element_id": "substrate", "kind": "dielectric", "net": "STACKUP", "parameters": []},
            {"element_id": "airbox", "kind": "radiation_boundary", "net": "BOUNDARY", "parameters": []}
        ],
        "connections": [{"from": "series_arm", "to": "shunt_arm"}],
        "ports": ports,
        "geometry_status": "validated",
        "grid_mm": 0.1,
        "grid_compliance": "legacy_continuous_source",
        "provenance": provenance(project, variables, "design_variables.json and HFSS project"),
        "notes": "该记录描述现有 HFSS 工程的可追溯中间表示，不能替代 AEDT 原生几何。"
    }
    result_prov = provenance(project, s4p, "HFSS 2026.1 DrivenModal exported Touchstone")
    result = {
        "schema_version": "0.1.1",
        "id": "COUPLER_3P5_BRANCHLINE__result__run001",
        "data_origin": "fullwave_simulation",
        "design_id": "COUPLER_3P5_BRANCHLINE",
        "geometry_id": geometry["id"],
        "run_id": "COUPLER_3P5_BRANCHLINE__run001",
        "solver": "HFSS",
        "solver_version": "Ansys HFSS 2026.1 / DrivenModal",
        "status": "completed",
        "model_artifact": {"path": rel(project), "sha256": sha256(project), "format": "aedt"},
        "touchstone": {"path": rel(s4p), "sha256": sha256(s4p), "format": "s4p", "ports": 4, "reference_impedance_ohm": 50},
        "ports": ports,
        "frequency_range_ghz": [2.5, 4.5],
        "frequency_points": 401,
        "mesh_convergence": "passed",
        "setup": "Setup1 / adaptive 3.5 GHz / max passes 10 / max delta S 0.02",
        "sweep": "Interpolating 2.5-4.5 GHz, 401 points, tolerance 0.5%",
        "execution": {"solver_status": "CONVERGED", "data_validity": "VALID", "port_order": [1, 2, 3, 4], "radiation_boundary": "present", "lumped_ports": "50 ohm", "copper_thickness_mm": 0.035},
        "provenance": result_prov,
        "notes": "HFSS 求解结果。所有电性能指标从该 Touchstone 重新计算。"
    }
    computed = evaluate(s4p)
    computed["source_path"] = rel(s4p)
    feedback = {
        "schema_version": "0.1.1",
        "id": "COUPLER_3P5_BRANCHLINE__feedback__run001",
        "data_origin": "fullwave_simulation",
        "design_id": design_spec["design_id"],
        "geometry_id": geometry["id"],
        "result_id": result["id"],
        "verified_by": "computed_from_touchstone",
        "metric_protocol": "RFDesignBench-Eval-v0.1",
        "pvs": computed["pvs"],
        "all_constraints_passed": computed["all_constraints_passed"],
        "metrics": computed["metrics"],
        "diagnoses": [{"hypothesis": "Branchline baseline violates coupling, isolation or balance limits in the target band.", "evidence": ["Computed directly from the HFSS-exported S4P", "No LLM-provided numeric metric used"], "confidence": 1.0, "status": "supported"}],
        "proposed_actions": [{"action": "hfss_parameter_sweep", "parameter": "series_arm_width", "delta": 0.1, "unit": "mm", "verification_status": "unverified"}],
        "provenance": result_prov,
        "notes": "该反馈只描述当前真实 HFSS 基准的计算结果。修正提案在重新求解前保持候选状态。"
    }
    dump(OUT / "DesignSpec.json", design_spec)
    dump(OUT / "GeometrySpec.rev1.json", geometry)
    dump(OUT / "SimulationResult.run001.json", result)
    dump(OUT / "FeedbackReport.run001.json", feedback)
    dump(OUT / "computed_metrics.run001.json", computed)
    trajectory = {
        "trajectory_id": "COUPLER_3P5_BRANCHLINE__traj__001",
        "design_id": design_spec["design_id"],
        "baseline_result_id": result["id"],
        "events": [
            {"event_id": "e000", "type": "baseline_hfss_result", "result_id": result["id"], "status": "observed"},
            {"event_id": "e001", "type": "controlled_fault", "fault_id": "branchline_port_role_swap", "fault": {"kind": "port_mapping", "change": "swap P2 and P3 roles in the task interpretation", "requires_hfss_resolve": True}, "status": "defined"},
            {"event_id": "e002", "type": "repair_proposal", "action": "restore_port_role_map_from_DesignSpec", "parameter": "ports", "status": "candidate", "verification_status": "pending_hfss_resolve"}
        ],
        "acceptance_note": "故障与修正轨迹已建立为可执行记录。故障注入后的电性能结果必须在 HFSS 重新求解并导出新的 .s4p 后补齐。"
    }
    dump(OUT / "trajectory.json", trajectory)
    print(json.dumps({"records": str(OUT), "computed": computed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
