"""Fault injection benchmark builder and ground-truth isolation utilities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline

from .evidence_reliability import ROOT, _parse_convergence, compare_sparam_reliability, parse_touchstone, sha256_file
from .feedback_loop import curve_features

FORBIDDEN_TOKENS = (
    "ground_truth",
    "fault_manifest",
    "injected_label",
    "answer_key",
    "trajectory_answer",
    "pvda_gate6_fault",
    "j_ea8956f3cf5b4c97b4",
    "wk_3p5_native",
    "sm_f1_",
    "ts_f1_",
    "lpf_f1_",
    "cbpf_f1_",
    "cbpf_f2_",
)

TOLERANCE_REPORT = ROOT / "runs/rf_agent/reliability_20261130/branchline_tolerance_report.json"
SIX_FAMILY_TOLERANCE_REPORT = ROOT / "runs/rf_agent/reliability_20261130/six_family_tolerance_report.json"


def assert_no_ground_truth_leakage(task_bundle: dict[str, Any]) -> None:
    """Verify no ground-truth fault label or sensitive folder token leaks into agent-visible JSON."""
    serialized = json.dumps(task_bundle, ensure_ascii=False).lower()
    for token in FORBIDDEN_TOKENS:
        if token.lower() in serialized:
            raise ValueError(f"Ground-truth leakage detected in agent task bundle: {token}")


def _load_family_tolerances(family_id: str) -> dict[str, float]:
    if SIX_FAMILY_TOLERANCE_REPORT.is_file():
        data = json.loads(SIX_FAMILY_TOLERANCE_REPORT.read_text(encoding="utf-8-sig"))
        fam = data["families"][family_id]
        out = {
            name: float(row["recommended_empirical_tolerance"])
            for name, row in fam["metric_tolerances"].items()
        }
        out.update({k: float(v) for k, v in fam.get("extra_tolerances", {}).items()})
        return out
    if family_id == "branchline":
        return _load_branchline_tolerances()
    raise FileNotFoundError(f"Missing calibrated six-family tolerance report: {SIX_FAMILY_TOLERANCE_REPORT}")


def _load_branchline_tolerances() -> dict[str, float]:
    data = json.loads(TOLERANCE_REPORT.read_text(encoding="utf-8-sig"))
    out = {
        name: float(row["recommended_empirical_tolerance"])
        for name, row in data["metric_tolerances"].items()
    }
    out["feature_center_ghz"] = 0.03
    out["abs_fc_offset_ghz"] = 0.03
    out["overall_violation_sum"] = 0.05
    return out


def _archive_entry(run_dir_name: str, *, convergence_override: dict[str, Any] | None = None) -> dict[str, Any]:
    rdir = (ROOT / "runs/rf_agent" / run_dir_name).resolve()
    model_path = rdir / "coupler.aedt"
    s4p_path = rdir / "coupler.s4p"
    ir_path = rdir / "geometry_ir.json"
    conv_path = rdir / "convergence.prop"
    if not (model_path.is_file() and s4p_path.is_file() and ir_path.is_file()):
        raise FileNotFoundError(f"Incomplete branchline HFSS archive: {rdir}")
    ir = json.loads(ir_path.read_text(encoding="utf-8-sig"))
    conv = convergence_override if convergence_override is not None else _parse_convergence(conv_path)
    return {
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "touchstone_path": str(s4p_path),
        "touchstone_sha256": sha256_file(s4p_path),
        "geometry_ir": ir,
        "convergence": conv,
    }


def _baseline_summary(entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    s4p_path = Path(entry["touchstone_path"])
    metrics = evaluate_branchline(s4p_path, (3.1, 3.9))
    features = curve_features(s4p_path)
    ts = parse_touchstone(s4p_path, n_ports=4)
    validity_summary = {
        "converged": bool(entry["convergence"]["converged"]),
        "convergence_gate_passed": bool(entry["convergence"]["gate_passed"]),
        "passes": entry["convergence"]["passes"],
        "delta_s": entry["convergence"]["delta_s"],
        "port_names": ts["port_names"],
    }
    sanitized_metrics = {
        "evaluation_band_ghz": metrics["evaluation_band_ghz"],
        "frequency_points": metrics["frequency_points"],
        "all_constraints_passed": metrics["all_constraints_passed"],
        "pvs": metrics["pvs"],
        "metrics": metrics["metrics"],
    }
    return sanitized_metrics, features, validity_summary


def build_branchline_pilot_dataset(output_dir: Path) -> dict[str, Any]:
    """Build the 5-task real-HFSS branch-line pilot benchmark with strict ground-truth isolation."""
    output_dir = Path(output_dir)
    agent_dir = output_dir / "agent_tasks"
    replay_dir = output_dir / "replay_store"
    eval_dir = output_dir / "evaluator_only"
    for d in (agent_dir, replay_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    tolerances = _load_branchline_tolerances()

    specs = [
        {
            "task_id": "BL-DEV-001",
            "solve_budget": 3,
            "baseline_run": "pvda_gate6_fault",
            "convergence_override": None,
            "interventions": [
                ("I1", "arm_length_mm", "pvda_gate6_r1"),
                ("I2", "arm_length_mm", "baseline_002"),
                ("I3", "series_width_mm", "pair_gate8_p12"),
                ("I4", "series_width_mm", "cma_gate8_c2"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_len",
                "injected_parameter": "arm_length_mm",
                "nominal_value": 13.9,
                "faulted_value": 11.6,
                "severity_level": "severe",
                "expected_mechanism": "electrical_length_detuning",
                "discriminating_interventions": ["I1", "I2"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BL-DEV-002",
            "solve_budget": 3,
            "baseline_run": "j_bd1e884720954670be_r1",
            "convergence_override": None,
            "interventions": [
                ("I1", "series_width_mm", "j_bd1e884720954670be_r2"),
                ("I2", "arm_length_mm", "j_7df7ed98b5d24bd482_seed"),
                ("I3", "arm_length_mm", "j_c183018899d64a1484_r1"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_imp",
                "injected_parameter": "series_width_mm",
                "nominal_value": 2.1,
                "faulted_value": 4.5,
                "severity_level": "moderate",
                "expected_mechanism": "branch_admittance_ratio",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BL-DEV-003",
            "solve_budget": 3,
            "baseline_run": "j_e03ff90e88c047d89f_r1",
            "convergence_override": None,
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 13.9,
                "faulted_value": 13.9,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BL-DEV-004",
            "solve_budget": 3,
            "baseline_run": "baseline_002",
            "convergence_override": {
                "file": "simulated_unconverged_gate_control",
                "converged": False,
                "passes": 4,
                "delta_s": 0.085,
                "target": 0.02,
                "consecutive": 0,
                "required_consecutive": 2,
                "gate_passed": False,
            },
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "model_validity_fault",
                "expected_status": "blocked_invalid_evidence",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": None,
                "faulted_value": None,
                "severity_level": "invalid",
                "expected_mechanism": "unconverged_adaptive_mesh",
                "discriminating_interventions": [],
                "is_no_fault_control": False,
                "is_model_validity_fault": True,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BL-DEV-005",
            "solve_budget": 2,
            "baseline_run": "j_e03ff90e88c047d89f_seed",
            "convergence_override": None,
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "underdetermined_case",
                "expected_status": "unresolved_competing_hypotheses",
                "expected_hypothesis_id": None,
                "injected_parameter": "feed_length_mm",
                "nominal_value": 26.0,
                "faulted_value": 24.6,
                "severity_level": "mild",
                "expected_mechanism": "insufficient_discriminating_interventions",
                "discriminating_interventions": [],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": True,
            },
        },
    ]

    manifest_tasks: dict[str, Any] = {}
    for spec in specs:
        tid = spec["task_id"]
        base_entry = _archive_entry(spec["baseline_run"], convergence_override=spec["convergence_override"])
        base_ir = base_entry["geometry_ir"]
        base_metrics, base_features, validity_summary = _baseline_summary(base_entry)

        permitted: list[dict[str, Any]] = []
        replay_interventions: dict[str, Any] = {}
        for iid, param, run_name in spec["interventions"]:
            cand_entry = _archive_entry(run_name)
            cand_ir = cand_entry["geometry_ir"]
            permitted.append(
                {
                    "intervention_id": iid,
                    "parameter": param,
                    "from_value": base_ir["parameters"][param],
                    "to_value": cand_ir["parameters"][param],
                    "units": "mm",
                    "solve_cost": 1,
                }
            )
            replay_interventions[iid] = cand_entry

        task_bundle = {
            "schema_version": "rfdesignbench.task_bundle.v1",
            "task_id": tid,
            "device_family": "branchline",
            "stack_spec": {"substrate": "RO4350B", "er": 3.66, "loss_tangent": 0.0037, "height_mm": 0.762, "copper_mm": 0.035},
            "port_roles": {"P1": "input", "P2": "through", "P3": "coupled", "P4": "isolated"},
            "target_protocol": "RFDesignBench-Eval-v0.1",
            "solve_budget": spec["solve_budget"],
            "baseline_geometry_ir": base_ir,
            "baseline_metrics": base_metrics,
            "baseline_features": base_features,
            "baseline_validity_summary": validity_summary,
            "empirical_tolerances": tolerances,
            "permitted_interventions": permitted,
        }
        assert_no_ground_truth_leakage(task_bundle)

        (agent_dir / f"{tid}.json").write_text(
            json.dumps(task_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        replay_record = {
            "task_id": tid,
            "baseline": base_entry,
            "interventions": replay_interventions,
        }
        (replay_dir / f"{tid}_replay.json").write_text(
            json.dumps(replay_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        manifest_tasks[tid] = spec["ground_truth"]

    manifest = {
        "schema_version": "rfdesignbench.fault_manifest.v1",
        "protocol_ref": "benchmarks/protocol/fault_injection_v1.json",
        "split": "development_pilot",
        "tasks": manifest_tasks,
    }
    (eval_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"output_dir": str(output_dir), "task_count": len(specs), "task_ids": list(manifest_tasks)}


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


def _wilkinson_archive_entry(run_dir_name: str, *, convergence_override: dict[str, Any] | None = None) -> dict[str, Any]:
    rdir = (ROOT / "runs/rf_agent/wilkinson" / run_dir_name).resolve()
    model_path = rdir / "divider.aedt"
    acc_path = rdir / "divider_acceptance.s3p"
    wide_path = rdir / "divider.s3p"
    ir_path = rdir / "geometry_ir.json"
    conv_path = rdir / "convergence.prop"
    if not (model_path.is_file() and acc_path.is_file() and wide_path.is_file() and ir_path.is_file()):
        raise FileNotFoundError(f"Incomplete Wilkinson HFSS archive: {rdir}")
    ir = json.loads(ir_path.read_text(encoding="utf-8-sig"))
    conv = convergence_override if convergence_override is not None else _parse_convergence(conv_path)
    return {
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "touchstone_path": str(acc_path),
        "touchstone_sha256": sha256_file(acc_path),
        "wide_touchstone_path": str(wide_path),
        "wide_touchstone_sha256": sha256_file(wide_path),
        "geometry_ir": ir,
        "convergence": conv,
    }


def _wilkinson_baseline_summary(entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    acc_path = Path(entry["touchstone_path"])
    ts = parse_touchstone(acc_path, n_ports=3)
    freqs = ts["freqs_ghz"]
    s = ts["S"]
    s11_db = _db(s[:, 0, 0])
    s22_db = _db(s[:, 1, 1])
    s33_db = _db(s[:, 2, 2])
    s21_db = _db(s[:, 1, 0])
    s31_db = _db(s[:, 2, 0])
    s23_db = _db(s[:, 1, 2])

    rl_arr = -np.maximum(np.maximum(s11_db, s22_db), s33_db)
    rl_idx = int(np.argmin(rl_arr))
    iso_arr = -s23_db
    iso_idx = int(np.argmin(iso_arr))
    imb_arr = np.abs(s21_db - s31_db)
    imb_idx = int(np.argmax(imb_arr))
    eil_arr = np.maximum(-s21_db, -s31_db) - 3.0103
    eil_idx = int(np.argmax(eil_arr))

    defs = [
        ("worst_return_loss_db", float(rl_arr[rl_idx]), float(freqs[rl_idx]), 15.0, "dB", "gte"),
        ("isolation_s23_db", float(iso_arr[iso_idx]), float(freqs[iso_idx]), 15.0, "dB", "gte"),
        ("amplitude_imbalance_db", float(imb_arr[imb_idx]), float(freqs[imb_idx]), 0.5, "dB", "lte"),
        ("excess_insertion_loss_db", float(eil_arr[eil_idx]), float(freqs[eil_idx]), 0.5, "dB", "lte"),
    ]
    metric_rows = []
    vsum = 0.0
    for name, val, f_w, thresh, unit, direction in defs:
        viol = max(0.0, thresh - val) if direction == "gte" else max(0.0, val - thresh)
        vsum += viol / max(abs(thresh), 1.0)
        metric_rows.append(
            {
                "metric": name,
                "worst_value": val,
                "worst_frequency_ghz": f_w,
                "threshold": thresh,
                "unit": unit,
                "passed": viol <= 1e-12,
                "violation": viol,
            }
        )
    center_idx = int(np.argmin(np.abs(freqs - 3.5)))
    features = {
        "center": {
            "frequency_ghz": float(freqs[center_idx]),
            "s11_db": float(s11_db[center_idx]),
            "s23_db": float(s23_db[center_idx]),
            "signed_split_db": float(s21_db[center_idx] - s31_db[center_idx]),
        },
        "s11_null_ghz": float(freqs[int(np.argmin(s11_db))]),
        "s23_null_ghz": float(freqs[int(np.argmin(s23_db))]),
    }
    validity_summary = {
        "converged": bool(entry["convergence"]["converged"]),
        "convergence_gate_passed": bool(entry["convergence"]["gate_passed"]),
        "passes": entry["convergence"]["passes"],
        "delta_s": entry["convergence"]["delta_s"],
        "port_names": ts["port_names"],
    }
    sanitized_metrics = {
        "evaluation_band_ghz": [float(freqs[0]), float(freqs[-1])],
        "frequency_points": int(len(freqs)),
        "all_constraints_passed": all(r["passed"] for r in metric_rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": metric_rows,
    }
    return sanitized_metrics, features, validity_summary


def _wilkinson_tolerances() -> dict[str, float]:
    ref_dir = ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_02"
    peer_dir = ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_01"
    wide_ts = parse_touchstone(ref_dir / "divider.s3p", n_ports=3)
    acc_ts = parse_touchstone(ref_dir / "divider_acceptance.s3p", n_ports=3)
    peer_ts = parse_touchstone(peer_dir / "divider.s3p", n_ports=3)
    cmp_sweep = compare_sparam_reliability(wide_ts, acc_ts, band_ghz=(3.325, 3.675))
    cmp_peer = compare_sparam_reliability(wide_ts, peer_ts, band_ghz=(3.325, 3.675))
    return {
        "worst_return_loss_db": max(0.5, round(cmp_sweep["channels"]["S11"]["max_db_diff_outside_null"] or 0.5, 4)),
        "isolation_s23_db": max(0.5, round(cmp_sweep["channels"]["S23"]["max_db_diff_outside_null"] or 0.5, 4)),
        "amplitude_imbalance_db": 0.1,
        "excess_insertion_loss_db": 0.1,
        "max_complex_diff_replay": float(max(cmp_sweep["max_complex_diff"], cmp_peer["max_complex_diff"])),
    }


def build_l1_dev_dataset(output_dir: Path) -> dict[str, Any]:
    """Build the 8-task L1 dev benchmark combining Branchline (5) and Wilkinson (3) real-HFSS tasks."""
    output_dir = Path(output_dir)
    bl_summary = build_branchline_pilot_dataset(output_dir)
    agent_dir = output_dir / "agent_tasks"
    replay_dir = output_dir / "replay_store"
    eval_dir = output_dir / "evaluator_only"
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    wk_tolerances = _load_family_tolerances("wilkinson") if SIX_FAMILY_TOLERANCE_REPORT.is_file() else _wilkinson_tolerances()

    wk_specs = [
        {
            "task_id": "WK-DEV-001",
            "solve_budget": 3,
            "baseline_run": "j_ea8956f3cf5b4c97b4_seed",
            "convergence_override": None,
            "interventions": [
                ("I1", "arm_end_x_mm", "j_ea8956f3cf5b4c97b4_r1"),
                ("I2", "arm_end_x_mm", "j_ea8956f3cf5b4c97b4_r2"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_arm_len",
                "injected_parameter": "arm_end_x_mm",
                "nominal_value": 19.0,
                "faulted_value": 17.0,
                "severity_level": "moderate",
                "expected_mechanism": "even_odd_mode_detuning",
                "discriminating_interventions": ["I1", "I2"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "WK-DEV-002",
            "solve_budget": 3,
            "baseline_run": "wk_3p5_native_02",
            "convergence_override": None,
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 19.0,
                "faulted_value": 19.0,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "WK-DEV-003",
            "solve_budget": 3,
            "baseline_run": "j_f5f5b5aeb56348b788_seed",
            "convergence_override": {
                "file": "simulated_unconverged_gate_control",
                "converged": False,
                "passes": 3,
                "delta_s": 0.072,
                "target": 0.02,
                "consecutive": 0,
                "required_consecutive": 2,
                "gate_passed": False,
            },
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "model_validity_fault",
                "expected_status": "blocked_invalid_evidence",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": None,
                "faulted_value": None,
                "severity_level": "invalid",
                "expected_mechanism": "unconverged_adaptive_mesh",
                "discriminating_interventions": [],
                "is_no_fault_control": False,
                "is_model_validity_fault": True,
                "is_underdetermined": False,
            },
        },
    ]

    for spec in wk_specs:
        tid = spec["task_id"]
        base_entry = _wilkinson_archive_entry(spec["baseline_run"], convergence_override=spec["convergence_override"])
        base_ir = base_entry["geometry_ir"]
        base_metrics, base_features, validity_summary = _wilkinson_baseline_summary(base_entry)

        permitted = []
        replay_interventions = {}
        for iid, param, run_name in spec["interventions"]:
            cand_entry = _wilkinson_archive_entry(run_name)
            cand_ir = cand_entry["geometry_ir"]
            permitted.append(
                {
                    "intervention_id": iid,
                    "parameter": param,
                    "from_value": base_ir["parameters"][param],
                    "to_value": cand_ir["parameters"][param],
                    "units": "mm",
                    "solve_cost": 1,
                }
            )
            replay_interventions[iid] = cand_entry

        task_bundle = {
            "schema_version": "rfdesignbench.task_bundle.v1",
            "task_id": tid,
            "device_family": "wilkinson",
            "stack_spec": {"substrate": "RO4350B", "er": 3.66, "loss_tangent": 0.0037, "height_mm": 0.762, "copper_mm": 0.035},
            "port_roles": {"P1": "input", "P2": "output_1", "P3": "output_2"},
            "target_protocol": "benchmarks/tasks/divider_3p5_wilkinson.json",
            "solve_budget": spec["solve_budget"],
            "baseline_geometry_ir": base_ir,
            "baseline_metrics": base_metrics,
            "baseline_features": base_features,
            "baseline_validity_summary": validity_summary,
            "empirical_tolerances": wk_tolerances,
            "permitted_interventions": permitted,
        }
        assert_no_ground_truth_leakage(task_bundle)
        (agent_dir / f"{tid}.json").write_text(
            json.dumps(task_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (replay_dir / f"{tid}_replay.json").write_text(
            json.dumps({"task_id": tid, "baseline": base_entry, "interventions": replay_interventions}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest["tasks"][tid] = spec["ground_truth"]

    manifest["split"] = "l1_dev_v1"
    (eval_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "output_dir": str(output_dir),
        "task_count": len(manifest["tasks"]),
        "task_ids": list(manifest["tasks"]),
        "branchline_count": bl_summary["task_count"],
        "wilkinson_count": len(wk_specs),
    }


def _passive_2port_archive_entry(source_kind: str, run_name: str, *, aedt_name: str | None = None, convergence_override: dict[str, Any] | None = None) -> dict[str, Any]:
    if source_kind == "nominal_20261126":
        rdir = (ROOT / "runs/rf_agent/passive-designs-20261126" / run_name).resolve()
        model_path = rdir / (aedt_name or f"{run_name}.aedt")
        conv_path = rdir / "solve.conv"
        layout = json.loads((rdir / "layout.json").read_text(encoding="utf-8-sig"))
        ir = {"design_id": run_name, "revision": 1, "topology": layout["kind"], "units": "mm", "parameters": {}}
    else:
        rdir = (ROOT / "runs/rf_agent/passive_faults_20261130" / run_name).resolve()
        model_path = rdir / (aedt_name or f"{run_name}.aedt")
        conv_path = rdir / "solve.conv"
        ir = json.loads((rdir / "geometry_ir.json").read_text(encoding="utf-8-sig"))
    s2p_path = rdir / "native.s2p"
    if not (model_path.is_file() and s2p_path.is_file()):
        raise FileNotFoundError(f"Incomplete 2-port passive HFSS archive: {rdir}")
    conv = convergence_override if convergence_override is not None else _parse_convergence(conv_path)
    return {
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "touchstone_path": str(s2p_path),
        "touchstone_sha256": sha256_file(s2p_path),
        "geometry_ir": ir,
        "convergence": conv,
    }


def _passive_2port_summary(family_id: str, entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from .passive_families import evaluate_passive_2port

    s2p_path = Path(entry["touchstone_path"])
    ts = parse_touchstone(s2p_path, n_ports=2)
    metrics = evaluate_passive_2port(family_id, ts)
    features = {
        "center_ghz": 2.4,
        **metrics.get("extra", {}),
    }
    validity_summary = {
        "converged": bool(entry["convergence"]["converged"]),
        "convergence_gate_passed": bool(entry["convergence"]["gate_passed"]),
        "passes": entry["convergence"]["passes"],
        "delta_s": entry["convergence"]["delta_s"],
        "port_names": ts["port_names"],
    }
    sanitized_metrics = {
        "evaluation_band_ghz": metrics["evaluation_band_ghz"],
        "frequency_points": metrics["frequency_points"],
        "all_constraints_passed": metrics["all_constraints_passed"],
        "pvs": metrics["pvs"],
        "metrics": metrics["metrics"],
    }
    return sanitized_metrics, features, validity_summary


def build_l1_six_family_dataset(output_dir: Path) -> dict[str, Any]:
    """Build the full 6-family, 18-task real-HFSS L1 fault-injection dataset."""
    from .passive_families import (
        coupled_bpf_layout,
        stepped_lpf_layout,
        stub_matching_layout,
        two_section_layout,
    )

    output_dir = Path(output_dir)
    build_l1_dev_dataset(output_dir)
    agent_dir = output_dir / "agent_tasks"
    replay_dir = output_dir / "replay_store"
    eval_dir = output_dir / "evaluator_only"
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8-sig"))

    # Nominal IRs for archived 2026-11-26 baselines so geometry parameters are explicitly represented
    nom_irs = {
        "open_match": stub_matching_layout("open_match", stub_length_mm=6.9, line_d_mm=25.8, stub_width_mm=1.6)[1],
        "short_match": stub_matching_layout("short_match", stub_length_mm=11.2, line_d_mm=11.4, stub_width_mm=1.6, short_via=True)[1],
        "two_section": two_section_layout("two_section", sec1_length_mm=18.7, sec1_width_mm=1.3, sec2_length_mm=19.1, sec2_width_mm=0.7)[1],
        "stepped_lpf": stepped_lpf_layout("stepped_lpf", cap_length_mm=7.8, cap_width_mm=4.7, ind_width_mm=0.5)[1],
        "coupled_bpf": coupled_bpf_layout("coupled_bpf", resonator_length_mm=37.0, coupling_gap_mm=0.3)[1],
        "coupled_bpf_tuned": coupled_bpf_layout("coupled_bpf_tuned", resonator_length_mm=39.8, coupling_gap_mm=0.3)[1],
    }

    p2_specs = [
        {
            "task_id": "SM-DEV-001",
            "family_id": "stub_matching",
            "solve_budget": 3,
            "baseline": ("fault_20261130", "sm_f1_len_short", None),
            "interventions": [
                ("I1", "stub_length_mm", "nominal_20261126", "open_match"),
                ("I2", "line_d_mm", "fault_20261130", "sm_f1_alt_pos"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_stub_len",
                "injected_parameter": "stub_length_mm",
                "nominal_value": 6.9,
                "faulted_value": 4.9,
                "severity_level": "moderate",
                "expected_mechanism": "shunt_susceptance_detuning",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "SM-DEV-002",
            "family_id": "stub_matching",
            "solve_budget": 3,
            "baseline": ("nominal_20261126", "open_match", None),
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 6.9,
                "faulted_value": 6.9,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "SM-DEV-003",
            "family_id": "stub_matching",
            "solve_budget": 3,
            "baseline": (
                "nominal_20261126",
                "short_match",
                {
                    "file": "simulated_unconverged_gate_control",
                    "converged": False,
                    "passes": 3,
                    "delta_s": 0.064,
                    "target": 0.02,
                    "consecutive": 0,
                    "required_consecutive": 2,
                    "gate_passed": False,
                },
            ),
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "model_validity_fault",
                "expected_status": "blocked_invalid_evidence",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": None,
                "faulted_value": None,
                "severity_level": "invalid",
                "expected_mechanism": "unconverged_adaptive_mesh",
                "discriminating_interventions": [],
                "is_no_fault_control": False,
                "is_model_validity_fault": True,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "TS-DEV-001",
            "family_id": "two_section_transformer",
            "solve_budget": 3,
            "baseline": ("fault_20261130", "ts_f1_len_short", None),
            "interventions": [
                ("I1", "sec1_length_mm", "nominal_20261126", "two_section"),
                ("I2", "sec2_width_mm", "fault_20261130", "ts_f1_alt_w2"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_sec1_len",
                "injected_parameter": "sec1_length_mm",
                "nominal_value": 18.7,
                "faulted_value": 14.7,
                "severity_level": "moderate",
                "expected_mechanism": "quarter_wave_length_detuning",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "TS-DEV-002",
            "family_id": "two_section_transformer",
            "solve_budget": 3,
            "baseline": ("nominal_20261126", "two_section", None),
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 18.7,
                "faulted_value": 18.7,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "LPF-DEV-001",
            "family_id": "stepped_impedance_lpf",
            "solve_budget": 3,
            "baseline": ("fault_20261130", "lpf_f1_cap_short", None),
            "interventions": [
                ("I1", "cap_length_mm", "nominal_20261126", "stepped_lpf"),
                ("I2", "ind_width_mm", "fault_20261130", "lpf_f1_alt_indw"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_cap_len",
                "injected_parameter": "cap_length_mm",
                "nominal_value": 7.8,
                "faulted_value": 5.4,
                "severity_level": "moderate",
                "expected_mechanism": "equivalent_capacitance_shift",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "LPF-DEV-002",
            "family_id": "stepped_impedance_lpf",
            "solve_budget": 3,
            "baseline": ("nominal_20261126", "stepped_lpf", None),
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 7.8,
                "faulted_value": 7.8,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BPF-DEV-001",
            "family_id": "parallel_coupled_bpf",
            "solve_budget": 3,
            "baseline": ("nominal_20261126", "coupled_bpf", None),
            "interventions": [
                ("I1", "resonator_length_mm", "nominal_20261126", "coupled_bpf_tuned"),
                ("I2", "coupling_gap_mm", "fault_20261130", "cbpf_f1_alt_gap"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_res_len",
                "injected_parameter": "resonator_length_mm",
                "nominal_value": 39.8,
                "faulted_value": 37.0,
                "severity_level": "moderate",
                "expected_mechanism": "resonator_center_frequency_shift",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BPF-DEV-002",
            "family_id": "parallel_coupled_bpf",
            "solve_budget": 3,
            "baseline": ("fault_20261130", "cbpf_f2_gap_wide", None),
            "interventions": [
                ("I1", "coupling_gap_mm", "nominal_20261126", "coupled_bpf_tuned"),
            ],
            "ground_truth": {
                "ground_truth_fault_class": "physical_design_fault",
                "expected_status": "diagnosed_unique",
                "expected_hypothesis_id": "H_gap",
                "injected_parameter": "coupling_gap_mm",
                "nominal_value": 0.3,
                "faulted_value": 0.7,
                "severity_level": "moderate",
                "expected_mechanism": "even_odd_mode_coupling_bandwidth",
                "discriminating_interventions": ["I1"],
                "is_no_fault_control": False,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
        {
            "task_id": "BPF-DEV-003",
            "family_id": "parallel_coupled_bpf",
            "solve_budget": 3,
            "baseline": ("nominal_20261126", "coupled_bpf_tuned", None),
            "interventions": [],
            "ground_truth": {
                "ground_truth_fault_class": "no_fault_control",
                "expected_status": "no_fault_confirmed",
                "expected_hypothesis_id": None,
                "injected_parameter": None,
                "nominal_value": 39.8,
                "faulted_value": 39.8,
                "severity_level": "none",
                "expected_mechanism": "no_fault",
                "discriminating_interventions": [],
                "is_no_fault_control": True,
                "is_model_validity_fault": False,
                "is_underdetermined": False,
            },
        },
    ]

    for spec in p2_specs:
        tid = spec["task_id"]
        fam_tolerances = _load_family_tolerances(spec["family_id"])
        src_kind, run_name, conv_ov = spec["baseline"]
        base_entry = _passive_2port_archive_entry(src_kind, run_name, convergence_override=conv_ov)
        if run_name in nom_irs:
            base_entry["geometry_ir"] = nom_irs[run_name]
        base_ir = dict(base_entry["geometry_ir"], design_id=tid)
        base_metrics, base_features, validity_summary = _passive_2port_summary(spec["family_id"], base_entry)

        permitted = []
        replay_interventions = {}
        for iid, param, c_kind, c_name in spec["interventions"]:
            cand_entry = _passive_2port_archive_entry(c_kind, c_name)
            if c_name in nom_irs:
                cand_entry["geometry_ir"] = nom_irs[c_name]
            cand_ir = cand_entry["geometry_ir"]
            permitted.append(
                {
                    "intervention_id": iid,
                    "parameter": param,
                    "from_value": base_ir["parameters"][param],
                    "to_value": cand_ir["parameters"][param],
                    "units": "mm",
                    "solve_cost": 1,
                }
            )
            replay_interventions[iid] = cand_entry

        task_bundle = {
            "schema_version": "rfdesignbench.task_bundle.v1",
            "task_id": tid,
            "device_family": spec["family_id"],
            "stack_spec": {"substrate": "RO4350B", "er": 3.66, "loss_tangent": 0.0037, "height_mm": 0.762, "copper_mm": 0.035},
            "port_roles": {"P1": "input", "P2": "output"},
            "target_protocol": f"passive_2p4_{spec['family_id']}",
            "solve_budget": spec["solve_budget"],
            "baseline_geometry_ir": base_ir,
            "baseline_metrics": base_metrics,
            "baseline_features": base_features,
            "baseline_validity_summary": validity_summary,
            "empirical_tolerances": fam_tolerances,
            "permitted_interventions": permitted,
        }
        assert_no_ground_truth_leakage(task_bundle)
        (agent_dir / f"{tid}.json").write_text(
            json.dumps(task_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (replay_dir / f"{tid}_replay.json").write_text(
            json.dumps({"task_id": tid, "baseline": base_entry, "interventions": replay_interventions}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest["tasks"][tid] = spec["ground_truth"]

    manifest["split"] = "l1_six_family_v1"
    (eval_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "output_dir": str(output_dir),
        "task_count": len(manifest["tasks"]),
        "task_ids": list(manifest["tasks"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fault injection datasets.")
    parser.add_argument("--suite", choices=("branchline_pilot", "l1_dev", "l1_six_family"), default="branchline_pilot")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.suite == "l1_six_family":
        out = args.output_dir or (ROOT / "benchmarks/fault_injection/l1_six_family_v1")
        summary = build_l1_six_family_dataset(out)
    elif args.suite == "l1_dev":
        out = args.output_dir or (ROOT / "benchmarks/fault_injection/l1_dev_v1")
        summary = build_l1_dev_dataset(out)
    else:
        out = args.output_dir or (ROOT / "benchmarks/fault_injection/branchline_pilot_v1")
        summary = build_branchline_pilot_dataset(out)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
