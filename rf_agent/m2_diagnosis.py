"""Six-module M2 predict-then-test root-cause diagnosis loop across all six L1 passive RF families."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline

from .evidence_reliability import (
    ROOT,
    check_physical_validity,
    compare_sparam_reliability,
    parse_touchstone,
    sha256_file,
)
from .fault_injection import (
    _passive_2port_summary,
    _wilkinson_baseline_summary,
    assert_no_ground_truth_leakage,
)
from .feedback_loop import curve_features
from .passive_families import evaluate_passive_2port

F0_GHZ = 3.5
SURVIVING_STATUSES = {"active", "supported_consistent"}

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "branchline": {
        "ports": 4,
        "port_names": ["P1", "P2", "P3", "P4"],
        "band_ghz": (3.1, 3.9),
        "deep_null_channels": ("S11", "S14", "S23"),
    },
    "wilkinson": {
        "ports": 3,
        "port_names": ["P1", "P2", "P3"],
        "band_ghz": (3.325, 3.675),
        "deep_null_channels": ("S11", "S23"),
    },
    "stub_matching": {
        "ports": 2,
        "port_names": ["P1", "P2"],
        "band_ghz": (1.2, 4.8),
        "deep_null_channels": ("S11", "S21"),
    },
    "two_section_transformer": {
        "ports": 2,
        "port_names": ["P1", "P2"],
        "band_ghz": (1.2, 4.8),
        "deep_null_channels": ("S11", "S21"),
    },
    "stepped_impedance_lpf": {
        "ports": 2,
        "port_names": ["P1", "P2"],
        "band_ghz": (1.2, 4.8),
        "deep_null_channels": ("S11", "S21"),
    },
    "parallel_coupled_bpf": {
        "ports": 2,
        "port_names": ["P1", "P2"],
        "band_ghz": (1.2, 4.8),
        "deep_null_channels": ("S11", "S21"),
    },
}

FAMILY_PRIMARY_METRIC: dict[str, tuple[str, str]] = {
    "wilkinson": ("isolation_s23_db", "increase"),
    "stub_matching": ("G100_2p4_db", "decrease"),
    "two_section_transformer": ("G100_worst_1p92_2p88_db", "decrease"),
    "stepped_impedance_lpf": ("cutoff_offset_ghz", "decrease"),
    "parallel_coupled_bpf": ("S21_2p4_db", "increase"),
}


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _overall_violation_sum(metrics_list: list[dict[str, Any]]) -> float:
    return float(sum(m["violation"] / max(abs(m["threshold"]), 1.0) for m in metrics_list))


def _extract_observables(
    family: str, metrics_payload: dict[str, Any], features: dict[str, Any]
) -> dict[str, float]:
    obs: dict[str, float] = {
        "pvs": float(metrics_payload["pvs"]),
        "overall_violation_sum": _overall_violation_sum(metrics_payload["metrics"]),
    }
    for row in metrics_payload["metrics"]:
        obs[row["metric"]] = float(row["worst_value"])
    if family == "branchline":
        fc = float(features["feature_center_ghz"])
        obs["feature_center_ghz"] = fc
        obs["abs_fc_offset_ghz"] = abs(fc - F0_GHZ)
    return obs


def _evaluate_family_entry(family: str, entry: dict[str, Any], band_ghz: tuple[float, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    s_path = Path(entry["touchstone_path"])
    if family == "branchline":
        return evaluate_branchline(s_path, band_ghz), curve_features(s_path)
    if family == "wilkinson":
        metrics, features, _ = _wilkinson_baseline_summary(entry)
        return metrics, features
    metrics, features, _ = _passive_2port_summary(family, entry)
    return metrics, features


def run_m1_assessment(task_bundle: dict[str, Any], replay_record: dict[str, Any]) -> dict[str, Any]:
    """Separate model validity, physical consistency, and spec compliance before causal diagnosis."""
    assert_no_ground_truth_leakage(task_bundle)
    family = task_bundle["device_family"]
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unsupported device family in M1: {family}")
    spec = FAMILY_SPECS[family]

    base = replay_record["baseline"]
    model_path = Path(base["model_path"])
    s_path = Path(base["touchstone_path"])
    if not (model_path.is_file() and s_path.is_file()):
        return {"status": "INVALID", "reason": "Missing baseline .aedt or Touchstone file"}
    if sha256_file(model_path) != base["model_sha256"] or sha256_file(s_path) != base["touchstone_sha256"]:
        return {"status": "INVALID", "reason": "Baseline artifact SHA-256 mismatch"}

    conv = base["convergence"]
    ts = parse_touchstone(s_path, n_ports=spec["ports"])
    model_valid = bool(conv.get("gate_passed") is True and ts["port_names"] == spec["port_names"])
    phys_validity = check_physical_validity(ts, reciprocal=True)
    if not model_valid or not phys_validity["valid"]:
        return {
            "status": "INVALID",
            "reason": "Failed convergence gate or physical validity check",
            "model_validity": {"passed": model_valid, "convergence": conv, "port_names": ts["port_names"]},
            "physical_consistency": phys_validity,
            "artifacts": {
                "model_path": str(model_path),
                "model_sha256": base["model_sha256"],
                "touchstone_path": str(s_path),
                "touchstone_sha256": base["touchstone_sha256"],
            },
        }

    band = tuple(task_bundle["baseline_metrics"]["evaluation_band_ghz"])
    metrics, features = _evaluate_family_entry(family, base, band)
    observables = _extract_observables(family, metrics, features)
    failing = [m["metric"] for m in metrics["metrics"] if not m["passed"]]
    status = "VALID_PASS" if metrics["all_constraints_passed"] else "VALID_FAIL"
    return {
        "status": status,
        "device_family": family,
        "model_validity": {"passed": True, "convergence": conv, "port_names": ts["port_names"]},
        "physical_consistency": phys_validity,
        "spec_compliance": {
            "all_constraints_passed": metrics["all_constraints_passed"],
            "pvs": metrics["pvs"],
            "failing_metrics": failing,
            "metrics": metrics["metrics"],
        },
        "features": features,
        "observables": observables,
        "artifacts": {
            "model_path": str(model_path),
            "model_sha256": base["model_sha256"],
            "touchstone_path": str(s_path),
            "touchstone_sha256": base["touchstone_sha256"],
        },
    }


class HypothesisGenerator:
    """Propose competing component-specific hypotheses grounded in M1 facts across all 6 families."""

    def generate(self, m1_report: dict[str, Any], task_bundle: dict[str, Any]) -> list[dict[str, Any]]:
        family = task_bundle["device_family"]
        failing = m1_report["spec_compliance"]["failing_metrics"]

        if family == "branchline":
            fc = m1_report["observables"]["feature_center_ghz"]
            split = m1_report["features"]["center"]["signed_split_db"]
            return [
                {
                    "hypothesis_id": "H_len",
                    "component": "coupler_quarter_wave_arms",
                    "suspected_parameters": ["arm_length_mm"],
                    "mechanism": "electrical_length_detuning",
                    "observable_signature": (
                        f"Feature center at {fc:.3f} GHz (target 3.500 GHz) shifts match/isolation/quadrature together."
                    ),
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_imp",
                    "component": "series_shunt_branch_impedances",
                    "suspected_parameters": ["series_width_mm", "shunt_width_mm"],
                    "mechanism": "branch_admittance_ratio",
                    "observable_signature": (
                        f"Signed P2/P3 power split {split:+.3f} dB at 3.5 GHz indicates branch impedance imbalance."
                    ),
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_feed",
                    "component": "feed_lines_and_port_transitions",
                    "suspected_parameters": ["feed_length_mm", "feed_width_mm"],
                    "mechanism": "feed_line_transition",
                    "observable_signature": (
                        f"Failing metrics {failing} arise from external feed/junction mismatch rather than core arms."
                    ),
                    "status": "active",
                },
            ]

        if family == "wilkinson":
            return [
                {
                    "hypothesis_id": "H_arm_len",
                    "component": "quarter_wave_arm_length",
                    "suspected_parameters": ["arm_end_x_mm"],
                    "mechanism": "even_odd_mode_detuning",
                    "observable_signature": f"Failing {failing} reflect shifted quarter-wave electrical length.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_arm_imp",
                    "component": "branch_and_feed_widths",
                    "suspected_parameters": ["w70_mm", "w50_mm", "ysep_mm"],
                    "mechanism": "arm_impedance_mismatch",
                    "observable_signature": f"Failing {failing} stem from 70.7-ohm branch impedance error.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_iso_res",
                    "component": "isolation_resistor_bridge",
                    "suspected_parameters": ["isolation_resistance_ohm"],
                    "mechanism": "isolation_bridge_mismatch",
                    "observable_signature": f"Failing {failing} stem from 100-ohm isolation termination mismatch.",
                    "status": "active",
                },
            ]

        if family == "stub_matching":
            return [
                {
                    "hypothesis_id": "H_stub_len",
                    "component": "shunt_stub_length",
                    "suspected_parameters": ["stub_length_mm"],
                    "mechanism": "shunt_susceptance_detuning",
                    "observable_signature": f"Loaded 100-ohm match fails {failing} due to shunt susceptance length error.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_stub_pos",
                    "component": "series_line_attachment_position",
                    "suspected_parameters": ["line_d_mm"],
                    "mechanism": "series_line_phase_shift",
                    "observable_signature": f"Loaded 100-ohm match fails {failing} due to stub attachment position.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_stub_width",
                    "component": "stub_characteristic_admittance",
                    "suspected_parameters": ["stub_width_mm"],
                    "mechanism": "characteristic_admittance_error",
                    "observable_signature": f"Loaded 100-ohm match fails {failing} due to stub line width.",
                    "status": "active",
                },
            ]

        if family == "two_section_transformer":
            return [
                {
                    "hypothesis_id": "H_sec1_len",
                    "component": "section1_electrical_length",
                    "suspected_parameters": ["sec1_length_mm", "sec2_length_mm"],
                    "mechanism": "quarter_wave_length_detuning",
                    "observable_signature": f"Wideband match fails {failing} due to section electrical length detuning.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_sec2_imp",
                    "component": "section_characteristic_impedances",
                    "suspected_parameters": ["sec2_width_mm", "sec1_width_mm"],
                    "mechanism": "section_impedance_transformation",
                    "observable_signature": f"Wideband match fails {failing} due to section width / impedance ratio.",
                    "status": "active",
                },
            ]

        if family == "stepped_impedance_lpf":
            return [
                {
                    "hypothesis_id": "H_cap_len",
                    "component": "low_z_capacitive_sections",
                    "suspected_parameters": ["cap_length_mm", "cap_width_mm"],
                    "mechanism": "equivalent_capacitance_shift",
                    "observable_signature": f"LPF response fails {failing} due to low-Z capacitive patch length.",
                    "status": "active",
                },
                {
                    "hypothesis_id": "H_ind_imp",
                    "component": "high_z_inductive_sections",
                    "suspected_parameters": ["ind_width_mm", "mid_ind_length_mm", "end_ind_length_mm"],
                    "mechanism": "equivalent_inductance_shift",
                    "observable_signature": f"LPF response fails {failing} due to high-Z inductive trace width.",
                    "status": "active",
                },
            ]

        return [
            {
                "hypothesis_id": "H_res_len",
                "component": "coupled_resonator_length",
                "suspected_parameters": ["resonator_length_mm"],
                "mechanism": "resonator_center_frequency_shift",
                "observable_signature": f"BPF fails {failing} due to half-wave resonator length shift.",
                "status": "active",
            },
            {
                "hypothesis_id": "H_gap",
                "component": "inter_resonator_coupling_gap",
                "suspected_parameters": ["coupling_gap_mm"],
                "mechanism": "even_odd_mode_coupling_bandwidth",
                "observable_signature": f"BPF fails {failing} due to coupled-line gap mismatch.",
                "status": "active",
            },
        ]

    def propose_fallback(self, eliminated_ids: set[str]) -> list[dict[str, Any]]:
        """Replenish hypothesis set when all initial hypotheses are falsified with budget remaining."""
        if "H_unmodeled_parasitic" in eliminated_ids:
            return []
        return [
            {
                "hypothesis_id": "H_unmodeled_parasitic",
                "component": "unmodeled_junction_or_stack_parasitic",
                "suspected_parameters": [],
                "mechanism": "unmodeled_parasitic_or_multi_parameter_fault",
                "observable_signature": "Initial single-component hypotheses were falsified; residual multi-parameter or junction parasitic effect.",
                "status": "active",
            }
        ]


class PredictionRegistry:
    """Freeze directional predictions and verification rules BEFORE test evidence is read."""

    def freeze_predictions(
        self,
        hypotheses: list[dict[str, Any]],
        experiments: list[dict[str, Any]],
        m1_report: dict[str, Any],
        tolerances: dict[str, float],
        device_family: str = "branchline",
    ) -> list[dict[str, Any]]:
        obs = m1_report["observables"]
        failing = set(m1_report["spec_compliance"]["failing_metrics"])
        active_hyps = [h for h in hypotheses if h["status"] in SURVIVING_STATUSES]
        active_ids = {h["hypothesis_id"] for h in active_hyps}
        frozen: list[dict[str, Any]] = []
        now = datetime.now(timezone.utc).isoformat()

        def _register(
            hid: str,
            exp: dict[str, Any],
            observable: str,
            direction: str,
            assumptions: list[str],
            tol_override: float | None = None,
        ) -> None:
            tol = float(tol_override if tol_override is not None else tolerances.get(observable, 0.05))
            controlled = sorted(
                k for k in m1_report.get("controlled_space", [exp["parameter"]]) if k != exp["parameter"]
            )
            core = {
                "prediction_id": f"{hid}__{exp['intervention_id']}__{observable}",
                "hypothesis_id": hid,
                "experiment_id": exp["intervention_id"],
                "observable": observable,
                "direction": direction,
                "assumptions": assumptions,
                "controlled_variables": controlled,
                "tolerance_ref": f"evidence_reliability_v1:{observable}",
                "decision_rule": {"tolerance": tol, "rule": f"direction={direction}, abs_delta_gate={tol}"},
            }
            core["frozen_utc"] = now
            core["frozen_sha256"] = _canonical_sha256({k: v for k, v in core.items() if k != "frozen_utc"})
            frozen.append(core)

        if device_family == "branchline":
            fc = obs["feature_center_ghz"]
            split = m1_report["features"]["center"]["signed_split_db"]
            for exp in experiments:
                param = exp["parameter"]
                delta = float(exp["to_value"]) - float(exp["from_value"])
                if param == "arm_length_mm":
                    corrective = (fc > F0_GHZ and delta > 0) or (fc < F0_GHZ and delta < 0)
                    if "H_len" in active_ids:
                        _register(
                            "H_len",
                            exp,
                            "abs_fc_offset_ghz",
                            "decrease" if corrective else "increase",
                            ["Arm length governs quarter-wave resonance frequency monotonically."],
                        )
                        _register(
                            "H_len",
                            exp,
                            "overall_violation_sum",
                            "decrease" if corrective else "increase",
                            ["Correcting electrical length detuning reduces total specification violation."],
                        )
                        if "return_loss_db" in failing and abs(fc - F0_GHZ) >= 0.10 and corrective:
                            _register(
                                "H_len",
                                exp,
                                "return_loss_db",
                                "increase",
                                ["Re-centering detuned arms raises worst-case band return loss."],
                            )
                            _register(
                                "H_len",
                                exp,
                                "phase_imbalance_deg",
                                "decrease",
                                ["Re-centering detuned arms reduces quadrature phase error."],
                            )
                    if "H_imp" in active_ids:
                        if "return_loss_db" in failing and abs(fc - F0_GHZ) >= 0.10:
                            _register(
                                "H_imp",
                                exp,
                                "return_loss_db",
                                "no_change",
                                ["If branch impedance ratio is the dominant fault, arm length changes leave return loss within solver tolerance."],
                            )
                        else:
                            _register(
                                "H_imp",
                                exp,
                                "overall_violation_sum",
                                "increase",
                                ["Perturbing arm length on an admittance-faulted coupler worsens overall match/isolation."],
                            )
                    if "H_feed" in active_ids:
                        _register(
                            "H_feed",
                            exp,
                            "phase_imbalance_deg",
                            "no_change",
                            ["If feed transition mismatch is the sole cause, internal arm length changes leave quadrature phase within tolerance."],
                        )
                elif param == "series_width_mm":
                    corrective_split = (split < 0 and delta > 0) or (split > 0 and delta < 0)
                    if "H_imp" in active_ids:
                        _register(
                            "H_imp",
                            exp,
                            "amplitude_imbalance_db",
                            "decrease" if corrective_split else "increase",
                            ["Series width adjusts through/coupled power division toward equal split."],
                        )
                        if failing == {"amplitude_imbalance_db"}:
                            _register(
                                "H_imp",
                                exp,
                                "overall_violation_sum",
                                "decrease" if corrective_split else "increase",
                                ["Adjusting series impedance resolves the sole failing amplitude imbalance metric."],
                            )
                    if "H_len" in active_ids:
                        _register(
                            "H_len",
                            exp,
                            "abs_fc_offset_ghz",
                            "no_change",
                            ["Minor series width adjustment does not correct large electrical-length detuning."],
                        )
                        if failing == {"amplitude_imbalance_db"}:
                            _register(
                                "H_len",
                                exp,
                                "amplitude_imbalance_db",
                                "no_change",
                                ["If electrical length were the primary cause, small series-width change would leave imbalance within tolerance."],
                            )
                    if "H_feed" in active_ids:
                        _register(
                            "H_feed",
                            exp,
                            "amplitude_imbalance_db",
                            "no_change",
                            ["If feed transition were the primary cause, internal series width would leave amplitude imbalance within tolerance."],
                        )
            return frozen

        # General multi-family predict-then-test rules for Wilkinson and 2.4 GHz passive families
        prim_obs, prim_dir = FAMILY_PRIMARY_METRIC[device_family]
        prim_tol = float(tolerances.get(prim_obs, tolerances.get("s_parameter_db", 0.5)))
        for exp in experiments:
            param = exp["parameter"]
            for h in active_hyps:
                hid = h["hypothesis_id"]
                if param in h["suspected_parameters"]:
                    _register(
                        hid,
                        exp,
                        "overall_violation_sum",
                        "decrease",
                        [f"Correcting suspected parameter {param} reduces overall specification violation."],
                        tol_override=0.05,
                    )
                    if prim_obs in obs:
                        _register(
                            hid,
                            exp,
                            prim_obs,
                            prim_dir,
                            [f"Correcting {param} moves primary metric {prim_obs} in direction {prim_dir}."],
                            tol_override=prim_tol,
                        )
                else:
                    _register(
                        hid,
                        exp,
                        "overall_violation_sum",
                        "increase",
                        [f"If {hid} is the true fault, perturbing unrelated parameter {param} worsens or fails to cure violation."],
                        tol_override=0.05,
                    )
        return frozen


class ExperimentDesigner:
    """Enumerate feasible, unexecuted single-variable interventions."""

    def propose(self, task_bundle: dict[str, Any], executed_ids: set[str]) -> list[dict[str, Any]]:
        return [
            exp for exp in task_bundle["permitted_interventions"] if exp["intervention_id"] not in executed_ids
        ]


class ExperimentSelector:
    """Select the feasible experiment maximizing pairwise hypothesis separation."""

    def select(
        self,
        hypotheses: list[dict[str, Any]],
        experiments: list[dict[str, Any]],
        frozen_predictions: list[dict[str, Any]],
        remaining_budget: int,
    ) -> dict[str, Any] | None:
        active_ids = sorted(h["hypothesis_id"] for h in hypotheses if h["status"] in SURVIVING_STATUSES)
        if len(active_ids) < 2:
            return None

        best_score: tuple[int, int, int, str] | None = None
        best_exp: dict[str, Any] | None = None
        for exp in experiments:
            if exp["solve_cost"] > remaining_budget:
                continue
            eid = exp["intervention_id"]
            preds_e = [p for p in frozen_predictions if p["experiment_id"] == eid]
            by_hyp: dict[str, dict[str, str]] = {hid: {} for hid in active_ids}
            for pred in preds_e:
                if pred["hypothesis_id"] in by_hyp:
                    by_hyp[pred["hypothesis_id"]][pred["observable"]] = pred["direction"]

            sep_pairs = 0
            for i in range(len(active_ids)):
                for j in range(i + 1, len(active_ids)):
                    hi, hj = by_hyp[active_ids[i]], by_hyp[active_ids[j]]
                    shared = set(hi) & set(hj)
                    if any(hi[o] != hj[o] for o in shared):
                        sep_pairs += 1
            if sep_pairs == 0:
                continue
            rank = (sep_pairs, -int(exp["solve_cost"]), len(preds_e), eid)
            if best_score is None or rank[:3] > best_score[:3] or (rank[:3] == best_score[:3] and eid < best_score[3]):
                best_score = rank
                best_exp = exp
        return best_exp


def _verify_frozen_sha256(pred: dict[str, Any]) -> None:
    expected = _canonical_sha256({k: v for k, v in pred.items() if k not in ("frozen_utc", "frozen_sha256")})
    if pred.get("frozen_sha256") != expected:
        raise ValueError(f"Frozen prediction hash mismatch for {pred.get('prediction_id')}")


class PhysicsVerifier:
    """Verify HFSS evidence validity and deterministically judge frozen predictions."""

    def verify(
        self,
        experiment: dict[str, Any],
        frozen_preds: list[dict[str, Any]],
        baseline_m1: dict[str, Any],
        replay_record: dict[str, Any],
        tolerances: dict[str, float],
        *,
        device_family: str = "branchline",
        band_ghz: tuple[float, float] = (3.1, 3.9),
    ) -> dict[str, Any]:
        for pred in frozen_preds:
            _verify_frozen_sha256(pred)

        spec = FAMILY_SPECS[device_family]
        eid = experiment["intervention_id"]
        entry = replay_record["interventions"][eid]
        model_path = Path(entry["model_path"])
        s_path = Path(entry["touchstone_path"])
        if (
            not (model_path.is_file() and s_path.is_file())
            or sha256_file(model_path) != entry["model_sha256"]
            or sha256_file(s_path) != entry["touchstone_sha256"]
        ):
            return {
                "experiment_id": eid,
                "evidence_valid": False,
                "reason": "Missing or tampered intervention artifacts",
                "outcomes": [{**p, "verdict": "indeterminate", "observed_delta": None} for p in frozen_preds],
            }

        ts_cand = parse_touchstone(s_path, n_ports=spec["ports"])
        phys = check_physical_validity(ts_cand, reciprocal=True)
        conv_ok = bool(entry["convergence"].get("gate_passed") is True)
        if not (conv_ok and phys["valid"]):
            return {
                "experiment_id": eid,
                "evidence_valid": False,
                "reason": "Intervention solve failed convergence or passivity/reciprocity",
                "outcomes": [{**p, "verdict": "indeterminate", "observed_delta": None} for p in frozen_preds],
            }

        ts_base = parse_touchstone(Path(baseline_m1["artifacts"]["touchstone_path"]), n_ports=spec["ports"])
        reliability_cmp = compare_sparam_reliability(ts_base, ts_cand, band_ghz=band_ghz, null_threshold_db=-20.0)
        cand_metrics, cand_features = _evaluate_family_entry(device_family, entry, band_ghz)
        cand_obs = _extract_observables(device_family, cand_metrics, cand_features)
        base_obs = baseline_m1["observables"]

        outcomes = []
        for pred in frozen_preds:
            obs_name = pred["observable"]
            tol = float(pred["decision_rule"]["tolerance"])
            delta = float(cand_obs[obs_name] - base_obs[obs_name])
            direction = pred["direction"]
            if direction == "increase":
                verdict = "matched" if delta > tol else ("contradicted" if delta < -tol else "indeterminate")
            elif direction == "decrease":
                verdict = "matched" if delta < -tol else ("contradicted" if delta > tol else "indeterminate")
            elif direction == "no_change":
                verdict = "matched" if abs(delta) <= tol else "contradicted"
            else:
                verdict = "not_tested"
            outcomes.append(
                {
                    "prediction_id": pred["prediction_id"],
                    "hypothesis_id": pred["hypothesis_id"],
                    "observable": obs_name,
                    "expected_direction": direction,
                    "tolerance": tol,
                    "baseline_value": base_obs[obs_name],
                    "candidate_value": cand_obs[obs_name],
                    "observed_delta": delta,
                    "verdict": verdict,
                }
            )

        return {
            "experiment_id": eid,
            "evidence_valid": True,
            "artifacts": {
                "model_path": str(model_path),
                "model_sha256": entry["model_sha256"],
                "touchstone_path": str(s_path),
                "touchstone_sha256": entry["touchstone_sha256"],
            },
            "candidate_observables": cand_obs,
            "deep_null_comparison": {
                k: reliability_cmp["channels"][k].get("deep_null")
                for k in spec["deep_null_channels"]
                if k in reliability_cmp["channels"]
            },
            "outcomes": outcomes,
        }


class HypothesisManager:
    """Update hypothesis states deterministically from verified prediction outcomes."""

    def update(self, hypotheses: list[dict[str, Any]], verification_result: dict[str, Any]) -> list[dict[str, Any]]:
        if not verification_result.get("evidence_valid"):
            return hypotheses
        by_hyp: dict[str, list[str]] = {}
        for row in verification_result["outcomes"]:
            by_hyp.setdefault(row["hypothesis_id"], []).append(row["verdict"])

        updated: list[dict[str, Any]] = []
        for h in hypotheses:
            h_copy = dict(h)
            if h_copy["status"] == "contradicted_eliminated":
                updated.append(h_copy)
                continue
            verdicts = by_hyp.get(h_copy["hypothesis_id"], [])
            if "contradicted" in verdicts:
                h_copy["status"] = "contradicted_eliminated"
            elif "matched" in verdicts:
                h_copy["status"] = "supported_consistent"
            updated.append(h_copy)
        return updated


def run_m2_diagnosis(task_bundle: dict[str, Any], replay_record: dict[str, Any]) -> dict[str, Any]:
    """Execute the full M1 + 6-module M2 predict-then-test loop under a fixed solve budget."""
    family = task_bundle["device_family"]
    band_ghz = tuple(task_bundle["baseline_metrics"]["evaluation_band_ghz"])
    m1_report = run_m1_assessment(task_bundle, replay_record)
    m1_report["controlled_space"] = list(task_bundle["baseline_geometry_ir"]["parameters"])
    budget_total = int(task_bundle["solve_budget"])
    trace: dict[str, Any] = {
        "schema_version": "rfdesignbench.m2_trace.v1",
        "protocol_ref": "benchmarks/protocol/m2_diagnosis_v1.json",
        "task_id": task_bundle["task_id"],
        "device_family": family,
        "budget_total": budget_total,
        "budget_spent": 0,
        "initial_m1_report": m1_report,
        "hypotheses_history": [],
        "frozen_predictions": [],
        "selected_experiments": [],
        "verification_outcomes": [],
        "final_diagnosis_status": None,
        "surviving_hypotheses": [],
        "abstained": False,
    }

    if m1_report["status"] == "INVALID":
        trace["final_diagnosis_status"] = "blocked_invalid_evidence"
        trace["abstained"] = True
        return trace

    if m1_report["status"] == "VALID_PASS":
        trace["final_diagnosis_status"] = "no_fault_confirmed"
        trace["abstained"] = False
        return trace

    generator = HypothesisGenerator()
    registry = PredictionRegistry()
    designer = ExperimentDesigner()
    selector = ExperimentSelector()
    verifier = PhysicsVerifier()
    manager = HypothesisManager()

    hypotheses = generator.generate(m1_report, task_bundle)
    trace["hypotheses_history"].append({"step": 0, "hypotheses": [dict(h) for h in hypotheses]})
    executed_ids: set[str] = set()
    step = 0
    replenished = False

    while trace["budget_spent"] < budget_total:
        surviving = [h for h in hypotheses if h["status"] in SURVIVING_STATUSES]
        if len(surviving) == 1 and surviving[0]["status"] == "supported_consistent":
            break
        if len(surviving) == 0 and not replenished:
            eliminated_ids = {h["hypothesis_id"] for h in hypotheses}
            extras = generator.propose_fallback(eliminated_ids)
            replenished = True
            if extras:
                hypotheses.extend(extras)
                trace["hypotheses_history"].append(
                    {"step": f"{step}_replenish", "hypotheses": [dict(h) for h in hypotheses]}
                )
            break

        candidates = designer.propose(task_bundle, executed_ids)
        if not candidates:
            break
        frozen_preds = registry.freeze_predictions(
            hypotheses, candidates, m1_report, task_bundle["empirical_tolerances"], device_family=family
        )
        selected = selector.select(
            hypotheses, candidates, frozen_preds, budget_total - trace["budget_spent"]
        )
        if selected is None:
            break

        step += 1
        preds_for_exp = [p for p in frozen_preds if p["experiment_id"] == selected["intervention_id"]]
        trace["frozen_predictions"].extend(preds_for_exp)
        trace["selected_experiments"].append({"step": step, **selected})
        trace["budget_spent"] += int(selected["solve_cost"])
        executed_ids.add(selected["intervention_id"])

        ver_res = verifier.verify(
            selected,
            preds_for_exp,
            m1_report,
            replay_record,
            task_bundle["empirical_tolerances"],
            device_family=family,
            band_ghz=band_ghz,
        )
        trace["verification_outcomes"].append({"step": step, **ver_res})
        hypotheses = manager.update(hypotheses, ver_res)
        trace["hypotheses_history"].append({"step": step, "hypotheses": [dict(h) for h in hypotheses]})

    surviving = [h for h in hypotheses if h["status"] in SURVIVING_STATUSES]
    if len(surviving) == 0 and trace["budget_spent"] < budget_total and not replenished:
        eliminated_ids = {h["hypothesis_id"] for h in hypotheses}
        extras = generator.propose_fallback(eliminated_ids)
        if extras:
            hypotheses.extend(extras)
            trace["hypotheses_history"].append(
                {"step": f"{step}_replenish", "hypotheses": [dict(h) for h in hypotheses]}
            )
            surviving = [h for h in hypotheses if h["status"] in SURVIVING_STATUSES]

    trace["surviving_hypotheses"] = surviving
    if len(surviving) == 1 and surviving[0]["status"] == "supported_consistent":
        trace["final_diagnosis_status"] = "diagnosed_unique"
        trace["abstained"] = False
    else:
        for h in surviving:
            h["status"] = "inconclusive_unresolved"
        trace["final_diagnosis_status"] = "unresolved_competing_hypotheses"
        trace["abstained"] = True
    return trace


def evaluate_pilot_traces(dataset_dir: Path, traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluator-only scoring against hidden fault_manifest.json."""
    manifest = json.loads((dataset_dir / "evaluator_only/manifest.json").read_text(encoding="utf-8-sig"))
    gt_tasks = manifest["tasks"]
    rows = []
    for tr in traces:
        tid = tr["task_id"]
        gt = gt_tasks[tid]
        surviving_ids = [h["hypothesis_id"] for h in tr["surviving_hypotheses"]]
        status_ok = tr["final_diagnosis_status"] == gt["expected_status"]
        hyp_ok = True if gt["expected_hypothesis_id"] is None else (surviving_ids == [gt["expected_hypothesis_id"]])
        rows.append(
            {
                "task_id": tid,
                "fault_class": gt["ground_truth_fault_class"],
                "expected_status": gt["expected_status"],
                "actual_status": tr["final_diagnosis_status"],
                "expected_hypothesis_id": gt["expected_hypothesis_id"],
                "surviving_hypotheses": surviving_ids,
                "abstained": tr["abstained"],
                "budget_spent": tr["budget_spent"],
                "budget_total": tr["budget_total"],
                "passed": bool(status_ok and hyp_ok),
            }
        )
    return {
        "schema_version": "rfdesignbench.m2_pilot_eval.v1",
        "total_tasks": len(rows),
        "passed_tasks": sum(1 for r in rows if r["passed"]),
        "total_solves_spent": sum(r["budget_spent"] for r in rows),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 predict-then-test closed loop across passive RF families.")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "benchmarks/fault_injection/l1_six_family_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/rf_agent/m2_six_family_20261130")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    traces: list[dict[str, Any]] = []
    for task_file in sorted((args.dataset_dir / "agent_tasks").glob("*.json")):
        task_bundle = json.loads(task_file.read_text(encoding="utf-8-sig"))
        replay_record = json.loads(
            (args.dataset_dir / "replay_store" / f"{task_bundle['task_id']}_replay.json").read_text(encoding="utf-8-sig")
        )
        trace = run_m2_diagnosis(task_bundle, replay_record)
        traces.append(trace)
        (args.output_dir / f"{task_bundle['task_id']}_trace.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    evaluation = evaluate_pilot_traces(args.dataset_dir, traces)
    (args.output_dir / "summary.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# 六类无源器件 M2 竞争假设与预测检验闭环报告 (2026-11-30)",
        "",
        f"- 通过任务数: `{evaluation['passed_tasks']} / {evaluation['total_tasks']}`",
        f"- 总消耗回放求解次数: `{evaluation['total_solves_spent']}`",
        "",
        "| 任务 ID | 类型 | 期望状态 / 根因 | 实际状态 / 幸存假设 | 预算消耗 | 判定 |",
        "|---|---|---|---|---:|---|",
    ]
    for r in evaluation["results"]:
        md_lines.append(
            f"| `{r['task_id']}` | `{r['fault_class']}` | `{r['expected_status']}` / `{r['expected_hypothesis_id']}` | "
            f"`{r['actual_status']}` / `{r['surviving_hypotheses']}` | {r['budget_spent']} / {r['budget_total']} | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )
    md_lines.extend(["", "## HFSS 原始工程与 Touchstone 证据溯源", ""])
    for tr in traces:
        base_art = tr["initial_m1_report"].get("artifacts", {})
        md_lines.append(
            f"- `{tr['task_id']}` 基线: model=`{base_art.get('model_path')}`, data=`{base_art.get('touchstone_path')}`"
        )
        for vo in tr["verification_outcomes"]:
            art = vo.get("artifacts", {})
            md_lines.append(
                f"  - `{vo['experiment_id']}`: model=`{art.get('model_path')}`, data=`{art.get('touchstone_path')}`"
            )
    (args.output_dir / "m2_diagnosis_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"passed_tasks": evaluation["passed_tasks"], "total_tasks": evaluation["total_tasks"], "total_solves_spent": evaluation["total_solves_spent"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
