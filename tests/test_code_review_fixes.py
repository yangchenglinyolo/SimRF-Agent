"""Regression tests for Turn 4 SMA post-processing and RF-Agent/eval code-review fixes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import m3_coopt_and_routing as m3
from scripts import direct_blind_eval as dbe
from scripts import run_dsh_smart_task_b as dsh_runner
from research_exploration.task_b_dual_bypass import sma_launch_post as slp


def _write_touchstone_2p(path: Path, freqs: np.ndarray, S: np.ndarray) -> None:
    lines = ["# GHz S MA R 50"]
    for k, f in enumerate(freqs):
        vals = []
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            z = S[k, i, j]
            vals.extend([f"{abs(z):.9e}", f"{np.degrees(np.angle(z)):.6f}"])
        lines.append(f"{f:.6f} " + " ".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


class CodeReviewFixesTests(unittest.TestCase):
    def test_sma_post_blocks_overlap_and_computes_dynamic_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            freqs = np.linspace(2.0, 5.0, 31)
            # Synthetic symmetric reciprocal 2x-Thru with ~-18 dB mismatch
            H_true = slp.half_model(np.array([48.0, 20.0, 0.2, 0.35, 50.0, 25.0, 1e-3]), freqs)
            S_thru = slp.cascade(H_true, slp.flip(H_true))
            _write_touchstone_2p(td / "sma_2xthru.s2p", freqs, S_thru)

            # Synthetic DUT (simple passive matched block)
            S_dut = np.zeros_like(S_thru)
            S_dut[:, 1, 0] = S_dut[:, 0, 1] = 0.9 * np.exp(-1j * 2 * np.pi * freqs * 0.1)
            dut_p = td / "dut.s2p"
            _write_touchstone_2p(dut_p, freqs, S_dut)
            # Plant stale cascade file that must be unlinked
            stale = td / "c3_with_sma_cascade.s2p"
            stale.write_text("stale", encoding="utf-8")

            out = slp.run_post(
                out_dir=td,
                dut_path=dut_p,
                dut_aedt=td / "dut.aedt",
                sma_half_feed_mm=5.0,
                dut_feed_mm=5.0,
                write_plot=False,
            )
            self.assertFalse(stale.exists())
            self.assertEqual(out["fixture_acceptance"]["status"], "待独立验证")
            self.assertIsNone(out["fixture_acceptance"]["passed"])
            self.assertEqual(out["c3_sma_connector_plane_cascade"]["status"], "blocked_reference_plane_overlap")

            rej = out["sma_half"]["fit"]["rejected_exact_splits"]
            sha1 = rej["source_2xthru_sha256"]
            sig1 = rej["centre_matched_S22h_0"]["sigma_max"]

            # Perturb input 2x-Thru -> rejected split diagnostics & source sha must recompute dynamically
            H_true2 = slp.half_model(np.array([44.0, 20.0, 0.4, 0.55, 50.0, 25.0, 1e-3]), freqs)
            _write_touchstone_2p(td / "sma_2xthru.s2p", freqs, slp.cascade(H_true2, slp.flip(H_true2)))
            out2 = slp.run_post(out_dir=td, dut_path=dut_p, dut_aedt=td / "dut.aedt", write_plot=False)
            rej2 = out2["sma_half"]["fit"]["rejected_exact_splits"]
            self.assertNotEqual(rej2["source_2xthru_sha256"], sha1)
            self.assertNotAlmostEqual(rej2["centre_matched_S22h_0"]["sigma_max"], sig1, places=4)

    def test_dsh_cli_default_permission_mode_matches_internal_default(self):
        # Parse normal prompt argv without --permission-mode -> must default to workspace-write
        with patch("sys.argv", ["run_dsh_smart_task_b.py", "--prompt", "test"]), patch.object(
            dsh_runner, "run_dsh_turn", return_value={"turn": 1, "returncode": 0, "elapsed_s": 0.1, "dsh_session_id": "s", "reason": "ok", "tool_calls_count": 0, "final_text": "OK", "stderr_tail": ""}
        ) as mock_turn:
            rc = dsh_runner.main()
            self.assertEqual(rc, 0)
            self.assertEqual(mock_turn.call_args.kwargs["permission_mode"], "workspace-write")

    def test_audit_3d_missing_incomplete_stale_sha_excluded_in_blind_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp)
            trials_specs = [
                ("missing_a3", None),
                ("status_only", {"status": "PASS"}),
                ("stale_sha", {"status": "PASS", "checks_passed": True, "aedt_sha256": "deadbeef"}),
                ("valid_a3", {"status": "PASS", "checks_passed": True}),
            ]
            job_map: dict[str, dict] = {}
            for name, a3_payload in trials_specs:
                arch = td_root / name
                arch.mkdir()
                aedt = arch / f"{name}.aedt"
                ts = arch / "native.s2p"
                aedt.write_text("aedt", encoding="utf-8")
                ts.write_text("# GHz S MA R 50\n3.5 0.1 0 0.9 0 0.9 0 0.1 0\n", encoding="utf-8")
                a_sha = hashlib.sha256(aedt.read_bytes()).hexdigest()
                t_sha = hashlib.sha256(ts.read_bytes()).hexdigest()
                (arch / "evidence.json").write_text(json.dumps({
                    "model_path": str(aedt), "model_sha256": a_sha,
                    "touchstone_path": str(ts), "touchstone_sha256": t_sha,
                    "convergence": {"gate_passed": True, "delta_s": 0.005, "passes": 8},
                }), encoding="utf-8")
                (arch / "metrics.json").write_text(json.dumps({"pvs": 0.95, "all_constraints_passed": True}), encoding="utf-8")
                (arch / "design_variables.json").write_text(json.dumps({"geometry_ir": {"parameters": {}}}), encoding="utf-8")
                if a3_payload is not None:
                    (arch / "audit_3d").mkdir()
                    p = dict(a3_payload)
                    if "aedt_sha256" not in p and name == "valid_a3":
                        p["aedt_sha256"] = a_sha
                    (arch / "audit_3d" / "audit_3d.json").write_text(json.dumps(p), encoding="utf-8")
                rp = arch / "result.json"
                rp.write_text(json.dumps({"archive_dir": str(arch)}), encoding="utf-8")
                job_map[name] = {"state": "completed", "result_path": str(rp)}

            with patch.object(dbe.jobs, "get_job", side_effect=lambda jid: job_map[jid]):
                audited = dbe._audit_model_trials([n for n, _ in trials_specs])
            by_name = {t["trial_name"]: t for t in audited["trials"]}
            self.assertFalse(by_name["missing_a3"]["eligible_for_scoring"])
            self.assertIn("audit_3d_missing", by_name["missing_a3"]["exclusion_reasons"])
            self.assertFalse(by_name["status_only"]["eligible_for_scoring"])
            self.assertIn("audit_3d_missing_checks_passed", by_name["status_only"]["exclusion_reasons"])
            self.assertFalse(by_name["stale_sha"]["eligible_for_scoring"])
            self.assertIn("audit_3d_stale_sha", by_name["stale_sha"]["exclusion_reasons"])
            self.assertTrue(by_name["valid_a3"]["eligible_for_scoring"])
            self.assertEqual(audited["best_trial"]["trial_name"], "valid_a3")

    def test_persist_hard_blind_refuses_to_overwrite_corrupt_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            res_file = td / "results.json"
            att_file = td / "attempts.jsonl"
            corrupt = "{broken json!!!"
            res_file.write_text(corrupt, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                dbe._persist_hard_blind_attempt(
                    {"ablation_mode": "full_m1_m4", "case_id": "case_f", "model": "m", "status": "ok"},
                    results_file=res_file,
                    attempts_file=att_file,
                )
            # Summary untouched; attempt still preserved in append-only jsonl
            self.assertEqual(res_file.read_text(encoding="utf-8"), corrupt)
            self.assertTrue(att_file.is_file())
            self.assertEqual(len(att_file.read_text(encoding="utf-8").splitlines()), 1)

    def test_m3_coopt_excludes_missing_or_spec_unknown_trials_from_trajectory(self):
        m1_stub = {
            "device_id": "dev",
            "archive_dir": "runs/base",
            "model_validity": {"status": "PASS"},
            "physical_consistency": {"status": "PASS"},
            "spec_compliance": {"status": "FAIL", "metrics": [{"metric": "il", "worst_value": 1.2, "target": 0.5, "passed": False}]},
            "scorecard": {"pvs": 0.5, "subscores": {}},
            "engineering_diagnostics": {"current_parameters": {"w": 1.0}},
        }
        comps = [
            {"comparison_id": "c_unk_verdict", "trial_name": "t_unk", "trial_gate_verdict": "VALID_SPEC_UNKNOWN", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.9, "trial_archive_dir": "r1"},
            {"comparison_id": "c_no_verdict", "trial_name": "t_nv", "trial_gate_verdict": None, "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.9, "trial_archive_dir": "r2"},
            {"comparison_id": "c_no_conv", "trial_name": "t_nc", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": None, "provenance_verified": True, "trial_pvs": 0.9, "trial_archive_dir": "r3"},
            {"comparison_id": "c_valid", "trial_name": "t_ok", "trial_gate_verdict": "VALID_FAIL", "trial_valid": True, "trial_converged": True, "provenance_verified": True, "trial_pvs": 0.7, "trial_archive_dir": "r4"},
        ]
        res = m3.build_rf_task_plan_loop(
            m1_result=m1_stub,
            physics_reduction={"dissipation_svd": {"lossiest_mode": "odd_anti_phase"}, "warm_start_length_scale_hint": 1.0},
            m2_diagnosis={"hypotheses": [{"hypothesis_id": "H1", "mechanism": "m", "suspected_parameters": ["w"], "summary": "s"}], "deterministic_verification": [], "archive_comparisons": comps, "m4_routing": {}},
            solve_budget=3,
            solves_used=1,
        )
        traj = res["loop"]["pvs_trajectory"]
        self.assertEqual([t["label"] for t in traj], ["baseline", "t_ok"])
        inv = {x["label"]: x["exclusion_reason"] for x in res["loop"]["invalid_trials"]}
        self.assertEqual(set(inv.keys()), {"t_unk", "t_nv", "t_nc"})


if __name__ == "__main__":
    unittest.main()
