"""Closed-loop decision regressions with synthetic scores and a stub solver."""

import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rf_agent import wilkinson, wilkinson_feedback
from tools.agent import design, policy


class WilkinsonFeedbackTests(unittest.TestCase):
    def test_a_new_hard_failure_rolls_back_but_a_soft_failure_does_not(self):
        ir = wilkinson.dimensioned_ir()
        metrics = {
            "excess_il_db": (.4, "PASS"),
            "return_loss_db": (16, "PASS"),
            "isolation_db": (5, "FAIL"),
            "split_ratio_error_db": (.1, "PASS"),
            "phase_imbalance_deg": (1, "PASS"),
            "fbw_pct": (20, "PASS"),
        }

        def observation(values, passed=False):
            return {
                "run_id": "unit_wil", "geometry_ir": ir, "passed": passed,
                "model_path": "unit.aedt", "touchstone_path": "unit.s3p",
                "touchstone_sha256": "unit",
                "metrics": [
                    {"metric": name, "value": value, "status": status}
                    for name, (value, status) in values.items()
                ],
            }

        seed = observation(metrics)
        reduced_violation = observation(dict(metrics, isolation_db=(16, "PASS"), return_loss_db=(9.9, "FAIL")))
        hard_pass = observation(dict(metrics, isolation_db=(16, "PASS"), phase_imbalance_deg=(6, "FAIL")), passed=True)
        options = [
            {"parameter": key, "value": value, "hypothesis_id": "unit_test"}
            for key, value in (("w70_mm", -1), ("w50_mm", 1.8), ("arm_end_x_mm", 19.2))
        ]
        # The diagnostic can read this unit fixture. Its proposed actions are supplied by the test.
        point = SimpleNamespace(freq_ghz=3.5, s=[[0] * 3 for _ in range(3)])
        solved = iter((reduced_violation, hard_pass))

        def bind(candidate, run_id):
            return {**next(solved), "geometry_ir": candidate, "run_id": run_id}

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(wilkinson, "inspect_run", return_value=seed),
            patch.object(wilkinson, "build_and_solve", side_effect=bind) as solve,
            patch.object(wilkinson_feedback, "read_hfss_touchstone", return_value=SimpleNamespace(points=[point])),
            patch.object(wilkinson_feedback.dual_loop, "intervention_proposals", return_value=options),
        ):
            trace = wilkinson_feedback.run_design("test_wil", 2, folder, baseline_run_id="unit_wil")

        first, second = trace["decisions"]
        self.assertLess(first["native_score_after"], first["native_score_before"])
        self.assertEqual(first["decision"], "rollback")
        self.assertEqual(first["newly_failed_metrics"], ["return_loss_db"])
        self.assertEqual(second["parent_run"], "unit_wil")
        self.assertEqual(second["decision"], "accept")
        self.assertEqual(second["newly_failed_metrics"], [])
        self.assertTrue(trace["all_constraints_passed"])
        self.assertEqual(trace["repair_solves"], 2)
        self.assertEqual(trace["run_id"], "test_wil_r2")
        self.assertEqual(len(trace["skipped_proposals"]), 1)
        self.assertEqual(trace["skipped_proposals"][0]["parameter"], "w70_mm")
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(
            [a["geometry_ir"]["revision"] for a in trace["attempts"]],
            [ir["revision"] + 1, ir["revision"] + 2],
        )

    def test_low_and_high_isolation_edges_propose_opposite_directions(self):
        params = design.merge_known(wilkinson.dimensioned_ir()["parameters"])
        observation = {"status": "FAIL",
                       "raw_metrics": {"isolation_db": {"passed": False, "value": 10, "limit": 15}}}
        low, high = (
            policy.propose({**observation, "nulls": {"isolation_null_GHz": edge, "isolation_null_at_edge": True}},
                           params=params)["patch"]["arm_end_x_mm"]
            for edge in (2.5, 4.5)
        )
        self.assertLess(low, params["arm_end_x_mm"])
        self.assertGreater(high, params["arm_end_x_mm"])

    def test_failed_seed_retains_the_dispatched_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            journal = Path(folder) / "wilkinson_trajectory.json"

            def fail(candidate, run_id):
                trace = json.loads(journal.read_bytes())
                self.assertEqual(trace["attempts"][0]["status"], "dispatching")
                self.assertEqual(trace["attempts"][0]["geometry_ir"], candidate)
                self.assertEqual(trace["attempts"][0]["candidate_run"], run_id)
                raise RuntimeError("unit solver failure")

            with patch.object(wilkinson, "build_and_solve", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "unit solver failure"):
                    wilkinson_feedback.run_design("test_failure", 1, folder)
            trace = json.loads(journal.read_bytes())
        self.assertEqual(trace["status"], "error")
        self.assertEqual(trace["attempts"][0]["status"], "invalid_or_failed")
        self.assertEqual(trace["repair_solves"], 0)
        self.assertIsNone(trace["run_id"])
