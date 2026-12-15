"""Regression checks for rat-race port semantics, independent sizing and real archive replay."""

import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from rf_agent import rat_race as rr
from rf_agent.device_families import size_device


class RatRaceTests(unittest.TestCase):
    def test_baseline_matches_published_sizing(self):
        ir = rr.baseline_ir()
        rr.validate_ir(ir)
        seed = size_device("rat_race")
        p = ir["parameters"]
        self.assertEqual(p["radius_mm"], seed["centerline_radius_mm"])
        self.assertEqual(p["ring_width_mm"], seed["ring"]["width_mm"])
        self.assertEqual(p["feed_width_mm"], seed["feed"]["width_mm"])
        self.assertEqual(rr.ANGLES, seed["placement_angles_deg"])
        for bad in (12.45, "12.4", False, float("nan"), -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rr.validate_ir({**ir, "parameters": {**p, "radius_mm": bad}})

    def test_resume_is_exclusive_with_new_geometry(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "geometry"):
            rr.run_design("test_rr", 0, folder, rr.baseline_ir(), baseline_run_id="rr35_native_01")

    def test_sum_difference_circular_phase_and_late_band_failure(self):
        # Only a numerical unit fixture, never an HFSS artifact or design result.
        f = np.linspace(3.325, 3.675, 71)
        m = np.zeros((len(f), 4, 4), dtype=complex)
        for drive in (0, 2):
            m[:, 1, drive] = 1 / np.sqrt(2)
            m[:, 3, drive] = (-1 if drive == 0 else 1) / np.sqrt(2)
        for output in (1, 3):
            for drive in (0, 2):
                m[:, drive, output] = m[:, output, drive]
        self.assertTrue(all(v["passed"] for v in rr._metrics(f, m).values()))
        m[0, 3, 0] *= np.exp(1j * np.deg2rad(-4.5))
        m[-1, 1, 2] *= np.exp(1j * np.deg2rad(-12))
        m[10, 3, 1] = 0.21
        got = rr._metrics(f, m)
        self.assertAlmostEqual(got["difference_phase_error_deg"]["value"], 4.5)
        self.assertAlmostEqual(got["sum_phase_error_deg"]["value"], 12)
        self.assertEqual(got["sum_phase_error_deg"]["frequency_ghz"], f[-1])
        self.assertFalse(got["sum_phase_error_deg"]["passed"])
        self.assertEqual(got["isolation_db"]["channel"], "S42")
        self.assertFalse(got["isolation_db"]["passed"])

    @unittest.skipUnless(
        (rr.ARCHIVE / "rr35_native_01" / "evidence.json").is_file(), "requires real HFSS archive"
    )
    def test_real_native_archive(self):
        run = rr.inspect_run("rr35_native_01")
        self.assertEqual(run["evaluation"]["samples"], 71)
        self.assertEqual(run["evaluation"]["port_roles"], rr.PROTOCOL["port_roles"])
        self.assertEqual(run["passed"], all(m["passed"] for m in run["metrics"].values()))
        self.assertEqual(len(run["metrics"]), 8)
        with self.assertRaisesRegex(ValueError, "registration mismatch"):
            rr.evaluate(
                run["model_path"],
                run["touchstone_path"],
                expected_sha256={"model": "0" * 64, "touchstone": run["touchstone_sha256"]},
            )

    @unittest.skipUnless(
        (rr.ARCHIVE / "rr35_native_01" / "evidence.json").is_file(), "requires real HFSS archive"
    )
    def test_pass_stops_and_unimproved_trial_rolls_back(self):
        archive = rr.inspect_run("rr35_native_01")
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(rr, "build_and_solve") as solve:
                replay = rr.run_design("test_resume", 0, folder, baseline_run_id=archive["run_id"])
                solve.assert_not_called()
                self.assertEqual(replay["run_id"], archive["run_id"])
                self.assertTrue(replay["all_constraints_passed"])
            def report_for(archive_report):
                return lambda ir, run_id: {**archive_report, "run_id": run_id, "geometry_ir": ir}

            with patch.object(rr, "build_and_solve", side_effect=report_for(archive)) as solve:
                trace = rr.run_design("test_rr", 3, folder)
                self.assertEqual(solve.call_count, 1)
                self.assertTrue(trace["all_constraints_passed"])
                self.assertEqual(trace["repair_solves"], 0)
            # Deliberately replace the metric for this policy unit test only.
            fail = {
                **archive,
                "passed": False,
                "metrics": {"sum_phase_error_deg": {"value": 13.0, "limit": 10.0, "passed": False}},
            }
            with patch.object(rr, "build_and_solve", side_effect=report_for(fail)) as solve:
                trace = rr.run_design("test_rr", 1, folder)
                self.assertEqual(trace["run_id"], "test_rr_seed")
                self.assertEqual(solve.call_count, 2)
                self.assertEqual(trace["decisions"][0]["decision"], "rollback")
                self.assertFalse(trace["all_constraints_passed"])
                self.assertEqual(trace["repair_solves"], 1)

    def test_a_better_score_cannot_trade_a_passing_mode_for_a_failing_mode(self):
        geometry = rr.baseline_ir()
        invalid = deepcopy(geometry)
        invalid["parameters"]["radius_mm"] = -1
        valid = deepcopy(geometry)
        valid["parameters"]["radius_mm"] += .1
        valid["revision"] += 1
        seed = {
            "run_id": "unit_rr", "geometry_ir": geometry, "passed": False,
            "model_path": "unit.aedt", "touchstone_path": "unit.s4p",
            "model_sha256": "model", "touchstone_sha256": "touchstone",
            "metrics": {
                "difference_phase_error_deg": {"value": 20, "limit": 10, "passed": False},
                "sum_phase_error_deg": {"value": 1, "limit": 10, "passed": True},
            },
        }
        trial = {
            **seed, "run_id": "test_rr_r1", "geometry_ir": valid,
            "metrics": {
                "difference_phase_error_deg": {"value": 1, "limit": 10, "passed": True},
                "sum_phase_error_deg": {"value": 10.1, "limit": 10, "passed": False},
            },
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(rr, "inspect_run", return_value=seed),
            patch.object(rr, "_proposals", return_value=[(invalid, {"new_mm": -1}), (valid, {"new_mm": 12.5})]),
            patch.object(rr, "build_and_solve", return_value=trial) as solve,
        ):
            trace = rr.run_design("test_rr", 1, folder, baseline_run_id=seed["run_id"])
        solve.assert_called_once_with(valid, "test_rr_r1")
        self.assertLess(rr._score(trial), rr._score(seed))
        self.assertEqual(trace["run_id"], seed["run_id"])
        self.assertEqual(trace["repair_solves"], 1)
        self.assertEqual(trace["skipped_proposals"][0]["proposal"]["new_mm"], -1)
        self.assertEqual(trace["decisions"][0]["decision"], "rollback")
        self.assertEqual(trace["decisions"][0]["newly_failed_metrics"], ["sum_phase_error_deg"])


if __name__ == "__main__":
    unittest.main()
