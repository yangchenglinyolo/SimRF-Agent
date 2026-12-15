"""Check feedback admission and re-verification without launching HFSS."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rf_agent import feedback_loop


class BranchlineFeedbackTests(unittest.TestCase):
    def test_different_declared_threshold_cannot_pass_as_the_frozen_protocol(self):
        archive = feedback_loop.ARCHIVE / "j_e03ff90e88c047d89f_r1"
        if not (archive / "evidence.json").is_file():
            self.skipTest("requires the saved HFSS candidate")
        protocol = feedback_loop.read_json(feedback_loop.PROTOCOL)
        protocol["metrics"]["return_loss_db"]["threshold"] += 1
        with TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            feedback_loop.save(path, protocol)
            with patch.object(feedback_loop, "PROTOCOL", path):
                with self.assertRaisesRegex(ValueError, "thresholds or units differ"):
                    feedback_loop.inspect_run(archive)

    def test_archived_response_and_previous_dimension_are_rechecked(self):
        archive = feedback_loop.ARCHIVE / "feedback" / "j_e03ff90e88c047d89f" / "trajectory.json"
        if not archive.is_file():
            self.skipTest("requires the saved HFSS repair trace")
        original = feedback_loop.read_json(archive)
        self.assertTrue(feedback_loop.verify_trajectory(archive)["verified"])
        with TemporaryDirectory() as directory:
            altered = Path(directory) / "trajectory.json"
            trace = deepcopy(original)
            trace["events"][-1]["proposal"]["old_mm"] += .1
            feedback_loop.save(altered, trace)
            with self.assertRaisesRegex(ValueError, "name the previous value"):
                feedback_loop.verify_trajectory(altered)
            trace = deepcopy(original)
            event = trace["events"][-1]
            event["tested_response"]["direction_supported"] = not event["tested_response"]["direction_supported"]
            feedback_loop.save(altered, trace)
            with self.assertRaisesRegex(ValueError, "physical response disagrees"):
                feedback_loop.verify_trajectory(altered)

    def test_attempt_identity_mismatch_is_recorded_as_failed(self):
        ir = {"revision": 2, "parameters": {"width_mm": 3.0}}
        trace = {"status": "running", "attempts": []}
        with TemporaryDirectory() as directory:
            journal = Path(directory) / "trajectory.json"
            with self.assertRaisesRegex(ValueError, "different candidate or geometry"):
                feedback_loop.solve_candidate(
                    lambda geometry, run_id: {"run_id": run_id + "_wrong", "geometry_ir": geometry},
                    ir, "unit_candidate", trace, journal, parent_run="unit_parent",
                )
            recorded = json.loads(journal.read_bytes())
        self.assertEqual(recorded["status"], "error")
        self.assertEqual(recorded["attempts"][0]["status"], "invalid_or_failed")
        self.assertEqual(recorded["attempts"][0]["parent_run"], "unit_parent")
