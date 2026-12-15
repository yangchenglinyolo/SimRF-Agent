"""Check explicit calibration-set selection, reproducibility and candidate provenance."""
from pathlib import Path
import unittest
from unittest.mock import patch

from rf_agent import builder, feedback_loop, sizing_calibration as sizing


class ReferenceSetCalibrationTests(unittest.TestCase):
    def test_reject_implicit_or_unlisted_reference(self):
        with patch.object(sizing.web_data, "archive_file", side_effect=AssertionError("unexpected archive access")):
            for ids, reference in (([], None), (["baseline_002"], "other"), (["../runs"], None)):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    sizing.calibrate_candidates(ids, reference_run_id=reference)

    def test_equal_geometry_is_used_once_and_search_stays_on_grid(self):
        # Two physically identical archived geometries from independently named runs.
        ids = ["cma_gate8_c1", "baseline_002", "baseline_002", "ma_64a457c52925_r1"]
        with (patch.object(sizing, "POPULATION", 12), patch.object(sizing, "GENERATIONS", 3),
              patch.object(sizing.web_data, "bootstrap", side_effect=AssertionError("unrequested archive scan")),
              patch.object(sizing.web_data, "archive_file", wraps=sizing.web_data.archive_file) as read):
            result = sizing.calibrate_candidates(ids, reference_run_id="baseline_002", seed=60)
            self.assertCountEqual([call.args[0] for call in read.call_args_list], set(ids))
            self.assertEqual(result, sizing.calibrate_candidates(ids, reference_run_id="baseline_002", seed=60))
        self.assertEqual(result["inputs"]["run_ids"], ids)
        self.assertEqual(result["fit_run_ids"], ["baseline_002", "ma_64a457c52925_r1"])
        for row in result["sources"]:
            self.assertEqual(feedback_loop.digest(Path(row["touchstone_path"])), row["touchstone_sha256"])
            self.assertEqual(feedback_loop.digest(Path(row["model_path"])), row["model_sha256"])
            if row["run_id"] == "cma_gate8_c1":
                self.assertFalse(row["used_for_fit"])
                self.assertEqual(row["geometry_representative"], "baseline_002")
        for family, row in result["candidates"].items():
            self.assertIn(sizing.synthesis.NOTICE, row["notice"])
            self.assertEqual(row["status"], "CANDIDATE")
            builder.validate_ir(row["geometry_ir"])
            length = row["geometry_ir"]["parameters"]["feed_length_mm"]
            self.assertEqual(length >= 16.0, family == "extended")
            self.assertIn(row["nearest_reference_run_id"], result["fit_run_ids"])
            self.assertNotIn("passed", row)
