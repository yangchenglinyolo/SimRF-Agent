"""Read-only workbench contract, including a nonreciprocal matrix-order regression."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rf_agent import records, web_data


class WebDataTests(unittest.TestCase):
    def test_nonreciprocal_four_port_curves_use_the_first_column(self):
        # Synthetic parser fixture only. Distinct S12/S21 and complex S31 catch both
        # an input/output transpose and an accidental plot of real(S) instead of |S|.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "port_order.s4p"
            path.write_text("# GHz S RI R 50\n3.5  0 0  .81 0  .82 0  .83 0\n"
                            " .2 0  .01 0  .02 0  .03 0\n"
                            " .3 .4  .04 0  .05 0  .06 0\n"
                            " .1 0  .07 0  .08 0  .09 0\n", encoding="ascii")
            result = web_data._curves(path)
        self.assertEqual(result["frequencies_ghz"], [3.5])
        self.assertEqual(result["series"]["S11"], [None])
        for trace, magnitude in [("S21", .2), ("S31", .5), ("S41", .1)]:
            self.assertAlmostEqual(result["series"][trace][0], 20 * math.log10(magnitude))

    def test_index_does_not_replay_native_results(self):
        with patch.object(records, "_canonical", side_effect=AssertionError("index evaluated a run")):
            index = web_data.bootstrap()
        ids = [r["id"] for r in index["runs"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("baseline_002", ids)
        self.assertIn(index["default_run_id"], ids)
        self.assertNotIn("benchmarks", ids)
        self.assertFalse(any("pvs" in run for run in index["runs"]))

    def test_downloads_are_fixed_and_require_valid_evidence(self):
        for run_id, kind in [("../baseline_002", "model"), ("baseline_002", "../coupler.aedt"),
                             ("controller", "report"), ("not_a_run", "model")]:
            with self.subTest(run_id=run_id, kind=kind), self.assertRaises(FileNotFoundError):
                web_data.archive_file(run_id, kind)
        with patch.object(records, "_canonical", side_effect=ValueError("evidence invalid")):
            with self.assertRaisesRegex(ValueError, "evidence invalid"):
                web_data.archive_file("baseline_002", "touchstone")

    def test_real_run_replays_the_feedback_and_supplies_both_artifacts(self):
        run_id = "ma_baf9f59f5f23_r2"
        detail = web_data.run_detail(run_id)
        json.dumps(detail, allow_nan=False)
        self.assertEqual(detail["warnings"], [])
        self.assertEqual(detail["simulation_id"], "rf:" + run_id)
        report = records.read(records.ARCHIVE / run_id / "records/FeedbackReport.json")
        self.assertEqual(detail["pvs"], report["pvs"])
        self.assertEqual(detail["passed"], report["all_constraints_passed"])
        for kind in ("model", "touchstone", "report"):
            artifact = detail["artifacts"][kind]
            path = web_data.archive_file(run_id, kind)
            self.assertEqual(path, records.ROOT / artifact["path"])
            self.assertEqual(records.sha256(path), artifact["sha256"])
            self.assertEqual(artifact["download_url"], f"/api/runs/{run_id}/files/{kind}")
        self.assertEqual([r["role"] for r in detail["roles"]],
                         ["Planner", "Builder", "Diagnostician", "Repair", "Diagnostician", "Repair"])
        self.assertEqual(len(set(r["session_id"] for r in detail["roles"])), len(detail["roles"]))
        trials = detail["feedback_trajectory"]
        self.assertEqual(trials[0]["run_id"], trials[1]["parent_run"])
        self.assertEqual(trials[-1]["artifacts"]["model"], detail["artifacts"]["model"])
        self.assertEqual(trials[-1]["artifacts"]["touchstone"], detail["artifacts"]["touchstone"])
        for trial in trials:
            for pair in (trial["artifacts"], trial["parent_artifacts"]):
                self.assertEqual(set(pair), {"model", "touchstone"})
                for artifact in pair.values():
                    self.assertEqual(records.sha256(records.ROOT / artifact["path"]), artifact["sha256"])


if __name__ == "__main__":
    unittest.main()
