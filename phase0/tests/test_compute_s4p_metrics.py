"""Regression checks for valid HFSS data and invalid input to the Stage 0 evaluator."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PHASE0 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE0 / "scripts"))
from compute_s4p_metrics import evaluate  # noqa: E402


class TestS4PEvaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.sample = Path(temp.name) / "interface_fixture.s4p"

    def fixture(self, header="# GHz S MA R 50", frequencies=(3.1, 3.3, 3.5, 3.7, 3.9),
                change=None):
        # Synthetic inputs only exercise file handling and rejection behavior.
        rows = [header]
        for frequency in frequencies:
            pairs = ["0.3 45"] * 16
            if change:
                index, replacement = change
                pairs[index] = replacement
            rows.append(f"{frequency} " + " ".join(pairs))
        self.sample.write_text("\n".join(rows), encoding="ascii")
        return self.sample

    def test_real_case_matches_archived_metrics(self):
        archive = PHASE0 / "records" / "COUPLER_3P5_BRANCHLINE" / "computed_metrics.run001.json"
        expected = json.loads(archive.read_text(encoding="utf-8"))
        observed = evaluate(PHASE0.parent / expected["source_path"])
        for field in ("metrics", "pvs", "all_constraints_passed"):
            self.assertEqual(observed[field], expected[field])

    def test_nonfinite_and_unrepresentable_s_parameters_rejected(self):
        for value in ("NaN 0", "Inf 1", "1 -inf", "-1 0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate(self.fixture(change=(0, value)))
        with self.assertRaises(ValueError):
            evaluate(self.fixture(header="# GHz S DB R 50", change=(0, "7000 0")))

    def test_non_s_or_ambiguous_metadata_rejected(self):
        for header in ("# GHz Y MA R 50", "# GHz Z MA R 50", "# GHz S MA R 75",
                       "# GHz S UNKNOWN R 50", "# GHz S MA R", "# GHz S MA R 50\n# GHz S MA R 50"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                evaluate(self.fixture(header=header))

    def test_measured_band_endpoints_required(self):
        for frequencies in ((3.5, 3.505, 3.51, 3.515, 3.52), (3.09, 3.2, 3.3, 3.5, 3.7, 3.9),
                            (3.1, 3.3, 3.5, 3.7, 3.8, 3.91)):
            with self.subTest(frequencies=frequencies), self.assertRaises(ValueError):
                evaluate(self.fixture(frequencies=frequencies))

    def test_unit_conversion_counts_edge_samples(self):
        reference = evaluate(self.fixture())
        for unit, scale in (("MHz", 10**3), ("kHz", 10**6), ("Hz", 10**9)):
            points = [int(f * scale) for f in (3.1, 3.3, 3.5, 3.7, 3.9)]
            actual = evaluate(self.fixture(header=f"# {unit} S MA R 50", frequencies=points))
            self.assertEqual(actual["pvs"], reference["pvs"])

    def test_undefined_phase_and_ratio_rejected(self):
        for channel in (4, 8):  # row-major S21 and S31
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                evaluate(self.fixture(change=(channel, "0 0")))

    def test_cli_reports_invalid_without_scores(self):
        cli = PHASE0 / "scripts" / "compute_s4p_metrics.py"
        path = self.fixture(change=(0, "NaN 0"))
        output = subprocess.run([sys.executable, "-B", str(cli), str(path)], text=True, capture_output=True)
        self.assertNotEqual(output.returncode, 0)
        error = json.loads(output.stdout)
        self.assertEqual(error["status"], "INVALID")
        self.assertNotIn("pvs", error)
        self.assertNotIn("metrics", error)


if __name__ == "__main__":
    unittest.main()
