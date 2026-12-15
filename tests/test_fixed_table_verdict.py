import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rf_agent.fixed_table_coverage_band import SWEEP_MHZ, evaluate
from rf_agent.fixed_table_verdict import evaluate_verdict, evaluate_verdict_file


def add(data, mesh, tier, freq, width, start=0, count=128, first=0):
    for code, phase in enumerate(np.linspace(start, start + width, count), first):
        data[mesh, tier, code, freq] = np.exp(1j * np.deg2rad(phase))


class FixedTableVerdictTests(unittest.TestCase):
    def test_dense_only_counterexample_and_common_upper_bound(self):
        data = {}
        for mesh in "CF":
            add(data, mesh, 0, 3404, 360)
        v = evaluate_verdict(evaluate(data, {}))
        for metric in ("low", "common"):
            item = v["metrics"][metric]
            self.assertEqual(item["counterexample_mhz"], [3404])
            witness, = item["counterexamples"]
            self.assertEqual(witness["grid"], "direct_51")
            self.assertAlmostEqual(witness["meshes"]["F"]["upper"], 360)
        self.assertEqual(witness["meshes"]["C"]["upper_basis"], "complete_low")
        self.assertEqual(v["metrics"]["high"]["status"], "pending")
        self.assertFalse(v["terminal"])

    def test_measured_prefix_certifies_band_before_all_states(self):
        data = {}
        for f in SWEEP_MHZ:
            for mesh in "CF":
                for tier in (0, 1):
                    add(data, mesh, tier, f, 405, start=tier * 5, count=64)
        v = evaluate_verdict(evaluate(data, {}))
        self.assertEqual([m["status"] for m in v["metrics"].values()], ["supported"] * 3)
        self.assertTrue(v["all_decided"])
        self.assertFalse(v["all_direct_states_measured"])

    def test_unanchored_measured_segments_do_not_certify_common(self):
        data = {}
        for f in SWEEP_MHZ:
            for mesh in "CF":
                for tier in (0, 1):
                    add(data, mesh, tier, f, 410, first=40, count=65)
        v = evaluate_verdict(evaluate(data, {}))["metrics"]
        self.assertEqual(v["high"]["status"], "supported")
        self.assertEqual(v["common"]["status"], "pending")

    def test_conflicting_meshes_and_different_frequency_shortfalls(self):
        data = {}
        add(data, "C", 0, 3404, 360)
        add(data, "F", 0, 3404, 410)
        add(data, "F", 0, 3408, 362)
        item = evaluate_verdict(evaluate(data, data))["metrics"]["low"]
        self.assertEqual(item["status"], "indeterminate")
        self.assertEqual(item["mesh_disagreement_mhz"], [3404])
        self.assertEqual(item["counterexample_mhz"], [])
        add(data, "C", 0, 3408, 365)
        item = evaluate_verdict(evaluate(data, data))["metrics"]["low"]
        self.assertEqual(item["status"], "below_target")
        self.assertEqual(item["counterexample_mhz"], [3408])

    def test_single_complete_command_or_interpolation_never_bridges_holes(self):
        native = {}
        for f in SWEEP_MHZ:
            for mesh in "CF":
                for tier in (0, 1):
                    add(native, mesh, tier, f, 440, start=tier)
        direct = {k: z for k, z in native.items() if k[2] in (0, 127)}
        v = evaluate_verdict(evaluate(direct, native))
        self.assertTrue(all(m["status"] == "pending" for m in v["metrics"].values()))

    def test_winding_independent_bound_without_frequency_reference(self):
        data = {}
        for mesh in "CF":
            for tier in (0, 1):
                add(data, mesh, tier, 3404, 390, start=tier * 70)
        item = evaluate_verdict(evaluate(data, {}))["metrics"]["common"]
        proof, = item["counterexamples"]
        self.assertEqual(proof["meshes"]["C"]["upper_basis"], "best_overlap_over_all_integral_turns")
        self.assertAlmostEqual(proof["meshes"]["C"]["upper"], 320)
        self.assertIsNone(proof["meshes"]["C"]["lower"])

    def test_sparse_winding_can_hide_one_full_turn(self):
        data = {}
        anchors = [3400, 3420, 3440, 3460, 3480, 3500]
        offsets = [0, 0, 0, 120, -120, 0]
        for mesh in "CF":
            for tier in (0, 1):
                for freq, delta in zip(anchors, offsets):
                    add(data, mesh, tier, freq, 0, start=tier * delta, count=1)
                add(data, mesh, tier, 3400, 400)
        s = evaluate(data, {})
        sparse = next(r for r in s["rows"] if r["mesh"] == "C" and r["mhz"] == 3400)
        self.assertAlmostEqual(sparse["common"]["span_deg"], 40)
        self.assertEqual(evaluate_verdict(s)["metrics"]["common"]["counterexample_mhz"], [])
        for mesh in "CF":
            for tier in (0, 1):
                for freq in range(3404, 3500, 4):
                    add(data, mesh, tier, freq, 0, start=tier * np.interp(freq, anchors, offsets), count=1)
        item = evaluate_verdict(evaluate(data, {}))["metrics"]["common"]
        self.assertEqual(item["counterexample_mhz"], [])
        self.assertIn(3400, item["supported_mhz"])

    def test_complete_unresolvable_phase_and_threshold(self):
        data = {}
        for mesh in "CF":
            for tier in (0, 1):
                for f in SWEEP_MHZ:
                    add(data, mesh, tier, f, 380 - 5e-10)
                    if tier == 1:
                        data[mesh, tier, 80, f] = 0j
        v = evaluate_verdict(evaluate(data, {}))
        self.assertTrue(v["terminal"])
        self.assertFalse(v["all_decided"])
        self.assertTrue(all(m["status"] == "indeterminate" for m in v["metrics"].values()))
        self.assertEqual(v["metrics"]["low"]["counterexample_mhz"], [])

    def test_receipt_identity_and_direct_data_only(self):
        s = evaluate({}, {})
        s["source_runs"] = [dict(mesh="C", tier=0, code=0, project="a.aedt", model_sha256="m",
                                 export="a.s2p", export_sha256="e", direct_mhz=[3500])]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "status.json"
            path.write_text(json.dumps(s), encoding="utf-8")
            first = evaluate_verdict_file(path)
            s["source_runs"][0]["export_sha256"] = "e2"
            path.write_text(json.dumps(s), encoding="utf-8")
            second = evaluate_verdict_file(path)
            self.assertNotEqual(first["source_sha256"], second["source_sha256"])
            self.assertNotEqual(first["direct_source_index_sha256"], second["direct_source_index_sha256"])
        s["direct_51_rows"][0]["evidence_counts"][0]["interpolated"] = 1
        with self.assertRaises(ValueError):
            evaluate_verdict(s)


if __name__ == "__main__":
    unittest.main()
