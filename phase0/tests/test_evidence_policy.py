"""Exercise both the RF tool contract and the archived feedback validator."""
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase1/rf_tool"))
import evaluate_sparameters as tool
import validate_phase0 as checks


class TestEvidencePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        entry = checks.read(tool.PHASE0 / "dataset_manifest.json")["records"][0]
        cls.files = {key: tool.PHASE0 / entry[key] for key in (
            "design_spec", "geometry_spec", "simulation_result", "feedback_report", "trajectory")}
        cls.records = {key: checks.read(path) for key, path in cls.files.items()}
        cls.simulation_id = cls.records["simulation_result"]["id"]
        cls.design_id = cls.records["design_spec"]["id"]

    def call(self, *args):
        return tool.evaluate_sparameters(*(args or (self.simulation_id, self.design_id)))

    def test_real_baseline_recomputed_with_both_artifacts(self):
        # The tool must succeed without reading any archived feedback.
        def read_inputs(path):
            self.assertNotEqual(path, self.files["feedback_report"])
            return checks.read(path)
        with patch.object(tool, "read", side_effect=read_inputs):
            out = self.call()
        self.assertEqual(out["status"], "OK", out)
        self.assertIs(out["passed"], False)
        self.assertTrue(out["model_path"].endswith(".aedt"))
        self.assertTrue(out["touchstone_path"].endswith(".s4p"))
        checks.verify_feedback(self.records["feedback_report"], out["feedback_report"])
        for key, artifact in (("model_sha256", "model_artifact"), ("touchstone_sha256", "touchstone")):
            self.assertEqual(out[key], self.records["simulation_result"][artifact]["sha256"])
        self.assertEqual(out["constraint_violations"], {m["metric"]:m["violation"] for m in out["metrics"]})
        json.dumps(out, allow_nan=False)

    def test_invalid_ids(self):
        for ids, code in [
            (("no-such-simulation", self.design_id), "UNKNOWN_SIMULATION_ID"),
            ((self.simulation_id, "wrong-design"), "DESIGN_ID_MISMATCH"),
            ((None, self.design_id), "INVALID_INPUT"),
        ]:
            with self.subTest(code=code):
                self.assertEqual(self.call(*ids)["error_code"], code)

    def test_invalid_evidence_has_no_score_or_report(self):
        cases = [
            ("simulation_result", ("ports", 1, "role"), "coupled", "PORT_MAPPING_MISMATCH"),
            ("geometry_spec", ("ports", 3, "name"), "P2", "PORT_MAPPING_MISMATCH"),
            ("simulation_result", ("execution", "port_order"), [1,3,2,4], "PORT_MAPPING_MISMATCH"),
            ("simulation_result", ("status",), "failed", "SOLVE_INVALID"),
            ("simulation_result", ("data_origin",), "synthetic", "SCHEMA_INVALID"),
            ("simulation_result", ("mesh_convergence",), "unknown", "SOLVE_INVALID"),
            ("simulation_result", ("provenance","source_kind"), "synthetic", "SOURCE_MISMATCH"),
            ("simulation_result", ("model_artifact","sha256"), "0"*64, "MODEL_HASH_MISMATCH"),
            ("simulation_result", ("touchstone","sha256"), "0"*64, "TOUCHSTONE_HASH_MISMATCH"),
            ("simulation_result", ("touchstone","path"), "../wrong.s4p", "INVALID_PATH"),
            ("simulation_result", ("solver_version",), "other HFSS", "SOLVE_EVIDENCE_MISMATCH"),
            ("geometry_spec", ("revision",), 2, "MODEL_VERSION_MISMATCH"),
            ("geometry_spec", ("parameters","series_arm_width","value"), 10.4, "MODEL_VERSION_MISMATCH"),
            ("design_spec", ("geometry_id",), "stale", "OBJECT_LINK_MISMATCH"),
            ("design_spec", ("schema_version",), "99", "SCHEMA_INVALID"),
            ("design_spec", ("evaluation_protocol_id",), "unknown", "SCHEMA_INVALID"),
            ("design_spec", ("constraints",0,"threshold"), 7, "PROTOCOL_MISMATCH"),
            ("design_spec", ("constraints",0,"unit"), "deg", "PROTOCOL_MISMATCH"),
            ("design_spec", ("substrate","name"), "FR4", "MODEL_VERSION_MISMATCH"),
            ("design_spec", ("substrate","relative_permittivity"), 4.3, "MODEL_VERSION_MISMATCH"),
            ("design_spec", ("substrate","loss_tangent"), 0.02, "MODEL_VERSION_MISMATCH"),
            ("design_spec", ("substrate","thickness_mm"), 0.8, "MODEL_VERSION_MISMATCH"),
            ("design_spec", ("substrate","copper_thickness_mm"), 0.018, "MODEL_VERSION_MISMATCH"),
            ("simulation_result", ("execution","copper_thickness_mm"), 0.07, "MODEL_VERSION_MISMATCH"),
        ]
        for obj, fields, value, code in cases:
            with self.subTest(obj=obj, fields=fields):
                changed = copy.deepcopy(self.records[obj])
                target = changed
                for key in fields[:-1]:
                    target = target[key]
                target[fields[-1]] = value
                def read_modified(path):
                    return changed if path == self.files[obj] else checks.read(path)
                with patch.object(tool, "read", side_effect=read_modified):
                    out = self.call()
                self.assertEqual(out.get("error_code"), code, out)
                self.assertEqual(set(out), {"status","error_code","message"})

    def test_archived_feedback_and_trajectory_guards(self):
        report = self.call()["feedback_report"]
        edits = [
            lambda r: r.update(design_id="foreign-design"),
            lambda r: r.update(metrics=r["metrics"][:1]),
            lambda r: r["metrics"][0].update(threshold=-99),
            lambda r: r["metrics"][0].update(unit="kg"),
            lambda r: r["metrics"][0].update(worst_frequency_ghz=8.1),
            lambda r: r.pop("pvs"),
        ]
        for edit in edits:
            changed = copy.deepcopy(self.records["feedback_report"])
            edit(changed)
            with self.assertRaises(checks.EvidenceError):
                checks.verify_feedback(changed, report)
        events = self.records["trajectory"]["events"]
        for sequence in (list(reversed(events)), [*events[:2], dict(events[2], verification_status="verified")]):
            with self.assertRaises(checks.EvidenceError):
                checks.verify_trajectory(dict(self.records["trajectory"], events=sequence), self.records["simulation_result"])


if __name__ == "__main__":
    unittest.main()
