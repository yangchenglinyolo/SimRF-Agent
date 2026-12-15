"""Regression tests for geometry-only, circuit-level screening of RF candidates."""
import unittest
from unittest.mock import patch

import numpy as np

from phase0.scripts.compute_s4p_metrics import parse_s4p
from rf_agent import builder, feedback_loop, synthesis


class CouplerCandidateTests(unittest.TestCase):
    def _require_baseline_002(self):
        directory = builder.ARCHIVE / "baseline_002"
        if not (directory / "geometry_ir.json").exists():
            self.skipTest("Local HFSS archive baseline_002 absent in lightweight checkout")
        return directory

    def test_singular_reference_does_not_pretend_to_calibrate(self):
        geometry = builder.baseline_ir()["parameters"]
        dimensions = [geometry[name] for name in synthesis.NAMES]
        # Ideal shorts make the modal admittance transform singular.
        with self.assertRaisesRegex(ValueError, "singular circuit calibration"):
            synthesis._CalibratedCircuit([3.5], [-np.eye(4)], dimensions, builder.hf.SUBSTRATE)

    def test_dimension_worksheet_uses_mm_ghz_and_preserves_snapped_geometry(self):
        directory = self._require_baseline_002()
        reference = feedback_loop.inspect_run(directory)
        ir = reference["geometry_ir"]
        stack = builder.hf.SUBSTRATE
        sheet = synthesis.dimensions_for_bridge(ir, stack, 3.5, 50)
        self.assertEqual(sheet["candidate_dimensions_mm"], ir["parameters"])
        arms = sheet["classical_equal_split_seed"]["arms"]
        self.assertGreater(arms["series"]["width_mm"], arms["shunt"]["width_mm"])
        for name, target in (("series", 50 / np.sqrt(2)), ("shunt", 50)):
            arm = arms[name]
            continuous = synthesis.microstrip(arm["continuous_width_mm"], stack["height_mm"], stack["permittivity"])
            self.assertAlmostEqual(continuous["impedance_ohm"], target, places=7)
            self.assertLessEqual(abs(arm["width_mm"] - arm["continuous_width_mm"]), .0500001)
            self.assertAlmostEqual(arm["quarter_wave_centerline_mm"] * np.sqrt(arm["effective_er"]) * 4 * 3.5, 299.792458)
        self.assertEqual(sheet["geometry_checks_mm"]["copper"], stack["copper_thickness_mm"])
        for name, dimension in ir["parameters"].items():
            self.assertEqual(sheet["aedt_parameters"][name], {"variable": builder.PARAMETERS[name][0], "value_mm": dimension})

    def test_standalone_proposals_are_individual_trials_with_evidence(self):
        directory = self._require_baseline_002()
        run = feedback_loop.inspect_run(directory)
        options = synthesis.calibrated_options(run)
        self.assertCountEqual([option["parameter"] for option in options], synthesis.NAMES)
        for option in options:
            name = option["parameter"]
            ir = run["geometry_ir"]
            self.assertEqual(option["old_mm"], ir["parameters"][name])
            self.assertNotEqual(option["new_mm"], option["old_mm"])
            self.assertIn(synthesis.NOTICE, option["expected_response"])
            self.assertEqual(option["baseline_evidence"], run["evidence"])
            self.assertEqual(option["status"], "candidate")
            self.assertEqual(option["violated_constraints"], [m for m in run["metrics"] if not m["passed"]])
            builder.validate_ir(feedback_loop.changed_ir(ir, name, option["new_mm"], ir["revision"] + 1))
        # Bounds with two allowed dimensions and a rejection of one leave one legal probe.
        options = synthesis.calibrated_options(run, {"shunt_width_mm"},
                                               {"series_width_mm": (2.8, 2.9), "shunt_width_mm": (1.6, 1.9)})
        self.assertEqual([(o["parameter"], o["new_mm"]) for o in options], [("series_width_mm", 2.9)])
        self.assertEqual(synthesis.calibrated_options({"passed": True}), [])
        self.assertEqual(synthesis.calibrated_options(run, set(synthesis.NAMES)), [])

    def test_reference_response_reproduces_all_scored_paths(self):
        directory = self._require_baseline_002()
        run = feedback_loop.inspect_run(directory)
        freqs, raw, _ = parse_s4p(directory / "coupler.s4p")
        matrix = np.asarray(raw)
        parameters = run["geometry_ir"]["parameters"]
        dimensions = np.array([parameters[name] for name in synthesis.NAMES])
        substrate = feedback_loop.read_json(directory / "preflight.json")["material"]
        model = synthesis._CalibratedCircuit(freqs, matrix, dimensions, substrate)
        expected = np.stack([matrix[:, 0, 0], matrix[:, 1, 0], matrix[:, 2, 0],
                             matrix[:, 3, 0], matrix[:, 1, 2]], axis=-1)
        np.testing.assert_allclose(model.predict(dimensions[None, :])[0], expected, atol=1e-12)

    def test_candidate_is_repeatable_grid_ir_and_never_invokes_solver(self):
        directory = self._require_baseline_002()
        before = feedback_loop.read_json(directory / "geometry_ir.json")
        with patch.object(builder, "build_and_solve", side_effect=AssertionError("unexpected solve")):
            first = synthesis.suggest_geometry(directory)
            self.assertEqual(first, synthesis.suggest_geometry(directory))
        builder.validate_ir(first)
        self.assertEqual(first["revision"], before["revision"] + 1)
        self.assertNotEqual(first["parameters"], before["parameters"])
        self.assertEqual(before, feedback_loop.read_json(directory / "geometry_ir.json"))
