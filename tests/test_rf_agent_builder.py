"""Geometry and native-proof gates before any HFSS candidate is evaluated."""
import copy
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from rf_agent.builder import _convergence, baseline_ir, build_and_solve, validate_ir
from tools.hfss.hfss_common import create_airbox, export_solved_touchstone


class BranchlineGateTest(unittest.TestCase):
    def test_export_requires_a_new_confirmed_file(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "coupler.s4p"
            output.write_bytes(b"previous evidence")
            app = MagicMock()

            def export(receipt, content):
                def call(**options):
                    target = Path(options["output_file"])
                    self.assertNotEqual(target, output)
                    target.write_bytes(content)
                    return target if receipt is None else receipt

                return call

            for receipt, content in ((False, b"partial attempt"), (output, b"wrong receipt"), (None, b"")):
                app.export_touchstone.side_effect = export(receipt, content)
                with self.assertRaisesRegex(RuntimeError, "Touchstone export failed"):
                    export_solved_touchstone(app, output, "Sweep1")
                self.assertEqual(output.read_bytes(), b"previous evidence")
            app.export_touchstone.side_effect = export(None, b"new test bytes")
            self.assertEqual(Path(export_solved_touchstone(app, output, "Sweep1")), output.resolve())
            self.assertEqual(output.read_bytes(), b"new test bytes")

    def test_airbox_requires_six_distinct_external_faces(self):
        app = MagicMock()
        app.modeler.create_box.return_value.name = "AirBox"
        lookup = app.modeler.get_faceid_from_position
        lookup.side_effect = [1, 2, 3, 4, 5, 6]
        create_airbox(app, (-10, -20, -30, 20, 40, 50), None)
        self.assertEqual([call.args[0] for call in lookup.call_args_list],
                         [[-10,10,10], [20,10,10], [5,-20,10], [5,40,10], [5,10,-30], [5,10,50]])
        app.assign_radiation_boundary_to_faces.assert_called_once_with([1,2,3,4,5,6], name="Radiation")
        app.assign_radiation_boundary_to_faces.reset_mock()
        lookup.side_effect = [1, 2, 3, 4, 5, 5]
        with self.assertRaises(RuntimeError):
            create_airbox(app, (-10, -20, -30, 20, 40, 50), None)
        app.assign_radiation_boundary_to_faces.assert_not_called()

    def test_grid_and_topology(self):
        validate_ir(baseline_ir())
        for key, value in [
            ("series_width_mm", 2.803), ("feed_width_mm", float("nan")),
            ("arm_length_mm", True), ("arm_length_mm", 4.0), ("feed_length_mm", 0.5)
        ]:
            with self.subTest(key=key, value=value):
                ir = baseline_ir()
                ir["parameters"][key] = value
                with self.assertRaises(ValueError):
                    validate_ir(ir)

    def test_invalid_template_and_non_ascii_work_root(self):
        wrong = copy.deepcopy(baseline_ir())
        wrong["topology"] = "other"
        with self.assertRaises(ValueError):
            validate_ir(wrong)
        with self.assertRaises(ValueError):
            build_and_solve(baseline_ir(), "case1", work_root=Path("C:/测试"))
        with self.assertRaises(ValueError):
            build_and_solve(baseline_ir(), "../outside")

    def test_failed_native_readback_blocks_solve_and_preserves_measurements(self):
        checks = [{"name": "P2 physical integration line mm", "passed": False,
                   "observed": [0, 0, 0], "expected": [1, 0, 0]}]
        with TemporaryDirectory() as directory:
            base = Path(directory)
            with (
                patch("tools.hfss.hfss_common.launch_hfss"),
                patch("rf_agent.builder._build_geometry", return_value={"aedt_validation": True}),
                patch("rf_agent.model_audit._extract"),
                patch("rf_agent.model_audit.inspect_native", return_value=checks),
                patch("tools.hfss.hfss_common.solve_and_export") as solve,
            ):
                with self.assertRaisesRegex(ValueError, "P2 physical integration line"):
                    build_and_solve(baseline_ir(), "wrong_port", archive_root=base / "archive", work_root=base / "work")
            solve.assert_not_called()
            report = json.loads((base / "work/wrong_port/preflight.json").read_bytes())["native_model"]
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["checks"], checks)
            self.assertFalse((base / "archive").exists())

    def test_reject_nonconverged_or_one_pass_result(self):
        source = (Path(__file__).resolve().parents[1] / "runs/hfss_baselines_v011" /
                  "branchline_3p5_protocol_v1/convergence.prop").read_text()
        with TemporaryDirectory() as td:
            prop = Path(td) / "convergence.prop"
            prop.write_text(source)
            with self.assertRaises(RuntimeError):
                _convergence(prop)
            improved = source.replace("Passes  : 1", "Passes  : 2").replace("Passes : 1", "Passes : 2")
            prop.write_text(improved)
            self.assertTrue(_convergence(prop)["converged"])
            prop.write_text(improved.replace("Converged : Yes", "Converged : No"))
            with self.assertRaises(RuntimeError):
                _convergence(prop)
            prop.write_text(re.sub(r"^Current\s*:\s*\S+", "Current : -0.01", improved, flags=re.M))
            with self.assertRaises(RuntimeError):
                _convergence(prop)


if __name__ == "__main__":
    unittest.main()
