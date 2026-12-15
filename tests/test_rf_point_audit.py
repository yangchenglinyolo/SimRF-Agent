"""Exercise the extrema and field checks used in the dual-hybrid native audit."""

import unittest
from unittest.mock import patch
import numpy as np
from rf_agent.dual_hybrid_point_audit import local_shoulders
from rf_agent.native_surface import cut, voltage_calibration, check_sheet_loss
from rf_agent.dual_hybrid_transverse import verify_width


class TestPointAudit(unittest.TestCase):
    def test_width_change_keeps_both_centers_and_every_other_box(self):
        base = {
            key: {"YPosition": y, "YSize": 3.0} for key, y in (("BT", 11.6), ("BB", -1.5), ("AT", 11.6))
        }
        ports = [(0, 0, 0), (1, 1, 1)]
        for moved in (None, "AT", "BT"):
            trial = {key: value.copy() for key, value in base.items()}
            for name in ("BT", "BB"):
                trial[name]["YPosition"] -= 0.05
                trial[name]["YSize"] = 3.1
            if moved:
                trial[moved]["YPosition"] += 0.1
            with (
                self.subTest(moved=moved),
                patch(
                    "rf_agent.dual_hybrid_transverse.native_board",
                    side_effect=[(base, ports), (trial, ports)],
                ),
                patch("rf_agent.dual_hybrid_transverse.validate_load_lines"),
            ):
                if moved:
                    with self.assertRaisesRegex(ValueError, "Uncontrolled|Changed physical"):
                        verify_width("base", "candidate", 3.1)
                else:
                    verify_width("base", "candidate", 3.1)

    def test_slope_and_flat_shoulder_are_not_minima(self):
        for right in (0.4, 0.5, 0.6):
            with self.subTest(right=right):
                self.assertEqual(
                    local_shoulders({96: 0.7, 100: 0.5, 104: right}, 100)["below_both"], right > 0.5
                )

    def test_clipped_linear_complex_field(self):
        triangles = np.array(
            [[[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[2, 0, 0], [2, 2, 0], [0, 2, 0]]], float
        )
        samples = (2 + 1j) * triangles[:, :, 0] + 3j
        val, span = cut(triangles, samples, 0.53, [0.3, 1.7])
        self.assertAlmostEqual(span, 1.4)
        self.assertAlmostEqual(val, 0.0014 * (2 + 4j))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            cut(np.concatenate((triangles, triangles)), np.concatenate((samples, samples)), 0.53)

    def test_port_orientation_keeps_quadrature(self):
        self.assertEqual(voltage_calibration(-2 - 4j, 2 + 4j), {"reversed": True, "relative_error": 0.0})
        self.assertGreater(voltage_calibration(4 - 2j, 2 + 4j)["relative_error"], 1)
        with self.assertRaises(ValueError):
            voltage_calibration(1, 0)

    def test_surface_loss_cannot_exceed_port_residual(self):
        r = check_sheet_loss(0.2, 0.4, [0.3, 0.17], [0.11, 0.08])
        self.assertAlmostEqual(r["port_residual_w"], 0.4)
        self.assertTrue(r["exceeds_port_residual"])
        with self.assertRaises(ValueError):
            check_sheet_loss(0.2, 0.4, [float("nan")], [0.1])
