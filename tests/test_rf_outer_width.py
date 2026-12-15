import unittest

import numpy as np

from rf_agent.dual_hybrid_outer_result import fixture_metrics, full_metrics


class SingleArmFeedbackTest(unittest.TestCase):
    def test_matched_b_bridge_uses_its_own_excitation_and_expected_quadrature(self):
        f = np.linspace(3.1, 3.9, 201)
        s = np.zeros((len(f), 6, 6), complex)
        s[:, 2, 0], s[:, 3, 0] = 0.4j, 0.4
        # B is close to quadrature, but has a 2:1 voltage ratio.
        s[:, 4, 1], s[:, 5, 1] = 0.4 * np.exp(1j * np.deg2rad(95)), 0.2
        result = fixture_metrics(f, s)
        self.assertAlmostEqual(result["A"]["worst_quadrature_deg"], 0)
        self.assertAlmostEqual(result["B"]["worst_quadrature_deg"], 5)
        self.assertAlmostEqual(result["B"]["worst_balance_db"], 20 * np.log10(2))
        self.assertAlmostEqual(result["A"]["min_wanted_power"], 0.32)

    def test_band_order_uses_same_commands_at_every_frequency(self):
        f = list(range(3100, 3901, 4))
        p = np.repeat([[0.1], [0.3], [0.8]], len(f), axis=1)
        p[2, 20] = 0.19
        p[0, 80] = 0.3
        result = full_metrics(p, f)
        self.assertEqual(result["ordered_points"], 199)
        self.assertEqual(result["worst_mhz"], f[20])
        self.assertAlmostEqual(result["worst_margin"], -0.11)
        self.assertEqual(result["center_output"], [0.1, 0.3, 0.8])
