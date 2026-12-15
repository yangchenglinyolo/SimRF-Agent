import unittest

import numpy as np

from rf_agent.dual_hybrid_order_audit import channels, crossing_grid
from rf_agent.dual_hybrid_order_hardware import accepted_power_split


class PowerOrderAuditTest(unittest.TestCase):
    def test_acceptance_and_efficiency_have_distinct_effects(self):
        p = dict(reflected=0.2, output=0.4)
        change = accepted_power_split(p, dict(reflected=0.4, output=0.3))
        self.assertAlmostEqual(change["acceptance_term"], -0.1)
        self.assertAlmostEqual(change["efficiency_term"], 0)
        change = accepted_power_split(p, dict(reflected=0.2, output=0.6))
        self.assertAlmostEqual(change["acceptance_term"], 0)
        self.assertAlmostEqual(change["efficiency_term"], 0.2)
        self.assertIsNone(accepted_power_split(p, dict(reflected=1, output=0)))

    def test_zero_plateau_and_separate_crossings(self):
        mhz = [3100, 3200, 3300, 3400, 3500, 3600, 3700]
        grid, bracket = crossing_grid(mhz, [-1, -2, 0, 0, 1, 2, -1], 3200, 3500)
        self.assertEqual(bracket, [3200, 3500])
        self.assertIn(3300, grid)
        _, descending = crossing_grid(mhz, [-1, -2, 0, 0, 1, 2, -1], 3700, 3500)
        self.assertEqual(descending, [3600, 3700])
        with self.assertRaises(ValueError):
            crossing_grid(mhz, np.ones(len(mhz)), 3200, 3500)

    def test_residual_and_accepted_power(self):
        freq = np.array([3.316, 3.5])
        mats = []
        for r, t in [(0.1, 0.2), (0.2, 0.6), (0.4, 0.4)]:
            m = np.zeros((2, 2, 2), dtype=complex)
            m[:, 0, 0] = np.sqrt(r) * 1j
            m[:, 1, 0] = np.sqrt(t)
            mats.append(m)
        sample = channels(freq, mats)[0]
        self.assertAlmostEqual(sample["high_minus_middle"], -0.2)
        self.assertAlmostEqual(sample["reflection_contribution"], -0.2)
        self.assertAlmostEqual(sample["residual_contribution"], 0)
        self.assertAlmostEqual(sample["accepted_margin"], 0.4 / 0.6 - 0.6 / 0.8)
        # A fully reflecting low state has no effect on the high-to-middle comparison.
        mats[0][:, 0, 0] = 1
        mats[0][:, 1, 0] = 0
        reflected_low = channels(freq, mats)[0]
        self.assertAlmostEqual(reflected_low["accepted_margin"], sample["accepted_margin"])
