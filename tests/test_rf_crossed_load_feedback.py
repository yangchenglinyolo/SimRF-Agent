import unittest

import numpy as np

from rf_agent.crossed_load_feedback import _contrast


class CrossedLoadFeedbackTest(unittest.TestCase):
    def test_moving_worst_frequency_and_wrapped_switch_phase(self):
        f = np.array([3400, 3500, 3600])
        old = np.sqrt([0.85, 0.82, 0.60]) * np.exp(1j*np.deg2rad(179))
        new = np.sqrt([0.70, 0.79, 0.82]) * np.exp(1j*np.deg2rad(-179))
        observed = _contrast(old, new, f)
        self.assertAlmostEqual(observed["floor_change"], 0.10)
        self.assertAlmostEqual(observed["edge_power_change"], 0.22)
        self.assertAlmostEqual(observed["edge_phase_deg"], 2.0)
        self.assertAlmostEqual(observed["max_abs_phase_deg"], 2.0)

    def test_null_prevents_phase_attribution(self):
        f = np.array([3400, 3500, 3600])
        with self.assertRaisesRegex(ValueError, "null"):
            _contrast(np.array([0.5, 0.0, 0.4]), np.ones(3), f)
