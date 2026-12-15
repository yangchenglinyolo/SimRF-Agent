import unittest
import numpy as np
from rf_agent.dual_hybrid_power_row import select_crossings
from rf_agent.dual_hybrid_three_levels import next_voltage, shared_phase_span, feed_lengths


class FixedPowerCommandTest(unittest.TestCase):
    def test_select_first_upward_crossing(self):
        ix, hit = select_crossings([[0.1, 0.35, 0.31, 0.4], [0.11, 0.18, 0.22, 0.21]], 0.316)
        self.assertEqual(ix.tolist(), [1, 2])
        self.assertEqual(hit, [True, False])

    def test_three_intervals_must_share_the_same_lift(self):
        self.assertEqual(shared_phase_span([[0, 380], [410, 760], [-310, 0]]), 310)
        self.assertEqual(shared_phase_span([[0, 60], [50, 110], [100, 160]]), 0)
        self.assertEqual(shared_phase_span([[0, 380], [1080, 1460], [-720, -340]]), 380)

    def test_correction_is_bracketed_and_limited(self):
        p = next_voltage([0.5, 4.2, 6.0], [0.08, 0.24, 0.72], 0.316)
        self.assertEqual(p["new_b_v"], 4.4)
        self.assertEqual(p["bracket_v"], [4.2, 6.0])
        self.assertIsNone(next_voltage([0.5, 4.2, 6], [0.08, 0.315, 0.72], 0.316))
        self.assertIsNone(next_voltage([0.5, 4.2, 6], [0.3, 0.2, 0.72], 0.316))
        self.assertIsNone(next_voltage([0.5, 6, 6], [0.1, 0.7, 0.71], 0.68))

    def test_rectangular_bridge_feed_length(self):
        feed = dict(YPosition=13.1, YSize=4.0)
        boxes = dict(InputFeedA=feed, InputFeedB=feed)
        ports = [[12.5, 17.1, -0.762, 12.5, 17.1, 0.035], [20.5, 17.1, -0.762, 20.5, 17.1, 0.035]]
        self.assertEqual(feed_lengths((boxes, ports)), [4.0, 4.0])
        ports[1][4] = 17.3
        with self.assertRaises(ValueError):
            feed_lengths((boxes, ports))
