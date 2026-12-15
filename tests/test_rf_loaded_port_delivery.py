import unittest

import numpy as np

from rf_agent.loaded_port_delivery import loaded_waves


class LoadedPortDeliveryTest(unittest.TestCase):
    def test_matched_through_line_returns_the_load_reflection_to_source(self):
        s = np.array([[[0, 1j], [1j, 0]]])
        a, b, power = loaded_waves(s)
        np.testing.assert_allclose(a[0], [1, 1j/3])
        np.testing.assert_allclose(b[0], [-1/3, 1j])
        np.testing.assert_allclose(power[0], [1/9, 8/9, 0], atol=1e-12)

    def test_circulator_routes_the_load_reflection_to_a_different_port(self):
        s = np.array([[[0, 0, 1], [1, 0, 0], [0, 1, 0]]])
        _, _, power = loaded_waves(s)
        np.testing.assert_allclose(power[0], [0, 8/9, 1/9, 0], atol=1e-12)
        _, _, reverse = loaded_waves(s.swapaxes(1,2))
        np.testing.assert_allclose(reverse[0], [0, 0, 1, 0], atol=1e-12)

    def test_rejects_active_network_even_if_drive_is_weak(self):
        with self.assertRaisesRegex(ValueError, "passive"):
            loaded_waves(np.array([np.diag([.1, .2, 1.5])]))
