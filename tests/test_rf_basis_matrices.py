import unittest

import numpy as np

from rf_agent.hfss_basis_matrices import _at_50_ohms, _integer_hz


class BasisMatrixTest(unittest.TestCase):
    def test_complex_unequal_impedance_nonreciprocal_network(self):
        impedance = np.array([[42+8j, 19-3j], [4+12j, 68-5j]])
        reference = np.array([47+2j, 62-3j])
        scale = np.diag(1/np.sqrt(reference))
        identity = np.eye(2)
        normalized = scale @ impedance @ scale
        raw = np.linalg.solve(normalized+identity, normalized-identity)
        expected = np.linalg.solve(impedance+50*identity, impedance-50*identity)
        np.testing.assert_allclose(_at_50_ohms(raw,reference),expected,rtol=0,atol=1e-13)
        np.testing.assert_allclose(_at_50_ohms(identity,reference),identity,rtol=0,atol=1e-13)

    def test_native_frequency_roundoff(self):
        self.assertEqual(_integer_hz("6249999999.999999"),6250000000)
        with self.assertRaises(ValueError):
            _integer_hz("6249999999.5")
