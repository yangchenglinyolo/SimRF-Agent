import unittest
import numpy as np

from rf_agent.passive_load_power import close_ports, passive_bound, series_resistors
from rf_agent.bypass_power_balance import fractions, contrasts
from rf_agent.common_b_power import transmission_coefficients, equal_load_transmission
from rf_agent.coupled_stage_diagnosis import reflection_terms
from rf_agent.dual_hybrid_input_match import cascade


class PassiveLoadPowerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2081)
        m = self.rng.normal(size=(6, 6)) + 1j*self.rng.normal(size=(6, 6))
        m = m + m.T
        self.board = .94 * m / np.linalg.norm(m, 2)

    def test_group_certificate_is_achievable_by_a_passive_multiport(self):
        s = self.board
        d, v, u = s[2:,2:], s[2:,0], s[1,2:]
        h = np.eye(len(v)) - d.conj().T @ d
        m = np.linalg.solve(h, d.conj().T @ v)
        w = np.linalg.solve(h, u.conj())
        radius = np.sqrt(np.vdot(v,v).real + np.vdot(m,h@m).real)
        center = s[1,0] + u@m
        incident = m + w * (center/abs(center)) * radius / np.sqrt((u@w).real)
        reflected = v + d@incident
        load = np.outer(incident,reflected.conj()) / np.vdot(reflected,reflected).real
        self.assertLessEqual(np.linalg.norm(load,2), 1+1e-12)
        solution = np.linalg.solve(np.eye(4)-load@d, load@v)
        self.assertAlmostEqual(abs(s[1,0]+u@solution)**2, passive_bound(s,[1]*4), places=12)

    def test_common_bias_reduction_matches_two_independent_port_terminations(self):
        four = self.board[:4, :4]
        loads = np.array([0, .45+.3j, -.35+.8j, -.65j, 1])
        full = close_ports(four, [2, 3], np.stack([loads, loads], axis=-1))
        reduced = equal_load_transmission(transmission_coefficients(four), loads)
        np.testing.assert_allclose(reduced, full[:, 1, 0], rtol=0, atol=2e-15)

    def test_stage_reflections_preserve_the_signed_interference_term(self):
        a = np.array([[.2, .7j], [.7j, .1]], dtype=complex)
        b = np.array([[.3, .5j], [.5j, -.1]], dtype=complex)
        combined = cascade(a, b)
        terms = reflection_terms(a, b, combined)
        self.assertLess(terms['interference'], 0)
        self.assertAlmostEqual(terms['total'], terms['a_when_b_matched']
                               + terms['b_return_squared'] + terms['interference'], places=14)

    def test_separate_groups_and_series_plane_preserve_feasible_loads(self):
        # Different positive weights create a certificate for arbitrary independent loads at A and B.
        transformed = series_resistors(self.board, [0,0,50,50])
        ceiling = passive_bound(transformed,[1,1,1.2,1.2])
        for _ in range(40):
            z = self.rng.uniform(.1,100,4) + 1j*self.rng.uniform(-140,140,4)
            through = z + [0,0,50,50]
            actual = close_ports(self.board,[2,3,4,5],(through-50)/(through+50))
            equivalent = close_ports(transformed,[2,3,4,5],(z-50)/(z+50))
            np.testing.assert_allclose(actual,equivalent,rtol=0,atol=2e-13)
            self.assertLessEqual(abs(actual[1,0])**2,ceiling+1e-12)

    def test_singular_feedback_cannot_supply_finite_ellipsoid(self):
        s = np.eye(4,dtype=complex)
        self.assertTrue(np.isinf(passive_bound(s,[1,1])))
        with self.assertRaises(ValueError):
            passive_bound(s,[1,0])
        with self.assertRaises(ValueError):
            close_ports(s,[2,2],[.2,.4])

    def test_two_port_residual_and_joint_difference_preserve_correlation(self):
        s = np.zeros((2,2),dtype=complex)
        s[0,0], s[1,0] = .5j, .3+.4j
        np.testing.assert_allclose(fractions(s),[.25,.25,.5],atol=1e-12)
        original = [.25,.25,.5]
        # The ranking is identical on both grids even though the two power terms vary.
        p = np.array([[original,[.49,.28,.23]],[original,[.59,.23,.18]]])
        result = contrasts(np.repeat(p[:,:,None,:],3,axis=2))
        d = result['released_remainder_minus_released_reflection']['intervals'][0]
        self.assertAlmostEqual(d['lower'],.30)
        self.assertAlmostEqual(d['upper'],.30)
        self.assertEqual(d['sign'],'increase')
        with self.assertRaises(ValueError):
            fractions(2*np.eye(2))
