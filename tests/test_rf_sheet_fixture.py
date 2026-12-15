from pathlib import Path
import tempfile
import unittest

import numpy as np

from rf_agent.sheet_fixture_feedback import SHEETS, gamma_z, local_loads, network, score, six_response
from rf_agent.passive_load_power import close_ports


class SheetFixtureTests(unittest.TestCase):
    def test_mixed_commands_follow_saved_modes_and_dataset_names(self):
        f = np.array([3.4, 3.5, 3.6])
        cfg = {'curves': {'frequency_ghz': [3.4, 3.6], 'C': [1., 3.]},
               'curves_A0': {'frequency_ghz': [3.4, 3.6], 'C': [2., 4.]}}
        roles = {name: {'mode': 'Serial', 'values': {'Resistance': '50ohm'}} for name in SHEETS}
        roles[SHEETS[0]] = {'mode': 'Serial', 'values': {'Resistance': '3ohm', 'Capacitance': 'pwl(Chi,Freq)'}}
        roles[SHEETS[1]] = {'mode': 'Parallel', 'values': {'Inductance': '2nH', 'Capacitance': 'pwl(C,Freq)'}}
        scale = 2 / 3
        actual = local_loads(f, cfg, roles, scale)
        w = 2j*np.pi*f
        np.testing.assert_allclose(actual[:,0], gamma_z(scale*(3+1000/(w*np.array([2.,3.,4.])))))
        np.testing.assert_allclose(actual[:,1], gamma_z(scale/(1/(2*w)+w*np.array([1.,2.,3.])/1000)))
        np.testing.assert_allclose(actual[:,2:], gamma_z(scale*50))
        with self.assertRaises(ValueError):
            local_loads([3.3,3.5], cfg, roles, scale)

    def test_six_port_keeps_distinct_arms_and_part_order(self):
        rng = np.random.default_rng(41)
        m = rng.normal(size=(6,6)) + 1j*rng.normal(size=(6,6))
        m = (m+m.T)/18
        z = np.array([12+8j,37-11j,50,11+3j,18+9j,61-4j,45,22-4j])
        equiv = [1/(1/z[0]+1/z[1]),1/(1/z[4]+1/z[5]),z[2]+z[3],z[6]+z[7]]
        expected = close_ports(m, range(2,6), gamma_z(np.asarray(equiv)))
        np.testing.assert_allclose(six_response(m,gamma_z(z)),expected)

    def test_touchstone_port_ten_can_appear_after_port_one(self):
        order = [1,10,2,3,4,5,6,7,8,9]
        quoted = [f'! Port[{i}] = P{p}' for i,p in enumerate(order,1)]
        values = ' '.join(f'{p/100 if i==j else 0} 0' for i,p in enumerate(order) for j in range(10))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'port.s10p'
            source.write_text('\n'.join(quoted+['# GHz S RI R 50','3.4 '+values,'3.6 '+values]))
            _,s = network(source,10,3.4,3.6,2)
            np.testing.assert_allclose(s[0].diagonal(), np.arange(1,11)/100)

    def test_phase_error_uses_short_arc_at_wrap(self):
        wave = lambda deg: np.exp(1j*np.deg2rad(np.asarray(deg)))
        compared = score(wave([[0],[179]]), wave([[0],[-179]]), [(0,1)])
        self.assertAlmostEqual(compared['phase_contrast_rms_deg'],2.)
