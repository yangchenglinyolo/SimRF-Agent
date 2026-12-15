import tempfile
import unittest
from pathlib import Path
import numpy as np
from rf_agent.dual_spdt_feedback import phase_diagnostics, switch_pair, switched_model, upstream_from_control
from rf_agent.external_attenuator_feedback import two_port_product


class DualSPDTTests(unittest.TestCase):
    def test_ideal_selector_preserves_the_nonreciprocal_branch_in_both_directions(self):
        through = np.array([[0,1],[1,0]],complex)[None]
        path = np.array([[.15j,.5],[-.25j,-.18]],complex)[None]
        for active,expected in [(1,through),(2,path)]:
            dev = np.zeros((1,3,3),complex)
            dev[0,0,active]=dev[0,active,0]=1
            np.testing.assert_allclose(switch_pair(dev,dev,through,path),expected)

    def test_an_unselected_branch_with_leakage_changes_the_external_result(self):
        sw = np.array([[[.1,.75,.14],[.74,.1,.12],[.13,.08,-.3]]])
        through = np.array([[[0,1],[1,0]]])
        load = np.array([[[.15,.5],[.4,-.2]]])
        active_only = switch_pair(sw,sw,through,np.zeros_like(load))
        self.assertGreater(np.max(abs(switch_pair(sw,sw,through,load)-active_only)),1e-3)

    def test_removing_a_known_nonreciprocal_two_port(self):
        upstream=np.array([[[.3j,.7],[.4j,-.2]],[[.1,-.2j],[.5,-.2j]]])
        end=np.array([[[.15,-.17j],[.33,.20j]],[[-.2,.80],[.80,-.10]]])
        np.testing.assert_allclose(upstream_from_control(two_port_product(upstream,end),end),upstream,atol=1e-13,rtol=0)

    def test_order_and_physical_phase_offset_are_independent(self):
        frequencies=[3400,3500,3600]
        low=np.repeat(np.linspace(0,390,128)[:,None],3,axis=1)
        high=low+np.array([60,65,70])
        waves=np.exp(1j*np.deg2rad(np.stack([low,high])))
        result=phase_diagnostics(waves,frequencies)
        np.testing.assert_allclose(result["min_common_deg"],320,atol=1e-10)
        self.assertEqual(result["ordered_frequency_count"],[3,3])
        np.testing.assert_allclose(result["constant_rotation_diagnostic"]["all_frequency_380_intersection_deg"],[-70,-60],atol=1e-10)

    def test_swapped_measured_port_roles_are_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"sw.s3p"
            p.write_text("!Port1=RF1, Port2=RFC, Port3=RF2\n",encoding="ascii")
            with self.assertRaisesRegex(ValueError,"mapping"):switched_model(p,1,[3.5])
