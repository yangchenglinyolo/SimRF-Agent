import unittest
import numpy as np

from rf_agent.band_power_bias import tracking_error
from rf_agent.power_command_resolution import resolution
from rf_agent.tier_phase_calibration import center_lookup, measure
from rf_agent.high_tier_power import power_limits, sampled_matrices


class DiscretePowerCalibration(unittest.TestCase):
    def test_every_frequency_can_have_a_strong_state_without_one_strong_fixed_state(self):
        s=np.zeros((2,3,2,2),complex)
        s[:,:,1,0]=np.sqrt([[.95,.91,.31],[.32,.91,.96]])
        result=power_limits([3400,3500,3600],[2,5],s,.90)
        self.assertEqual(result['all_tested_below_target_mhz'],[])
        self.assertEqual([v['code'] for v in result['limiting_states']],[2,5])
        self.assertAlmostEqual(result['fixed_floor'],.32)
        self.assertEqual(result['best_fixed_states'][0]['mhz'],3400)
        self.assertAlmostEqual(result['best_fixed_states'][0]['unreturned'],.68)

    def test_power_witness_uses_requested_subband_of_larger_native_export(self):
        from unittest.mock import patch
        s=np.zeros((5,2,2),complex)
        s[:,0,1]=s[:,1,0]=[.1,.2,.3,.4,.5]
        parsed=([3.3,3.4,3.5,3.6,3.7],s,{1:'P1',2:'P2'})
        with patch('rf_agent.high_tier_power.read_snp',return_value=parsed), patch('rf_agent.high_tier_power.path_for'):
            np.testing.assert_allclose(sampled_matrices('archive',[3400,3500,3600])[:,1,0],[.2,.3,.4])
            with self.assertRaises(ValueError):
                sampled_matrices('archive',[3410])

    def test_high_phase_lookup_stays_frozen_and_preserves_center_collisions(self):
        mhz = [3400,3500,3600]
        wave = lambda power, phase: np.sqrt(power)*np.exp(1j*np.deg2rad(phase))
        lower = {0:wave(.2,np.array([179,179,179])), 1:wave(.25,np.array([178,178,178]))}
        upper = {0:wave(.94,np.array([168,168,168])), 1:wave(.85,np.array([70,-179,75]))}
        choice = center_lookup(*[{k:v[1] for k,v in group.items()} for group in (lower,upper)])
        self.assertEqual(choice,{0:1,1:1})
        result = measure(mhz,lower,upper,choice,[.30,.90])
        self.assertFalse(result['high_indices_strictly_increasing'])
        self.assertEqual(result['repeated_high_codes'],[1])
        row = result['rows'][0]
        self.assertAlmostEqual(row['calibrated']['center_deg'],2)
        self.assertAlmostEqual(row['calibrated']['worst_off_center_abs_deg'],109)
        self.assertAlmostEqual(row['calibrated']['center_high'],.85)
        self.assertEqual(row['calibrated']['endpoint_bracket_mhz'],[])
        self.assertEqual(row['original']['endpoint_bracket_mhz'],mhz)

    def test_tier_lookup_tie_preserves_original_and_zero_has_no_phase(self):
        self.assertEqual(center_lookup({8:.5,9:0},{7:-.5j,8:.5j,9:0}),{8:8})
        row = measure([3490,3500,3510],{8:np.array([0,.5,0])},{8:np.ones(3)}, {8:8}, [.3,.9])['rows'][0]
        self.assertIsNone(row['calibrated']['worst_off_center_abs_deg'])
        self.assertEqual(row['calibrated']['undefined_phase_mhz'],[3490,3510])

    def test_exact_midpoint_keeps_lower_tier_and_neighbor_uses_upper(self):
        f = [3400,3500,3600]
        power = np.array([[.8,.25,.25],[.62,1.,.9]])
        z = np.sqrt(power)
        result = resolution(f,z,['low','high'],[.625,.75])
        self.assertEqual(result['cells'][0]['lower'], result['cells'][0]['upper'])
        self.assertTrue(result['cells'][0]['includes_lower'])
        self.assertFalse(result['cells'][1]['includes_lower'])
        for i in range(3):
            targets = np.linspace(.625,.75,10001)
            row = (targets > .625).astype(int)
            expected = np.max(abs(power[row,i]-targets))
            self.assertAlmostEqual(result['worst_by_frequency'][i],expected,delta=.00002)

    def test_largest_phase_between_used_commands_can_involve_an_interior_level(self):
        f = [3400,3500,3600]
        z = np.repeat((np.sqrt([.25,.5,1.])*np.exp(1j*np.deg2rad([0,90,0])))[:,None],3,axis=1)
        self.assertAlmostEqual(resolution(f,z,[3,2,1],[.3,.9])['max_phase_between_used_tiers']['degrees'],90)
        z[1,0]=0
        self.assertIsNone(resolution(f,z,[3,2,1],[.3,.9])['max_phase_between_used_tiers'])

    def test_batched_crossing_assumptions_use_only_nominal_center_calibration(self):
        rng = np.random.default_rng(702)
        f = np.arange(3400,3601,50)
        z = np.sqrt(np.sort(rng.uniform(0,1,(3,3,9,len(f))),axis=1))
        ref = abs(z[1,:,:,2])**2
        for reachable in (True,False):
            expected=[]
            for c in range(9):
                a,b = (max(.30,ref[0,c]),min(.90,ref[-1,c])) if reachable else (.30,.90)
                if b<=a:
                    continue
                expected.append(max(resolution(f,z[k,:,c],list(range(3)),[a,b],calibration_power=ref[:,c])['worst']['error'] for k in range(3)))
            actual=tracking_error(z,2,reachable)
            self.assertAlmostEqual(actual['maximum'],max(expected))
            self.assertAlmostEqual(actual['mean'],np.mean(expected))
