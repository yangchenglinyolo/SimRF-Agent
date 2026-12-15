from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rf_agent.dual_hybrid_fixed_shunt import equivalent,series_impedance
from rf_agent.dual_hybrid_load_power_result import terminal_contrast
from rf_agent.native_field_storage import require_full_field_points
from rf_agent.native_discrete_sweep_fields import require_full_field_points as require_uniform_fields
from rf_agent.dual_hybrid_bias_floor import choose, diode_tables
from rf_agent.dual_hybrid_branch_power import power_balance
from rf_agent.dual_hybrid_single_feed_result import compare


class ShuntPowerTest(unittest.TestCase):
    def test_matched_budget_can_have_better_match_but_worse_transmission(self):
        states=np.zeros((2,1,2,2),complex)
        states[:,0,0,0]=np.sqrt([.19,.16])
        states[:,0,1,0]=np.sqrt([.66,.45])
        row,=power_balance(*states)
        self.assertAlmostEqual(row['margin'],-.21)
        self.assertAlmostEqual(row['reflection_term'],.03)
        self.assertAlmostEqual(row['residual_term'],-.24)
        states[0,0,1,0]=1
        with self.assertRaisesRegex(ValueError,'exceed'):
            power_balance(*states)

    def test_power_acceptance_tracks_missing_neighbors_of_shifted_extremum(self):
        grid=list(range(3100,3901,4)); points=[3100,3276,3500,3900]
        values=np.zeros((2,3,201,2,2),complex)
        values[:,:,:,1,0]=np.sqrt([.1,.3,.7])[None,:,None]
        values[0,2,grid.index(3276),1,0]=np.sqrt(.2)
        values[1,2,grid.index(3244),1,0]=np.sqrt(.28)
        direct=values[:,:,[grid.index(f) for f in points]]
        result=compare(values,direct,grid,points)
        self.assertIn(3244,result['missing_minimum_neighbors_mhz'])
        self.assertFalse(result['retain'])

    def test_single_interior_probe_uses_measured_endpoints_and_one_center_choice(self):
        volts = [.5, 1., 2., 4.2, 6.]
        matrix = np.zeros((5, 3, 2, 2), dtype=complex)
        matrix[:, 1, 1, 0] = np.sqrt([.21, .15, .06, .33, .9])
        result = choose(volts, [3.1, 3.5, 3.9], matrix, [.5, 4.2, 6.], [.27, .3, .73])
        self.assertEqual(result['bias_v'], 2.)
        self.assertEqual(result['status'], 'candidate')
        with self.assertRaisesRegex(ValueError, 'must both exceed'):
            choose(volts, [3.1, 3.5, 3.9], matrix, [.5, 4.2, 6.], [.09, .3, .73])

    def test_diode_bias_reuses_positive_sheet_inductor_without_changing_impedance(self):
        ghz = np.array([3.1, 3.5, 3.9])
        omega = 2*np.pi*ghz
        impedance = 1.6 + 1j*(omega*.55 - 1000/(omega*1.4))
        rp, cp = diode_tables(ghz, impedance, .08, 1.2)
        recovered = 1/rp + 1j*(omega*cp/1000 - 1/(omega*.08))
        np.testing.assert_allclose(recovered, 1/impedance + 1/(1j*omega*1.2), rtol=0, atol=1e-12)

    def test_uniform_field_grid_preserves_real_frequency_and_storage_choices(self):
        body="""$begin 'Direct'
        RangeType='LinearCount'
        RangeStart='3.4GHz'
        RangeEnd='3600MHz'
        RangeCount=3
        Type='Discrete'
        SaveFields=true
        $end 'Direct'"""
        require_uniform_fields(body,"Direct",[3400,3500,3600])
        for text,points in ((body,[3450]),(body.replace("true","false"),[3400]),
                            (body.replace("SaveFields=true","SaveFields=true\nSaveRadFields=true"),[3500]),
                            (body.replace("'Discrete'","'Interpolating'"),[3500])):
            with self.assertRaises(ValueError):
                require_uniform_fields(text,"Direct",points)

    def test_field_storage_rejects_radiated_only_and_unsaved_subrange(self):
        body="""$begin 'Spot'
        Type='Discrete'
        SaveFields=true
        SaveRadFields=false
        RangeType='SinglePoints'
        RangeStart='3.276GHz'
        RangeEnd='3276MHz'
        SaveSingleField=true
        $begin 'Subrange'
        RangeType='SinglePoints'
        RangeStart='3500MHz'
        RangeEnd='3500MHz'
        SaveSingleField=false
        $end 'Subrange'
        $end 'Spot'"""
        require_full_field_points(body,"Spot",[3276])
        with self.assertRaisesRegex(ValueError,"(?i)radiating fields alone"):
            require_full_field_points(body.replace("SaveRadFields=false","SaveRadFields=true"),"Spot",[3276])
        with self.assertRaisesRegex(ValueError,"all required"):
            require_full_field_points(body,"Spot",[3276,3500])

    def test_series_mode_twoport_conversion_preserves_resistance_and_inductance(self):
        frequency=np.array([3.1,3.5,3.9])
        z=.85+1j*2*np.pi*frequency
        t=100/(100+z);r=1-t
        with TemporaryDirectory() as directory:
            path=Path(directory)/"inductor.s2p"
            data=np.column_stack((frequency*1e9,r.real,r.imag,t.real,t.imag,t.real,t.imag,r.real,r.imag))
            header="!Measured in Series Mode Connection\n# Hz S RI R 50"
            np.savetxt(path,data,header=header,comments="")
            np.testing.assert_allclose(series_impedance(path,frequency),z,atol=1e-12)
            rp,lp=equivalent(path,frequency)
            np.testing.assert_allclose(1/np.array(rp)+1/(1j*2*np.pi*frequency*lp),1/50+1/z,atol=1e-12)
            data[:,1]+=.02
            np.savetxt(path,data,header=header,comments="")
            with self.assertRaises(AssertionError):
                series_impedance(path,frequency)

    def test_diagnostic_contrast_preserves_signed_substitution(self):
        mid=dict(pair=.01,upper=.006,lower=.004,other=.13,direct_residual=.13,shift=.01,voltage_pair=.009,voltage_min=.008,voltage_max=.010)
        high=dict(pair=.26,upper=.16,lower=.10,other=.08,direct_residual=.31,shift=.03,voltage_pair=.22,voltage_min=.21,voltage_max=.23)
        x=terminal_contrast(mid,high)
        self.assertTrue(x["sign_agrees"])
        self.assertAlmostEqual(x["direct_residual"],.18)
        self.assertAlmostEqual(x["substitution_sensitivity"],.04)
        np.testing.assert_allclose(x["voltage_interval"],[.20,.222])
