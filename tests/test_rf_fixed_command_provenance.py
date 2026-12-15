import unittest

import numpy as np

from rf_agent.fixed_command_provenance import codebook, matches, power_window


class FixedCommandProvenanceTests(unittest.TestCase):
    def test_same_bias_can_match_another_table_without_matching_its_board(self):
        a=np.stack([np.arange(128)/100+.1,np.arange(128)/100+1.])
        table=codebook(a,[1.1,4.7])
        other=codebook(a,[3.05,4.2])
        result=matches({'coupon':('old',table),'reference':('new',other),'transfer':('new',table)},
                       'new',a[0,8],a[0,8],1.1)
        self.assertEqual([(r['table'],r['tier'],r['code'],r['board_matches']) for r in result],
                         [('coupon',0,8,False),('transfer',0,8,True)])
        self.assertEqual(matches({'transfer':('new',table)},'new',a[0,8],a[0,9],1.1),[])
        with self.assertRaises(ValueError):
            matches({'transfer':('new',table)},'new',a[0,8]+.0005,a[0,8]+.0005,1.1)

    def test_known_high_caps_signed_gap_without_any_low_measurement(self):
        low=np.array([.2,.1]);high=np.array([.14,.02])
        lower,upper=power_window(None,high)
        np.testing.assert_allclose(upper,high)
        np.testing.assert_allclose(lower,high-1)
        lower,upper=power_window(low,None)
        np.testing.assert_allclose(upper,1-low)
        np.testing.assert_allclose(lower,-low)
        lower,upper=power_window(low,high)
        np.testing.assert_allclose(lower,high-low)
        np.testing.assert_array_equal(lower,upper)
        for a,b in [(None,None),([.1],[.2,.3]),([-.1],None),(None,[float('nan')])]:
            with self.assertRaises(ValueError):
                power_window(a,b)
