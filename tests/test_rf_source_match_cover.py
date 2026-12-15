import unittest

import numpy as np
import pytest

pytest.importorskip("scipy")

from rf_agent.source_match_cover import disk_cover
from rf_agent.input_matching import delivered


class SourceMatchCoverTests(unittest.TestCase):
    def test_three_disjoint_disks_require_three_settings(self):
        r=.6*np.exp(2j*np.pi*np.arange(3)/3)
        power=np.full(3,.55)
        result=disk_cover(r,power,.84)
        self.assertTrue(result["minimum_proven_by_disjoint_codes"])
        self.assertEqual(result["settings_lower_bound"],3)
        self.assertEqual(result["settings_upper_bound"],3)
        sources=np.array([complex(*v) for v in result["source_reflections"]])
        gain=delivered(r,power,sources[result["code_to_setting"]])
        self.assertGreaterEqual(gain.min(),.84)

    def test_single_match_for_duplicate_commands(self):
        r=np.array([.4j,.4j,.41j])
        result=disk_cover(r,np.full(3,.7),.78)
        self.assertEqual(result["settings_upper_bound"],1)
        self.assertEqual(result["transitions_in_code_order"],0)

    def test_unreachable_single_command_is_identified(self):
        result=disk_cover([0,.5j],[.1,.6],.3)
        self.assertEqual(result["status"],"some_codes_individually_unreachable")
        self.assertEqual(result["codes"],[0])


if __name__=="__main__":
    unittest.main()
