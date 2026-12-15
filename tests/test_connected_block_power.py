import unittest

import numpy as np
from rf_agent.connected_block_power import connected_power


class BlockPowerTests(unittest.TestCase):
    def test_mismatch_recirculates(self):
        # Lossless, mismatched reciprocal section, then a genuinely lossy matched termination path.
        r=.6
        a=np.array([[r,.8],[.8,-r]])
        b=np.array([[.25,.55],[.55,.15]])
        out=connected_power({"a":a,"b":b},[(("a",1),("b",0))],("a",0),("b",1))
        np.testing.assert_allclose(out["s21"],.55*.8/(1+.6*.25))
        self.assertAlmostEqual(out["accepted"]["a"],0.)
        self.assertAlmostEqual(out["accepted"]["b"],1-out["reflected"]-out["transmitted"])

    def test_port_map_must_be_complete(self):
        block={"a":np.zeros((3,3))}
        with self.assertRaises(ValueError):
            connected_power(block,[],("a",0),("a",1))
        with self.assertRaises(ValueError):
            connected_power(block,[(("a",0),("a",2))],("a",0),("a",1))

    def test_one_port_dissipation(self):
        # Ideal matched equal divider over a terminated isolation mode with third port matched.
        s=np.array([[0,.5,.5],[.5,0,0],[.5,0,0]])
        out=connected_power({"split":s,"load":np.zeros((1,1))},[(("split",2),("load",0))],("split",0),("split",1))
        self.assertAlmostEqual(out["accepted"]["load"],.25)
        self.assertAlmostEqual(out["accepted"]["split"],.5)
        self.assertAlmostEqual(out["transmitted"],.25)
