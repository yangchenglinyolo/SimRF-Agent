import unittest
import numpy as np
from rf_agent.fixed_table_coverage_band import assess_frequency, evaluate, reference_paths, DIRECT_MHZ, SWEEP_MHZ


def ph(degrees):
    return np.exp(1j * np.deg2rad(degrees))


def trace(start, excursion, count=128):
    return {i: ph(v) for i,v in enumerate(np.linspace(start,start+excursion,count))}


class FixedPhaseFrequencyTests(unittest.TestCase):
    def test_anchors_and_reversal(self):
        tiers, common = assess_frequency([trace(170,420), trace(-170,420)])
        self.assertTrue(common["exact"])
        self.assertAlmostEqual(common["span_deg"],400)
        self.assertEqual(common["high_lift_deg"],360)
        self.assertAlmostEqual(tiers[1]["anchored_interval_deg"][0],190)
        _, common = assess_frequency([trace(0,400),trace(10,-400)])
        self.assertAlmostEqual(common["span_deg"],10)
        self.assertEqual(common["status"],"below_target")

    def test_missing_anchors_unknown_and_partial_width(self):
        tiers, common = assess_frequency([{40:ph(0),41:ph(6)}, {40:ph(0),41:ph(6)}])
        self.assertIsNone(common["span_deg"])
        self.assertAlmostEqual(tiers[0]["measured_span_lower_bound_deg"],6)
        _, common = assess_frequency([{0:ph(10)},{0:ph(12)}])
        self.assertEqual(common["span_deg"],0.)
        self.assertFalse(common["exact"])
        _, common=assess_frequency([trace(0,400),trace(180,400)])
        self.assertEqual(common["status"],"ambiguous_reference_half_turn")

    def test_each_mesh_frequency_and_interpolation_report(self):
        direct = {}
        interp = {}
        for t in (0,1):
            for c,v in trace(t*10,405).items():
                for f in SWEEP_MHZ:
                    interp["C",t,c,f] = v * ph(c*.02)
                for f in DIRECT_MHZ:
                    direct["C",t,c,f] = v
        out=evaluate(direct,interp)
        q=out["interpolation_audit"]["C"]
        self.assertEqual(q["raw_phase_overlap_count"],2*128*11)
        self.assertEqual(len(q["full_table_overlap_mhz"]),11)
        self.assertAlmostEqual(q["max_complete_common_span_error_deg"],2.54)
        self.assertAlmostEqual(q["tiers"][1]["max_complete_span_error_deg"],2.54)
        self.assertAlmostEqual(q["max_code_phase_error_deg"],2.54)
        self.assertEqual(out["sweep_rows"][0]["evidence_counts"][0],dict(direct=128,interpolated=0))
        self.assertEqual(out["sweep_rows"][1]["evidence_counts"][0],dict(direct=0,interpolated=128))
        self.assertEqual(out["band_summary"]["F"]["band_review"]["status"],"incomplete")
        self.assertEqual(out["band_summary"]["C"]["band_review"]["status"],"sampled_grid_supported_with_observed_sweep_difference")

    def test_center_winding_and_cross_frequency_intersection(self):
        data={}
        for f in DIRECT_MHZ:
            offset=170 if f<3500 else 179 if f==3500 else 190
            for t in (0,1):
                for c,z in trace((1+t)*offset,420).items():
                    data["C",t,c,f]=z
        out=evaluate(data,{})
        row,= [r for r in out["rows"] if r["mesh"]=="C" and r["mhz"]==3520]
        self.assertAlmostEqual(row["common"]["code_zero_offset_deg"],-170)
        self.assertAlmostEqual(row["common"]["lifted_code_zero_offset_deg"],190)
        np.testing.assert_allclose(row["common"]["interval_deg"],[380,610])
        summary=out["band_summary"]["C"]
        self.assertAlmostEqual(summary["band_review"]["min_common_direct_deg"],230)
        self.assertAlmostEqual(summary["common_absolute_across_frequency"]["direct"]["span_deg"],210)
        np.testing.assert_allclose(summary["common_absolute_across_frequency"]["direct"]["interval_deg"],[380,590])
        self.assertIsNone(summary["common_absolute_across_frequency"]["native_interpolated"]["span_deg"])

    def test_reference_gaps_relative_ambiguity_and_low_only_ambiguity(self):
        grid=[3480,3500,3520,3540]
        data={("C",t,0,f):ph((0 if t==0 else 10)) for t in (0,1) for f in grid}
        data.pop(("C",1,0,3520))
        refs=reference_paths(data,grid,"direct")
        self.assertEqual(refs["C",3540]["relative_status"],"disconnected_reference_frequency")
        self.assertEqual(refs["C",3540]["low_status"],"connected")
        data["C",1,0,3520]=ph(-170)
        refs=reference_paths(data,grid,"direct")
        self.assertEqual(refs["C",3520]["relative_status"],"ambiguous_frequency_half_turn")
        self.assertEqual(refs["C",3540]["relative_status"],"ambiguous_frequency_half_turn")
        data["C",0,0,3520]=ph(180)
        refs=reference_paths(data,grid,"direct")
        self.assertEqual(refs["C",3520]["relative_status"],"connected")
        self.assertEqual(refs["C",3520]["low_status"],"ambiguous_frequency_half_turn")
        _,common=assess_frequency([trace(180,400),trace(190,400)],refs["C",3520])
        self.assertAlmostEqual(common["span_deg"],390)
        self.assertIsNone(common["interval_deg"])

    def test_direct_51_and_single_tier_certificate(self):
        sparse={("C",0,c,3400):z for c,z in trace(15,360).items()}
        result=evaluate(sparse,{})
        row=result["rows"][0]
        self.assertIsNone(row["common"]["span_deg"])
        self.assertAlmostEqual(row["common"]["measured_upper_bound_deg"],360)
        self.assertEqual(result["band_summary"]["C"]["direct"]["common"]["below_mhz"],[3400])
        native={("F",t,c,f):z for f in SWEEP_MHZ for t in (0,1) for c,z in trace(t*5,400).items()}
        result=evaluate(native,{})
        review=result["band_summary"]["F"]["band_review"]
        self.assertEqual(review["status"],"sampled_grid_supported_by_51_direct_points")
        self.assertAlmostEqual(review["min_common_51_direct_deg"],395)
        self.assertIsNone(review["min_common_sampled_deg"])


if __name__=="__main__":
    unittest.main()

