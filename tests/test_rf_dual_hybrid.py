"""Phase wrap, multiport elimination, and center-connected acceptance in the dual-hybrid tool."""
import unittest
import numpy as np
from rf_agent.dual_hybrid import observables, summarize, terminate
from rf_agent.dual_hybrid_coverage import trajectory
from rf_agent.dual_hybrid_fixture import response
from rf_agent.dual_hybrid_alignment import align
from rf_agent.dual_hybrid_devices import compare, compare_absorber_bias, fixture_metrics
from rf_agent.dual_hybrid_bias import select
from rf_agent.dual_hybrid_bias_band import select_band
from rf_agent.dual_hybrid_resolution import assess


class DualHybridFeedbackTests(unittest.TestCase):
    def test_small_signed_gains_require_mesh_agreement(self):
        from rf_agent.dual_hybrid_interstage import resolved_change, same_observations
        self.assertEqual(resolved_change(.012, .010)["direction"], "improved")
        self.assertEqual(resolved_change(-.01, -.009)["direction"], "worsened")
        self.assertEqual(resolved_change(.01, -.009)["direction"], "unresolved")
        self.assertEqual(resolved_change(.01, .002)["direction"], "unresolved")
        self.assertTrue(same_observations({"power": [.125]}, {"power": [.125 + 1e-15]}))
        self.assertFalse(same_observations({"power": [.125]}, {"power": [.125 + 1e-8]}))
        self.assertFalse(same_observations({"arm": "high"}, {"arm": "low"}))

    def test_absorber_factorial_accounts_for_probe_perturbation(self):
        from rf_agent.dual_hybrid_stage_power import CORNERS, interaction, power_channels
        values = {}
        for index, corner in enumerate(reversed(CORNERS)):
            # Distinct perturbations on the external ports prevent a spurious exact attribution.
            p = np.zeros((2, 4, 4))
            s = np.zeros((2, 2, 2))
            p[:, :, 0] = [.2, .3 + .01*index**2, .2 + .01*index, .15]
            s[:, :, 0] = [.18, .35 + .01*index]
            values[corner] = power_channels(p, s)
        def effect(name):
            return interaction({w: v[name] for w, v in values.items()})
        np.testing.assert_allclose(effect("direct_residual"), effect("pair")+effect("other")-effect("shift"), atol=1e-14)
        self.assertGreater(abs(effect("shift")[0]), .005)
        with self.assertRaisesRegex(ValueError, "four distinct"):
            interaction({CORNERS[0]: 0.})

    def test_stage_spacing_checks_external_plane_translation(self):
        from unittest.mock import patch
        from rf_agent.dual_hybrid_interstage import validate_translation
        board = {"Interstage": {"XPosition": 12.5, "XSize": 8.}, "BInner": {"XPosition": 19.65}}
        changed = {"Interstage": {"XPosition": 12.5, "XSize": 6.}, "BInner": {"XPosition": 17.65}}
        planes = [(12.5,17.,-.762,12.5,17.,.035), (20.5,17.,-.762,20.5,17.,.035)]
        new_planes = [planes[0], (18.5,17.,-.762,18.5,17.,.035)]
        with patch("rf_agent.dual_hybrid_interstage.native_board", side_effect=[
            (board, planes), (changed, new_planes), (board, planes), (changed, planes)
        ]):
            validate_translation("old", "new", 6.)
            with self.assertRaisesRegex(ValueError, "external reference plane"):
                validate_translation("old", "wrong external reference", 6.)

    def test_native_phase_interval_probes_are_distinct_existing_codes(self):
        from rf_agent.dual_hybrid_phase_arc import interval_probes
        self.assertEqual(interval_probes(76,90,168),[79,83,86])
        self.assertEqual(interval_probes(76,90,100),[83])
        self.assertEqual(interval_probes(80,83,175),[81])
        self.assertEqual(interval_probes(80,81,175),[])

    def test_one_bridge_width_may_change_while_centerlines_stay_fixed(self):
        from unittest.mock import patch
        from rf_agent.dual_hybrid_linewidth import stage_copper, vertical_copper
        def native(widths):
            solids={f"pad{i}":{} for i in range(20)}
            for key, center, width in zip(("AInner","AOuter","BInner","BOuter"),(12.5,0,20.5,33),widths):
                solids[key]={"XPosition":center-width/2,"XSize":width}
            return solids
        with patch("rf_agent.dual_hybrid_linewidth.path_for"), patch("rf_agent.dual_hybrid_linewidth.boxes") as parse:
            parse.side_effect=[native([1.7]*4), native([1.5,1.5,1.7,1.7]),native([1.5,1.5,1.7,1.7]),native([1.5,1.6,1.7,1.7])]
            _, original=vertical_copper("fixture")
            widths, changed=stage_copper("single-stage")
            self.assertEqual(widths,[1.5,1.7])
            self.assertEqual(original,changed)
            with self.assertRaisesRegex(ValueError,"four identical"):
                vertical_copper("single-stage")
            with self.assertRaisesRegex(ValueError,"within each bridge"):
                stage_copper("unequal arms inside one stage")

    def test_absorber_sheet_preserves_diode_compensation_on_both_branches(self):
        from rf_agent.dual_hybrid_absorber_l import compare_loads, sheet_inductance
        base=0.07804885663375662
        expected=1/(1/base+1/1.1-1/1.2)
        self.assertAlmostEqual(sheet_inductance(1.1,1.2,base),expected)
        old=[[k,"Serial",50,0,0,.2] for k in ("A00","A01","A10","A11","R0","R1")]
        old+=[[k,"Parallel","Rb",base,"Cb",.2] for k in ("LoadB0","LoadB1")]
        new=[r.copy() for r in old]
        for row in new[-2:]:
            row[3]=expected
        self.assertEqual(set(compare_loads(old,new,1.2,1.1)),{"LoadB0","LoadB1"})
        new[-1][3]=1.1
        with self.assertRaisesRegex(ValueError,"physical-to-sheet"):
            compare_loads(old,new,1.2,1.1)

    def test_absorber_inductance_changes_only_parallel_arm(self):
        from rf_agent.mxd_loads import impedances
        f=np.array([3.1,3.5,3.9])
        ga=np.full(3,.1j);gb=np.full(3,-.22j)
        before=impedances(f,ga,gb)
        after=impedances(f,ga,gb,absorber_l_nh=1.1)
        np.testing.assert_array_equal(before[:2],after[:2])
        np.testing.assert_allclose(1/after[2]-1/before[2],(1/1.1-1/1.2)/(2j*np.pi*f))
        with self.assertRaisesRegex(ValueError,"positive"):
            impedances(f,ga,gb,absorber_l_nh=0.)

    def test_second_phase_inductor_changes_only_its_series_arm(self):
        from rf_agent.mxd_loads import impedances
        f=np.array([3.1,3.5,3.9]); ga=np.full(3,.1j); gb=np.full(3,-.22j)
        old=impedances(f,ga,gb);new=impedances(f,ga,gb,phase_l2_nh=.82)
        np.testing.assert_array_equal(old[0],new[0])
        np.testing.assert_array_equal(old[2],new[2])
        np.testing.assert_allclose(new[1]-old[1],2j*np.pi*f*(.82-4.7))
        with self.assertRaisesRegex(ValueError,"positive"):
            impedances(f,ga,gb,phase_l2_nh=float('nan'))

    def test_absolute_sampled_phase_overlap_preserves_reference_and_branch(self):
        from rf_agent.dual_hybrid_phase_inductance import common_span
        self.assertAlmostEqual(common_span([20.,395.],[405.,765.]),350.)
        self.assertAlmostEqual(common_span([395.,20.],[765.,405.]),350.)
        self.assertEqual(common_span([0.,20.],[90.,110.]),0.)

    def test_measured_phase_mapping_is_selected_only_at_center(self):
        from rf_agent.dual_hybrid_phase_inductance import match_measured_phase
        freqs=np.array([3.1,3.5,3.9]);codes=[0,127]
        high=np.exp(1j*np.deg2rad([[0,0,0],[80,80,80]]))
        low=.3*np.exp(1j*np.deg2rad([[0,80,0],[80,0,80]]))
        result=match_measured_phase(codes,high,low,freqs)
        self.assertEqual([v["low_code"] for v in result["pairs"]],[127,0])
        self.assertAlmostEqual(result["center_max_abs_phase_error_deg"],0.)
        self.assertAlmostEqual(result["pairs"][0]["worst_abs_phase_error_deg"],80.)

    def test_fullband_bias_requires_a_single_frequency_independent_code(self):
        powers=np.array([[.14,.08,.14],[.18,.1,.14],[.11,.096,.13]])
        raw=np.sqrt(powers).astype(complex)
        result=select_band([1.,2.,3.],raw,raw[0],0,1,.1,0.)
        self.assertEqual(result["index"],2)
        self.assertAlmostEqual(result["predicted_band_error"],.03)
        raw[2,1]*=1j
        self.assertIsNone(select_band([1.,2.,3.],raw,raw[0],0,1,.1,0.))

    def test_adaptive_comparison_requires_resolvable_center_and_band_gains(self):
        def row(power,peak):
            return dict(power=power,phase_deg=179.,band_power_range=[power,peak])
        anchor=row(.08,.2); improved=row(.095,.15)
        self.assertEqual(assess((anchor,improved),(row(.081,.199),row(.094,.15)),.1,5.)["outcome"],
                         "resolved_joint_improvement")
        self.assertEqual(assess((anchor,improved),(row(.093,.152),row(.088,.156)),.1,5.)["outcome"],
                         "unresolved")
        failed=dict(improved,phase_deg=-140.)
        self.assertEqual(assess((anchor,failed),(anchor,failed),.1,5.)["outcome"],"phase_limit_exceeded")

    def test_bias_replay_checks_frozen_phase_network(self):
        original = dict(part="tuner",source_kind="vendor_equivalent",sources=["source"],geometry={"arm_mm":12.5},
                        fixed=[50,2.2,4.7,1.2],phase_side_sha256="same",control=[12.,.5],
                        arm="baseline",power=.08,phase_deg=179,evidence={})
        changed = dict(original,arm="adjusted",control=[12.,.1],power=.09,phase_deg=-178)
        self.assertEqual(compare_absorber_bias(original,changed)["delta_phase_deg"],3)
        for modification in ({"phase_side_sha256":"changed"},{"control":[11.,.1]},{"geometry":{"arm_mm":12.2}}):
            with self.assertRaises(ValueError):
                compare_absorber_bias(original,dict(changed,**modification))

    def test_bias_selector_keeps_phase_across_the_wrapped_boundary(self):
        bias = [.1,.5,1.]
        p = np.array([.099,.08,.1])
        s = np.sqrt(p)*np.exp(1j*np.deg2rad([179.,-179.,50.]))
        self.assertEqual(select(bias,s,s[1],1,.1)["index"],2)
        self.assertEqual(select(bias,s,s[1],1,.1,-179.)["index"],0)
        self.assertIsNone(select(bias,s,s[1],1,.08))
        self.assertIsNone(select(bias,s,s[1],1,.1,90.))
        with self.assertRaises(ValueError):
            select([.5,.1,1.],s,s[1],1,.1)

    def test_controlled_geometry_and_wrapped_device_phase(self):
        before = dict(part="diode", source_kind="vendor_equivalent", sources=["source"], curve_sha256="curve", boundary_loads=[],
                      control=[12, 6], fixed=[50, 2.2, 4.7, 1.2], arm="baseline",
                      geometry={"arm_mm":12.5,"vertical_arm_mm":None}, phase_deg=179., power=.5, evidence={})
        after = dict(before, arm="candidate", geometry={"arm_mm":12.5,"vertical_arm_mm":13.1}, phase_deg=-178.)
        result = compare(before, after)
        self.assertEqual((result["old_mm"], result["new_mm"], result["delta_phase_deg"]), (12.5, 13.1, 3.))
        for change in ({"control":[12,5]}, {"sources":["replacement"]}, {"curve_sha256":"other"},
                       {"boundary_loads":[["new_load"]]}, {"geometry":dict(before["geometry"])}):
            with self.assertRaises(ValueError):
                compare(before, dict(after, **change))

    def test_matched_quadrature_ports(self):
        matrix = np.zeros((3,6,6), dtype=complex)
        matrix[:,2,0] = matrix[:,4,1] = 1 / np.sqrt(2)
        matrix[:,3,0] = matrix[:,5,1] = -1j / np.sqrt(2)
        result = fixture_metrics(matrix)
        self.assertAlmostEqual(result["worst_wanted_power"], 1.)
        self.assertAlmostEqual(result["worst_quad_error_deg"], 0.)

    def test_common_arc_keeps_each_reused_capacitor_pair(self):
        old=[];samples={}
        for row,(origin,span,power) in enumerate([(8,401,1.),(3,414,.1)]):
            a=np.linspace(.21,.83,128).round(6)
            b=np.linspace(1.6,1.7,128).round(6)
            old.append(dict(target_power=power,ca_pf=a.tolist(),cb_pf=b.tolist()))
            samples[row]=[(code,np.sqrt(power)*np.exp(1j*np.deg2rad(origin-span*code/127)),
                           f"row{row}_{code}") for code in (0,16,32,48,64,80,96,112,127)]
        result=align(old,samples)
        self.assertAlmostEqual(result['origin_spread_deg'],0)
        for row,out in enumerate(result['rows']):
            self.assertGreater(float(np.min(np.diff(out['source_codes']))),0)
            self.assertAlmostEqual(out['requested_relative_phase_deg'][-1],-380)
        for key,alias in result['native_aliases'].items():
            r,j=alias['power_row'],alias['code']
            original=int(key.split('_')[-1])
            for axis in ('ca_pf','cb_pf'):
                self.assertEqual(result['rows'][r][axis][j],old[r][axis][original])

    def test_ten_port_sheet_loads_match_full_wave_boundary_equations(self):
        rng=np.random.default_rng(10)
        raw=rng.normal(size=(10,10))+1j*rng.normal(size=(10,10))
        s=(raw+raw.T)/35
        w=2*np.pi*3.5
        a,b=.42,1.6
        z1,z2=[1j*(w*l-1000/(w*a)) for l in (2.2,4.7)]
        zb=1j*w*1.2/(1-w*w*1.2*b/1000)
        z=np.array([z1,z2,50,zb]*2)
        lhs=np.eye(10,dtype=complex)
        lhs[2:,:]-=((z-50)/(z+50))[:,None]*s[2:,:]
        expected=(s@np.linalg.solve(lhs,np.eye(10)[:,:2]))[:2]
        np.testing.assert_allclose(response(s,3.5,a,b),expected)

    def test_power_and_winding_follow_control_order(self):
        codes = np.array([0,32,64,96,127])
        z = np.sqrt(.1)*np.exp(-1j*np.deg2rad(codes*380/127))
        result = trajectory(codes,z,128)
        self.assertAlmostEqual(result['sampled_span_deg'],-380)
        self.assertAlmostEqual(result['power_min'],.1)
        self.assertFalse(result['complete'])
        self.assertIsNone(trajectory(codes[::2],z[::2],128)['sampled_span_deg'])
        with self.assertRaises(ValueError):
            trajectory(codes[::-1],z,128)

    def test_voltage_sweep_keeps_power_minimum_and_positive_winding(self):
        from rf_agent.dual_hybrid_phase_arc import select_codes
        codes=np.arange(128)
        phase=420*(codes/127)**2
        power=np.ones(128);power[13]=.1
        z=np.sqrt(power)*np.exp(1j*np.deg2rad(phase))
        chosen=select_codes(z,119)
        self.assertTrue({0,13,119,127}.issubset(chosen))
        self.assertLessEqual(max(np.diff(chosen)),32)
        self.assertLessEqual(max(np.diff(phase[chosen])),55)
        result=trajectory(chosen,z[chosen],128,direction=1)
        self.assertEqual(result['reversed_steps'],0)
        self.assertAlmostEqual(result['sampled_span_deg'],420)
        self.assertFalse(result['complete'])

    def test_cascaded_input_match_includes_both_internal_reflections(self):
        from rf_agent.dual_hybrid_input_match import cascade, external_metrics
        rng=np.random.default_rng(96)
        a,b=(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)) for _ in range(2))
        a/=5;b/=5
        expected=np.empty((2,2),complex)
        for i,(p,q) in enumerate(((1,0),(0,1))):
            x,y=np.linalg.solve([[1,-a[1,1]],[-b[0,0],1]],[a[1,0]*p,b[0,1]*q])
            expected[:,i]=[a[0,0]*p+a[0,1]*y,b[1,0]*x+b[1,1]*q]
        np.testing.assert_allclose(cascade(a,b),expected)
        with self.assertRaises(ValueError):
            cascade(np.eye(2),np.eye(2))
        f=np.array([3.1,3.5,3.9]);s=np.tile([[1/3,0],[.5,0]],(3,1,1))
        metrics=external_metrics(f,s)["references"][-1]
        self.assertEqual([r["ghz"] for r in external_metrics(f,s,[1,0])["references"]],[3.5,3.1])
        np.testing.assert_allclose(metrics["zin_ohm"],[100,0])
        self.assertAlmostEqual(metrics["output_per_accepted_power"],.25/(1-1/9))

    def test_legacy_tab_width_recovery_requires_native_geometry(self):
        from rf_agent.dual_hybrid_input_match import tab_measurement_report
        legacy={"tab_width_mm":"D:/example/old_trial/DtcCB.tab"}
        result=tab_measurement_report(legacy,"old_trial",[12.,12.])
        self.assertEqual(result["status"],"incorrect_log_field")
        self.assertEqual(result["recorded"],legacy["tab_width_mm"])
        with self.assertRaises(ValueError):
            tab_measurement_report(legacy,"other_trial",[12.,12.])
        with self.assertRaises(ValueError):
            tab_measurement_report(legacy,"old_trial",[12.,11.8])
        with self.assertRaises(ValueError):
            tab_measurement_report({"tab_width_mm":12.},"new_trial",[12.,12.])
        current={"tab_width_mm":12.,"tab_face_widths_mm":[12.,12.]}
        self.assertEqual(tab_measurement_report(current,"new_trial",[12.,12.])["status"],"verified")

    def test_full_termination_matches_wave_equations(self):
        rng = np.random.default_rng(3500)
        raw = rng.normal(size=(6,6)) + 1j*rng.normal(size=(6,6))
        matrix = (raw + raw.T) / 25
        loads = np.array([1j * -95]*2 + [32.]*2)
        gamma = (loads-50)/(loads+50)
        reduced = terminate(matrix, 32., -95.)
        for port in range(2):
            system = np.eye(6,dtype=complex)
            system[2:,:] -= gamma[:,None]*matrix[2:,:]
            incident = np.linalg.solve(system, np.eye(6)[:,port])
            np.testing.assert_allclose(reduced[:,port],(matrix@incident)[:2])
        np.testing.assert_allclose(terminate(matrix, np.array([32.,40.]), -95.)[0],reduced)

    def test_interval_is_connected_to_center_on_native_grid(self):
        f = np.array([3.3,3.4,3.5,3.6,3.7])
        s = np.zeros((5,2,2),complex)
        s[:,1,0] = 10**(-10/20)*np.exp(1j*np.deg2rad(-179.))
        s[1,0,0] = .5
        result = summarize(f,s,10.,179.)
        self.assertEqual(result['center_band']['points'],3)
        self.assertEqual(result['passing_points'],4)
        self.assertAlmostEqual(result['center']['phase_error_deg'],2.)
        s[2,1,1] = .5
        self.assertIsNone(summarize(f,s,10.,179.)['center_band'])
        self.assertAlmostEqual(observables(s,10.,-179.)['phase_error_deg'][2],0.)
