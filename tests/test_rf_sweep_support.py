import tempfile
import unittest
from pathlib import Path

import numpy as np

from rf_agent.early_pair_metrology import direct_checkpoint
from rf_agent.hfss_sweep_support import scan
from rf_agent.independent_phase_step import compare_step


class SweepSupportTest(unittest.TestCase):
    def test_independent_step_uses_signed_complex_ratio_and_two_fresh_solves(self):
        frequency = 3476000000
        with tempfile.TemporaryDirectory() as scratch:
            endpoints = []
            for code, fit_deg, direct_deg in [(8, 178, 177), (9, -175.5, -175)]:
                project = Path(scratch)/f'code{code}.aedt'
                arm = dict(fit_project=project, direct_project=project, basis_hz=[], new_solves_hz=[frequency])
                for kind, phase in [('fit', fit_deg), ('direct', direct_deg)]:
                    target = Path(scratch)/f'{code}_{kind}.s2p'
                    target.write_text(f'! File: {project.as_posix()}\n! Port[1] = P1\n! Port[2] = P2\n'
                                      f'# GHz S MA R 50\n3.476 0 0 0.2 {phase} 0.2 {phase} 0 0\n')
                    arm[kind] = target
                endpoints.append(arm)
            row, = compare_step([frequency], endpoints)
            self.assertAlmostEqual(row['direct_deg'], 8)
            self.assertAlmostEqual(row['direct_minus_fit_deg'], 1.5)
            self.assertTrue(row['fit_within_limits'])
            self.assertFalse(row['direct_within_limits'])
            np.testing.assert_allclose(row['direct_power_ratio'], [.04, .04])
            for field, value in [('basis_hz', [frequency]), ('new_solves_hz', [])]:
                changed = [endpoints[0], dict(endpoints[1], **{field: value})]
                with self.assertRaisesRegex(ValueError, 'fitted, reused, or missing'):
                    compare_step([frequency], changed)

    def test_solver_usage_and_reused_endpoints(self):
        profile = """  Solution - Fit    Interpolating HFSS Frequency Sweep,
Frequency: 3.4GHz has already been solved
Basis Element # 1, Frequency: 3.4GHz; More required
  Frequency - 3.6GHz   machine
  Matrix Assembly  00:01
  Matrix Solve     00:02
Basis Element # 2, Frequency: 3.6GHz; Converged
Interpolating sweep converged and is passive
  Solution - Check   Discrete HFSS Frequency Sweep,
Frequency: 3.4GHz has already been solved
  Frequency - 3480MHz   machine
  Matrix Assembly  00:01
  Matrix Solve     00:02
Status: Normal Completion
"""
        index = ""
        for i,(name,grid,fresh) in enumerate([('Fit','3400000000,3480000000,3600000000',3600000000),
                                               ('Check','3400000000,3480000000',3480000000)]):
            index += (f"$begin 'SolutionBlock{i}'\n SolutionName='{name}'\n Frequencies({grid})\n"
                      f"$begin 'SolverUsage'\n IDDblMap(1,{fresh})\n$end 'SolverUsage'\n$end 'SolutionBlock{i}'\n")
        with tempfile.TemporaryDirectory() as scratch:
            p=Path(scratch)/'solve.prof'
            a=Path(scratch)/'solution.asol'
            p.write_text(profile)
            a.write_text(index)
            result=scan(p,a)
            self.assertEqual(result['Fit']['basis_hz'],[3400000000,3600000000])
            self.assertEqual(result['Check']['new_solves_hz'],[3480000000])
            self.assertEqual(result['Check']['reused_hz'],[3400000000])
            a.write_text(index.replace('IDDblMap(1,3480000000)','IDDblMap(1,3490000000)'))
            with self.assertRaisesRegex(ValueError,'solver-usage map'):
                scan(p,a)

    def test_direct_sensitivity_cancels_common_rotation_and_avoids_all_support(self):
        angle=lambda x: .14*np.exp(1j*np.deg2rad(x))
        first=np.stack([angle([0,0,0]),angle([2,3,6])])
        second=np.stack([angle([27,27,27]),angle([29,29.9,33.7])])
        s=np.tile(angle(np.zeros(51)),(2,1))
        s[1]=angle(np.linspace(2,6,51))
        reserved=[3400,3440,3480,3500,3520,3560,3600]
        result=direct_checkpoint(first,second,s,s,{3404000000,3596000000},reserved)
        self.assertAlmostEqual(result['direct'][0]['mesh_change_deg'],0)
        self.assertFalse(result['direct'][-1]['inside_step_limits'])
        self.assertEqual([r['mhz'] for r in result['withheld_candidates']],[3408,3592])
