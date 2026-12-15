"""Queue contracts and isolated worker exercise. No HFSS process or real submission."""
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

from rf_agent import a_short_match as match, capabilities as api, jobs
from rf_agent.tool_policy import ToolPolicy


class MatchingTests(unittest.TestCase):
    def test_policy_and_atomic_queue(self):
        name = 'rf_submit_a_short_match'
        args = {'request_id': 'nominal'}
        with tempfile.TemporaryDirectory() as temp, patch.object(jobs, 'submit_job', partial(jobs.submit_job, base=temp, autostart=False)):
            def call(policy, **extra):
                return api.tool_response(name, {**args, **extra}, policy=policy)
            self.assertEqual(call(ToolPolicy())['error']['code'], 'RF_JOB_WRITE_DENIED')
            self.assertEqual(call(ToolPolicy('test', 0))['error']['code'], 'SOLVE_BUDGET_EXCEEDED')
            self.assertEqual(call(ToolPolicy('test', 1, frozenset()))['error']['code'], 'RUN_NOT_PERMITTED')
            policy = ToolPolicy('test', 1)
            for extra in ({'stub_length_mm': [10]}, {'stub_length_mm': 13}, {'stub_length_mm': 9.75}, {'source': 'other.aedt'}):
                self.assertEqual(call(policy, **extra)['error']['code'], 'INVALID_INPUT')
            self.assertTrue(call(policy)['ok'])
            self.assertTrue(call(policy, stub_length_mm=10)['ok'])
            self.assertEqual(call(policy, stub_length_mm=9)['error']['code'], 'REQUEST_ID_CONFLICT')
            self.assertEqual(call(policy, request_id='other')['error']['code'], 'SOLVE_BUDGET_EXCEEDED')
            row, = jobs.list_jobs(base=temp)
            self.assertEqual((row['kind'], row['payload'], row['state']), ('a_short_match', {'stub_length_mm': 10}, 'queued'))
            with self.assertRaisesRegex(ValueError, 'budgeted'):
                jobs.submit_job('a_short_match', {}, autostart=False)

    def test_worker_refuses_changed_template(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(match.builder, 'WORK', Path(temp)/'work'):
            source = Path(temp)/'untrusted.aedt'
            source.write_bytes(b'bad')
            job = 'j_' + '3'*18
            with patch.object(match, 'SOURCE', source), patch('ansys.aedt.core.Hfss') as hfss:
                with self.assertRaisesRegex(ValueError, 'fingerprint'):
                    match.solve(job, 10, Path(temp)/job)
                hfss.assert_not_called()

    def test_queue_worker_and_verified_status_with_simulated_solver(self):
        def export_data(app, path, sweep):
            ports = ['IN2', 'IN', 'IN3', 'IN1']
            text = [f'! Port[{i}] = {port}:1' for i, port in enumerate(ports, 1)] + ['# GHz S RI R 50']
            for point in range(301):
                row = ['0.1 0'] * 16
                row[10] = '0.5 0' if point == 140 else '0.01 0'
                text.append(f'{2 + point / 100:.2f} ' + ' '.join(row))
            path.write_text('\n'.join(text))
        def export_convergence(setup, output_file):
            Path(output_file).write_text('Converged: Yes\nCompleted: 5\nCurrent: 0.01\nTarget: 0.02\nCurrent Consecutive Passes: 2\nTarget Consecutive Passes: 2\n')
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)/'queue'
            row = jobs.submit_job('a_short_match', {'stub_length_mm': 9.5}, base=base, autostart=False,
                                  request_id='fixture', tool_budget=('fixture', 1, 1))
            folder = Path(row['job_dir'])
            folder.mkdir()
            source = Path(temp)/'fixture.aedt'
            source.write_bytes(b'worker fixture')
            app = MagicMock(design_name='A2x2_CP', excitation_names=[name + ':1' for name in match.PORTS])
            app.variable_manager.variables = {'P_STUB_L': '10mm'}
            app.get_evaluated_value.return_value = 9.5
            setup = app.get_setup.return_value
            setup.sweeps = [MagicMock(), MagicMock()]
            setup.sweeps[0].name, setup.sweeps[1].name = 'Sweep1', 'NF_Sweep'
            setup.get_sweep_names.return_value = ['Sweep1']
            app.validate_full_design.return_value = ([], True)
            app.export_convergence.side_effect = export_convergence
            with jobs._db(base) as db:
                db.execute("UPDATE jobs SET state='running'")
            with patch.object(match.builder, 'WORK', Path(temp)/'work'), patch.object(match, 'SOURCE', source), patch.object(match, 'SOURCE_SHA', match.hf.sha256_file(source)), patch('ansys.aedt.core.Hfss', return_value=app), patch.object(match.hf, 'export_solved_touchstone', export_data):
                jobs._execute(base, row['id'])
                app.analyze_setup.assert_called_once_with('Setup1', cores=4, tasks=1, blocking=True)
                app.__setitem__.assert_called_once_with('P_STUB_L', '9.5mm')
                setup.delete_sweep.assert_called_once_with('NF_Sweep')
                with jobs._db(base) as db:
                    db.execute("UPDATE jobs SET state='completed',result_sha256=?", (match.hf.sha256_file(folder/'result.json'),))
                job = jobs.get_job(row['id'], base=base)
                metrics = api._job_output(job)['matching']
                self.assertEqual(metrics['worst_port'], 'IN3')
                self.assertAlmostEqual(metrics['worst_return_loss_db'], 6.020599913)
                (folder/'match.aedt').write_bytes(b'changed after solve')
                with self.assertRaisesRegex(ValueError, 'evidence changed'):
                    api._job_output(job)
