import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rf_agent import capabilities, short_archive
from rf_agent.tool_policy import ToolError, ToolPolicy


class ShortArchiveTests(unittest.TestCase):
    def test_verified_geometry_is_not_a_solved_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, RF_ASHORT_ARCHIVE=tmp):
            root = Path(tmp)
            model = root / 'A' / 'A_short.aedt'
            model.parent.mkdir()
            model.write_bytes(b'model')
            native = {'F_SHIFT': '3.5mm'}
            ports = {'IN_sheet': [-47.244, -43.4]}
            manifest = json.dumps({'native_parameters': native, 'touchstone': None, 'models': {'A': {
                'sha256': hashlib.sha256(b'model').hexdigest(), 'external_port_xy_mm': ports}}}).encode()
            (root / 'manifest.json').write_bytes(manifest)
            with patch.object(short_archive, '_MANIFEST_SHA', hashlib.sha256(manifest).hexdigest()):
                turn = capabilities.invoke('rf_design_turn', {'message': 'A_short 阵列的一分四功分器，开始仿真'})
                report = turn['archive_diagnosis']
                self.assertEqual(turn['stage'], 'diagnosis')
                self.assertIsNone(turn['device'])
                self.assertIsNone(turn['geometry_ir'])
                self.assertEqual(report['geometry']['external_port_xy_mm'], ports)
                self.assertEqual(report['baseline_status'], 'NO_SAME_RELEASE_BASELINE')
                self.assertIsNone(report['electrical_verdict'])
                self.assertEqual(capabilities.invoke('rf_design_turn', {'message': '继续', 'state': turn['state']})['stage'], 'diagnosis')
                model.write_bytes(b'wrong')
                self.assertEqual(short_archive.diagnose(True)['status'], 'ARCHIVE_MISMATCH')
                model.unlink()
                self.assertEqual(short_archive.diagnose(True)['status'], 'ARCHIVE_UNAVAILABLE')
                (root / 'manifest.json').write_bytes(b'{}')
                self.assertEqual(short_archive.diagnose(True)['status'], 'ARCHIVE_MISMATCH')

    def test_dialogue_only_attaches_matching_project_results(self):
        report = {'status': 'GEOMETRY_ONLY', 'matching_study': {'sha256': 'expected', 'nominal_mm': 10}}
        job = {'id': 'j_' + '1' * 18, 'kind': 'a_short_match', 'state': 'completed',
               'status': 'SOLVED', 'source_model_sha256': 'other', 'stub_length_mm': 10,
               'matching': {'worst_port': 'IN2', 'worst_return_loss_db': 14.955},
               'convergence': {'converged': True}, 'touchstone_path': 'scan.s4p', 'touchstone_sha256': 'digest'}
        request = {'message': '读取这个short的四端口基线', 'job_id': job['id']}
        with patch.object(short_archive, 'diagnose', side_effect=lambda _: dict(report)), patch.object(capabilities, '_job_status', return_value=job):
            self.assertNotIn('verified_job', capabilities.invoke('rf_design_turn', request)['archive_diagnosis'])
            job['source_model_sha256'] = 'expected'
            result = capabilities.invoke('rf_design_turn', request)['archive_diagnosis']
            self.assertEqual(result['verified_job']['matching'], job['matching'])
            self.assertEqual(result['baseline_status'], 'VERIFIED_NOMINAL_SCAN_JOB')

    def test_stalled_short_review_reads_job_once_and_preserves_field_plan(self):
        request = {'message': '诊断 A_short，多轮未达标', 'job_id': 'j_' + '1' * 18}
        job = {'kind': 'a_short_match', 'state': 'running'}
        report = {'status': 'GEOMETRY_ONLY', 'matching_study': {'sha256': 'expected'}}
        with patch.object(short_archive, 'diagnose', return_value=report), patch.object(capabilities, '_job_status', return_value=job) as lookup:
            result = capabilities.invoke('rf_design_turn', request)
        lookup.assert_called_once()
        self.assertIn('正在求解', result['reply'])
        self.assertIn('表面电流', result['reply'])
        self.assertEqual(result['stage'], 'diagnosis')

    def test_restricted_archive_is_not_read(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError):
            turn = capabilities.invoke('rf_design_turn', {'message': '诊断短版 A'}, policy=ToolPolicy(readable_runs=frozenset()))
            self.assertEqual(turn['archive_diagnosis']['status'], 'ARCHIVE_RESTRICTED')

    def test_sizing_does_not_substitute_wilkinson(self):
        with self.assertRaisesRegex(ToolError, 'rf_design_turn'):
            capabilities.invoke('rf_size_device', {'task': 'A_short 一分四 Wilkinson 3.4 GHz'})
        self.assertTrue(short_archive.matches('你来优化这个short，这个效果好像不是很好，边优化边改工具调用'))
        for other in ['B_short 阵列', 'B-short 阵列', 'A_shorter', '诊断这个 short circuit', '优化 short stub', '设计 Wilkinson 功分器']:
            self.assertFalse(short_archive.matches(other))
