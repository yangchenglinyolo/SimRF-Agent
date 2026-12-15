import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rf_agent.dual_hybrid_branch_fields import integrate, relative, unpack
from rf_agent.dual_hybrid_minimum import comparison_grid
from tools.hfss.hfss_evidence import atomic_json


class BranchFieldFeedbackTest(unittest.TestCase):
    def test_shared_direct_grid_covers_both_valleys_and_keeps_anchors(self):
        freqs = [3100, 3104, 3108, 3112, 3116, 3120, 3124, 3128]
        original = [1, 0, 2, 3, 4, 5, 6, 7]
        trial = original[::-1]
        points, minima = comparison_grid(freqs, original, trial, [3116])
        self.assertEqual(minima, [3104, 3124])
        self.assertEqual(points, [3100, 3104, 3108, 3116, 3120, 3124, 3128])
        edge = list(range(len(freqs)))
        self.assertEqual(comparison_grid(freqs, edge, edge, [3120]), ([3100, 3104, 3120], [3100, 3100]))
        with self.assertRaises(ValueError):
            comparison_grid(freqs[::-1], original, trial, [])
        with self.assertRaises(ValueError):
            comparison_grid(freqs, original, trial, [3115])

    def test_oriented_voltage_uses_si_distance_and_full_span(self):
        mesh = np.array([[[0, -1, 0], [2, -1, 0], [0, 1, 0]],
                         [[0, 1, 0], [2, -1, 0], [2, 1, 0]]], dtype=float)
        ex = np.full((2, 3), 1000 + 2000j)
        v = unpack(integrate(mesh, ex, 0, 0, 2)["value"])
        self.assertAlmostEqual(v, 2 + 4j)
        self.assertAlmostEqual(unpack(integrate(mesh, ex, 0, 2, 0)["value"]), -v)
        with self.assertRaisesRegex(ValueError, "full integration line"):
            integrate(mesh, ex, 0, 0, 2.2)

    def test_relative_phase_wraps_and_does_not_use_an_unresolved_reference(self):
        upper, lower = np.exp(1j*np.deg2rad([179, -179]))
        self.assertAlmostEqual(relative(upper, lower)["phase_deg"], -2)
        self.assertIsNone(relative(1+1j, 0j)["magnitude_ratio"])
        self.assertIsNone(relative(2e-7j, 1+0j, (3e-7, 0))["phase_deg"])

    def test_native_json_preserves_unicode_paths_on_a_legacy_reader(self):
        payload = {"project":r"D:\工作\电桥\设计.aedt","measured_delta":-0.0125}
        with TemporaryDirectory() as base:
            dest = Path(base)/"release.json"
            atomic_json(dest, payload, ensure_ascii=True)
            self.assertTrue(dest.read_bytes().isascii())
            self.assertEqual(json.loads(dest.read_bytes().decode("gbk")), payload)
