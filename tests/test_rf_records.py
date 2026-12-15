"""Round-trip and corruption checks against the archived HFSS branchline, without a solve."""
import contextlib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from phase1.rf_tool.evaluate_sparameters import evaluate_sparameters
from rf_agent import records


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def changed_json(path, mutate):
    before = path.read_bytes()
    value = json.loads(before)
    mutate(value)
    write_json(path, value)
    try:
        yield
    finally:
        path.write_bytes(before)


class RecordArchiveTests(unittest.TestCase):
    simulation = "rf:baseline_002"
    design = "RF_AGENT_BRANCHLINE"

    @classmethod
    def setUpClass(cls):
        source = records.ARCHIVE / "baseline_002"
        tmp = tempfile.TemporaryDirectory(dir=records.ROOT / "runs")
        cls.addClassCleanup(tmp.cleanup)
        archive = Path(tmp.name)
        cls.run_dir = archive / source.name
        cls.run_dir.mkdir()
        for path in source.iterdir():
            if path.is_file():
                shutil.copyfile(path, cls.run_dir / path.name)
        # The read-only gate inspects the solver index and a mesh. Copy genuine
        # native files for those checks and leave unrelated volumetric fields in place.
        native = "coupler.aedtresults"
        for suffix in ("*.asol", "*.ngmesh"):
            original = min((source / native).rglob(suffix), key=lambda x: x.stat().st_size)
            target = cls.run_dir / original.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        for name, fields in [
            ("evidence.json", {"archive_dir": "", "model_path": "coupler.aedt",
                               "touchstone_path": "coupler.s4p", "metrics_path": "metrics.json"}),
            ("metrics.json", {"source_path": "coupler.s4p", "model_path": "coupler.aedt"}),
        ]:
            path = cls.run_dir / name
            data = json.loads(path.read_bytes())
            data.update({key: str(cls.run_dir / filename) for key, filename in fields.items()})
            write_json(path, data)
        manifest_path = cls.run_dir / "publication_manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["files"]["metrics.json"] = records.sha256(cls.run_dir / "metrics.json")
        write_json(manifest_path, manifest)
        archived = patch.object(records, "ARCHIVE", archive)
        archived.start()
        cls.addClassCleanup(archived.stop)
        records.register_run(cls.run_dir)

    def evaluate(self):
        return evaluate_sparameters(self.simulation, self.design)

    @contextlib.contextmanager
    def changed_export(self, changed):
        s4p = self.run_dir / "coupler.s4p"
        marker = self.run_dir / "touchstone_sha256.txt"
        with contextlib.ExitStack() as stack:
            stack.callback(s4p.write_bytes, s4p.read_bytes())
            stack.callback(marker.write_bytes, marker.read_bytes())
            s4p.write_bytes(changed)
            digest = records.sha256(s4p)
            marker.write_text(f"{digest}  coupler.s4p\n", encoding="ascii")
            for filename in ("run_summary.json", "evidence.json"):
                stack.enter_context(changed_json(self.run_dir / filename,
                                                 lambda d: d.update(touchstone_sha256=digest)))
            files = ("coupler.s4p", "touchstone_sha256.txt", "run_summary.json")
            hashes = {name: records.sha256(self.run_dir / name) for name in files}
            stack.enter_context(changed_json(self.run_dir / "publication_manifest.json",
                                             lambda d: d["files"].update(hashes)))
            yield

    def test_fresh_metrics_match_two_command_line_reads(self):
        ref = self.evaluate()
        self.assertEqual(ref["status"], "OK", ref)
        for relative_key, hash_key in [("model_path", "model_sha256"), ("touchstone_path", "touchstone_sha256")]:
            path = records.ROOT / ref[relative_key]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), ref[hash_key])
        outputs = []
        for _ in range(2):
            ran = subprocess.run([str(records.ROOT / "RF-Agent.cmd"), "evaluate", "--simulation-id",
                                  self.simulation, "--design-id", self.design], cwd=records.ROOT,
                                 capture_output=True, timeout=30, check=True)
            outputs.append(json.loads(ran.stdout))
        self.assertEqual(outputs[0], outputs[1])
        for key in ("metrics", "constraint_violations", "pvs", "passed", "model_sha256", "touchstone_sha256"):
            self.assertEqual(outputs[0][key], ref[key])

    def test_wrong_reference_in_each_stored_object_is_rejected(self):
        fields = {"DesignSpec": "geometry_id", "GeometrySpec": "design_id", "SimulationResult": "geometry_id",
                  "FeedbackReport": "result_id"}
        for name, field in fields.items():
            with self.subTest(name=name):
                path = self.run_dir / "records" / (name + ".json")
                with changed_json(path, lambda value: value.update({field: "wrong-id"})):
                    self.assertEqual(self.evaluate()["status"], "ERROR")

    def test_boolean_is_not_an_integer_revision(self):
        path = self.run_dir / "records" / "GeometrySpec.json"
        with changed_json(path, lambda value: value.update(revision=True)):
            self.assertEqual(self.evaluate()["status"], "ERROR")

    def test_wrong_id_and_input_domain_are_rejected(self):
        for sim_id, design_id in [(self.simulation, "other"), ("rf:../baseline_002", self.design),
                                  ("rf:absent-case", self.design), ([self.simulation], self.design)]:
            with self.subTest(sim_id=sim_id):
                self.assertEqual(evaluate_sparameters(sim_id, design_id)["status"], "ERROR")

    def test_geometry_ir_hash_and_archived_metrics_corruption_are_rejected(self):
        for name, change in [("evidence.json", {"geometry_ir_sha256": "0" * 64}),
                             ("metrics.json", {"pvs": -1})]:
            with self.subTest(name=name):
                with changed_json(self.run_dir / name, lambda value: value.update(change)):
                    self.assertEqual(self.evaluate()["status"], "ERROR")

    def test_wrong_export_variation_is_rejected_after_publisher_rehashes(self):
        # An export selected from the wrong HFSS variation can be published
        # with internally consistent digests. The native metadata must match.
        s4p = self.run_dir / "coupler.s4p"
        original = s4p.read_bytes()
        token = b"x_BLC_l_Arm = 12.5mm"
        self.assertEqual(original.count(token), 1)
        with self.changed_export(original.replace(token, b"x_BLC_l_Arm = 13.5mm")):
            self.assertEqual(self.evaluate()["error_code"], "MODEL_VERSION_MISMATCH")

    def test_exact_count_and_unchanged_band_edges_do_not_hide_grid_drift(self):
        original = (self.run_dir / "coupler.s4p").read_bytes()
        changed, matches = re.subn(rb"(?m)^3\.5(?=[ \t])", b"3.5005", original)
        self.assertEqual(matches, 1)
        with self.changed_export(changed):
            self.assertEqual(self.evaluate()["error_code"], "SWEEP_MISMATCH")

    def test_stale_metrics_are_rejected_after_publisher_rehashes(self):
        path = self.run_dir / "metrics.json"
        manifest = self.run_dir / "publication_manifest.json"
        with changed_json(path, lambda d: d.update(pvs=d["pvs"] + 1.0)):
            with changed_json(manifest, lambda d: d["files"].update({"metrics.json": records.sha256(path)})):
                self.assertEqual(self.evaluate()["error_code"], "FEEDBACK_MISMATCH")

    def test_primary_artifact_corruption_is_rejected(self):
        for name in ("coupler.s4p", "coupler.aedt", "solver_profile.prof"):
            with self.subTest(name=name):
                path = self.run_dir / name
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\ncorrupted")
                    self.assertEqual(self.evaluate()["status"], "ERROR")
                finally:
                    path.write_bytes(original)

    def test_empty_native_results_are_rejected(self):
        native = self.run_dir / "coupler.aedtresults"
        backup = self.run_dir / "saved-results"
        native.rename(backup)
        native.mkdir()
        try:
            self.assertEqual(self.evaluate()["status"], "ERROR")
        finally:
            native.rmdir()
            backup.rename(native)


if __name__ == "__main__":
    unittest.main()
