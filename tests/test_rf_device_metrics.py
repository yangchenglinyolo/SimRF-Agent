"""Three/four-port direction checks and native Wilkinson report replay."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rf_agent import wilkinson
from rf_agent.device_metrics import evaluate_wilkinson, read_hfss_touchstone


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "runs/hfss_revalidation_20261028/wilkinson_v3_r1"
DIVIDER_GEOMETRY = wilkinson.ARCHIVE / "wk_3p5_native_02"


class WilkinsonNativePreflightTests(unittest.TestCase):
    @unittest.skipUnless((DIVIDER_GEOMETRY / "native_geometry.json").is_file(), "requires native Wilkinson geometry")
    def test_native_sweep_and_boundary_readback_gates_solve(self):
        native = json.loads((DIVIDER_GEOMETRY / "native_geometry.json").read_bytes())
        ir = json.loads((DIVIDER_GEOMETRY / "geometry_ir.json").read_bytes())

        def node(children):
            return SimpleNamespace(GetChildObject=children.__getitem__, GetChildNames=lambda: list(children))

        for change in (None, "wrong_type", "disabled_sweep", "wrong_start", "extra_boundary"):
            with self.subTest(change=change):
                raw_geometry = deepcopy(native)
                wide = {"Type": "Interpolating", "Start": "2.5GHz", "Stop": "4.5GHz", "Count": "401", "Enabled": True}
                acceptance = {"Type": "Discrete", "Start": "3.325GHz", "Stop": "3.675GHz", "Count": "51", "Enabled": True}
                expected_fail = set()
                if change == "wrong_type":
                    acceptance["Type"] = "Interpolating"
                    expected_fail.add("Acceptance native sweep settings")
                if change == "disabled_sweep":
                    acceptance["Enabled"] = "False"
                    expected_fail.add("Acceptance native sweep settings")
                if change == "wrong_start":
                    wide["Start"] = "3GHz"
                    expected_fail.add("Sweep1 native sweep settings")
                if change == "extra_boundary":
                    raw_geometry["boundaries"]["Extra"] = {"type": "Perfect E", "faces": [1]}
                    expected_fail.add("native boundary inventory")
                sweeps = {
                    name: SimpleNamespace(GetPropNames=values.keys, GetPropValue=values.__getitem__)
                    for name, values in {"Sweep1": wide, "Acceptance": acceptance}.items()
                }
                app = SimpleNamespace(
                    odesign=node({"Analysis": node({"Setup1": node(sweeps)})}),
                    boundaries=[SimpleNamespace(name="Riso", type="Lumped RLC", props=native["rlc_properties"])],
                )
                raw_geometry["sweeps"] = wilkinson.hf.native_sweeps(app)
                with patch("rf_agent.model_audit._extract", return_value=raw_geometry):
                    outcome, _ = wilkinson._audit(app, ir, "audit_wilkinson")
                self.assertEqual(outcome["passed"], not expected_fail)
                self.assertEqual({c["name"] for c in outcome["checks"] if not c["passed"]}, expected_fail)


class TouchstoneTests(unittest.TestCase):
    def test_asymmetric_full_matrix_and_closed_port_map(self):
        # Artificial RI matrix for parser direction checks only.
        with tempfile.TemporaryDirectory() as tmp:
            for ports in (3, 4):
                path = Path(tmp) / f"channel.s{ports}p"
                labels = "".join(f"! Port[{n}] = P{n}\n" for n in range(1, ports + 1))
                record = "3.5 " + " ".join(f"{i}.{j} 0" for i in range(ports) for j in range(ports)) + "\n"
                path.write_text("# GHz S RI R 50\n" + labels + record, encoding="utf8")
                fingerprint = sha256(path.read_bytes()).hexdigest()
                ds = read_hfss_touchstone(path, expected_ports=ports, expected_sha256=fingerprint)
                self.assertEqual(ds.points[0].s[1][0], 1+0j)
                self.assertEqual(ds.points[0].s[0][1], .1+0j)
                with self.assertRaisesRegex(ValueError, "extension"):
                    read_hfss_touchstone(path, expected_ports=7-ports, expected_sha256=fingerprint)
                path.write_text("# GHz S RI R 50\n" + labels.replace("= P1", "= P2") + record, encoding="utf8")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    read_hfss_touchstone(path, expected_ports=ports, expected_sha256=fingerprint)
                with self.assertRaisesRegex(ValueError, "port map"):
                    read_hfss_touchstone(path, expected_ports=ports, expected_sha256=sha256(path.read_bytes()).hexdigest())


@unittest.skipUnless((DIVIDER_GEOMETRY / "geometry_ir.json").is_file(), "requires native Wilkinson exports")
class WilkinsonEvidenceTests(unittest.TestCase):
    def test_rehashed_sweeps_cannot_mask_wrong_variation_or_bad_overlapping_point(self):
        names = {"model": "divider.aedt", "touchstone": "divider.s3p", "acceptance": "divider_acceptance.s3p"}
        for damage, error in (
            ("variation", "variation differs"),
            ("overlap", "passivity or reciprocity"),
            ("convergence", "Delta S"),
        ):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name in (*names.values(), "geometry_ir.json", "run_summary.json", "convergence.prop"):
                    copyfile(DIVIDER_GEOMETRY / name, root / name)
                original_model_tree = DIVIDER_GEOMETRY / "divider.aedtresults"
                mesh = min(original_model_tree.rglob("*.asol"), key=lambda p: p.stat().st_size)
                native = root / "divider.aedtresults"
                native.mkdir()
                copyfile(mesh, native / mesh.name)
                paths = {key: root / name for key, name in names.items()}
                if damage == "variation":
                    target = paths["acceptance"]
                    changed, matches = re.subn(rb"(?m)(x_WIL_End = )19mm", rb"\g<1>19.1mm", target.read_bytes())
                elif damage == "overlap":
                    # 3.5 GHz exists in both sweeps. The old merge discarded the
                    # widened sweep's impossible reflection before testing it.
                    target = paths["touchstone"]
                    changed, matches = re.subn(rb"(?m)^(3\.5[ \t]+)\S+", rb"\g<1>1.5", target.read_bytes())
                else:
                    target = root / "convergence.prop"
                    changed, matches = re.subn(rb"(?m)^(Current[ \t]+:[ \t]*)\S+", rb"\g<1>0.03", target.read_bytes())
                self.assertEqual(matches, 1)
                target.write_bytes(changed)
                hashes = {key: sha256(file.read_bytes()).hexdigest() for key, file in paths.items()}
                summary_path = root / "run_summary.json"
                summary = json.loads(summary_path.read_bytes())
                summary.update(project_sha256=hashes["model"], touchstone_sha256=hashes["touchstone"],
                               acceptance_touchstone_sha256=hashes["acceptance"])
                summary_path.write_text(json.dumps(summary), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    evaluate_wilkinson(paths["model"], paths["touchstone"], paths["acceptance"], expected_sha256=hashes)


@unittest.skipUnless((NATIVE / "evaluation.json").is_file(), "requires registered native HFSS Wilkinson fixture")
class WilkinsonTests(unittest.TestCase):
    def evaluate(self, **kwargs):
        project = NATIVE / "divider_3p5_baseline.aedt"
        wide = project.with_suffix(".s3p")
        discrete = NATIVE / "divider_3p5_baseline_acceptance.s3p"
        files = json.loads((NATIVE / "publication_manifest.json").read_bytes())["files"]
        hashes = {"model": files[project.name], "touchstone": files[wide.name], "acceptance": files[discrete.name]}
        return evaluate_wilkinson(project, wide, discrete, expected_sha256=hashes, **kwargs)

    def test_real_report_agreement(self):
        got = self.evaluate()
        stored = json.loads((NATIVE / "evaluation.json").read_bytes())["task_result"]
        self.assertEqual(got["task_result"], stored)
        self.assertTrue(got["passed"])
        self.assertEqual(got["samples"], {"wide": 401, "discrete": 51, "merged": 441})
        self.assertEqual(set(got["branch_observations"]), {"S21", "S31"})

    def test_explicit_tighter_phase_stays_soft(self):
        got = self.evaluate(limits={"phase_imbalance_deg": .001})
        self.assertEqual(got["status"], "PASS")
        self.assertEqual(got["task_result"]["soft_failures"], ["phase_imbalance_deg"])
        self.assertEqual(self.evaluate(limits={"split_ratio_error_db": .001})["status"], "FAIL")

    def test_invalid_or_unknown_limits(self):
        for override in ({"isolation_db": 0}, {"isolation_db": float("nan")}, {"unknown": 1}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.evaluate(limits=override)
