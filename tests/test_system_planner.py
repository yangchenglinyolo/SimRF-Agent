"""Automatic decomposition controls and topology, not EM design quality."""
from copy import deepcopy
from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest

from emdesignarena.contracts import ContractError, SystemSpec
from emdesignarena.contracts.architecture_proposal import (
    REQUIREMENTS_SCHEMA, ArrayRequirements, PlanLimits, PlanningCapability,
)
from emdesignarena.planning import parse_requirements, plan_system
from emdesignarena.planning.decomposition_rules import decompose
from emdesignarena.planning.graph_compiler import compile_tasks
from emdesignarena.planning.interface_planner import classify_interface
from emdesignarena.planning.physical_precheck import C0, precheck
from emdesignarena.planning.task_scheduler import DesignTask, ready_tasks, replan_tasks, topological_batches
from emdesignarena.system_graph import DependencyIndex, validate_system


def requirements(rows=2, cols=2):
    return {"schema": REQUIREMENTS_SCHEMA, "system_id": "array_demo", "rows": rows, "cols": cols,
            "frequency_hz": [3.4e9, 3.6e9], "scan_max_deg": 30.0, "scan_axis": "both_principal",
            "phase_bits": 2, "control_granularity": "system", "layers": ["L1", "L2", "L3", "L4"],
            "feed_layer": "L1", "radiator_layer": "L3", "stackup_revision": "example-stackup-not-cad-r1",
            "reference_impedance_ohm": 50.0, "spacing_m": [0.04, 0.04],
            "max_excess_loss_db": 4.0, "return_loss_db": 10.0, "sidelobe_limit_db": -10.0,
            "budget_ads": 200, "budget_hfss": 100}


class TestRequirements(unittest.TestCase):
    def test_json_roundtrip_and_unknown_requirements_stay_unknown(self):
        req = ArrayRequirements.from_dict(requirements())
        self.assertEqual(req.to_dict(), requirements())
        raw = requirements()
        del raw["sidelobe_limit_db"]
        unknown = ArrayRequirements.from_dict(raw)
        self.assertIn("sidelobe_limit_db", unknown.unresolved())
        self.assertIsNone(unknown.sidelobe_limit_db)

    def test_malformed_requirements(self):
        for key, value in [("rows", True), ("phase_bits", 0), ("phase_bits", 9),
                           ("scan_max_deg", 90), ("frequency_hz", [4e9, 3e9]),
                           ("reference_impedance_ohm", math.nan), ("spacing_m", [0, .04]),
                           ("layers", ["L1", "L1"]), ("layers", [{}]), ("feed_layer", "L8"),
                           ("sidelobe_limit_db", 10), ("budget_hfss", -1)]:
            raw = requirements()
            raw[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ContractError):
                ArrayRequirements.from_dict(raw)
        raw = requirements()
        raw["pretend_verified"] = True
        with self.assertRaises(ContractError):
            ArrayRequirements.from_dict(raw)

    def test_natural_language_extraction_keeps_missing_and_conflicting_fields(self):
        brief = "设计4×4相控阵，3.4–3.6 GHz，支持±30°扫描，2-bit移相器，多层PCB，尽量低损耗。"
        parsed = parse_requirements(brief)
        self.assertEqual(parsed["requirements"]["rows"], 4)
        self.assertEqual(parsed["requirements"]["frequency_hz"], [3.4e9, 3.6e9])
        self.assertEqual(parsed["requirements"]["phase_bits"], 2)
        self.assertIsNone(parsed["requirements"]["max_excess_loss_db"])
        self.assertIsNone(parsed["requirements"]["control_granularity"])
        self.assertTrue(parsed["requires_semantic_review"])
        conflicting = parse_requirements(brief + "改成2×2，5–6 GHz。")
        self.assertIn("frequency_hz", conflicting["conflicting_fields"])
        self.assertIsNone(conflicting["requirements"]["rows"])
        self.assertEqual(parsed["source_text"], brief)

    def test_explicit_independent_control_is_separate_from_bits(self):
        parsed = parse_requirements("要求每个阵元独立控制，2-bit移相器，馈电层L1，天线层L3，参考阻抗50 ohm")
        self.assertEqual(parsed["requirements"]["control_granularity"], "element")
        self.assertEqual(parsed["requirements"]["feed_layer"], "L1")
        self.assertIsNone(parsed["requirements"]["layers"])
        negated = parse_requirements("不要求每个阵元独立控制，只需要整机扫描")
        self.assertIsNone(negated["requirements"]["control_granularity"])
        self.assertIn("control_granularity_requires_review", negated["conflicting_fields"])


class TestArchitecturePlanning(unittest.TestCase):
    def test_multiple_architectures_and_transition_choices(self):
        report = plan_system(requirements())
        self.assertEqual(len(report["candidates"]), 4)
        self.assertEqual({c["architecture"] for c in report["candidates"]}, {"element_control", "subarray_control"})
        self.assertFalse(report["physics_verified"])
        self.assertEqual(report["llm_calls"], 0)
        for candidate in report["candidates"]:
            self.assertEqual(candidate["status"], "NEEDS_EVIDENCE")
            self.assertEqual(candidate["structural_status"], "VALID")
            self.assertEqual(candidate["execution_feasibility"], "UNSUPPORTED")
            spec = SystemSpec.from_dict(candidate["system_spec"])
            self.assertEqual(validate_system(spec).status, "VALID")
            self.assertEqual(len(spec.external_ports), 1)
            self.assertEqual(spec.terminated_ports, ())
            self.assertEqual(candidate["count_proxies"]["splitters"], 3)
            self.assertEqual(candidate["count_proxies"]["interfaces"], 4)
        channels = {c["architecture"]: c["count_proxies"]["phase_channels"] for c in report["candidates"]}
        self.assertEqual(channels, {"element_control": 4, "subarray_control": 2})

    def test_4x4_counts_and_deterministic_output(self):
        raw = requirements(4, 4)
        report = plan_system(raw)
        self.assertEqual(report, plan_system(deepcopy(raw)))
        for candidate in report["candidates"]:
            self.assertEqual(candidate["count_proxies"]["splitters"], 15)
            self.assertEqual(candidate["count_proxies"]["interfaces"], 16)
            count = 16 if candidate["architecture"] == "element_control" else 4
            self.assertEqual(candidate["count_proxies"]["phase_channels"], count)
            self.assertAlmostEqual(candidate["budget"]["ideal_split_db"], -12.041199826559248)

    def test_independent_element_control_rejects_subarray_and_keeps_reasons(self):
        raw = requirements()
        raw["control_granularity"] = "element"
        candidates = plan_system(raw)["candidates"]
        rejected = [c for c in candidates if c["architecture"] == "subarray_control"]
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(c["status"] == "REJECTED" and c["reasons"] for c in rejected))

    def test_grating_bound_and_grazing_boundary(self):
        raw = requirements()
        raw["spacing_m"] = [.06, .04]
        self.assertTrue(all(c["status"] == "REJECTED" for c in plan_system(raw)["candidates"]))
        bound = C0 / 3.6e9 / 1.5
        raw["spacing_m"] = [bound, bound]
        checks = precheck(ArrayRequirements.from_dict(raw), "element_control")
        self.assertEqual(next(c for c in checks if c["id"] == "principal_axis_grating_bound")["status"], "UNKNOWN")

    def test_missing_stackup_never_fabricated(self):
        raw = requirements()
        raw["stackup_revision"] = None
        report = plan_system(raw)
        self.assertTrue(all(c["system_spec"] is None for c in report["candidates"]))
        self.assertTrue(all(c["status"] == "UNRESOLVED_REQUIREMENT" for c in report["candidates"]))

    def test_missing_loss_and_spacing_not_promoted_to_frozen_metrics(self):
        raw = requirements()
        raw["spacing_m"] = None
        raw["max_excess_loss_db"] = None
        candidate = plan_system(raw)["candidates"][0]
        self.assertEqual(candidate["structural_status"], "VALID")
        self.assertIsNone(candidate["budget"]["proposed_excess_loss_db_by_path_stage"])
        check = next(c for c in candidate["checks"] if c["id"] == "principal_axis_grating_bound")
        self.assertEqual(check["spacing_origin"], "half_wavelength_proposal")

    def test_budget_reserves_acceptance_and_excludes_ideal_split_loss(self):
        raw = requirements()
        candidate = plan_system(raw)["candidates"][0]
        budget = candidate["budget"]
        self.assertAlmostEqual(sum(budget["proposed_excess_loss_db_by_path_stage"].values()), 4.0)
        self.assertAlmostEqual(budget["ideal_output_share"], .25)
        self.assertEqual(budget["acceptance_calls_reserved"]["HFSS"], 1)
        raw["budget_hfss"] = 0
        self.assertEqual(plan_system(raw)["candidates"][0]["status"], "BUDGET_EXCEEDED")

    def test_unsupported_shape_and_bounded_search(self):
        report = plan_system(requirements(3, 3))
        self.assertTrue(all(c["status"] == "UNSUPPORTED" for c in report["candidates"]))
        for limit in [PlanLimits(max_depth=2), PlanLimits(max_modules=8), PlanLimits(max_elements=2), PlanLimits(max_tasks=2)]:
            with self.subTest(limit=limit):
                report = plan_system(requirements(), limits=limit)
                self.assertTrue(all(c["status"] == "LIMIT_EXCEEDED" for c in report["candidates"]))
        report = plan_system(requirements(), limits=PlanLimits(max_candidates=1))
        self.assertTrue(report["truncated"])
        self.assertEqual(len(report["candidates"]), 1)

    def test_same_layer_needs_routes_but_no_automatic_vias(self):
        raw = requirements()
        raw["radiator_layer"] = "L1"
        candidates = plan_system(raw)["candidates"]
        self.assertEqual(len(candidates), 2)
        for candidate in candidates:
            self.assertEqual(candidate["count_proxies"]["interfaces"], 0)
            self.assertEqual(candidate["interface_decision"]["candidate_types"], ["routed_line"])

    def test_all_requirement_fields_trace_to_real_objects_and_tasks(self):
        candidate = plan_system(requirements())["candidates"][0]
        trace = candidate["budget"]["requirement_trace"]
        self.assertEqual({t["requirement"] for t in trace}, set(requirements()) - {"schema", "system_id"})
        modules = {m["instance_id"] for m in candidate["system_spec"]["modules"]}
        tasks = {t["task_id"] for t in candidate["tasks"]}
        for entry in trace:
            self.assertTrue(set(entry["targets"]) <= modules)
            self.assertTrue(set(entry["verification_tasks"]) <= tasks)

    def test_existing_wilkinson_capability_does_not_cover_generic_templates(self):
        cap = PlanningCapability("legacy_wilkinson", "divider_design", "ADS", (3.325e9, 3.675e9),
                "example-stackup-not-cad-r1", "fixed_3p5_wilkinson", None, "isolated", "historical-evidence", "legacy_fixed_entry")
        candidate = plan_system(requirements(), capabilities=(cap,))["candidates"][0]
        self.assertTrue(all(c["status"] == "UNSUPPORTED" for c in candidate["capability_coverage"]))


class TestTaskPlanning(unittest.TestCase):
    def setUp(self):
        self.spec, _ = decompose(ArrayRequirements.from_dict(requirements()), "element_control", PlanLimits())
        self.tasks = compile_tasks(self.spec, PlanLimits())

    def test_readiness_and_frozen_acceptance(self):
        self.assertEqual(ready_tasks(self.tasks, set()), ("layout",))
        ready = ready_tasks(self.tasks, {"layout"})
        self.assertTrue(ready)
        self.assertNotIn("integrate", ready)
        by_id = {t.task_id: t for t in self.tasks}
        self.assertEqual(by_id["acceptance"].depends_on, ("freeze",))
        self.assertEqual(by_id["freeze"].depends_on, ("system_em",))
        for task in self.tasks:
            if task.kind == "joint_em":
                self.assertTrue(all(k.startswith("design_") for k in task.depends_on))
        with self.assertRaises(ContractError):
            ready_tasks(self.tasks, {"acceptance"})

    def test_cycles_duplicates_missing_deps_and_illegal_states(self):
        task = DesignTask("a", "test", "NONE", (), ("b",), "test", 0, "test")
        other = replace(task, task_id="b", depends_on=("a",))
        for tasks in [(task,), (task, other), (task, task)]:
            with self.subTest(tasks=tasks), self.assertRaises(ContractError):
                topological_batches(tasks)
        with self.assertRaises(ContractError):
            ready_tasks(self.tasks, {"layout"}, {"layout"})

    def test_local_replanning_uses_existing_invalidation_and_preserves_unrelated_work(self):
        modules = tuple(replace(m, design_revision="repair-r2") if m.instance_id == "transition_000" else m for m in self.spec.modules)
        newer = replace(self.spec, modules=modules)
        dirty = DependencyIndex(self.spec).invalidated_by(DependencyIndex(newer))
        completed = {t.task_id for t in self.tasks}
        report = replan_tasks(self.tasks, dirty, completed)
        self.assertIn("design_transition_000", report["invalidated_tasks"])
        self.assertIn("acceptance", report["invalidated_tasks"])
        self.assertIn("design_phase_000", report["preserved_completed"])
        self.assertIn("layout", report["preserved_completed"])
        self.assertNotIn("integrate", report["ready_tasks"])
        self.assertFalse(report["solver_started"])

    def test_interface_decision_four_states(self):
        for args, expected in [((True, True, True, False), "DIRECT"),
                               ((False, True, False, False), "TRANSITION_REQUIRED"),
                               ((True, True, False, True), "JOINT_EM_REQUIRED"),
                               ((True, False, True, False), "INVALID")]:
            result = classify_interface(**dict(zip(("same_layer", "compatible_ports", "coincident_boundary", "strong_coupling"), args)))
            self.assertEqual(result["status"], expected)


class TestPlannerCLI(unittest.TestCase):
    def test_cli_structured_and_brief_inputs_and_no_overwrite(self):
        from tools.agent.system_planner import main
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "requirements.json"
            output = folder / "plan.json"
            source.write_text(json.dumps(requirements()), encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--requirements", str(source), "--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["solver_started"])
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--requirements", str(source), "--output", str(output)]), 2)
            brief = folder / "brief.txt"
            brief.write_text("4×4相控阵，3.4–3.6 GHz，±30°扫描，2-bit移相器", encoding="utf-8")
            output2 = folder / "brief_plan.json"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--brief", str(brief), "--output", str(output2)]), 2)
            self.assertTrue(output2.exists())


class TestConstrainedModelPolicy(unittest.TestCase):
    def test_model_preference_is_bound_to_requirements_and_eligible_candidates(self):
        from tools.agent.architecture_policy import plan_with_model
        from tools.agent.llm import LLMResponse

        class Client:
            calls = 0
            def complete(self, *, system_prompt, user_prompt):
                self.calls += 1
                data = json.loads(user_prompt)
                proposal = {"requirements_hash": data["requirements_hash"],
                            "preferred_candidate_id": data["eligible_candidates"][-1]["architecture_id"],
                            "rationale": "fewer control channels, but beam verification remains required"}
                return LLMResponse(json.dumps(proposal), "test", "fake", {"total_tokens": 10})

        client = Client()
        report = plan_with_model(requirements(), client)
        self.assertEqual(client.calls, 1)
        self.assertEqual(report["llm_evidence"]["status"], "PREFERENCE_VALIDATED")
        self.assertFalse(report["physics_verified"])
        self.assertFalse(report["solver_started"])
        self.assertEqual(report["status"], "NEEDS_EVIDENCE")

    def test_invalid_proposal_preserves_raw_response_and_does_not_repair_or_execute(self):
        from tools.agent.architecture_policy import plan_with_model
        from tools.agent.llm import LLMResponse

        class Client:
            def complete(self, **kwargs):
                return LLMResponse('{"requirements_hash":"wrong","preferred_candidate_id":"invented","rationale":"PASS"}', "test", "fake")

        report = plan_with_model(requirements(), Client())
        self.assertEqual(report["llm_calls"], 1)
        self.assertEqual(report["status"], "MODEL_PROPOSAL_FAILED")
        self.assertIn("response_text", report["llm_evidence"])
        self.assertNotIn("preferred_candidate_id", report)

    def test_model_not_called_without_structural_candidates(self):
        from tools.agent.architecture_policy import plan_with_model
        class Client:
            def complete(self, **kwargs):
                raise AssertionError("unexpected model call")
        raw = requirements()
        raw["stackup_revision"] = None
        report = plan_with_model(raw, Client())
        self.assertEqual(report["llm_calls"], 0)


if __name__ == "__main__":
    unittest.main()
