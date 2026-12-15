"""Numerical identities and coordination gates; not solver/agent capability."""
from copy import deepcopy
from dataclasses import asdict, replace
import cmath
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from emdesignarena.contracts import SCHEMA, ContractError, canonical_hash, PortSpec, ModuleSpec, SystemSpec, ConnectionSpec
from emdesignarena.contracts.requirement_budget import MetricRequirement, LocalAllocation
from emdesignarena.coordination.allocation import allocate_path_bounds
from emdesignarena.coordination.propagation import check_allocation, trace_signal_paths
from emdesignarena.coordination.negotiation import negotiate_transfer, pareto_front, finite_difference, coordination_action
from emdesignarena.coordination.system_metrics import relative_excitation_errors, evaluate_external_network, synthesize_embedded_fields, evaluate_internal_excitation
from emdesignarena.coordination.evaluation import evaluate_system_constraints
from emdesignarena.coordination.geometry import GeometryEnvelope, check_envelopes
from emdesignarena.coordination.planning_bridge import architecture_feed_paths
from emdesignarena.network_compose import NetworkModel, NetworkSample, compose_network
from tools.agent.cooptimization_demo import synthetic_chain, run_demo


def unpack(matrix):
    return [[complex(*z) for z in row] for row in matrix]


def make_network(counts, connections, external):
    port_maps = {name: {f"p{i}": f"external_{name}_{i}" for i in range(count)} for name, count in counts.items()}
    for index, (a, b) in enumerate(connections):
        for endpoint in (a, b):
            module, port = endpoint.split(".")
            port_maps[module][port] = f"join_{index}"
    modules = tuple(ModuleSpec(name, "test_network", "synthetic", "r1", "r1", "synthetic", "component",
        tuple(PortSpec(p, "TEM", "normal", "power", 50., plane, (3.4e9, 3.6e9), "bidirectional") for p, plane in ports.items()),
        (name + "_region",), ()) for name, ports in port_maps.items())
    return SystemSpec(SCHEMA, "test_network", "task-r1", "stack-r1", "builder-r1", (3.4e9, 3.6e9), modules, (),
        tuple(ConnectionSpec(f"c{i}", *pair) for i, pair in enumerate(connections)), (), tuple(external), ())


def synthetic_models(spec, condition, blocks):
    return tuple(NetworkModel(m.instance_id, canonical_hash(asdict(m)), m.ports,
        (NetworkSample(condition, blocks[m.instance_id]),), "synthetic", "synthetic", "analytic-fixture", None, None) for m in spec.modules)


class TestRequirementAllocation(unittest.TestCase):
    def setUp(self):
        self.spec, self.budget, self.paths, self.allocation, self.obs, self.models = synthetic_chain()

    def test_complete_path_and_conditions_not_average_module_list(self):
        self.assertEqual(self.paths[0].modules, ("feed", "phase", "transition", "routing"))
        report = check_allocation(self.budget, self.allocation, self.spec, self.paths)
        self.assertEqual(report["status"], "PLANNING_FEASIBLE")
        self.assertEqual(len(report["path_checks"]), 12)
        self.assertFalse(report["physics_verified"])

    def test_missing_duplicate_stale_and_path_identity(self):
        invalids = [replace(self.allocation, allocations=self.allocation.allocations[:-1]),
                    replace(self.allocation, allocations=self.allocation.allocations + self.allocation.allocations[:1]),
                    replace(self.allocation, budget_hash="other")]
        for allocation in invalids:
            with self.subTest(allocation=allocation.identity):
                self.assertEqual(check_allocation(self.budget, allocation, self.spec, self.paths)["status"], "INVALID")
        self.assertEqual(check_allocation(self.budget, self.allocation, self.spec, ())["status"], "INVALID")
        stale = replace(self.allocation, allocations=(replace(self.allocation.allocations[0], module_hash="stale"),) + self.allocation.allocations[1:])
        self.assertEqual(check_allocation(self.budget, stale, self.spec, self.paths)["status"], "INVALID")

    def test_dB_metrics_separate_from_parameter_units_and_no_isolation_sum(self):
        isolation = MetricRequirement("ISO", "isolation", "dB", ">=", 20., True, "system_only", ("feed.in", "routing.out"), "all other external ports matched")
        budget = replace(self.budget, requirements=self.budget.requirements + (isolation,))
        allocation = replace(self.allocation, budget_hash=budget.identity)
        report = check_allocation(budget, allocation, self.spec, self.paths)
        self.assertEqual(report["system_verification_tasks"][0]["metric"], "isolation")
        bad = replace(allocation, allocations=allocation.allocations + (replace(allocation.allocations[0], requirement_id="ISO"),))
        self.assertEqual(check_allocation(budget, bad, self.spec, self.paths)["status"], "INVALID")
        with self.assertRaises(ContractError):
            replace(isolation, aggregation="matched_path_bound")

    def test_weighted_actual_path_allocation(self):
        weights = {"LOSS": {"feed": 6., "phase": 8., "transition": 1.5, "routing": 2.}}
        reserves = {("LOSS", c.condition_id): .25 for c in self.budget.conditions}
        definitions = {("LOSS", m): "explicit local matched excess loss" for m in weights["LOSS"]}
        revision = allocate_path_bounds(self.budget, self.spec, self.paths, weights=weights, reserves=reserves, local_definitions=definitions)
        self.assertEqual(check_allocation(self.budget, revision, self.spec, self.paths)["status"], "PLANNING_FEASIBLE")
        first = {a.module_id: a.max_value for a in revision.allocations if a.condition_id == self.budget.conditions[0].condition_id}
        self.assertAlmostEqual(first["transition"], .15)
        self.assertAlmostEqual(first["phase"], .8)

    def test_budget_transfer_example_keeps_system_and_reserve_frozen(self):
        outcome = negotiate_transfer(self.budget, self.allocation, self.spec, self.paths, self.obs,
            requirement_id="LOSS", donor_module="phase", receiver_module="transition", amount=.12)
        self.assertEqual(outcome["status"], "PROPOSED_REQUIRES_SYSTEM_VERIFICATION")
        revision = outcome["revision"]
        self.assertEqual(revision.parent_hash, self.allocation.identity)
        self.assertEqual(revision.reserves, self.allocation.reserves)
        self.assertEqual(revision.budget_hash, self.budget.identity)
        first = {a.module_id: a.max_value for a in revision.allocations if a.condition_id == self.budget.conditions[0].condition_id}
        self.assertAlmostEqual(first["phase"], .68)
        self.assertAlmostEqual(first["transition"], .27)

    def test_negotiation_needs_all_conditions_and_actual_margin(self):
        kwargs = dict(requirement_id="LOSS", donor_module="phase", receiver_module="transition", amount=.12)
        self.assertEqual(negotiate_transfer(self.budget, self.allocation, self.spec, self.paths, self.obs[:-1], **kwargs)["status"], "PROPOSED_REQUIRES_SYSTEM_VERIFICATION")  # removed routing evidence is irrelevant
        missing = tuple(o for o in self.obs if not (o.module_id == "phase" and o.condition_id == self.budget.conditions[-1].condition_id))
        self.assertEqual(negotiate_transfer(self.budget, self.allocation, self.spec, self.paths, missing, **kwargs)["status"], "NEEDS_EVIDENCE")
        changed = tuple(replace(o, value=.75) if o.module_id == "phase" else o for o in self.obs)
        self.assertEqual(negotiate_transfer(self.budget, self.allocation, self.spec, self.paths, changed, **kwargs)["status"], "REJECTED")
        stale = tuple(replace(o, validity="UNKNOWN") if o.module_id == "transition" else o for o in self.obs)
        self.assertEqual(negotiate_transfer(self.budget, self.allocation, self.spec, self.paths, stale, **kwargs)["status"], "NEEDS_EVIDENCE")

    def test_path_trace_is_explicit_and_bounded(self):
        with self.assertRaises(ContractError):
            trace_signal_paths(self.spec, "feed.in", ("routing.out",), {})
        with self.assertRaises(ContractError):
            trace_signal_paths(self.spec, "feed.in", ("routing.out",), {m.instance_id: (("in", "out"),) for m in self.spec.modules}, max_hops=2)

    def test_transfer_cannot_spend_margin_from_another_branch(self):
        spec = make_network({"feed": 3, "phase": 2, "transition": 2, "routing": 2},
            [("feed.p1", "phase.p0"), ("feed.p2", "transition.p0"), ("transition.p1", "routing.p0")],
            ("feed.p0", "phase.p1", "routing.p1"))
        paths = trace_signal_paths(spec, "feed.p0", ("phase.p1", "routing.p1"),
            {"feed": (("p0", "p1"), ("p0", "p2")), "phase": (("p0", "p1"),),
             "transition": (("p0", "p1"),), "routing": (("p0", "p1"),)})
        req = replace(self.budget.requirements[0], port_scope=("feed.p0", "phase.p1", "routing.p1"))
        budget = replace(self.budget, system_id=spec.system_id, task_hash=spec.task_revision,
                         system_hash=canonical_hash(spec.to_dict()), paths_hash=canonical_hash([asdict(p) for p in paths]), requirements=(req,))
        identities = {m.instance_id: canonical_hash(asdict(m)) for m in spec.modules}
        entries = tuple(replace(a, module_hash=identities[a.module_id], max_value=1.0 if a.module_id == "routing" else a.max_value) for a in self.allocation.allocations)
        allocation = replace(self.allocation, budget_hash=budget.identity, allocations=entries)
        observations = tuple(replace(o, budget_hash=budget.identity, module_hash=identities[o.module_id]) for o in self.obs)
        result = negotiate_transfer(budget, allocation, spec, paths, observations, requirement_id="LOSS", donor_module="phase", receiver_module="transition", amount=.12)
        self.assertEqual(result["status"], "REJECTED")
        self.assertIn("another actual path", result["reason"])

    def test_planner_bridge_propagates_all_paths_without_charging_radiation_loss(self):
        from emdesignarena.planning import plan_system
        from emdesignarena.contracts import SystemSpec
        from test_system_planner import requirements
        proposal = plan_system(requirements(4, 4))["candidates"][0]
        spec = SystemSpec.from_dict(proposal["system_spec"])
        paths = architecture_feed_paths(spec)
        self.assertEqual(len(paths), 16)
        templates = {m.instance_id: m.template_id for m in spec.modules}
        for path in paths:
            self.assertEqual(sum(templates[m] == "equal_divider_contract" for m in path.modules), 4)
            self.assertEqual(sum(templates[m] == "phase_shifter_contract" for m in path.modules), 1)
            self.assertEqual(sum(templates[m] == "via_transition_contract" for m in path.modules), 1)
            self.assertNotIn(path.endpoints[-1].split(".")[0], path.modules)


class TestNumericalIntegration(unittest.TestCase):
    def setUp(self):
        self.spec, self.budget, self.paths, self.allocation, self.obs, self.models = synthetic_chain()

    def test_matched_complex_chain_and_internal_wave_equations(self):
        result = compose_network(self.spec, self.models, self.budget.conditions)
        self.assertEqual(result["status"], "NUMERICALLY_SOLVED")
        for index, sample in enumerate(result["samples"]):
            expected = math.prod(abs(m.samples[index].s[1][0]) for m in self.models)
            s = unpack(sample["s_ri"])
            self.assertAlmostEqual(abs(s[1][0]), expected, places=12)
            self.assertAlmostEqual(abs(s[0][0]), 0.)
            a, b = unpack(sample["incident_transfer_ri"]), unpack(sample["outgoing_transfer_ri"])
            for model in self.models:
                start = sample["port_order"].index(model.module_id + ".in")
                for row in range(2):
                    expected_b = sum(model.samples[index].s[row][col] * a[start + col][0] for col in range(2))
                    self.assertAlmostEqual(abs(b[start + row][0] - expected_b), 0., places=12)
        metrics = evaluate_external_network(result, input_port="feed.in", output_ports=("routing.out",), target_shares=(1.,), target_phase_deg=(0.,))
        self.assertAlmostEqual(metrics["conditions"][0]["excess_path_loss_db"]["routing.out"], 1.69)
        self.assertEqual(result["independent_acceptance_status"], "NOT_RUN")

    def test_mismatched_chain_includes_multiple_reflections(self):
        # Use two symmetric passive lossy networks; connect only their join.
        modules = self.spec.modules[:2]
        phase_ports = (replace(modules[1].ports[0], reference_plane=modules[0].ports[1].reference_plane), modules[1].ports[1])
        modules = (modules[0], replace(modules[1], ports=phase_ports))
        spec = replace(self.spec, modules=modules, connections=self.spec.connections[:1], external_ports=("feed.in", "phase.out"))
        condition = self.budget.conditions[:1]
        a = ((.2 + 0j, .5 + .1j), (.5 + .1j, .1 + 0j))
        b = ((.3 + 0j, .4 + 0j), (.4 + 0j, -.1 + 0j))
        models = tuple(NetworkModel(m.instance_id, canonical_hash(asdict(m)), m.ports, (NetworkSample(condition[0], block),), "test", "synthetic", "analytic-two-port", None, None) for m, block in zip(modules, (a, b)))
        result = compose_network(spec, models, condition)
        actual = unpack(result["samples"][0]["s_ri"])[1][0]
        expected = b[1][0] * a[1][0] / (1 - a[1][1] * b[0][0])
        self.assertAlmostEqual(abs(actual - expected), 0., places=12)
        self.assertGreater(abs(actual - b[1][0] * a[1][0]), .001)

    def test_stale_order_frequency_state_and_real_source_hash(self):
        for changed in [replace(self.models[0], module_hash="stale"),
                        replace(self.models[0], ports=tuple(reversed(self.models[0].ports))),
                        replace(self.models[0], samples=tuple(reversed(self.models[0].samples)))]:
            with self.subTest(changed=changed.module_hash), self.assertRaises(ContractError):
                compose_network(self.spec, (changed,) + self.models[1:], self.budget.conditions)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            path.write_text("synthetic test bytes pretending to be an imported source", encoding="utf-8")
            changed = replace(self.models[0], evidence_kind="circuit", source_path=str(path), source_sha256="wrong")
            with self.assertRaises(ContractError):
                compose_network(self.spec, (changed,) + self.models[1:], self.budget.conditions)

    def test_incomplete_active_and_nonfinite_models_rejected(self):
        with self.assertRaises(ContractError):
            compose_network(self.spec, self.models[:-1], self.budget.conditions)
        active = replace(self.models[0], samples=tuple(NetworkSample(c, ((0j, 2+0j), (2+0j, 0j))) for c in self.budget.conditions))
        with self.assertRaises(ContractError):
            compose_network(self.spec, (active,) + self.models[1:], self.budget.conditions)
        with self.assertRaises(ContractError):
            NetworkSample(self.budget.conditions[0], ((complex(math.nan),),))

    def test_declared_coupling_blocks_unqualified_integration(self):
        from emdesignarena.contracts import CouplingRegion
        spec = replace(self.spec, coupling_regions=(CouplingRegion("shared_ground", ("phase", "transition"), "r1"),))
        result = compose_network(spec, self.models, self.budget.conditions)
        self.assertEqual(result["status"], "NEEDS_JOINT_EM")
        self.assertFalse(result["samples"])
        approximate = compose_network(spec, self.models, self.budget.conditions, allow_approximate_coupling=True)
        self.assertEqual(approximate["status"], "NUMERICALLY_SOLVED_APPROXIMATION")
        self.assertFalse(approximate["physics_verified"])

    def test_singular_internal_resonance_is_not_pseudoinverted(self):
        condition = self.budget.conditions[:1]
        models = tuple(replace(m, samples=m.samples[:1]) for m in self.models)
        first = replace(models[0], samples=(NetworkSample(condition[0], ((0j, 0j), (0j, 1+0j))),))
        second = replace(models[1], samples=(NetworkSample(condition[0], ((1+0j, 0j), (0j, 0j))),))
        with self.assertRaisesRegex(ContractError, "ill-conditioned"):
            compose_network(self.spec, (first, second) + models[2:], condition)

    def test_coherent_parallel_paths_cannot_be_replaced_by_dB_addition(self):
        spec = make_network({"split": 3, "a": 2, "b": 2, "combine": 3},
            [("split.p1", "a.p0"), ("split.p2", "b.p0"), ("a.p1", "combine.p1"), ("b.p1", "combine.p2")],
            ("split.p0", "combine.p0"))
        t = 1 / math.sqrt(2)
        divider = ((0j, t, t), (t, 0j, 0j), (t, 0j, 0j))
        condition = self.budget.conditions[0]
        for phase, expected in [(1., 1.), (-1., 0.)]:
            blocks = {"split": divider, "combine": divider,
                      "a": ((0j, 1+0j), (1+0j, 0j)), "b": ((0j, phase), (phase, 0j))}
            result = compose_network(spec, synthetic_models(spec, condition, blocks), (condition,))
            self.assertAlmostEqual(abs(unpack(result["samples"][0]["s_ri"])[1][0]), expected, places=12)

    def test_multiport_isolation_uses_named_response_and_matched_ports(self):
        spec = make_network({"split": 3}, [], ("split.p0", "split.p1", "split.p2"))
        condition = self.budget.conditions[0]
        block = ((0j, .6, .6), (.6, 0j, .05), (.6, .05, 0j))
        result = compose_network(spec, synthetic_models(spec, condition, {"split": block}), (condition,))
        metrics = evaluate_external_network(result, input_port="split.p0", output_ports=("split.p1", "split.p2"),
            target_shares=(.5, .5), target_phase_deg=(0, 0), isolation_pairs=(("split.p1", "split.p2"),))
        self.assertAlmostEqual(metrics["conditions"][0]["isolation"][0]["isolation_db"], 26.020599913)

    def test_numeric_constraints_are_not_independent_acceptance(self):
        result = compose_network(self.spec, self.models, self.budget.conditions)
        metrics = evaluate_external_network(result, input_port="feed.in", output_ports=("routing.out",), target_shares=(1.,), target_phase_deg=(0.,))
        checks = evaluate_system_constraints(self.budget, result, metrics)
        self.assertEqual(checks["status"], "SAMPLED_NUMERIC_PASS_REQUIRES_VALIDATION")
        self.assertEqual(checks["validity_status"], "UNKNOWN")
        changed = deepcopy(result)
        changed["task_hash"] = "wrong"
        with self.assertRaises(ContractError):
            evaluate_system_constraints(self.budget, changed, metrics)

    def test_internal_incident_excitation_and_delivered_power_include_loading(self):
        spec = make_network({"feed": 2, "antenna": 1}, [("feed.p1", "antenna.p0")], ("feed.p0",))
        condition = self.budget.conditions[0]
        models = synthetic_models(spec, condition, {"feed": ((0j, 1+0j), (1+0j, 0j)), "antenna": ((.5+0j,),)})
        result = compose_network(spec, models, (condition,))
        metrics = evaluate_internal_excitation(result, source_port="feed.p0", element_ports=("antenna.p0",),
                                               target_excitation_by_condition={condition.condition_id: (1+0j,)})
        self.assertAlmostEqual(metrics["conditions"][0]["incident_power"][0], 1.)
        self.assertAlmostEqual(metrics["conditions"][0]["net_delivered_power"][0], .75)
        self.assertAlmostEqual(abs(unpack(result["samples"][0]["s_ri"])[0][0]), .5)


class TestSystemDiagnostics(unittest.TestCase):
    def test_circular_phase_and_common_amplitude_are_not_rms(self):
        actual = [0.5 * cmath.exp(1j * math.radians(p)) for p in (179, -179)]
        result = relative_excitation_errors(actual, [1., 1.])
        self.assertAlmostEqual(result["max_additional_phase_error_deg"], 1.)
        self.assertAlmostEqual(result["common_path_loss_db"], 6.020599913)
        self.assertAlmostEqual(result["max_relative_amplitude_error_db"], 0.)
        common = relative_excitation_errors([1j, 1j], [1., 1.])
        self.assertEqual(common["max_additional_phase_error_deg"], 0.)
        self.assertEqual(relative_excitation_errors([0, 1], [1, 1])["status"], "UNKNOWN")

    def test_embedded_fields_do_not_double_apply_position_phase(self):
        import numpy as np
        fields = np.array([[[1+0j, 2j]], [[1j, 1+0j]]])
        actual = synthesize_embedded_fields([1, 1j], fields, includes_position_phase=True)
        np.testing.assert_allclose(actual, fields[0] + 1j * fields[1])
        with self.assertRaises(ContractError):
            synthesize_embedded_fields([1, 1j], fields, includes_position_phase=False)

    def test_local_pareto_and_sensitivity(self):
        candidates = [{"candidate_id": name, "context_hash": "same-module-all-conditions", "evidence_ref": "synthetic", "metrics": dict(zip(("loss", "phase", "area"), row))}
                      for name, row in [("A", (.65, 6, 160)), ("B", (.8, 4, 190)), ("C", (1., 2, 250)), ("D", (1.1, 6, 260))]]
        self.assertEqual(pareto_front(candidates, ("loss", "phase", "area")), ("A", "B", "C"))
        kwargs = dict(delta=.1, parameter_kind="continuous", base_context="fixed", perturbed_context="fixed", base_evidence="base-synthetic", perturbed_evidence="perturbed-synthetic")
        result = finite_difference({"loss": .2}, {"loss": .25}, **kwargs)
        self.assertAlmostEqual(result["derivatives"]["loss"], .5)
        self.assertEqual(finite_difference({"loss": .2}, {"loss": .25}, **{**kwargs, "parameter_kind": "discrete"})["status"], "UNSUPPORTED")

    def test_geometry_is_layer_aware_and_does_not_use_total_area(self):
        a = GeometryEnvelope("a", "L1", 1, 1, 10, 10, 0, "occupied")
        b = GeometryEnvelope("b", "L1", 5, 5, 10, 10, 0, "occupied")
        self.assertEqual(check_envelopes((a, b), board_width_mm=200, board_height_mm=200)["status"], "FAIL")
        b = replace(b, layer="L3")
        self.assertEqual(check_envelopes((a, b), board_width_mm=200, board_height_mm=200)["status"], "WITHIN_DECLARED_ENVELOPES")

    def test_coordination_routes_unknown_data_before_repair(self):
        self.assertEqual(coordination_action(data_validity="UNKNOWN", system_violation=True), "ACQUIRE_EVIDENCE")
        self.assertEqual(coordination_action(data_validity="PASS", system_violation=True, remaining_attempts=1), "ARCHITECTURE_REPLANNING")
        self.assertEqual(coordination_action(data_validity="PASS", system_violation=False), "FREEZE_FOR_INDEPENDENT_ACCEPTANCE")

    def test_synthetic_demo_and_cli_do_not_claim_real_solver_success(self):
        from tools.agent.cooptimization_demo import main
        report = run_demo()
        self.assertFalse(report["physics_verified"])
        self.assertFalse(report["solver_started"])
        self.assertEqual(report["negotiation"]["status"], "PROPOSED_REQUIRES_SYSTEM_VERIFICATION")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.json"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--output", str(path)]), 0)
                self.assertEqual(main(["--output", str(path)]), 2)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["evidence_kind"], "synthetic")


if __name__ == "__main__":
    unittest.main()
