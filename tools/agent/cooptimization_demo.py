"""Synthetic allocation/integration/negotiation example. No ADS/HFSS or API.

python -m tools.agent.cooptimization_demo --output new_report.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import cmath
import json
import math
from pathlib import Path

from emdesignarena.contracts import SCHEMA, ContractError, ModuleSpec, PortSpec, ConnectionSpec, SystemSpec, canonical_hash
from emdesignarena.contracts.requirement_budget import (
    OperatingCondition, MetricRequirement, RequirementBudgetSpec,
    LocalAllocation, AllocationRevision,
)
from emdesignarena.coordination.propagation import trace_signal_paths, check_allocation
from emdesignarena.coordination.negotiation import LocalObservation, negotiate_transfer
from emdesignarena.coordination.system_metrics import evaluate_external_network
from emdesignarena.coordination.evaluation import evaluate_system_constraints
from emdesignarena.network_compose import NetworkModel, NetworkSample, compose_network


def synthetic_chain():
    names = ("feed", "phase", "transition", "routing")
    modules = []
    for index, name in enumerate(names):
        ports = tuple(PortSpec(p, "quasi_TEM", "normal", "power", 50.,
            f"boundary_{index if p == 'in' else index + 1}", (3.4e9, 3.6e9), "input" if p == "in" else "output") for p in ("in", "out"))
        modules.append(ModuleSpec(name, "demo_chain", "synthetic_two_port", "r1", "synthetic-r1",
                                  "no_real_geometry", "component", ports, (name + "_declared_region",), ()))
    spec = SystemSpec(SCHEMA, "demo_chain", "synthetic_frozen_task_r1", "synthetic_stack_r1", "synthetic_builder_r1",
        (3.4e9, 3.6e9), tuple(modules), (),
        tuple(ConnectionSpec(f"join_{i}", names[i] + ".out", names[i + 1] + ".in") for i in range(3)), (),
        ("feed.in", "routing.out"), ())
    conditions = tuple(OperatingCondition(f"f{fi}_s{state}", frequency, f"code_{state}", (0., 0.), "synthetic_nominal")
                       for fi, frequency in enumerate((3.4e9, 3.5e9, 3.6e9)) for state in range(4))
    paths = trace_signal_paths(spec, "feed.in", ("routing.out",), {name: (("in", "out"),) for name in names})
    requirement = MetricRequirement("LOSS", "excess_path_loss", "dB", "<=", 2., True, "matched_path_bound",
                                    ("feed.in", "routing.out"), "output power share=1; matched complete path excess loss")
    budget = RequirementBudgetSpec(spec.system_id, spec.task_revision, canonical_hash(spec.to_dict()),
        canonical_hash([asdict(p) for p in paths]), conditions, (requirement,), "synthetic_negotiation_policy_r1")
    values = dict(zip(names, (.6, .8, .15, .2)))
    actual = dict(zip(names, (.6, .62, .27, .2)))
    entries, observations, models = [], [], []
    for m in spec.modules:
        identity = canonical_hash(asdict(m))
        definition = "matched two-port excess loss; ideal through=0 dB; other port matched"
        for c in conditions:
            entries.append(LocalAllocation("LOSS", m.instance_id, identity, c.condition_id, values[m.instance_id], "dB", definition))
            observations.append(LocalObservation(budget.identity, "LOSS", m.instance_id, identity, c.condition_id,
                actual[m.instance_id], "dB", definition, "PASS", f"synthetic:{m.instance_id}:{c.condition_id}"))
        samples = []
        for c in conditions:
            phase = int(c.control_state.split("_")[-1]) * 90 if m.instance_id == "phase" else 0
            t = 10 ** (-actual[m.instance_id] / 20) * cmath.exp(1j * math.radians(phase))
            samples.append(NetworkSample(c, ((0j, t), (t, 0j))))
        models.append(NetworkModel(m.instance_id, identity, m.ports, tuple(samples), "synthetic_settings_r1",
                                   "synthetic", f"synthetic-model:{m.instance_id}", None, None))
    revision = AllocationRevision(budget.identity, 1, None, tuple(entries),
        tuple(("LOSS", c.condition_id, .25) for c in conditions), "synthetic initial contract, not user-frozen hardware", ())
    return spec, budget, paths, revision, tuple(observations), tuple(models)


def run_demo():
    spec, budget, paths, allocation, observations, models = synthetic_chain()
    integration = compose_network(spec, models, budget.conditions)
    metrics = evaluate_external_network(integration, input_port="feed.in", output_ports=("routing.out",),
                                       target_shares=(1.,), target_phase_deg=(0.,))
    # Single-output common phase is immaterial; the phase-state command itself
    # is tested separately from this common-reference excitation diagnostic.
    negotiation = negotiate_transfer(budget, allocation, spec, paths, observations,
        requirement_id="LOSS", donor_module="phase", receiver_module="transition", amount=.12)
    if "revision" in negotiation:
        negotiation["revision"] = asdict(negotiation["revision"])
    return {"schema": "rfdesignbench.cooptimization_demo.v0.1", "evidence_kind": "synthetic",
            "scope": "aggregate two-port chain; not a 4x4 antenna simulation", "physics_verified": False,
            "solver_started": False, "system_spec": spec.to_dict(), "budget": asdict(budget),
            "paths": [asdict(p) for p in paths], "initial_allocation": asdict(allocation),
            "initial_check": check_allocation(budget, allocation, spec, paths),
            "integration": integration, "system_metrics": metrics,
            "system_constraint_check": evaluate_system_constraints(budget, integration, metrics),
            "negotiation": negotiation,
            "acceptance_status": "NOT_RUN"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or not args.output.parent.is_dir():
            raise ContractError("output must be a new file in an existing directory")
        result = run_demo()
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"output": str(args.output), "integration": result["integration"]["status"],
                          "negotiation": result["negotiation"]["status"], "evidence_kind": "synthetic",
                          "physics_verified": False}, ensure_ascii=False, indent=2))
        return 0
    except (ContractError, OSError) as exc:
        print(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
