"""PC-HAP v0.3.2 deterministic baseline and auditable candidate pipeline.

No LLM is called. This deliberately establishes the rule baseline before
studying a model's ability to select or propose architectures.
"""
from __future__ import annotations

from dataclasses import asdict

from ..contracts import ContractError, canonical_hash
from ..contracts.architecture_proposal import (
    PROPOSAL_SCHEMA, ArrayRequirements, PlanLimits, PlanningCapability,
)
from ..system_graph import validate_system
from .budget_allocator import allocate
from .decomposition_rules import decompose, RULE_REVISION
from .graph_compiler import compile_tasks
from .interface_planner import classify_interface
from .physical_precheck import precheck
from .task_scheduler import task_dicts, topological_batches


def capability_coverage(req, spec, tasks, capabilities):
    modules = {m.instance_id: m for m in spec.modules}
    results = []
    for task in tasks:
        template = "system_contract"
        if len(task.target_keys) == 1 and task.target_keys[0].startswith("module:"):
            template = modules[task.target_keys[0].split(":", 1)[1]].template_id
        matches = []
        for cap in capabilities:
            if (cap.task_kind == task.kind and cap.backend == task.backend
                    and cap.frequency_hz[0] <= req.frequency_hz[0]
                    and cap.frequency_hz[1] >= req.frequency_hz[1]
                    and cap.stackup_revision == req.stackup_revision
                    and cap.template_id == template and cap.evidence_scope == task.evidence_scope
                    and (task.kind != "phase_design" or cap.phase_bits == req.phase_bits)):
                matches.append(cap.capability_id)
        results.append({"task_id": task.task_id, "required_template": template,
                        "status": "DECLARED_SUPPORT_NOT_VERIFIED" if matches else "UNSUPPORTED",
                        "capability_ids": sorted(matches)})
    return results


def plan_system(requirements: ArrayRequirements | dict, *, limits: PlanLimits | None = None,
                capabilities: tuple[PlanningCapability, ...] = ()) -> dict:
    req = ArrayRequirements.from_dict(requirements) if isinstance(requirements, dict) else requirements
    if type(req) is not ArrayRequirements:
        raise ContractError("ArrayRequirements or structured JSON required")
    limits = limits or PlanLimits()
    if type(limits) is not PlanLimits:
        raise ContractError("PlanLimits required")
    if not isinstance(capabilities, tuple) or any(type(c) is not PlanningCapability for c in capabilities):
        raise ContractError("immutable tuple of PlanningCapability required")
    if len({c.capability_id for c in capabilities}) != len(capabilities):
        raise ContractError("duplicate capability IDs")
    crossed = req.feed_layer is None or req.radiator_layer is None or req.feed_layer != req.radiator_layer
    choices = [(arch, trans) for arch in ("element_control", "subarray_control")
               for trans in (("via_transition", "aperture_coupling") if crossed else ("direct_same_layer",))]
    candidates = []
    for architecture, transition in choices[:limits.max_candidates]:
        candidate = {"architecture_id": architecture + "__" + transition,
                     "architecture": architecture, "transition_choice": transition,
                     "status": "PROPOSED", "physics_verified": False,
                     "structural_status": "NOT_COMPILED", "execution_status": "PLAN_ONLY",
                     "unresolved_requirements": list(req.unresolved()), "reasons": [],
                     "checks": precheck(req, architecture), "system_spec": None, "tasks": []}
        candidates.append(candidate)
        if any(check["status"] == "FAIL" for check in candidate["checks"]):
            candidate["status"] = "REJECTED"
            candidate["reasons"] = [c["id"] + ": " + c["reason"] for c in candidate["checks"] if c["status"] == "FAIL"]
            continue
        try:
            spec, rule_trace = decompose(req, architecture, limits,
                "via_transition" if transition == "direct_same_layer" else transition)
            validation = validate_system(spec)
            if validation.status != "VALID":
                raise ContractError("STRUCTURAL_INVALID: " + str(validation.to_dict()))
            tasks = compile_tasks(spec, limits)
            budget = allocate(req, spec, tasks)
            coverage = capability_coverage(req, spec, tasks, capabilities)
            candidate.update({"system_spec": spec.to_dict(), "system_hash": canonical_hash(spec.to_dict()),
                              "structural_status": "VALID", "structural_report": validation.to_dict(),
                              "rule_trace": rule_trace, "tasks": task_dicts(tasks),
                              "topological_batches": topological_batches(tasks), "budget": budget,
                              "capability_coverage": coverage,
                              "interface_decision": classify_interface(same_layer=not crossed,
                                  compatible_ports=True, coincident_boundary=False, strong_coupling=False),
                              "coupling_status": "NEEDS_JOINT_EM",
                              "count_proxies": {"splitters": sum(m.template_id == "equal_divider_contract" for m in spec.modules),
                                                "phase_channels": sum(m.template_id == "phase_shifter_contract" for m in spec.modules),
                                                "interfaces": len(spec.interfaces), "modules": len(spec.modules), "tasks": len(tasks)},
                              "estimates": {"excess_loss_db": None, "hardware_cost": None, "solver_time_seconds": None},
                              "assumptions": ["topology-only rule templates; no native CAD or S-parameter data",
                                              "planned reference planes and proposed array positions require backend verification",
                                              "a radiator feed is internal to the full assembly; it is not a public matched termination",
                                              "phase-state response, layout DFM and finite-array beams unverified"]})
            candidate["execution_feasibility"] = "UNSUPPORTED" if any(c["status"] == "UNSUPPORTED" for c in coverage) else "DECLARED_SUPPORT_NOT_VERIFIED"
            candidate["status"] = "BUDGET_EXCEEDED" if budget["status"] == "BUDGET_EXCEEDED" else "NEEDS_EVIDENCE"
            candidate["reasons"] = ["missing adapter evidence or downstream physical validation"]
            if req.unresolved():
                candidate["reasons"].append("unresolved requirements prevent frozen acceptance")
        except ContractError as exc:
            prefix = str(exc).split(":", 1)[0]
            candidate["status"] = prefix if prefix in {"UNSUPPORTED", "UNRESOLVED_REQUIREMENT", "LIMIT_EXCEEDED"} else "STRUCTURAL_INVALID"
            candidate["reasons"] = [str(exc)]
    return {"schema": PROPOSAL_SCHEMA, "planner_version": "PC-HAP-v0.3.2-rule-baseline",
            "requirements": req.to_dict(), "requirements_hash": canonical_hash(req.to_dict()),
            "limits": asdict(limits), "rule_revision": RULE_REVISION,
            "status": "NEEDS_EVIDENCE" if any(c["system_spec"] for c in candidates) else "NO_COMPILED_CANDIDATE",
            "unresolved_requirements": list(req.unresolved()), "physics_verified": False,
            "solver_started": False, "llm_calls": 0,
            "ranking_policy": "stable template order; report count proxies only, no unsupported physical ranking",
            "candidate_space_size": len(choices), "truncated": len(choices) > limits.max_candidates,
            "candidates": candidates}
