"""Evaluate numeric frozen constraints while keeping evidence validity separate."""
import math
from dataclasses import asdict

from ..contracts import ContractError, canonical_hash


def evaluate_system_constraints(budget, integration, metrics):
    """Do not call sampled numeric agreement independent physical acceptance."""
    if (integration.get("system_hash") != budget.system_hash or integration.get("task_hash") != budget.task_hash
            or canonical_hash(integration.get("conditions")) != canonical_hash([asdict(c) for c in budget.conditions])):
        raise ContractError("integration identity/condition grid differs from frozen budget")
    by_condition = {c["condition_id"]: c for c in metrics.get("conditions", [])}
    expected_ids = {c.condition_id for c in budget.conditions}
    if len(by_condition) != len(metrics.get("conditions", [])) or set(by_condition) != expected_ids:
        return {"status": "UNKNOWN", "reason": "complete unique system metric condition coverage required", "physics_verified": False}
    checks = []
    for req in budget.requirements:
        for cid in sorted(expected_ids):
            sample = by_condition[cid]
            value = None
            if req.metric == "excess_path_loss":
                values = sample.get("excess_path_loss_db", {})
                # Exactly one input is excluded from path output values.
                outputs = [p for p in req.port_scope if p in values]
                if metrics.get("input_port") in req.port_scope and len(outputs) == len(req.port_scope) - 1 and outputs and all(values[p] is not None for p in outputs):
                    value = max(values[p] for p in outputs)
            elif req.metric in {"additional_phase_error", "relative_amplitude_error"}:
                key = "max_additional_phase_error_deg" if req.metric == "additional_phase_error" else "max_relative_amplitude_error_db"
                if set(req.port_scope) == {metrics.get("input_port"), *metrics.get("output_ports", [])}:
                    value = sample.get("excitation_errors", {}).get(key)
            elif req.metric == "return_loss":
                magnitude = sample.get("input_reflection_magnitude") if req.port_scope == (metrics.get("input_port"),) else None
                if magnitude is not None:
                    value = None if magnitude < 0 else float("inf") if magnitude == 0 else -20 * math.log10(magnitude)
            elif req.metric == "isolation" and len(req.port_scope) == 2:
                for isolation in sample.get("isolation", []):
                    if (isolation["to"], isolation["from"]) == req.port_scope:
                        value = float("inf") if isolation["zero_magnitude"] else isolation["isolation_db"]
            if value is None:
                status, margin = "UNKNOWN", None
            else:
                margin = req.limit - value if req.operator == "<=" else value - req.limit
                status = "NUMERIC_PASS" if margin >= -1e-12 else "NUMERIC_FAIL"
            checks.append({"requirement_id": req.requirement_id, "condition_id": cid, "hard": req.hard,
                           "value": value if value is not None and math.isfinite(value) else None,
                           "unbounded_positive_db": value == float("inf"),
                           "signed_margin": margin if margin is not None and math.isfinite(margin) else None, "status": status})
    hard = [c["status"] for c in checks if c["hard"]]
    status = "NUMERIC_FAIL" if "NUMERIC_FAIL" in hard else "UNKNOWN" if "UNKNOWN" in hard or not hard else "SAMPLED_NUMERIC_PASS_REQUIRES_VALIDATION"
    return {"status": status, "checks": checks, "physics_verified": False,
            "validity_status": "UNKNOWN", "independent_acceptance_status": "NOT_RUN",
            "model_scope": integration.get("status"), "reason": "sampled numeric checks do not certify missing coupling, convergence, CAD or independent acceptance"}
