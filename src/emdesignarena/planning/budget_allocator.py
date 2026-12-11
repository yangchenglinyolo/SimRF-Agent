"""Conservative call reservations and illustrative matched-path constraints."""
import math


def allocate(req, spec, tasks):
    calls = {backend: sum(t.calls_reserved for t in tasks if t.backend == backend) for backend in ("ADS", "HFSS")}
    limits = {"ADS": req.budget_ads, "HFSS": req.budget_hfss}
    status = "UNRESOLVED_REQUIREMENT" if any(v is None for v in limits.values()) else "WITHIN_CALL_CAP"
    if any(limits[b] is not None and calls[b] > limits[b] for b in calls):
        status = "BUDGET_EXCEEDED"
    # We reserve one attempt/task, not a guessed runtime; retries and adaptation
    # require new budget. Search may not consume the acceptance reservation.
    groups = {}
    for m in spec.modules:
        groups.setdefault(m.template_id, []).append(m.instance_id)
    proportions = {"feed": .25, "phase": .30, "interface": .15, "routing": .15, "reserve": .15}
    allocation = None if req.max_excess_loss_db is None else {k: v * req.max_excess_loss_db for k, v in proportions.items()}
    n = req.rows * req.cols
    trace = []
    mapping = {
        "rows": (["radiators"], ["layout", "joint_finite_array", "acceptance"]),
        "cols": (["radiators"], ["layout", "joint_finite_array", "acceptance"]),
        "frequency_hz": ([m.instance_id for m in spec.modules if m.kind != "assembly"], ["integrate", "acceptance"]),
        "scan_max_deg": (["radiators", "phase_bank", "feed"], ["joint_finite_array", "system_em", "acceptance"]),
        "scan_axis": (["radiators", "phase_bank"], ["joint_finite_array", "acceptance"]),
        "phase_bits": (groups.get("phase_shifter_contract", []), ["system_em", "acceptance"]),
        "control_granularity": (["phase_bank"], ["layout", "acceptance"]),
        "layers": (["interfaces", "routing", "radiators"], ["layout", "system_em", "acceptance"]),
        "feed_layer": (["feed", "phase_bank", "routing"], ["layout", "system_em", "acceptance"]),
        "radiator_layer": (["radiators", "interfaces"], ["layout", "joint_finite_array", "acceptance"]),
        "stackup_revision": (["interfaces", "radiators", "feed"], ["layout", "system_em", "acceptance"]),
        "reference_impedance_ohm": (["feed", "radiators", "interfaces", "phase_bank"], ["integrate", "acceptance"]),
        "spacing_m": (["radiators"], ["layout", "joint_finite_array", "acceptance"]),
        "max_excess_loss_db": (["feed", "phase_bank", "interfaces", "routing"], ["integrate", "system_em", "acceptance"]),
        "return_loss_db": (["feed", "radiators", "interfaces"], ["integrate", "acceptance"]),
        "sidelobe_limit_db": (["radiators", "phase_bank", "feed"], ["joint_finite_array", "acceptance"]),
        "budget_ads": (["feed", "phase_bank", "routing"], ["integrate", "acceptance"]),
        "budget_hfss": (["radiators", "interfaces"], ["system_em", "acceptance"]),
    }
    for name, (targets, tests) in mapping.items():
        trace.append({"requirement": name, "value": getattr(req, name), "targets": targets,
                      "verification_tasks": tests, "status": "ALLOCATED_NOT_VERIFIED" if getattr(req, name) is not None else "UNRESOLVED_REQUIREMENT"})
    return {"status": status, "call_caps": limits, "calls_reserved": calls,
            "acceptance_calls_reserved": {"HFSS": 1}, "runtime_estimate_seconds": None,
            "semantics": "one-attempt reservations, not measured execution cost; retries require additional budget",
            "ideal_output_share": 1 / n, "ideal_split_db": -10 * math.log10(n),
            "proposed_excess_loss_db_by_path_stage": allocation,
            "loss_allocation_origin": "illustrative policy 25/30/15/15/15, not optimized or user-frozen",
            "loss_allocation_scope": "per complete path and scan/frequency state under matched approximation; actual complex-network loading must be verified",
            "requirement_trace": trace}
