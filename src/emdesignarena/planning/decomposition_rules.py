"""Bounded binary-feed rule expansion into fully enumerated conceptual ports.

Rule templates are type/topology contracts, not available solver geometries.
Every dimension besides proposed array placement remains undesigned.
"""
from __future__ import annotations

from ..contracts import SCHEMA, ContractError, SystemSpec, canonical_hash
from ..contracts.architecture_proposal import ArrayRequirements, PlanLimits
from .physical_precheck import C0

RULE_REVISION = "pc-hap-binary-rules-v1"


def decompose(req: ArrayRequirements, architecture: str, limits: PlanLimits,
              transition_kind: str = "via_transition") -> tuple[SystemSpec, list[dict]]:
    required = ("rows", "cols", "frequency_hz", "phase_bits", "layers", "feed_layer",
                "radiator_layer", "stackup_revision", "reference_impedance_ohm")
    missing = [name for name in required if getattr(req, name) is None]
    if missing:
        raise ContractError("UNRESOLVED_REQUIREMENT: " + ", ".join(missing))
    n = req.rows * req.cols
    if n < 2 or n & (n - 1):
        raise ContractError("UNSUPPORTED: equal binary splitter rules require a power-of-two element count >= 2")
    if n > limits.max_elements:
        raise ContractError("LIMIT_EXCEEDED: max_elements")
    if architecture not in {"element_control", "subarray_control"}:
        raise ContractError("UNSUPPORTED: architecture not present in rule library")
    if transition_kind not in {"via_transition", "aperture_coupling"}:
        raise ContractError("UNSUPPORTED: transition not present in rule library")
    modules = []
    connections = []
    interfaces = []
    regions = []
    trace = []
    by_id = {}
    depths = {req.system_id: 0}
    raw_hash = canonical_hash(req.to_dict())

    def add(name, kind, template, parent, port_names=(), parameters=()):
        if len(modules) >= limits.max_modules:
            raise ContractError("LIMIT_EXCEEDED: max_modules")
        depth = depths[parent] + 1
        if depth > limits.max_depth:
            raise ContractError("LIMIT_EXCEEDED: max_depth")
        depths[name] = depth
        module = {"instance_id": name, "parent_id": parent, "kind": kind,
                  "template_id": template, "template_revision": RULE_REVISION,
                  "design_revision": "unparameterized-concept-v1", "context_revision": raw_hash,
                  "ports": [{"port_id": p, "mode": "quasi_TEM", "polarity": "normal",
                             "wave_definition": "power", "impedance_ohm": req.reference_impedance_ohm,
                             "reference_plane": f"planned:{name}.{p}", "frequency_hz": list(req.frequency_hz),
                             "role": "input" if p == "in" else "output"} for p in port_names],
                  "geometry_regions": [] if kind == "assembly" else [f"planned_region_{name}"],
                  "parameters": list(parameters)}
        modules.append(module)
        by_id[name] = module
        return name

    for name in ("feed", "phase_bank", "radiators", "interfaces", "routing"):
        if name == req.system_id:
            raise ContractError("system_id collides with reserved assembly name")
        add(name, "assembly", "assembly_contract", req.system_id)

    def port(endpoint):
        owner, p = endpoint.split(".")
        return next(v for v in by_id[owner]["ports"] if v["port_id"] == p)

    def direct(a, b):
        cid = f"join_{len(connections):04d}"
        plane = f"planned_shared_boundary:{cid}"
        port(a)["reference_plane"] = plane
        port(b)["reference_plane"] = plane
        connections.append({"connection_id": cid, "port_a": a, "port_b": b})

    def wire(a, b):
        name = f"route_{sum(m['template_id'] == 'routed_line_contract' for m in modules):03d}"
        add(name, "component", "routed_line_contract", "routing", ("in", "out"))
        direct(a, name + ".in")
        direct(name + ".out", b)

    def binary(count, prefix, parent, depth=0):
        if depth >= limits.max_depth:
            raise ContractError("LIMIT_EXCEEDED: recursion")
        container = add(prefix, "assembly", "binary_feed_contract", parent)
        splitter = add(prefix + "_split", "component", "equal_divider_contract", container, ("in", "out1", "out2"))
        trace.append({"rule": "CorporateFeed", "instance": container, "outputs": count,
                      "children": [splitter], "rule_revision": RULE_REVISION})
        if count == 2:
            return splitter + ".in", [splitter + ".out1", splitter + ".out2"]
        left_in, left_out = binary(count // 2, prefix + "a", container, depth + 1)
        right_in, right_out = binary(count // 2, prefix + "b", container, depth + 1)
        wire(splitter + ".out1", left_in)
        wire(splitter + ".out2", right_in)
        return splitter + ".in", left_out + right_out

    # Contiguous rectangular groups, explicit row-major element membership.
    if architecture == "element_control":
        groups = [[i] for i in range(n)]
    else:
        gr, gc = min(req.rows, 2), min(req.cols, 2)
        if gr * gc == n:
            gr, gc = (1, gc) if req.rows > 1 else (gr, 1)
        groups = [[r * req.cols + c for r in range(r0, r0 + gr) for c in range(c0, c0 + gc)]
                  for r0 in range(0, req.rows, gr) for c0 in range(0, req.cols, gc)]
        if any(len(g) < 2 for g in groups):
            raise ContractError("UNSUPPORTED: no nontrivial subarray partition for this shape")
    input_port, feed_outputs = binary(len(groups), "main_feed", "feed") if len(groups) > 1 else (None, [])
    sources = {}
    for g, elements in enumerate(groups):
        phase = add(f"phase_{g:03d}", "component", "phase_shifter_contract", "phase_bank", ("in", "out"),
                    [{"name": "control_bits", "value": req.phase_bits, "unit": "1"}])
        if input_port is None:
            input_port = phase + ".in"
        else:
            wire(feed_outputs[g], phase + ".in")
        if len(elements) == 1:
            sources[elements[0]] = phase + ".out"
        else:
            sub_in, sub_out = binary(len(elements), f"group_{g:03d}", "feed")
            wire(phase + ".out", sub_in)
            sources.update(zip(elements, sub_out))
    dx, dy = req.spacing_m or (C0 / req.frequency_hz[1] / 2,) * 2
    for index in range(n):
        row, col = divmod(index, req.cols)
        radiator = add(f"element_{index:03d}", "component", "radiator_contract", "radiators", ("in",),
                       [{"name": "proposed_x", "value": col * dx, "unit": "m"},
                        {"name": "proposed_y", "value": row * dy, "unit": "m"}])
        if req.feed_layer != req.radiator_layer:
            via = add(f"transition_{index:03d}", "interface", transition_kind + "_contract", "interfaces", ("in", "out"))
            interfaces.append({"module_id": via, "interface_kind": transition_kind,
                               "geometry_owner": via, "model_scope": "neighbor_aware"})
            wire(sources[index], via + ".in")
            direct(via + ".out", radiator + ".in")
            regions.append({"region_id": f"transition_neighborhood_{index:03d}",
                            "members": [via, radiator], "revision": "planned-context-v1"})
        else:
            wire(sources[index], radiator + ".in")
    regions.append({"region_id": "finite_array", "members": [f"element_{i:03d}" for i in range(n)], "revision": "planned-finite-array-v1"})
    trace.append({"rule": "PhaseGrouping", "architecture": architecture, "element_groups": groups,
                  "assumption": "contiguous grouping is a topology proposal, not a verified beam design"})
    raw = {"schema": SCHEMA, "system_id": req.system_id,
           "task_revision": raw_hash, "stackup_revision": req.stackup_revision,
           "builder_revision": RULE_REVISION, "frequency_hz": list(req.frequency_hz),
           "modules": modules, "interfaces": interfaces, "connections": connections,
           "coupling_regions": regions, "external_ports": [input_port], "terminated_ports": []}
    return SystemSpec.from_dict(raw), trace
