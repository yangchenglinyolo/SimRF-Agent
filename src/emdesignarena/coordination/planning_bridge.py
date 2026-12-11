"""Read-only path extraction bridge to the v0.3.2 architecture planner."""
from ..contracts import ContractError
from ..contracts.architecture_proposal import ArrayRequirements
from .propagation import trace_signal_paths


def architecture_feed_paths(spec):
    """Only known planner topology contracts authorize forward signal flow."""
    flows = {}
    sinks = []
    two_ports = {"phase_shifter_contract", "routed_line_contract", "via_transition_contract", "aperture_coupling_contract"}
    for module in spec.modules:
        if module.kind == "assembly":
            continue
        if module.template_id == "equal_divider_contract":
            flows[module.instance_id] = (("in", "out1"), ("in", "out2"))
        elif module.template_id in two_ports:
            flows[module.instance_id] = (("in", "out"),)
        elif module.template_id == "radiator_contract":
            sinks.append(module.instance_id + ".in")
        else:
            raise ContractError("unknown template: explicit signal-flow contract needed")
    if len(spec.external_ports) != 1:
        raise ContractError("planner bridge requires one RF source port")
    return trace_signal_paths(spec, spec.external_ports[0], tuple(sinks), flows)
