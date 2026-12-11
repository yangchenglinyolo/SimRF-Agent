"""Compile already expanded static systems into a separate conservative DAG."""
from ..contracts import ContractError
from ..system_graph import validate_system
from .task_scheduler import DesignTask, topological_batches


def compile_tasks(spec, limits):
    if validate_system(spec).status != "VALID":
        raise ContractError("static system invalid; cannot compile tasks")
    # Layout is an upstream plan input, not a consumer of every downstream
    # system performance change. New placement/topology requires a new plan.
    tasks = [DesignTask("layout", "layout_design", "PYTHON", (), (), "concept_layout", 0, "design")]
    leaf_tasks = {}
    for module in spec.modules:
        if module.kind == "assembly":
            continue
        kind, backend = {"equal_divider_contract": ("divider_design", "ADS"),
                         "phase_shifter_contract": ("phase_design", "ADS"),
                         "routed_line_contract": ("routing_design", "ADS"),
                         "via_transition_contract": ("transition_design", "HFSS"),
                         "aperture_coupling_contract": ("transition_design", "HFSS"),
                         "radiator_contract": ("radiator_design", "HFSS")}[module.template_id]
        key = "design_" + module.instance_id
        leaf_tasks[module.instance_id] = key
        tasks.append(DesignTask(key, kind, backend, ("module:" + module.instance_id,), ("layout",),
                                "isolated" if backend == "ADS" else "local_em", 1, "design"))
    region_tasks = []
    for region in spec.coupling_regions:
        key = "joint_" + region.region_id
        region_tasks.append(key)
        scope = "subarray" if region.region_id == "finite_array" else "neighbor_aware"
        if region.region_id == "finite_array" and len(region.members) > 4:
            scope = "full_assembly"
        tasks.append(DesignTask(key, "joint_em", "HFSS", ("coupling:" + region.region_id,),
                                tuple(leaf_tasks[m] for m in region.members), scope, 1, "integration"))
    tasks.append(DesignTask("integrate", "network_integration", "NETWORK", (f"system:{spec.system_id}",),
                            tuple(sorted(set(leaf_tasks.values()) | set(region_tasks))), "loaded_system", 0, "integration"))
    tasks.append(DesignTask("system_em", "system_em", "HFSS", (f"system:{spec.system_id}",),
                            ("integrate",), "full_assembly", 1, "search_validation"))
    tasks.append(DesignTask("freeze", "freeze_manifest", "PYTHON", (f"system:{spec.system_id}",),
                            ("system_em",), "frozen_assembly", 0, "freeze"))
    tasks.append(DesignTask("acceptance", "independent_acceptance", "HFSS", (f"system:{spec.system_id}",),
                            ("freeze",), "full_assembly_independent", 1, "acceptance"))
    if len(tasks) > limits.max_tasks:
        raise ContractError("LIMIT_EXCEEDED: max_tasks")
    tasks = tuple(tasks)
    topological_batches(tasks)
    return tasks
