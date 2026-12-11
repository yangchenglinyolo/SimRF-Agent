"""Microstrip coupon adapter for an explicitly supplied, fresh HFSS design."""
from importlib.metadata import version
from ..geometry import compile_geometry


def build_microstrip(hfss, recipe):
    plan = compile_geometry(recipe)
    if recipe.template != "microstrip" or not plan.get("static_gates_passed"):
        raise ValueError("only statically valid microstrip recipes can be built")
    if hfss.modeler.object_names:
        raise ValueError("a fresh empty design is required")
    hfss.modeler.model_units = "mm"
    material = hfss.materials.add_material("PGGS_Substrate")
    if not material:
        raise RuntimeError("material creation failed")
    material.permittivity = recipe.stackup.er
    material.dielectric_loss_tangent = recipe.stackup.loss_tangent
    for obj in plan["objects"]:
        name = obj["name"]
        origin, size = [], []
        for axis, value in zip("xyz", obj["origin"]):
            key = f"{axis}_{name}_l_Origin"
            hfss[key] = f"{value}mm"
            origin.append(key)
        for axis, value in zip("xyz", obj["size"]):
            key = f"{axis}_{name}_l_Size"
            hfss[key] = f"{value}mm"
            size.append(key)
        created = hfss.modeler.create_box(origin=origin, sizes=size, name=name,
                     material="PGGS_Substrate" if obj["material"] == "substrate" else "copper")
        if not created:
            raise RuntimeError(f"failed to create {name}")
        created.solve_inside = obj["material"] == "substrate"
    width = next(o["size"][1] for o in plan["objects"] if o["name"] == "Signal")
    for port in plan["ports"]:
        sheet = hfss.modeler.create_rectangle(orientation="YZ", origin=[port["x_mm"],-width/2,0],
                      sizes=[width,recipe.stackup.height_mm], name=port["name"]+"Sheet")
        if not sheet or not hfss.lumped_port(assignment=sheet.name, reference=["Ground"],
                integration_line=port["integration_line"], impedance=recipe.parameters["impedance_ohm"], name=port["name"]):
            raise RuntimeError(f"failed port {port['name']}")
    frequency = f"{recipe.frequency_hz}Hz"
    if not hfss.create_open_region(frequency=frequency):
        raise RuntimeError("radiation region failed")
    setup = hfss.create_setup("PGGS_Setup")
    if not setup:
        raise RuntimeError("setup creation failed")
    setup.props["Frequency"] = frequency
    setup.props["MaxDeltaS"] = .02
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["MaximumPasses"] = 15
    if not setup.update():
        raise RuntimeError("setup update failed")
    messages, valid = hfss.validate_full_design(ports=2)
    runtime = {"aedt": str(hfss.aedt_version_id), "pyaedt": version("pyaedt")}
    return {"identity": recipe.identity({"MaxDeltaS": .02, "MinimumConvergedPasses": 2,
                "MaximumPasses": 15, "runtime": runtime}, backend="hfss3d-microstrip-2"),
            "runtime": runtime,
            "maturity": "BUILD_VERIFIED" if valid else "PREVIEW", "native_validation": bool(valid),
            "messages": messages, "simulation_allowed": bool(valid), "solve_completed": False}
