"""Explicit solids and boolean operations; no CAD or full-wave verification claim."""
from ..predesign.transmission_line import positive, width_for_impedance


def compile_geometry(recipe):
    issues = []
    def fail(gate, rule, observed, repair=()):
        issues.append({"gate": gate, "failed_rule": rule, "observed": observed,
                       "repairable_parameters": list(repair), "next_action": "REGENERATE_GEOMETRY"})
    p, s = recipe.parameters, recipe.stackup
    if recipe.units != "mm" or recipe.revision != "1.0":
        fail("G1", "UNSUPPORTED_UNITS_OR_REVISION", [recipe.units, recipe.revision])
    if recipe.connections:
        fail("G1", "EXTERNAL_CONNECTIONS_NOT_SUPPORTED", recipe.connections)
    try:
        positive(frequency_hz=recipe.frequency_hz, **p)
    except (ValueError, TypeError) as exc:
        fail("G1", "INVALID_PARAMETER", str(exc))
    required = {"microstrip": {"length_mm", "board_width_mm", "impedance_ohm"},
                "via_transition": {"board_length_mm", "board_width_mm", "hole_mm", "plating_mm", "pad_mm", "antipad_mm", "annulus_mm", "clearance_mm", "return_pitch_mm"}}
    if recipe.template not in required:
        fail("G1", "UNSUPPORTED_TEMPLATE", recipe.template)
    elif set(p) != required[recipe.template]:
        fail("G1", "PARAMETER_SCHEMA", {"required": sorted(required[recipe.template]), "received": sorted(p)})
    if issues:
        return {"status": "PARAMETER_INVALID", "issues": issues, "simulation_allowed": False, "objects": []}
    objects, operations, ports = [], [], []
    def box(name, origin, size, material):
        objects.append(dict(name=name, kind="box", origin=origin, size=size, material=material))
    def cylinder(name, x, y, z, radius, height, material):
        objects.append(dict(name=name, kind="cylinder", origin=[x,y,z], radius=radius, height=height, material=material))
    h, t = s.height_mm, s.copper_mm
    if recipe.template == "microstrip":
        estimate = width_for_impedance(p["impedance_ohm"], h, s.er)
        w, length, bw = estimate["width_mm"], p["length_mm"], p["board_width_mm"]
        if w >= bw:
            fail("G2", "TRACE_OUTSIDE_BOARD", {"width_mm": w, "board_width_mm": bw}, ["board_width_mm"])
        box("Substrate", [0,-bw/2,0], [length,bw,h], "substrate")
        box("Ground", [0,-bw/2,-t], [length,bw,t], "copper")
        box("Signal", [0,-w/2,h], [length,w,t], "copper")
        ports = [dict(name=name, x_mm=x, signal="Signal", reference="Ground", integration_line=[[x,0,0],[x,0,h]], plane="YZ") for name,x in [("Input",0),("Output",length)]]
    else:
        length,bw = p["board_length_mm"],p["board_width_mm"]
        outer = p["hole_mm"] + 2*p["plating_mm"]
        if p["pad_mm"] < outer + 2*p["annulus_mm"]:
            fail("G2", "PAD_ANNULUS", {"minimum_mm": outer+2*p["annulus_mm"]}, ["pad_mm"])
        if p["antipad_mm"] < p["pad_mm"]+2*p["clearance_mm"]:
            fail("G2", "ANTIPAD_CLEARANCE", {"minimum_mm": p["pad_mm"]+2*p["clearance_mm"]}, ["antipad_mm"])
        pitch = p["return_pitch_mm"]
        if pitch - outer/2 <= p["antipad_mm"]/2 or 2*pitch+outer >= min(length,bw):
            fail("G2", "RETURN_VIA_CLEARANCE_OR_BOARD", {"pitch_mm": pitch}, ["return_pitch_mm"])
        box("Substrate", [-length/2,-bw/2,0], [length,bw,h], "substrate")
        for name,z in [("GroundBottom",-t),("GroundTop",h)]:
            box(name, [-length/2,-bw/2,z], [length,bw,t], "copper")
            cylinder(name+"Clearance",0,0,z,p["antipad_mm"]/2,t,"vacuum")
            operations.append(dict(blank=name, tool=name+"Clearance"))
            cylinder(name+"Pad",0,0,z,p["pad_mm"]/2,t,"copper")
        for name,x,y in [("SignalVia",0,0),("ReturnEast",pitch,0),("ReturnWest",-pitch,0),("ReturnNorth",0,pitch),("ReturnSouth",0,-pitch)]:
            cylinder(name,x,y,-t,outer/2,h+2*t,"copper")
            cylinder(name+"Drill",x,y,-t,p["hole_mm"]/2,h+2*t,"vacuum")
            # Cut the full outer cylinder from dielectric before hollowing it.
            operations.append(dict(blank="Substrate",tool=name,keep_tool=True))
            if name == "SignalVia":
                for pad in ["GroundBottomPad", "GroundTopPad"]:
                    operations.append(dict(blank=pad, tool=name+"Drill",keep_tool=True))
            operations.append(dict(blank=name,tool=name+"Drill"))
        fail("G3", "VIA_FEED_AND_PORT_CONTRACT_NOT_IMPLEMENTED", "coupon solids only; no declared routing or excitations")
    return {"identity": recipe.identity(), "status": "GEOMETRY_INVALID" if issues else "PREVIEW",
            "template": recipe.template, "objects": objects, "operations": operations, "ports": ports,
            "issues": issues, "static_gates_passed": not issues, "simulation_allowed": False,
            "cad_verified": False, "native_validation": "NOT_RUN", "maturity": "PREVIEW"}
