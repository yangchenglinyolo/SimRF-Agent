"""Real 3D coaxial edge-launch SMA connector spec, airbox sizing & PyAEDT/HFSS builder."""
from __future__ import annotations

import math
from typing import Any

SMA_EDGE_LAUNCH_SPEC: dict[str, float] = {
    "er_ptfe": 2.08,
    "tand_ptfe": 0.0004,
    "r_in_mm": 0.635,      # 1.27 mm center pin diameter
    "r_ptfe_mm": 2.11,     # 4.22 mm PTFE dielectric OD -> Z0 ~ 49.94 ohm
    "r_body_mm": 2.65,     # 5.30 mm outer barrel OD
    "barrel_l_mm": 5.0,    # Protruding coax barrel length from board edge
    "tab_l_mm": 1.6,       # Inboard launch tab length on top copper
    "tab_w_mm": 0.7,       # Inboard launch tab width
    "tab_t_mm": 0.25,      # Launch pin tab thickness
    "gnd_claw_l_mm": 2.0,  # Inboard bottom ground claw length under GND
    "gnd_claw_t_mm": 0.6,  # Bottom ground claw thickness
    "pec_cap_l_mm": 0.5,   # Backing PEC cap behind coaxial waveport
}


def coax_z0_ohm(
    r_in_mm: float = SMA_EDGE_LAUNCH_SPEC["r_in_mm"],
    r_ptfe_mm: float = SMA_EDGE_LAUNCH_SPEC["r_ptfe_mm"],
    er_ptfe: float = SMA_EDGE_LAUNCH_SPEC["er_ptfe"],
) -> float:
    """Analytical TEM coaxial characteristic impedance Z0 = (60 / sqrt(er)) * ln(r_out / r_in)."""
    if r_in_mm <= 0.0 or r_ptfe_mm <= r_in_mm or er_ptfe < 1.0:
        raise ValueError("Require 0 < r_in_mm < r_ptfe_mm and er_ptfe >= 1.0")
    return round((59.9584916 / math.sqrt(er_ptfe)) * math.log(r_ptfe_mm / r_in_mm), 3)


def sma_port_outward_dir(port: dict[str, Any], board: list[float]) -> tuple[float, float]:
    """Return unit outward edge normal (sx, sy) for a flush planar port."""
    bx0, by0, bx1, by1 = [float(v) for v in board]
    axis = str(port.get("axis", "X")).upper()
    px, py = float(port["x"]), float(port["y"])
    if axis == "X":
        return (-1.0, 0.0) if abs(px - bx0) <= abs(px - bx1) else (1.0, 0.0)
    if axis == "Y":
        return (0.0, -1.0) if abs(py - by0) <= abs(py - by1) else (0.0, 1.0)
    raise ValueError(f"Unsupported SMA port axis {axis!r}")


def sma_airbox_expansion(
    ports: list[dict[str, Any]],
    board: list[float],
    h_mm: float,
    t_cu: float,
    *,
    attach_all: bool = False,
    spec: dict[str, float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute tight bounding box enclosing board and any protruding 3D SMA barrels/caps."""
    sp = {**SMA_EDGE_LAUNCH_SPEC, **(spec or {})}
    bx0, by0, bx1, by1 = [float(v) for v in board]
    zmin = -float(h_mm) - float(t_cu) - sp["gnd_claw_t_mm"]
    zmax = float(t_cu) + sp["tab_t_mm"] + sp["r_body_mm"]
    ext = sp["barrel_l_mm"] + sp["pec_cap_l_mm"]
    rb = sp["r_body_mm"]

    for p in ports:
        ptype = str(p.get("type", "lumped")).lower()
        if not (attach_all or ptype == "sma"):
            continue
        sx, sy = sma_port_outward_dir(p, board)
        px, py = float(p["x"]), float(p["y"])
        if sx < 0:
            bx0 = min(bx0, px - ext)
            by0 = min(by0, py - rb)
            by1 = max(by1, py + rb)
        elif sx > 0:
            bx1 = max(bx1, px + ext)
            by0 = min(by0, py - rb)
            by1 = max(by1, py + rb)
        elif sy < 0:
            by0 = min(by0, py - ext)
            bx0 = min(bx0, px - rb)
            bx1 = max(bx1, px + rb)
        elif sy > 0:
            by1 = max(by1, py + ext)
            bx0 = min(bx0, px - rb)
            bx1 = max(bx1, px + rb)
    return (bx0, by0, zmin, bx1, by1, zmax)


def check_sma_port_clearance(
    ports: list[dict[str, Any]],
    board: list[float],
    *,
    attach_all: bool = False,
    min_clearance_mm: float = 0.5,
    spec: dict[str, float] | None = None,
) -> list[str]:
    """Check 3D SMA barrel body spacing along same board edge and corner clearance."""
    sp = {**SMA_EDGE_LAUNCH_SPEC, **(spec or {})}
    rb = float(sp["r_body_mm"])
    min_center_sep = 2.0 * rb + float(min_clearance_mm)
    bx0, by0, bx1, by1 = [float(v) for v in board]

    sma_ports: list[tuple[dict[str, Any], tuple[float, float]]] = []
    for p in ports:
        ptype = str(p.get("type", "lumped")).lower()
        if attach_all or ptype == "sma":
            sma_ports.append((p, sma_port_outward_dir(p, board)))

    issues: list[str] = []
    for p, (sx, _sy) in sma_ports:
        pname = str(p.get("name", "?"))
        px, py = float(p["x"]), float(p["y"])
        if abs(sx) > 0.5:
            if py - rb < by0 - 1e-6 or py + rb > by1 + 1e-6:
                issues.append(
                    f"sma_corner_clearance:{pname} at y={py:.2f} mm extends beyond board Y=[{by0:.2f}, {by1:.2f}] (r_body={rb:.2f} mm)"
                )
        else:
            if px - rb < bx0 - 1e-6 or px + rb > bx1 + 1e-6:
                issues.append(
                    f"sma_corner_clearance:{pname} at x={px:.2f} mm extends beyond board X=[{bx0:.2f}, {bx1:.2f}] (r_body={rb:.2f} mm)"
                )

    for i in range(len(sma_ports)):
        p1, dir1 = sma_ports[i]
        for j in range(i + 1, len(sma_ports)):
            p2, dir2 = sma_ports[j]
            if abs(dir1[0] - dir2[0]) > 0.1 or abs(dir1[1] - dir2[1]) > 0.1:
                continue
            sep = abs(float(p1["y"]) - float(p2["y"])) if abs(dir1[0]) > 0.5 else abs(float(p1["x"]) - float(p2["x"]))
            if sep < min_center_sep - 1e-6:
                issues.append(
                    f"sma_port_collision:{p1.get('name')}<->{p2.get('name')} spacing={sep:.2f} mm < min {min_center_sep:.2f} mm (2*r_body+clearance)"
                )
    return issues


def _mm(v: float) -> str:
    return f"{float(v):.6f}mm"


def _ensure_sma_ptfe_material(app: Any, spec: dict[str, float]) -> str:
    mat_name = "SMA_PTFE"
    try:
        exists = app.materials.exists_material(mat_name)
    except Exception:
        exists = False
    if not exists:
        mat = app.materials.add_material(mat_name)
        mat.permittivity = str(spec["er_ptfe"])
        mat.dielectric_loss_tangent = str(spec["tand_ptfe"])
    return mat_name


def build_sma_edge_launch_hfss(
    app: Any,
    m: Any,
    port: dict[str, Any],
    board: list[float],
    *,
    h_mm: float,
    t_cu: float,
    spec: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble a physical 3D edge-launch SMA connector (pin+tab, PTFE, body+claw, PEC cap & coaxial waveport)."""
    sp = {**SMA_EDGE_LAUNCH_SPEC, **(spec or {})}
    pname = str(port["name"])
    px, py, pw = float(port["x"]), float(port["y"]), float(port["width"])
    axis = str(port.get("axis", "X")).upper()
    sx, sy = sma_port_outward_dir(port, board)

    r_in = sp["r_in_mm"]
    r_ptfe = sp["r_ptfe_mm"]
    r_body = sp["r_body_mm"]
    barrel_l = sp["barrel_l_mm"]
    tab_l = sp["tab_l_mm"]
    tab_w = min(sp["tab_w_mm"], max(0.3, pw - 0.1))
    tab_t = sp["tab_t_mm"]
    claw_l = sp["gnd_claw_l_mm"]
    claw_t = sp["gnd_claw_t_mm"]
    cap_l = sp["pec_cap_l_mm"]

    ptfe_mat = _ensure_sma_ptfe_material(app, sp)
    z_c = float(t_cu) + tab_t / 2.0
    if z_c - r_in <= -float(h_mm) + 0.02:
        raise ValueError(
            f"Substrate height {h_mm} mm is too thin for edge-launch SMA r_in={r_in} mm "
            f"(pin bottom z={z_c - r_in:.3f} mm conflicts with ground z={-float(h_mm):.3f} mm)"
        )
    pin_in_ov = 0.15

    if axis == "X":
        # Barrel spans [bx_start, bx_start + barrel_l] outside board edge
        bx_start = (px - barrel_l) if sx < 0 else px
        x_port = (px - barrel_l) if sx < 0 else (px + barrel_l)
        x_cap = (x_port - cap_l) if sx < 0 else x_port
        x_tab_ov = (px - pin_in_ov) if sx < 0 else (px - tab_l)
        flange_t = 0.6
        flange_x = (px - flange_t) if sx < 0 else px
        x_claw = (px - 0.15) if sx < 0 else (px - claw_l)
        z_flange_lo = min(z_c - r_body, -float(h_mm) - float(t_cu) - claw_t)
        z_flange_hi = z_c + r_body
        bore_x0 = (bx_start - 0.05) if sx < 0 else (px - 0.05)
        bore_len = barrel_l + 0.1

        pin_cyl = m.create_cylinder("X", [_mm(bx_start), _mm(py), _mm(z_c)], _mm(r_in), _mm(barrel_l), name=f"SMA_{pname}_Pin", material="copper")
        pin_tab = m.create_box(
            [_mm(x_tab_ov), _mm(py - tab_w / 2.0), _mm(t_cu)],
            [_mm(tab_l + pin_in_ov), _mm(tab_w), _mm(tab_t)],
            name=f"SMA_{pname}_Tab",
            material="copper",
        )
        ptfe_outer = m.create_cylinder("X", [_mm(bx_start), _mm(py), _mm(z_c)], _mm(r_ptfe), _mm(barrel_l), name=f"SMA_{pname}_PTFE", material=ptfe_mat)
        ptfe_hole = m.create_cylinder("X", [_mm(bx_start - 0.05), _mm(py), _mm(z_c)], _mm(r_in), _mm(barrel_l + 0.1), name=f"SMA_{pname}_PTFEBore")
        body_outer = m.create_cylinder("X", [_mm(bx_start), _mm(py), _mm(z_c)], _mm(r_body), _mm(barrel_l), name=f"SMA_{pname}_Body", material="copper")
        flange = m.create_box(
            [_mm(flange_x), _mm(py - r_body), _mm(z_flange_lo)],
            [_mm(flange_t), _mm(2.0 * r_body), _mm(z_flange_hi - z_flange_lo)],
            name=f"SMA_{pname}_Flange",
            material="copper",
        )
        body_hole = m.create_cylinder("X", [_mm(bore_x0), _mm(py), _mm(z_c)], _mm(r_ptfe), _mm(bore_len), name=f"SMA_{pname}_BodyBore")
        claw = m.create_box(
            [_mm(x_claw), _mm(py - r_body), _mm(-h_mm - t_cu - claw_t)],
            [_mm(claw_l + 0.15), _mm(2.0 * r_body), _mm(claw_t)],
            name=f"SMA_{pname}_Claw",
            material="copper",
        )
        cap = m.create_cylinder("X", [_mm(x_cap), _mm(py), _mm(z_c)], _mm(r_body), _mm(cap_l), name=f"SMA_{pname}_Cap", material="copper")
        sheet = m.create_circle("YZ", [_mm(x_port), _mm(py), _mm(z_c)], _mm(r_ptfe), is_covered=True, name=f"SMA_{pname}_PortSheet")
        int_line = [[x_port, py, z_c + r_in], [x_port, py, z_c + r_ptfe]]
    else:
        by_start = (py - barrel_l) if sy < 0 else py
        y_port = (py - barrel_l) if sy < 0 else (py + barrel_l)
        y_cap = (y_port - cap_l) if sy < 0 else y_port
        y_tab_ov = (py - pin_in_ov) if sy < 0 else (py - tab_l)
        flange_t = 0.6
        flange_y = (py - flange_t) if sy < 0 else py
        y_claw = (py - 0.15) if sy < 0 else (py - claw_l)
        z_flange_lo = min(z_c - r_body, -float(h_mm) - float(t_cu) - claw_t)
        z_flange_hi = z_c + r_body
        bore_y0 = (by_start - 0.05) if sy < 0 else (py - 0.05)
        bore_len = barrel_l + 0.1

        pin_cyl = m.create_cylinder("Y", [_mm(px), _mm(by_start), _mm(z_c)], _mm(r_in), _mm(barrel_l), name=f"SMA_{pname}_Pin", material="copper")
        pin_tab = m.create_box(
            [_mm(px - tab_w / 2.0), _mm(y_tab_ov), _mm(t_cu)],
            [_mm(tab_w), _mm(tab_l + pin_in_ov), _mm(tab_t)],
            name=f"SMA_{pname}_Tab",
            material="copper",
        )
        ptfe_outer = m.create_cylinder("Y", [_mm(px), _mm(by_start), _mm(z_c)], _mm(r_ptfe), _mm(barrel_l), name=f"SMA_{pname}_PTFE", material=ptfe_mat)
        ptfe_hole = m.create_cylinder("Y", [_mm(px), _mm(by_start - 0.05), _mm(z_c)], _mm(r_in), _mm(barrel_l + 0.1), name=f"SMA_{pname}_PTFEBore")
        body_outer = m.create_cylinder("Y", [_mm(px), _mm(by_start), _mm(z_c)], _mm(r_body), _mm(barrel_l), name=f"SMA_{pname}_Body", material="copper")
        flange = m.create_box(
            [_mm(px - r_body), _mm(flange_y), _mm(z_flange_lo)],
            [_mm(2.0 * r_body), _mm(flange_t), _mm(z_flange_hi - z_flange_lo)],
            name=f"SMA_{pname}_Flange",
            material="copper",
        )
        body_hole = m.create_cylinder("Y", [_mm(px), _mm(bore_y0), _mm(z_c)], _mm(r_ptfe), _mm(bore_len), name=f"SMA_{pname}_BodyBore")
        claw = m.create_box(
            [_mm(px - r_body), _mm(y_claw), _mm(-h_mm - t_cu - claw_t)],
            [_mm(2.0 * r_body), _mm(claw_l + 0.15), _mm(claw_t)],
            name=f"SMA_{pname}_Claw",
            material="copper",
        )
        cap = m.create_cylinder("Y", [_mm(px), _mm(y_cap), _mm(z_c)], _mm(r_body), _mm(cap_l), name=f"SMA_{pname}_Cap", material="copper")
        sheet = m.create_circle("XZ", [_mm(px), _mm(y_port), _mm(z_c)], _mm(r_ptfe), is_covered=True, name=f"SMA_{pname}_PortSheet")
        int_line = [[px, y_port, z_c + r_in], [px, y_port, z_c + r_ptfe]]

    if not all([pin_cyl, pin_tab, ptfe_outer, ptfe_hole, body_outer, flange, body_hole, claw, cap, sheet]):
        raise RuntimeError(f"Failed to construct 3D SMA connector solids for port {pname}")

    if not m.unite([pin_cyl.name, pin_tab.name]):
        raise RuntimeError(f"Failed to unite SMA pin and launch tab for {pname}")
    if not m.subtract([ptfe_outer.name], [ptfe_hole.name], keep_originals=False):
        raise RuntimeError(f"Failed to hollow SMA PTFE cylinder for {pname}")
    if not m.unite([body_outer.name, flange.name, claw.name]):
        raise RuntimeError(f"Failed to unite SMA body, flange and ground claw for {pname}")
    if not m.subtract([body_outer.name], [body_hole.name], keep_originals=False):
        raise RuntimeError(f"Failed to hollow SMA outer body cylinder for {pname}")

    for cname in (pin_cyl.name, body_outer.name, cap.name):
        m[cname].solve_inside = False

    pin_obj = m[pin_cyl.name]
    ptfe_obj = m[ptfe_outer.name]
    body_obj = m[body_outer.name]
    cap_obj = m[cap.name]
    pin_obj.color = (234, 154, 42)
    ptfe_obj.color = (225, 232, 238)
    ptfe_obj.transparency = 0.45
    body_obj.color = (180, 148, 86)
    body_obj.transparency = 0.35
    cap_obj.color = (110, 120, 130)
    sheet.color = (220, 50, 50)
    sheet.transparency = 0.25

    bnd = app.wave_port(
        sheet.name,
        integration_line=int_line,
        modes=1,
        characteristic_impedance="Zpi",
        name=pname,
        renormalize=False,
    )
    if not bnd or bnd.name != pname:
        raise RuntimeError(f"Failed to assign 3D SMA coaxial Wave Port {pname}")

    return {
        "type": "sma",
        "axis": axis,
        "x_mm": px,
        "y_mm": py,
        "width_mm": pw,
        "wave_port": pname,
        "z0_analytical_ohm": coax_z0_ohm(r_in, r_ptfe, sp["er_ptfe"]),
        "integration_line_mm": int_line,
        "objects": [pin_obj.name, ptfe_obj.name, body_obj.name, cap_obj.name, sheet.name],
    }
