"""Port-snapping RF Planar Parametric Cell (PCell) library & canonical topology graph builders."""
from __future__ import annotations

import math
from typing import Any, Callable

from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .ir import (
    ComponentInstanceIR,
    ConnectionIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    PortAnchor,
    ResistorBindIR,
    SMD_PACKAGES,
    SubstrateSpecIR,
    snap_grid,
)


def _poly_union_list(geoms: list[Polygon]) -> list[Polygon]:
    merged = unary_union([g for g in geoms if g is not None and not g.is_empty])
    if merged.is_empty:
        return []
    return list(merged.geoms) if hasattr(merged, "geoms") else [merged]


def transform_pcell_geometry(
    polys: list[Polygon],
    ports: dict[str, PortAnchor],
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    rot_deg: float = 0.0,
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    """Rigid-body rotate around local (0, 0) then translate."""
    out_polys: list[Polygon] = []
    for p in polys:
        g = rotate(p, rot_deg, origin=(0.0, 0.0), use_radians=False) if abs(rot_deg) > 1e-9 else p
        g = translate(g, xoff=dx, yoff=dy)
        out_polys.append(g)

    rad = math.radians(rot_deg)
    c_r, s_r = math.cos(rad), math.sin(rad)
    out_ports: dict[str, PortAnchor] = {}
    for pname, pa in ports.items():
        rx = pa.x * c_r - pa.y * s_r + dx
        ry = pa.x * s_r + pa.y * c_r + dy
        ang = (pa.angle_deg + rot_deg) % 360.0
        out_ports[pname] = pa.model_copy(update={"x": round(rx, 6), "y": round(ry, 6), "angle_deg": round(ang, 6)})
    return out_polys, out_ports


def pcell_straight(
    length_mm: float,
    width_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    l = float(length_mm)
    w = float(width_mm)
    if l <= 0.0 or w <= 0.0:
        raise ValueError(f"straight requires length_mm > 0 and width_mm > 0, got L={l}, W={w}")
    poly = box(0.0, -w / 2.0, l, w / 2.0)
    ports = {
        "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w, layer=layer),
        "o2": PortAnchor(name="o2", x=l, y=0.0, angle_deg=0.0, width_mm=w, layer=layer),
    }
    return [poly], ports


def pcell_bend90(
    width_mm: float,
    direction: str = "left",
    miter_frac: float = 0.0,
    ext_mm: float = 0.0,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    """90-deg microstrip bend with filled square outer corner (zero notch) or 45-deg miter chamfer."""
    w = float(width_mm)
    ext = max(0.0, float(ext_mm))
    if w <= 0.0:
        raise ValueError(f"bend90 width_mm must be > 0, got {w}")
    d = str(direction).lower()
    if d not in ("left", "right"):
        raise ValueError(f"bend90 direction must be 'left' or 'right', got {direction!r}")
    sgn = 1.0 if d == "left" else -1.0
    xc = w / 2.0 + ext
    yc = sgn * (w / 2.0 + ext)

    # Horizontal stub [0, xc + w/2] x [-w/2, w/2] + vertical stub [xc - w/2, xc + w/2] x [-w/2..yc]
    h_box = box(0.0, -w / 2.0, xc + w / 2.0, w / 2.0)
    v_box = box(xc - w / 2.0, -w / 2.0, xc + w / 2.0, yc) if sgn > 0 else box(xc - w / 2.0, yc, xc + w / 2.0, w / 2.0)
    shape = unary_union([h_box, v_box])

    mf = max(0.0, min(0.49, float(miter_frac)))
    if mf > 1e-6:
        # Cut triangular outer corner at (xc + w/2, -sgn * w/2)
        cut = w * mf * math.sqrt(2.0)
        ox, oy = xc + w / 2.0, -sgn * (w / 2.0)
        tri = Polygon([(ox, oy), (ox - cut, oy), (ox, oy + sgn * cut)])
        shape = shape.difference(tri)

    polys = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    ports = {
        "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w, layer=layer),
        "o2": PortAnchor(name="o2", x=xc, y=yc, angle_deg=90.0 if sgn > 0 else 270.0, width_mm=w, layer=layer),
    }
    return polys, ports


def pcell_taper(
    length_mm: float,
    w1_mm: float,
    w2_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    l, w1, w2 = float(length_mm), float(w1_mm), float(w2_mm)
    if l <= 0.0 or w1 <= 0.0 or w2 <= 0.0:
        raise ValueError("taper dimensions must be > 0")
    poly = Polygon([(0.0, -w1 / 2.0), (l, -w2 / 2.0), (l, w2 / 2.0), (0.0, w1 / 2.0)])
    ports = {
        "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w1, layer=layer),
        "o2": PortAnchor(name="o2", x=l, y=0.0, angle_deg=0.0, width_mm=w2, layer=layer),
    }
    return [poly], ports


def pcell_tee(
    w_in_mm: float,
    w_left_mm: float | None = None,
    w_right_mm: float | None = None,
    style: str = "shunt",
    stem_mm: float = 0.0,
    direction: str = "left",
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    """Flush T-junction with guaranteed full-corner copper coverage.

    style='shunt': straight o1 (-X) -> o3 (+X) with perpendicular branch o2 (+Y or -Y).
    style='split': o1 (-X) enters T and splits vertically into o2 (+Y) and o3 (-Y).
    """
    w1 = float(w_in_mm)
    w2 = float(w_left_mm if w_left_mm is not None else w1)
    w3 = float(w_right_mm if w_right_mm is not None else w1)
    st = max(0.0, float(stem_mm))
    sty = str(style).lower()
    if min(w1, w2, w3) <= 0.0:
        raise ValueError("tee widths must be > 0")

    if sty == "split":
        cx = w2 / 2.0 if abs(w2 - w3) < 1e-6 else max(w2, w3) / 2.0
        horiz = box(0.0, -w1 / 2.0, cx + max(w2, w3) / 2.0, w1 / 2.0)
        y_top = w1 / 2.0 + st
        y_bot = -(w1 / 2.0 + st)
        up = box(cx - w2 / 2.0, 0.0, cx + w2 / 2.0, y_top)
        dn = box(cx - w3 / 2.0, y_bot, cx + w3 / 2.0, 0.0)
        polys = _poly_union_list([horiz, up, dn])
        ports = {
            "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w1, layer=layer),
            "o2": PortAnchor(name="o2", x=cx, y=y_top, angle_deg=90.0, width_mm=w2, layer=layer),
            "o3": PortAnchor(name="o3", x=cx, y=y_bot, angle_deg=270.0, width_mm=w3, layer=layer),
        }
        return polys, ports

    if sty == "shunt":
        sgn = 1.0 if str(direction).lower() != "right" else -1.0
        half_main = max(w1, w3) / 2.0
        len_x = w2 + 2.0 * st
        cx = len_x / 2.0
        arm_in = box(0.0, -w1 / 2.0, cx, w1 / 2.0)
        arm_out = box(cx, -w3 / 2.0, len_x, w3 / 2.0)
        fill_junc = box(cx - w2 / 2.0, -half_main, cx + w2 / 2.0, half_main)
        y_br = sgn * (half_main + st)
        branch = box(cx - w2 / 2.0, 0.0, cx + w2 / 2.0, y_br) if sgn > 0 else box(cx - w2 / 2.0, y_br, cx + w2 / 2.0, 0.0)
        polys = _poly_union_list([arm_in, arm_out, fill_junc, branch])
        ports = {
            "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w1, layer=layer),
            "o2": PortAnchor(name="o2", x=cx, y=y_br, angle_deg=90.0 if sgn > 0 else 270.0, width_mm=w2, layer=layer),
            "o3": PortAnchor(name="o3", x=len_x, y=0.0, angle_deg=0.0, width_mm=w3, layer=layer),
        }
        return polys, ports

    raise ValueError(f"Unsupported tee style {style!r}; expected 'shunt' or 'split'")


def pcell_cross(
    w_h_mm: float,
    w_v_mm: float,
    arm_mm: float = 0.0,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    wh, wv = float(w_h_mm), float(w_v_mm)
    arm = max(0.0, float(arm_mm))
    if wh <= 0.0 or wv <= 0.0:
        raise ValueError("cross widths must be > 0")
    total_x = wv + 2.0 * arm
    cx = total_x / 2.0
    hy = wh / 2.0 + arm
    h_arm = box(0.0, -wh / 2.0, total_x, wh / 2.0)
    v_arm = box(cx - wv / 2.0, -hy, cx + wv / 2.0, hy)
    polys = _poly_union_list([h_arm, v_arm])
    ports = {
        "o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=wh, layer=layer),
        "o2": PortAnchor(name="o2", x=cx, y=hy, angle_deg=90.0, width_mm=wv, layer=layer),
        "o3": PortAnchor(name="o3", x=total_x, y=0.0, angle_deg=0.0, width_mm=wh, layer=layer),
        "o4": PortAnchor(name="o4", x=cx, y=-hy, angle_deg=270.0, width_mm=wv, layer=layer),
    }
    return polys, ports


def pcell_open_stub(
    length_mm: float,
    width_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    l, w = float(length_mm), float(width_mm)
    if l <= 0.0 or w <= 0.0:
        raise ValueError("open_stub length_mm and width_mm must be > 0")
    poly = box(0.0, -w / 2.0, l, w / 2.0)
    return [poly], {"o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=w, layer=layer)}


def pcell_coupled_line(
    length_mm: float,
    width_mm: float,
    gap_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    l, w, g = float(length_mm), float(width_mm), float(gap_mm)
    if l <= 0.0 or w <= 0.0 or g <= 0.0:
        raise ValueError("coupled_line requires positive length_mm, width_mm, gap_mm")
    dy = 0.5 * (w + g)
    top = box(0.0, dy - w / 2.0, l, dy + w / 2.0)
    bot = box(0.0, -dy - w / 2.0, l, -dy + w / 2.0)
    ports = {
        "o1": PortAnchor(name="o1", x=0.0, y=dy, angle_deg=180.0, width_mm=w, layer=layer),
        "o2": PortAnchor(name="o2", x=l, y=dy, angle_deg=0.0, width_mm=w, layer=layer),
        "o3": PortAnchor(name="o3", x=l, y=-dy, angle_deg=0.0, width_mm=w, layer=layer),
        "o4": PortAnchor(name="o4", x=0.0, y=-dy, angle_deg=180.0, width_mm=w, layer=layer),
    }
    return [top, bot], ports


def pcell_patch(
    length_mm: float,
    width_mm: float,
    inset_depth_mm: float = 0.0,
    inset_gap_mm: float = 0.0,
    feed_width_mm: float = 0.0,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    l, w = float(length_mm), float(width_mm)
    if l <= 0.0 or w <= 0.0:
        raise ValueError("patch length_mm and width_mm must be > 0")
    rect = box(0.0, -w / 2.0, l, w / 2.0)
    d = max(0.0, float(inset_depth_mm))
    g = max(0.0, float(inset_gap_mm))
    fw = float(feed_width_mm) if float(feed_width_mm) > 0.0 else min(w * 0.25, 2.0)
    if d > 0.0 and g > 0.0:
        if d >= l - 0.5 or fw + 2.0 * g >= w:
            raise ValueError("patch inset dimensions exceed patch dimensions")
        slot_hi = box(0.0, fw / 2.0, d, fw / 2.0 + g)
        slot_lo = box(0.0, -(fw / 2.0 + g), d, -fw / 2.0)
        rect = rect.difference(unary_union([slot_hi, slot_lo]))
    polys = list(rect.geoms) if hasattr(rect, "geoms") else [rect]
    return polys, {"o1": PortAnchor(name="o1", x=0.0, y=0.0, angle_deg=180.0, width_mm=fw, layer=layer)}


def pcell_pad(
    length_mm: float,
    width_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    return pcell_straight(length_mm, width_mm, layer=layer)


PCELL_REGISTRY: dict[str, Callable[..., tuple[list[Polygon], dict[str, PortAnchor]]]] = {
    "straight": pcell_straight,
    "bend90": pcell_bend90,
    "taper": pcell_taper,
    "tee": pcell_tee,
    "cross": pcell_cross,
    "open_stub": pcell_open_stub,
    "coupled_line": pcell_coupled_line,
    "patch": pcell_patch,
    "pad": pcell_pad,
}


def build_pcell(pcell: str, params: dict[str, Any], *, layer: str = "SignalCopper") -> tuple[list[Polygon], dict[str, PortAnchor]]:
    fn = PCELL_REGISTRY.get(str(pcell).lower())
    if fn is None:
        raise ValueError(f"Unknown PCell {pcell!r}; available={sorted(PCELL_REGISTRY)}")
    return fn(**dict(params), layer=layer)


def build_branchline_graph(
    *,
    w_series_mm: float,
    w_shunt_mm: float,
    l_series_mm: float,
    l_shunt_mm: float,
    feed_w_mm: float = 1.6,
    feed_l_mm: float = 6.0,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a zero-coordinate closed-loop 90-deg branchline coupler PlanarGraphIR using port-snapping PCells.

    l_series_mm and l_shunt_mm are center-to-center quarter-wave lengths snapped onto grid_mm.
    """
    ws = snap_grid(w_series_mm, grid_mm)
    wsh = snap_grid(w_shunt_mm, grid_mm)
    fw = snap_grid(feed_w_mm, grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    # Clear lengths between Tee faces so center-to-center matches l_series_mm / l_shunt_mm
    l_ser_arm = snap_grid(float(l_series_mm) - wsh, grid_mm)
    l_sh_arm = snap_grid(float(l_shunt_mm) - 0.5 * (max(fw, ws) + max(fw, ws)), grid_mm)
    if l_ser_arm <= 0.2 or l_sh_arm <= 0.2:
        raise ValueError(f"Branchline clear arm lengths must be >0.2 mm, got ser={l_ser_arm}, sh={l_sh_arm}")

    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    components = [
        ComponentInstanceIR(id="t_p1", pcell="tee", params={"w_in_mm": fw, "w_left_mm": wsh, "w_right_mm": ws, "style": "shunt", "direction": "right"}, anchor={"x": 0.0, "y": float(l_shunt_mm), "angle_deg": 0.0}),
        ComponentInstanceIR(id="arm_top", pcell="straight", params={"length_mm": l_ser_arm, "width_mm": ws}),
        ComponentInstanceIR(id="t_p2", pcell="tee", params={"w_in_mm": ws, "w_left_mm": wsh, "w_right_mm": fw, "style": "shunt", "direction": "right"}),
        ComponentInstanceIR(id="arm_right", pcell="straight", params={"length_mm": l_sh_arm, "width_mm": wsh}),
        ComponentInstanceIR(id="t_p3", pcell="tee", params={"w_in_mm": fw, "w_left_mm": wsh, "w_right_mm": ws, "style": "shunt", "direction": "right"}),
        ComponentInstanceIR(id="arm_bot", pcell="straight", params={"length_mm": l_ser_arm, "width_mm": ws}),
        ComponentInstanceIR(id="t_p4", pcell="tee", params={"w_in_mm": ws, "w_left_mm": wsh, "w_right_mm": fw, "style": "shunt", "direction": "right"}),
        ComponentInstanceIR(id="arm_left", pcell="straight", params={"length_mm": l_sh_arm, "width_mm": wsh}),
        # Feeds attached to the 4 outer Tee ports
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": fw}),
        ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": fw}),
        ComponentInstanceIR(id="feed3", pcell="straight", params={"length_mm": fl, "width_mm": fw}),
        ComponentInstanceIR(id="feed4", pcell="straight", params={"length_mm": fl, "width_mm": fw}),
    ]
    # Note orientation loop: clockwise around the rectangle (t_p1 -> top -> t_p2 -> right -> t_p3 -> bot -> t_p4 -> left -> t_p1)
    connections = [
        ConnectionIR(src="t_p1.o3", dst="arm_top.o1"),
        ConnectionIR(src="arm_top.o2", dst="t_p2.o1"),
        ConnectionIR(src="t_p2.o2", dst="arm_right.o1"),
        ConnectionIR(src="arm_right.o2", dst="t_p3.o2"),
        ConnectionIR(src="t_p3.o3", dst="arm_bot.o1"),
        ConnectionIR(src="arm_bot.o2", dst="t_p4.o1"),
        ConnectionIR(src="t_p4.o2", dst="arm_left.o1"),
        ConnectionIR(src="arm_left.o2", dst="t_p1.o2"),
        # Feeds
        ConnectionIR(src="t_p1.o1", dst="feed1.o2"),
        ConnectionIR(src="t_p2.o3", dst="feed2.o1"),
        ConnectionIR(src="t_p3.o1", dst="feed3.o2"),
        ConnectionIR(src="t_p4.o3", dst="feed4.o1"),
    ]
    ports = [
        ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True),
        ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
        ExternalPortBindIR(name="P3", target="feed3.o1", port_type="lumped", extend_to_board_edge=True),
        ExternalPortBindIR(name="P4", target="feed4.o2", port_type="lumped", extend_to_board_edge=True),
    ]
    return PlanarGraphIR(
        board_margin_mm=10.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        substrate=sub,
        components=components,
        connections=connections,
        ports=ports,
    )


def build_wilkinson_graph(
    *,
    w50_mm: float,
    w_arm_mm: float,
    l_arm_mm: float,
    gap_mm: float | None = None,
    smd_package: str | None = None,
    feed_l_mm: float = 6.0,
    r_ohm: float = 100.0,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a zero-coordinate equal-split rectangular Wilkinson divider with EIA SMD resistor binding."""
    if smd_package is None:
        if gap_mm is None:
            pkg_key = "0603"
        else:
            g_req = float(gap_mm)
            fitting = [
                k for k, v in SMD_PACKAGES.items() if v["gap_min_mm"] - 1e-4 <= g_req <= v["gap_max_mm"] + 1e-4
            ]
            if fitting:
                pkg_key = min(fitting, key=lambda k: abs(SMD_PACKAGES[k]["default_gap_mm"] - g_req))
            else:
                pkg_key = min(SMD_PACKAGES, key=lambda k: abs(SMD_PACKAGES[k]["default_gap_mm"] - g_req))
    else:
        pkg_key = str(smd_package).strip().upper()
    if pkg_key not in SMD_PACKAGES:
        raise ValueError(f"Unsupported smd_package {smd_package!r}; expected one of {list(SMD_PACKAGES)}")
    pkg = SMD_PACKAGES[pkg_key]
    w50 = snap_grid(w50_mm, grid_mm)
    wa = snap_grid(w_arm_mm, grid_mm)
    la = snap_grid(l_arm_mm, grid_mm)
    pad_w = max(0.3, snap_grid(pkg["width_mm"], grid_mm))
    gap = max(0.4, snap_grid(pkg["default_gap_mm"] if gap_mm is None else gap_mm, grid_mm))
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    # Solve stem_split & shunt pad_stem so the opposing shunt tee gap closely matches `gap`
    stem_split = snap_grid(max(0.2, 0.5 * gap + max(w50, wa) / 2.0 - w50 / 2.0 - wa / 2.0 + 0.2), grid_mm)
    raw_gap = 2.0 * (w50 / 2.0 + stem_split + wa / 2.0 - max(wa, w50) / 2.0 - 0.2)
    pad_stem = snap_grid(max(0.2, 0.2 + 0.5 * max(0.0, raw_gap - gap)), grid_mm)
    if stem_split < 0.2:
        raise ValueError("gap_mm too small for Wilkinson split geometry")

    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    components = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
        ComponentInstanceIR(id="split_in", pcell="tee", params={"w_in_mm": w50, "w_left_mm": wa, "w_right_mm": wa, "style": "split", "stem_mm": stem_split}),
        ComponentInstanceIR(id="bend_top_in", pcell="bend90", params={"width_mm": wa, "direction": "right"}),
        ComponentInstanceIR(id="bend_bot_in", pcell="bend90", params={"width_mm": wa, "direction": "left"}),
        ComponentInstanceIR(id="arm_top", pcell="straight", params={"length_mm": la, "width_mm": wa}),
        ComponentInstanceIR(id="arm_bot", pcell="straight", params={"length_mm": la, "width_mm": wa}),
        # Shunt tees at output bridge sized to physical EIA SMD pad width for clean R1 anchoring
        ComponentInstanceIR(id="pad_p2", pcell="tee", params={"w_in_mm": wa, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "right", "stem_mm": pad_stem}),
        ComponentInstanceIR(id="pad_p3", pcell="tee", params={"w_in_mm": wa, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "left", "stem_mm": pad_stem}),
        ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="feed3", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
    ]
    connections = [
        ConnectionIR(src="feed1.o2", dst="split_in.o1"),
        ConnectionIR(src="split_in.o2", dst="bend_top_in.o1"),
        ConnectionIR(src="split_in.o3", dst="bend_bot_in.o1"),
        ConnectionIR(src="bend_top_in.o2", dst="arm_top.o1"),
        ConnectionIR(src="bend_bot_in.o2", dst="arm_bot.o1"),
        ConnectionIR(src="arm_top.o2", dst="pad_p2.o1"),
        ConnectionIR(src="arm_bot.o2", dst="pad_p3.o1"),
        ConnectionIR(src="pad_p2.o3", dst="feed2.o1"),
        ConnectionIR(src="pad_p3.o3", dst="feed3.o1"),
    ]
    ports = [
        ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True),
        ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
        ExternalPortBindIR(name="P3", target="feed3.o2", port_type="lumped", extend_to_board_edge=True),
    ]
    resistors = [
        ResistorBindIR(name="R1", p1="pad_p2.o2", p2="pad_p3.o2", resistance_ohm=float(r_ohm), width_mm=pad_w, overlap_mm=0.2, smd_package=pkg_key),
    ]
    return PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        substrate=sub,
        components=components,
        connections=connections,
        ports=ports,
        resistors=resistors,
    )


def build_siw_bpf_graph(
    *,
    L_cav_mm: float,
    y_io_mm: float,
    y_mid_mm: float,
    w_taper_end_mm: float,
    n_cavities: int = 3,
    L_mid_mm: float | None = None,
    siw_width_mm: float = 12.6,
    w50_mm: float = 1.6,
    feed_l_mm: float = 4.0,
    taper_l_mm: float = 4.0,
    wall_pitch_mm: float = 0.95,
    wall_drill_mm: float = 0.5,
    iris_drill_mm: float = 0.6,
    siw_max_freq_ghz: float = 12.0,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a declarative multi-cavity inductive-post SIW bandpass filter on grid_mm."""
    L_end = snap_grid(L_cav_mm, grid_mm)
    L_mid = snap_grid(L_mid_mm if L_mid_mm is not None else L_end, grid_mm)
    y_io = snap_grid(y_io_mm, grid_mm)
    y_mid_iris = snap_grid(y_mid_mm, grid_mm)
    w_tap = snap_grid(w_taper_end_mm, grid_mm)
    siw_w = snap_grid(siw_width_mm, grid_mm)
    w50 = snap_grid(w50_mm, grid_mm)
    feed_l = max(1.0, snap_grid(feed_l_mm, grid_mm))
    tap_l = max(1.0, snap_grid(taper_l_mm, grid_mm))
    ncav = max(2, int(n_cavities))

    cav_lengths = [L_end, L_end] if ncav == 2 else [L_end] + [L_mid] * (ncav - 2) + [L_end]
    siw_l = snap_grid(4.0 + sum(cav_lengths), grid_mm)
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))

    x_siw0 = snap_grid(feed_l + tap_l, grid_mm)
    x_siw1 = snap_grid(x_siw0 + siw_l, grid_mm)
    y_wall = snap_grid(siw_w / 2.0 - 0.7, grid_mm)

    via_fences = [
        {
            "name": "SIW_Wall_Bot",
            "role": "siw_wall",
            "points": [[snap_grid(x_siw0 + 0.8, grid_mm), -y_wall], [snap_grid(x_siw1 - 0.8, grid_mm), -y_wall]],
            "pitch_mm": float(wall_pitch_mm),
            "drill_mm": float(wall_drill_mm),
            "solid": True,
            "siw_max_freq_ghz": float(siw_max_freq_ghz),
            "er": float(sub.er),
        },
        {
            "name": "SIW_Wall_Top",
            "role": "siw_wall",
            "points": [[snap_grid(x_siw0 + 0.8, grid_mm), y_wall], [snap_grid(x_siw1 - 0.8, grid_mm), y_wall]],
            "pitch_mm": float(wall_pitch_mm),
            "drill_mm": float(wall_drill_mm),
            "solid": True,
            "siw_max_freq_ghz": float(siw_max_freq_ghz),
            "er": float(sub.er),
        },
    ]

    vias: list[dict[str, Any]] = []
    x_cur = snap_grid(x_siw0 + 2.0, grid_mm)
    for k in range(ncav + 1):
        xk = snap_grid(x_cur, grid_mm)
        yk = y_io if (k == 0 or k == ncav) else y_mid_iris
        tag = "In" if k == 0 else ("Out" if k == ncav else (f"Mid{k}" if ncav > 2 else "Mid"))
        vias.append({"name": f"Iris_{tag}_Bot", "x": xk, "y": -yk, "drill_mm": float(iris_drill_mm), "solid": True})
        vias.append({"name": f"Iris_{tag}_Top", "x": xk, "y": yk, "drill_mm": float(iris_drill_mm), "solid": True})
        if k < ncav:
            x_cur = snap_grid(x_cur + cav_lengths[k], grid_mm)

    return PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        substrate=sub,
        components=[
            ComponentInstanceIR(id="f1", pcell="straight", params={"length_mm": feed_l, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
            ComponentInstanceIR(id="t1", pcell="taper", params={"length_mm": tap_l, "w1_mm": w50, "w2_mm": w_tap}),
            ComponentInstanceIR(id="siw", pcell="straight", params={"length_mm": siw_l, "width_mm": siw_w}),
            ComponentInstanceIR(id="t2", pcell="taper", params={"length_mm": tap_l, "w1_mm": w_tap, "w2_mm": w50}),
            ComponentInstanceIR(id="f2", pcell="straight", params={"length_mm": feed_l, "width_mm": w50}),
        ],
        connections=[
            ConnectionIR(src="f1.o2", dst="t1.o1"),
            ConnectionIR(src="t1.o2", dst="siw.o1"),
            ConnectionIR(src="siw.o2", dst="t2.o1"),
            ConnectionIR(src="t2.o2", dst="f2.o1"),
        ],
        ports=[
            ExternalPortBindIR(name="P1", target="f1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="f2.o2", port_type="lumped", extend_to_board_edge=True),
        ],
        vias=vias,
        via_fences=via_fences,
    )


def build_wilkinson_1to4_graph(
    *,
    w50_mm: float = 1.6,
    w70_mm: float = 0.9,
    l_arm_mm: float = 12.9,
    smd_package: str | None = "0603",
    r_ohm: float = 100.0,
    jog_v_mm: float = 3.2,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a 5-port 2-stage corporate 1-to-4 Wilkinson power divider with 3 EIA SMD resistors."""
    pkg_key = str(smd_package or "0603").strip().upper()
    if pkg_key not in SMD_PACKAGES:
        raise ValueError(f"Unsupported smd_package {smd_package!r}; expected one of {list(SMD_PACKAGES)}")
    pkg = SMD_PACKAGES[pkg_key]
    w50 = snap_grid(w50_mm, grid_mm)
    w70 = snap_grid(w70_mm, grid_mm)
    la = snap_grid(l_arm_mm, grid_mm)
    pad_w = max(0.3, snap_grid(pkg["width_mm"], grid_mm))
    gap = snap_grid(pkg["default_gap_mm"], grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    jv = max(2.2, snap_grid(jog_v_mm, grid_mm))

    stem_split = snap_grid(max(0.2, 0.5 * gap + max(w50, w70) / 2.0 - w50 / 2.0 - w70 / 2.0 + 0.2), grid_mm)
    raw_gap = 2.0 * (w50 / 2.0 + stem_split + w70 / 2.0 - max(w70, w50) / 2.0 - 0.2)
    pad_stem = snap_grid(max(0.2, 0.2 + 0.5 * max(0.0, raw_gap - gap)), grid_mm)

    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    comps = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
        ComponentInstanceIR(id="s1_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_split}),
        ComponentInstanceIR(id="s1_b_t", pcell="bend90", params={"width_mm": w70, "direction": "right"}),
        ComponentInstanceIR(id="s1_b_b", pcell="bend90", params={"width_mm": w70, "direction": "left"}),
        ComponentInstanceIR(id="s1_arm_t", pcell="straight", params={"length_mm": la, "width_mm": w70}),
        ComponentInstanceIR(id="s1_arm_b", pcell="straight", params={"length_mm": la, "width_mm": w70}),
        ComponentInstanceIR(id="s1_pad_t", pcell="tee", params={"w_in_mm": w70, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "right", "stem_mm": pad_stem}),
        ComponentInstanceIR(id="s1_pad_b", pcell="tee", params={"w_in_mm": w70, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "left", "stem_mm": pad_stem}),
        ComponentInstanceIR(id="jt_1", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
        ComponentInstanceIR(id="jt_b1", pcell="bend90", params={"width_mm": w50, "direction": "left"}),
        ComponentInstanceIR(id="jt_v", pcell="straight", params={"length_mm": jv, "width_mm": w50}),
        ComponentInstanceIR(id="jt_b2", pcell="bend90", params={"width_mm": w50, "direction": "right"}),
        ComponentInstanceIR(id="jb_1", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
        ComponentInstanceIR(id="jb_b1", pcell="bend90", params={"width_mm": w50, "direction": "right"}),
        ComponentInstanceIR(id="jb_v", pcell="straight", params={"length_mm": jv, "width_mm": w50}),
        ComponentInstanceIR(id="jb_b2", pcell="bend90", params={"width_mm": w50, "direction": "left"}),
    ]
    conns = [
        ConnectionIR(src="feed1.o2", dst="s1_split.o1"),
        ConnectionIR(src="s1_split.o2", dst="s1_b_t.o1"),
        ConnectionIR(src="s1_split.o3", dst="s1_b_b.o1"),
        ConnectionIR(src="s1_b_t.o2", dst="s1_arm_t.o1"),
        ConnectionIR(src="s1_b_b.o2", dst="s1_arm_b.o1"),
        ConnectionIR(src="s1_arm_t.o2", dst="s1_pad_t.o1"),
        ConnectionIR(src="s1_arm_b.o2", dst="s1_pad_b.o1"),
        ConnectionIR(src="s1_pad_t.o3", dst="jt_1.o1"),
        ConnectionIR(src="jt_1.o2", dst="jt_b1.o1"),
        ConnectionIR(src="jt_b1.o2", dst="jt_v.o1"),
        ConnectionIR(src="jt_v.o2", dst="jt_b2.o1"),
        ConnectionIR(src="s1_pad_b.o3", dst="jb_1.o1"),
        ConnectionIR(src="jb_1.o2", dst="jb_b1.o1"),
        ConnectionIR(src="jb_b1.o2", dst="jb_v.o1"),
        ConnectionIR(src="jb_v.o2", dst="jb_b2.o1"),
    ]
    resistors = [
        ResistorBindIR(name="R1", p1="s1_pad_t.o2", p2="s1_pad_b.o2", resistance_ohm=float(r_ohm), width_mm=pad_w, overlap_mm=0.2, smd_package=pkg_key),
    ]
    ports = [ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True)]

    for tag, jog_out, rname, p_a, p_b in [
        ("s2t", "jt_b2.o2", "R2", "P2", "P3"),
        ("s2b", "jb_b2.o2", "R3", "P4", "P5"),
    ]:
        comps.extend([
            ComponentInstanceIR(id=f"{tag}_in", pcell="straight", params={"length_mm": 1.5, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_split}),
            ComponentInstanceIR(id=f"{tag}_bt", pcell="bend90", params={"width_mm": w70, "direction": "right"}),
            ComponentInstanceIR(id=f"{tag}_bb", pcell="bend90", params={"width_mm": w70, "direction": "left"}),
            ComponentInstanceIR(id=f"{tag}_at", pcell="straight", params={"length_mm": la, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_ab", pcell="straight", params={"length_mm": la, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_pt", pcell="tee", params={"w_in_mm": w70, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "right", "stem_mm": pad_stem}),
            ComponentInstanceIR(id=f"{tag}_pb", pcell="tee", params={"w_in_mm": w70, "w_left_mm": pad_w, "w_right_mm": w50, "style": "shunt", "direction": "left", "stem_mm": pad_stem}),
            ComponentInstanceIR(id=f"{tag}_ft", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_fb", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src=jog_out, dst=f"{tag}_in.o1"),
            ConnectionIR(src=f"{tag}_in.o2", dst=f"{tag}_split.o1"),
            ConnectionIR(src=f"{tag}_split.o2", dst=f"{tag}_bt.o1"),
            ConnectionIR(src=f"{tag}_split.o3", dst=f"{tag}_bb.o1"),
            ConnectionIR(src=f"{tag}_bt.o2", dst=f"{tag}_at.o1"),
            ConnectionIR(src=f"{tag}_bb.o2", dst=f"{tag}_ab.o1"),
            ConnectionIR(src=f"{tag}_at.o2", dst=f"{tag}_pt.o1"),
            ConnectionIR(src=f"{tag}_ab.o2", dst=f"{tag}_pb.o1"),
            ConnectionIR(src=f"{tag}_pt.o3", dst=f"{tag}_ft.o1"),
            ConnectionIR(src=f"{tag}_pb.o3", dst=f"{tag}_fb.o1"),
        ])
        resistors.append(
            ResistorBindIR(name=rname, p1=f"{tag}_pt.o2", p2=f"{tag}_pb.o2", resistance_ohm=float(r_ohm), width_mm=pad_w, overlap_mm=0.2, smd_package=pkg_key)
        )
        ports.extend([
            ExternalPortBindIR(name=p_a, target=f"{tag}_ft.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name=p_b, target=f"{tag}_fb.o2", port_type="lumped", extend_to_board_edge=True),
        ])

    return PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=ports,
        resistors=resistors,
    )


def build_coupled_line_bpf_graph(
    *,
    section_widths_mm: list[float],
    section_gaps_mm: list[float],
    section_lengths_mm: list[float],
    w50_mm: float = 1.6,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a staggered parallel edge-coupled quarter-wave microstrip bandpass filter."""
    n_sec = len(section_widths_mm)
    if n_sec < 2 or len(section_gaps_mm) != n_sec or len(section_lengths_mm) != n_sec:
        raise ValueError("Require matching lists with >= 2 coupled sections for section_widths_mm/gaps/lengths")
    w50 = snap_grid(w50_mm, grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))

    comps = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
    ]
    conns: list[ConnectionIR] = []
    prev_port = "feed1.o2"
    for k in range(n_sec):
        wk = max(0.2, snap_grid(section_widths_mm[k], grid_mm))
        gk = max(0.2, snap_grid(section_gaps_mm[k], grid_mm))
        lk = max(1.0, snap_grid(section_lengths_mm[k], grid_mm))
        cid = f"sec_{k}"
        comps.append(ComponentInstanceIR(id=cid, pcell="coupled_line", params={"length_mm": lk, "width_mm": wk, "gap_mm": gk}))
        conns.append(ConnectionIR(src=prev_port, dst=f"{cid}.o4"))
        prev_port = f"{cid}.o2"
    comps.append(ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}))
    conns.append(ConnectionIR(src=prev_port, dst="feed2.o1"))

    return PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        allow_em_coupling=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[
            ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )


def build_hairpin_bpf_graph(
    *,
    n_resonators: int = 3,
    res_length_mm: float = 11.6,
    res_width_mm: float = 0.8,
    arm_gap_mm: float = 1.0,
    coupling_gaps_mm: list[float] | None = None,
    tap_offset_mm: float = 3.2,
    w50_mm: float = 1.6,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build an N-resonator alternating U-shaped microstrip hairpin BPF with tapped 50-ohm feeds."""
    n_res = max(2, int(n_resonators))
    rw = max(0.2, snap_grid(res_width_mm, grid_mm))
    ag = max(0.3, snap_grid(arm_gap_mm, grid_mm))
    leg_l = max(4.0, snap_grid(res_length_mm, grid_mm))
    w50 = snap_grid(w50_mm, grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    tap_off = snap_grid(tap_offset_mm, grid_mm)
    if tap_off < w50 / 2.0 + rw / 2.0 + 0.2 or tap_off > leg_l - w50 / 2.0 - 0.2:
        raise ValueError(f"tap_offset_mm={tap_off} outside usable hairpin leg span [{w50 / 2.0 + rw / 2.0 + 0.2:.2f}, {leg_l - w50 / 2.0 - 0.2:.2f}]")

    gaps = [max(0.2, snap_grid(g, grid_mm)) for g in (coupling_gaps_mm or [0.4] * (n_res - 1))]
    if len(gaps) != n_res - 1:
        raise ValueError(f"coupling_gaps_mm must have {n_res - 1} entries for n_resonators={n_res}")

    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    comps: list[ComponentInstanceIR] = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}, anchor={"x": 0.0, "y": tap_off, "angle_deg": 0.0}),
    ]
    conns: list[ConnectionIR] = []

    arm_span = snap_grid(leg_l - rw / 2.0, grid_mm)
    len_tap_bot = snap_grid(tap_off - w50 / 2.0 - rw / 2.0, grid_mm)
    len_tap_top = snap_grid(leg_l - (tap_off + w50 / 2.0), grid_mm)
    if min(arm_span, len_tap_bot, len_tap_top) < 0.2:
        raise ValueError("Hairpin leg dimensions too small for clean tap & bend assembly")

    # Resonator 0 (leftmost, U opens +Y, spine at y=0, tapped on left leg by feed1.o2)
    comps.extend([
        ComponentInstanceIR(id="r0_tap", pcell="tee", params={"w_in_mm": rw, "w_left_mm": w50, "w_right_mm": rw, "style": "shunt", "direction": "left", "stem_mm": 0.0}),
        ComponentInstanceIR(id="r0_topL", pcell="straight", params={"length_mm": len_tap_top, "width_mm": rw}),
        ComponentInstanceIR(id="r0_botL", pcell="straight", params={"length_mm": len_tap_bot, "width_mm": rw}),
        ComponentInstanceIR(id="r0_b1", pcell="bend90", params={"width_mm": rw, "direction": "left"}),
        ComponentInstanceIR(id="r0_spine", pcell="straight", params={"length_mm": ag, "width_mm": rw}),
        ComponentInstanceIR(id="r0_b2", pcell="bend90", params={"width_mm": rw, "direction": "left"}),
        ComponentInstanceIR(id="r0_armR", pcell="straight", params={"length_mm": arm_span, "width_mm": rw}),
    ])
    conns.extend([
        ConnectionIR(src="feed1.o2", dst="r0_tap.o2"),
        ConnectionIR(src="r0_tap.o3", dst="r0_topL.o1"),
        ConnectionIR(src="r0_tap.o1", dst="r0_botL.o1"),
        ConnectionIR(src="r0_botL.o2", dst="r0_b1.o1"),
        ConnectionIR(src="r0_b1.o2", dst="r0_spine.o1"),
        ConnectionIR(src="r0_spine.o2", dst="r0_b2.o1"),
        ConnectionIR(src="r0_b2.o2", dst="r0_armR.o1"),
    ])

    w_u = 2.0 * rw + ag
    x_left_cur = fl + rw / 2.0
    for k in range(1, n_res):
        x_left_cur = round(x_left_cur + w_u - rw + gaps[k - 1] + rw, 6)
        # Copper outer-edge start x = fl + sum(w_u + gap) -> left leg centerline = + rw/2
        x_lk = snap_grid(fl + sum(w_u + gaps[j] for j in range(k)) + rw / 2.0, grid_mm)
        opens_up = (k % 2 == 0)
        is_last = (k == n_res - 1)
        pfx = f"r{k}"
        if opens_up:
            comps.append(ComponentInstanceIR(id=f"{pfx}_armL", pcell="straight", params={"length_mm": arm_span, "width_mm": rw}, anchor={"x": x_lk, "y": leg_l, "angle_deg": 270.0}))
            comps.extend([
                ComponentInstanceIR(id=f"{pfx}_b1", pcell="bend90", params={"width_mm": rw, "direction": "left"}),
                ComponentInstanceIR(id=f"{pfx}_spine", pcell="straight", params={"length_mm": ag, "width_mm": rw}),
                ComponentInstanceIR(id=f"{pfx}_b2", pcell="bend90", params={"width_mm": rw, "direction": "left"}),
            ])
            conns.extend([
                ConnectionIR(src=f"{pfx}_armL.o2", dst=f"{pfx}_b1.o1"),
                ConnectionIR(src=f"{pfx}_b1.o2", dst=f"{pfx}_spine.o1"),
                ConnectionIR(src=f"{pfx}_spine.o2", dst=f"{pfx}_b2.o1"),
            ])
            if is_last:
                comps.extend([
                    ComponentInstanceIR(id=f"{pfx}_botR", pcell="straight", params={"length_mm": len_tap_bot, "width_mm": rw}),
                    ComponentInstanceIR(id=f"{pfx}_tap", pcell="tee", params={"w_in_mm": rw, "w_left_mm": w50, "w_right_mm": rw, "style": "shunt", "direction": "right", "stem_mm": 0.0}),
                    ComponentInstanceIR(id=f"{pfx}_topR", pcell="straight", params={"length_mm": len_tap_top, "width_mm": rw}),
                    ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
                ])
                conns.extend([
                    ConnectionIR(src=f"{pfx}_b2.o2", dst=f"{pfx}_botR.o1"),
                    ConnectionIR(src=f"{pfx}_botR.o2", dst=f"{pfx}_tap.o1"),
                    ConnectionIR(src=f"{pfx}_tap.o3", dst=f"{pfx}_topR.o1"),
                    ConnectionIR(src=f"{pfx}_tap.o2", dst="feed2.o1"),
                ])
            else:
                comps.append(ComponentInstanceIR(id=f"{pfx}_armR", pcell="straight", params={"length_mm": arm_span, "width_mm": rw}))
                conns.append(ConnectionIR(src=f"{pfx}_b2.o2", dst=f"{pfx}_armR.o1"))
        else:
            # Inverted U: spine at top (y = leg_l), opens down to y = 0
            comps.append(ComponentInstanceIR(id=f"{pfx}_armL", pcell="straight", params={"length_mm": arm_span, "width_mm": rw}, anchor={"x": x_lk, "y": 0.0, "angle_deg": 90.0}))
            comps.extend([
                ComponentInstanceIR(id=f"{pfx}_b1", pcell="bend90", params={"width_mm": rw, "direction": "right"}),
                ComponentInstanceIR(id=f"{pfx}_spine", pcell="straight", params={"length_mm": ag, "width_mm": rw}),
                ComponentInstanceIR(id=f"{pfx}_b2", pcell="bend90", params={"width_mm": rw, "direction": "right"}),
            ])
            conns.extend([
                ConnectionIR(src=f"{pfx}_armL.o2", dst=f"{pfx}_b1.o1"),
                ConnectionIR(src=f"{pfx}_b1.o2", dst=f"{pfx}_spine.o1"),
                ConnectionIR(src=f"{pfx}_spine.o2", dst=f"{pfx}_b2.o1"),
            ])
            if is_last:
                # Going DOWN from y = leg_l - rw/2; tap offset measured down from spine (leg_l - tap_off)
                comps.extend([
                    ComponentInstanceIR(id=f"{pfx}_topR", pcell="straight", params={"length_mm": len_tap_bot, "width_mm": rw}),
                    ComponentInstanceIR(id=f"{pfx}_tap", pcell="tee", params={"w_in_mm": rw, "w_left_mm": w50, "w_right_mm": rw, "style": "shunt", "direction": "left", "stem_mm": 0.0}),
                    ComponentInstanceIR(id=f"{pfx}_botR", pcell="straight", params={"length_mm": len_tap_top, "width_mm": rw}),
                    ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
                ])
                conns.extend([
                    ConnectionIR(src=f"{pfx}_b2.o2", dst=f"{pfx}_topR.o1"),
                    ConnectionIR(src=f"{pfx}_topR.o2", dst=f"{pfx}_tap.o1"),
                    ConnectionIR(src=f"{pfx}_tap.o3", dst=f"{pfx}_botR.o1"),
                    ConnectionIR(src=f"{pfx}_tap.o2", dst="feed2.o1"),
                ])
            else:
                comps.append(ComponentInstanceIR(id=f"{pfx}_armR", pcell="straight", params={"length_mm": arm_span, "width_mm": rw}))
                conns.append(ConnectionIR(src=f"{pfx}_b2.o2", dst=f"{pfx}_armR.o1"))

    return PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        allow_em_coupling=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[
            ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )


def build_unequal_wilkinson_graph(
    *,
    w50_mm: float = 1.6,
    w_arm_hi_mm: float = 0.6,
    w_arm_lo_mm: float = 1.2,
    l_arm_mm: float = 13.0,
    r_ohm: float = 120.0,
    w_match_hi_mm: float | None = None,
    w_match_lo_mm: float | None = None,
    l_match_mm: float = 0.0,
    smd_package: str | None = "0603",
    gap_mm: float | None = None,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build an unequal-split 3-port Wilkinson divider with distinct arm widths & optional output transformers."""
    pkg_key = str(smd_package or "0603").strip().upper()
    if pkg_key not in SMD_PACKAGES:
        raise ValueError(f"Unsupported smd_package {smd_package!r}; expected one of {list(SMD_PACKAGES)}")
    pkg = SMD_PACKAGES[pkg_key]
    w50 = snap_grid(w50_mm, grid_mm)
    whi = max(0.2, snap_grid(w_arm_hi_mm, grid_mm))
    wlo = max(0.2, snap_grid(w_arm_lo_mm, grid_mm))
    la_hi = snap_grid(l_arm_mm, grid_mm)
    la_lo = snap_grid(l_arm_mm + 0.5 * (whi - wlo), grid_mm)
    pad_w = max(0.3, snap_grid(pkg["width_mm"], grid_mm))
    gap = max(0.4, snap_grid(pkg["default_gap_mm"] if gap_mm is None else gap_mm, grid_mm))
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))

    w_avg = 0.5 * (whi + wlo)
    stem_split = snap_grid(max(0.2, 0.5 * gap + max(w50, w_avg) / 2.0 - w50 / 2.0 - w_avg / 2.0 + 0.2), grid_mm)
    raw_gap = 2.0 * (w50 / 2.0 + stem_split + w_avg / 2.0 - max(w_avg, w50) / 2.0 - 0.2)
    pad_stem = snap_grid(max(0.2, 0.2 + 0.5 * max(0.0, raw_gap - gap)), grid_mm)

    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    lm = snap_grid(l_match_mm, grid_mm)
    wm_hi = snap_grid(w_match_hi_mm if w_match_hi_mm is not None else w50, grid_mm)
    wm_lo = snap_grid(w_match_lo_mm if w_match_lo_mm is not None else w50, grid_mm)

    comps = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
        ComponentInstanceIR(id="split_in", pcell="tee", params={"w_in_mm": w50, "w_left_mm": whi, "w_right_mm": wlo, "style": "split", "stem_mm": stem_split}),
        ComponentInstanceIR(id="bend_top", pcell="bend90", params={"width_mm": whi, "direction": "right"}),
        ComponentInstanceIR(id="bend_bot", pcell="bend90", params={"width_mm": wlo, "direction": "left"}),
        ComponentInstanceIR(id="arm_top", pcell="straight", params={"length_mm": la_hi, "width_mm": whi}),
        ComponentInstanceIR(id="arm_bot", pcell="straight", params={"length_mm": la_lo, "width_mm": wlo}),
        ComponentInstanceIR(id="pad_p2", pcell="tee", params={"w_in_mm": whi, "w_left_mm": pad_w, "w_right_mm": wm_hi if lm > 0.2 else w50, "style": "shunt", "direction": "right", "stem_mm": pad_stem}),
        ComponentInstanceIR(id="pad_p3", pcell="tee", params={"w_in_mm": wlo, "w_left_mm": pad_w, "w_right_mm": wm_lo if lm > 0.2 else w50, "style": "shunt", "direction": "left", "stem_mm": pad_stem}),
    ]
    conns = [
        ConnectionIR(src="feed1.o2", dst="split_in.o1"),
        ConnectionIR(src="split_in.o2", dst="bend_top.o1"),
        ConnectionIR(src="split_in.o3", dst="bend_bot.o1"),
        ConnectionIR(src="bend_top.o2", dst="arm_top.o1"),
        ConnectionIR(src="bend_bot.o2", dst="arm_bot.o1"),
        ConnectionIR(src="arm_top.o2", dst="pad_p2.o1"),
        ConnectionIR(src="arm_bot.o2", dst="pad_p3.o1"),
    ]
    if lm > 0.2:
        comps.extend([
            ComponentInstanceIR(id="m_hi", pcell="straight", params={"length_mm": lm, "width_mm": wm_hi}),
            ComponentInstanceIR(id="m_lo", pcell="straight", params={"length_mm": lm, "width_mm": wm_lo}),
            ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
            ComponentInstanceIR(id="feed3", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src="pad_p2.o3", dst="m_hi.o1"),
            ConnectionIR(src="m_hi.o2", dst="feed2.o1"),
            ConnectionIR(src="pad_p3.o3", dst="m_lo.o1"),
            ConnectionIR(src="m_lo.o2", dst="feed3.o1"),
        ])
    else:
        comps.extend([
            ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
            ComponentInstanceIR(id="feed3", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src="pad_p2.o3", dst="feed2.o1"),
            ConnectionIR(src="pad_p3.o3", dst="feed3.o1"),
        ])

    return PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[
            ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P3", target="feed3.o2", port_type="lumped", extend_to_board_edge=True),
        ],
        resistors=[
            ResistorBindIR(name="R1", p1="pad_p2.o2", p2="pad_p3.o2", resistance_ohm=float(r_ohm), width_mm=pad_w, overlap_mm=0.2, smd_package=pkg_key),
        ],
    )
