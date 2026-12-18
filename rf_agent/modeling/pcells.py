"""Port-snapping RF Planar Parametric Cell (PCell) library & canonical topology graph builders."""
from __future__ import annotations

import math
from typing import Any, Callable

from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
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


_C_MM_GHZ = 299.792458


def _ms_line_dims(
    z0_ohm: float,
    freq_ghz: float,
    sub: SubstrateSpecIR,
    grid_mm: float = 0.1,
) -> tuple[float, float, float]:
    """Closed-form Hammerstad-Jensen microstrip width (mm), guided wavelength (mm), and eps_eff."""
    er = max(1.0, float(sub.er))
    h = max(0.05, float(sub.height_mm))
    t_cu = max(0.0, float(sub.copper_thickness_mm))
    z0 = max(10.0, float(z0_ohm))
    f0 = max(0.1, float(freq_ghz))

    a_val = (z0 / 60.0) * math.sqrt((er + 1.0) / 2.0) + ((er - 1.0) / (er + 1.0)) * (0.23 + 0.11 / er)
    b_val = (376.73 * math.pi) / (2.0 * z0 * math.sqrt(er))
    if a_val > 1.52:
        wh = 8.0 * math.exp(a_val) / max(math.exp(2.0 * a_val) - 2.0, 1e-6)
    else:
        wh = (2.0 / math.pi) * (
            b_val
            - 1.0
            - math.log(max(2.0 * b_val - 1.0, 1.001))
            + ((er - 1.0) / (2.0 * er)) * (math.log(max(b_val - 1.0, 1.001)) + 0.39 - 0.61 / er)
        )
    w = max(0.2, snap_grid(wh * h - 0.5 * t_cu, grid_mm))
    u = max(w / h, 0.05)
    a_u = 1.0 + (1.0 / 49.0) * math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    b_er = 0.564 * ((er - 0.9) / max(er + 3.0, 1.0)) ** 0.053
    er_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) * (1.0 + 10.0 / u) ** (-a_u * b_er)
    lg = _C_MM_GHZ / (f0 * math.sqrt(max(er_eff, 1.0)))
    return w, round(lg, 4), round(er_eff, 4)


def _ms_open_end_dl(w_mm: float, sub: SubstrateSpecIR, er_eff: float) -> float:
    h = max(0.05, float(sub.height_mm))
    u = max(float(w_mm) / h, 0.05)
    return 0.412 * h * ((er_eff + 0.3) / max(er_eff - 0.258, 0.1)) * ((u + 0.264) / (u + 0.8))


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


def pcell_rat_race_ring(
    radius_mm: float,
    ring_width_mm: float,
    stub_width_mm: float = 1.6,
    stub_len_mm: float = 1.5,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    """Circular 1.5-lambda rat-race ring centered at (0,0) with flush 60/60/60/180-deg ports."""
    r = float(radius_mm)
    wr = float(ring_width_mm)
    ws = float(stub_width_mm)
    sl = max(0.6, float(stub_len_mm))
    if r <= wr + 0.5 or wr <= 0.1 or ws <= 0.1:
        raise ValueError(f"Invalid rat_race_ring dimensions R={r}, wr={wr}, ws={ws}")

    outer = Point(0.0, 0.0).buffer(r + wr / 2.0, quad_segs=24)
    inner = Point(0.0, 0.0).buffer(max(0.2, r - wr / 2.0), quad_segs=24)
    annulus = outer.difference(inner)

    ov = 0.2 * wr
    arm_1 = box(-(r + sl), -ws / 2.0, -(r - ov), ws / 2.0)
    arm_4 = box(r - ov, -ws / 2.0, r + sl, ws / 2.0)

    x60 = snap_grid(0.5 * r, 0.1)
    y60 = math.sqrt(3.0) * 0.5 * r
    y_top = snap_grid(r + wr / 2.0 + sl, 0.1)
    arm_2 = box(-x60 - ws / 2.0, 0.88 * y60, -x60 + ws / 2.0, y_top)
    arm_3 = box(x60 - ws / 2.0, 0.88 * y60, x60 + ws / 2.0, y_top)

    polys = _poly_union_list([annulus, arm_1, arm_2, arm_3, arm_4])
    ports = {
        "o1": PortAnchor(name="o1", x=round(-(r + sl), 6), y=0.0, angle_deg=180.0, width_mm=ws, layer=layer),
        "o2": PortAnchor(name="o2", x=round(-x60, 6), y=round(y_top, 6), angle_deg=90.0, width_mm=ws, layer=layer),
        "o3": PortAnchor(name="o3", x=round(x60, 6), y=round(y_top, 6), angle_deg=90.0, width_mm=ws, layer=layer),
        "o4": PortAnchor(name="o4", x=round(r + sl, 6), y=0.0, angle_deg=0.0, width_mm=ws, layer=layer),
    }
    return polys, ports


def pcell_siw_coupler_body(
    length_mm: float,
    width_mm: float,
    y_ch_mm: float,
    port_width_mm: float,
    layer: str = "SignalCopper",
) -> tuple[list[Polygon], dict[str, PortAnchor]]:
    """Rectangular dual-SIW coupling body with 4 channel-aligned ports (o1_t, o1_b, o2_t, o2_b)."""
    l = float(length_mm)
    w = float(width_mm)
    yc = float(y_ch_mm)
    pw = float(port_width_mm)
    if l <= 0.0 or w <= 0.0 or yc <= 0.0 or yc + 0.5 * pw > 0.5 * w + 1e-6:
        raise ValueError("Invalid siw_coupler_body dimensions")
    poly = box(0.0, -w / 2.0, l, w / 2.0)
    ports = {
        "o1_t": PortAnchor(name="o1_t", x=0.0, y=yc, angle_deg=180.0, width_mm=pw, layer=layer),
        "o1_b": PortAnchor(name="o1_b", x=0.0, y=-yc, angle_deg=180.0, width_mm=pw, layer=layer),
        "o2_t": PortAnchor(name="o2_t", x=l, y=yc, angle_deg=0.0, width_mm=pw, layer=layer),
        "o2_b": PortAnchor(name="o2_b", x=l, y=-yc, angle_deg=0.0, width_mm=pw, layer=layer),
    }
    return [poly], ports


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
    "rat_race_ring": pcell_rat_race_ring,
    "siw_coupler_body": pcell_siw_coupler_body,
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
    attach_sma_connectors: bool = False,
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
        attach_sma_connectors=bool(attach_sma_connectors),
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
    f0_ghz: float | None = None,
    w50_mm: float | None = None,
    w70_mm: float | None = None,
    l_arm_mm: float | None = None,
    smd_package: str | None = "0603",
    r_ohm: float = 100.0,
    jog_v_mm: float = 3.2,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a 5-port 2-stage corporate 1-to-4 Wilkinson power divider with 3 EIA SMD resistors."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    if f0_ghz is not None:
        w50_a, _, _ = _ms_line_dims(50.0, float(f0_ghz), sub, grid_mm=grid_mm)
        w70_a, lg70, _ = _ms_line_dims(70.71, float(f0_ghz), sub, grid_mm=grid_mm)
        w50_use = w50_a if w50_mm is None else float(w50_mm)
        w70_use = w70_a if w70_mm is None else float(w70_mm)
        la_use = max(2.0, snap_grid(0.25 * lg70 - 0.5 * w70_use, grid_mm)) if l_arm_mm is None else float(l_arm_mm)
    else:
        w50_use = 1.6 if w50_mm is None else float(w50_mm)
        w70_use = 0.9 if w70_mm is None else float(w70_mm)
        la_use = 12.9 if l_arm_mm is None else float(l_arm_mm)

    pkg_key = str(smd_package or "0603").strip().upper()
    if pkg_key not in SMD_PACKAGES:
        raise ValueError(f"Unsupported smd_package {smd_package!r}; expected one of {list(SMD_PACKAGES)}")
    pkg = SMD_PACKAGES[pkg_key]
    w50 = snap_grid(w50_use, grid_mm)
    w70 = snap_grid(w70_use, grid_mm)
    la = snap_grid(la_use, grid_mm)
    pad_w = max(0.3, snap_grid(pkg["width_mm"], grid_mm))
    gap = snap_grid(pkg["default_gap_mm"], grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    jv = max(6.0 if attach_sma_connectors else 2.2, snap_grid(jog_v_mm, grid_mm))

    stem_split = snap_grid(max(0.2, 0.5 * gap + max(w50, w70) / 2.0 - w50 / 2.0 - w70 / 2.0 + 0.2), grid_mm)
    raw_gap = 2.0 * (w50 / 2.0 + stem_split + w70 / 2.0 - max(w70, w50) / 2.0 - 0.2)
    pad_stem = snap_grid(max(0.2, 0.2 + 0.5 * max(0.0, raw_gap - gap)), grid_mm)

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
        ])
        resistors.append(
            ResistorBindIR(name=rname, p1=f"{tag}_pt.o2", p2=f"{tag}_pb.o2", resistance_ohm=float(r_ohm), width_mm=pad_w, overlap_mm=0.2, smd_package=pkg_key)
        )
        if attach_sma_connectors:
            # Equal-length symmetric 50-ohm output fanouts for >=5.8 mm SMA barrel clearance
            comps.extend([
                ComponentInstanceIR(id=f"{tag}_ft0", pcell="straight", params={"length_mm": 1.0, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_ftb1", pcell="bend90", params={"width_mm": w50, "direction": "left"}),
                ComponentInstanceIR(id=f"{tag}_ftv", pcell="straight", params={"length_mm": 2.0, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_ftb2", pcell="bend90", params={"width_mm": w50, "direction": "right"}),
                ComponentInstanceIR(id=f"{tag}_ft", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_fb0", pcell="straight", params={"length_mm": 1.0, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_fbb1", pcell="bend90", params={"width_mm": w50, "direction": "right"}),
                ComponentInstanceIR(id=f"{tag}_fbv", pcell="straight", params={"length_mm": 2.0, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_fbb2", pcell="bend90", params={"width_mm": w50, "direction": "left"}),
                ComponentInstanceIR(id=f"{tag}_fb", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
            ])
            conns.extend([
                ConnectionIR(src=f"{tag}_pt.o3", dst=f"{tag}_ft0.o1"),
                ConnectionIR(src=f"{tag}_ft0.o2", dst=f"{tag}_ftb1.o1"),
                ConnectionIR(src=f"{tag}_ftb1.o2", dst=f"{tag}_ftv.o1"),
                ConnectionIR(src=f"{tag}_ftv.o2", dst=f"{tag}_ftb2.o1"),
                ConnectionIR(src=f"{tag}_ftb2.o2", dst=f"{tag}_ft.o1"),
                ConnectionIR(src=f"{tag}_pb.o3", dst=f"{tag}_fb0.o1"),
                ConnectionIR(src=f"{tag}_fb0.o2", dst=f"{tag}_fbb1.o1"),
                ConnectionIR(src=f"{tag}_fbb1.o2", dst=f"{tag}_fbv.o1"),
                ConnectionIR(src=f"{tag}_fbv.o2", dst=f"{tag}_fbb2.o1"),
                ConnectionIR(src=f"{tag}_fbb2.o2", dst=f"{tag}_fb.o1"),
            ])
        else:
            comps.extend([
                ComponentInstanceIR(id=f"{tag}_ft", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
                ComponentInstanceIR(id=f"{tag}_fb", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
            ])
            conns.extend([
                ConnectionIR(src=f"{tag}_pt.o3", dst=f"{tag}_ft.o1"),
                ConnectionIR(src=f"{tag}_pb.o3", dst=f"{tag}_fb.o1"),
            ])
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
    section_widths_mm: list[float] | None = None,
    section_gaps_mm: list[float] | None = None,
    section_lengths_mm: list[float] | None = None,
    f0_ghz: float | None = None,
    n_sections: int = 3,
    fbw: float = 0.10,
    w50_mm: float | None = None,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a staggered parallel edge-coupled quarter-wave microstrip bandpass filter."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    if f0_ghz is not None:
        w50_a, lg50, er_eff = _ms_line_dims(50.0, float(f0_ghz), sub, grid_mm=grid_mm)
        w50_use = w50_a if w50_mm is None else float(w50_mm)
        nsec = max(2, int(n_sections))
        if section_widths_mm is None:
            w_edge = max(0.3, snap_grid(0.55 * w50_use, grid_mm))
            w_mid = max(0.3, snap_grid(0.85 * w50_use, grid_mm))
            section_widths_mm = [w_edge if (k == 0 or k == nsec - 1) else w_mid for k in range(nsec)]
        if section_gaps_mm is None:
            g_edge = max(0.2, snap_grid(0.30 * float(sub.height_mm), grid_mm))
            g_mid = max(0.2, snap_grid(0.80 * float(sub.height_mm) * max(0.05, 0.10 / max(fbw, 0.03)), grid_mm))
            section_gaps_mm = [g_edge if (k == 0 or k == nsec - 1) else g_mid for k in range(nsec)]
        if section_lengths_mm is None:
            dl = _ms_open_end_dl(w50_use, sub, er_eff)
            l_q = max(1.5, snap_grid(0.25 * lg50 - dl, grid_mm))
            section_lengths_mm = [l_q] * nsec
    else:
        w50_use = 1.6 if w50_mm is None else float(w50_mm)
    if section_widths_mm is None or section_gaps_mm is None or section_lengths_mm is None:
        raise ValueError("Provide section_widths_mm/gaps/lengths OR specify f0_ghz for auto-synthesis")

    n_sec = len(section_widths_mm)
    if n_sec < 2 or len(section_gaps_mm) != n_sec or len(section_lengths_mm) != n_sec:
        raise ValueError("Require matching lists with >= 2 coupled sections for section_widths_mm/gaps/lengths")
    w50 = snap_grid(w50_use, grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))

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
    f0_ghz: float | None = None,
    n_resonators: int = 3,
    res_length_mm: float | None = None,
    res_width_mm: float | None = None,
    arm_gap_mm: float = 1.0,
    coupling_gaps_mm: list[float] | None = None,
    tap_offset_mm: float | None = None,
    w50_mm: float | None = None,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build an N-resonator alternating U-shaped microstrip hairpin BPF with tapped 50-ohm feeds."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    n_res = max(2, int(n_resonators))
    ag = max(0.3, snap_grid(arm_gap_mm, grid_mm))
    if f0_ghz is not None:
        w50_a, _, _ = _ms_line_dims(50.0, float(f0_ghz), sub, grid_mm=grid_mm)
        rw_a, lg_r, _ = _ms_line_dims(75.0, float(f0_ghz), sub, grid_mm=grid_mm)
        w50_use = w50_a if w50_mm is None else float(w50_mm)
        rw_use = min(w50_use, max(0.3, rw_a)) if res_width_mm is None else float(res_width_mm)
        leg_use = max(4.0, snap_grid(0.5 * (0.5 * lg_r - ag - 0.8 * rw_use), grid_mm)) if res_length_mm is None else float(res_length_mm)
        tap_use = max(w50_use / 2.0 + rw_use / 2.0 + 0.3, snap_grid(0.28 * leg_use, grid_mm)) if tap_offset_mm is None else float(tap_offset_mm)
    else:
        w50_use = 1.6 if w50_mm is None else float(w50_mm)
        rw_use = 0.8 if res_width_mm is None else float(res_width_mm)
        leg_use = 11.6 if res_length_mm is None else float(res_length_mm)
        tap_use = 3.2 if tap_offset_mm is None else float(tap_offset_mm)

    rw = max(0.2, snap_grid(rw_use, grid_mm))
    leg_l = max(4.0, snap_grid(leg_use, grid_mm))
    w50 = snap_grid(w50_use, grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    tap_off = snap_grid(tap_use, grid_mm)
    if tap_off < w50 / 2.0 + rw / 2.0 + 0.2 or tap_off > leg_l - w50 / 2.0 - 0.2:
        raise ValueError(f"tap_offset_mm={tap_off} outside usable hairpin leg span [{w50 / 2.0 + rw / 2.0 + 0.2:.2f}, {leg_l - w50 / 2.0 - 0.2:.2f}]")

    gaps = [max(0.2, snap_grid(g, grid_mm)) for g in (coupling_gaps_mm or [0.4] * (n_res - 1))]
    if len(gaps) != n_res - 1:
        raise ValueError(f"coupling_gaps_mm must have {n_res - 1} entries for n_resonators={n_res}")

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


def build_rat_race_graph(
    *,
    f0_ghz: float = 3.5,
    w50_mm: float | None = None,
    w_ring_mm: float | None = None,
    radius_mm: float | None = None,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a 4-port 180-deg rat-race ring hybrid with 60/60/60/180-deg orthogonal port feeds."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    w50_a, _, _ = _ms_line_dims(50.0, float(f0_ghz), sub, grid_mm=grid_mm)
    wr_a, lg_r, _ = _ms_line_dims(70.71, float(f0_ghz), sub, grid_mm=grid_mm)
    w50 = snap_grid(w50_a if w50_mm is None else float(w50_mm), grid_mm)
    wr = snap_grid(wr_a if w_ring_mm is None else float(w_ring_mm), grid_mm)
    r_ring = snap_grid((1.5 * lg_r) / (2.0 * math.pi) if radius_mm is None else float(radius_mm), grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))

    comps = [
        ComponentInstanceIR(
            id="ring",
            pcell="rat_race_ring",
            params={"radius_mm": r_ring, "ring_width_mm": wr, "stub_width_mm": w50, "stub_len_mm": 1.6},
            anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0},
        ),
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="feed2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="feed3", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="feed4", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
    ]
    conns = [
        ConnectionIR(src="ring.o1", dst="feed1.o1"),
        ConnectionIR(src="ring.o2", dst="feed2.o1"),
        ConnectionIR(src="ring.o3", dst="feed3.o1"),
        ConnectionIR(src="ring.o4", dst="feed4.o1"),
    ]
    return PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[
            ExternalPortBindIR(name="P1", target="feed1.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="feed2.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P3", target="feed3.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P4", target="feed4.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )


def build_patch_array_2x2_graph(
    *,
    f0_ghz: float = 5.8,
    patch_l_mm: float | None = None,
    patch_w_mm: float | None = None,
    elem_spacing_mm: float | None = None,
    inset_depth_mm: float | None = None,
    inset_gap_mm: float | None = None,
    w50_mm: float | None = None,
    w70_mm: float | None = None,
    feed_l_mm: float = 5.0,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a 1-port 2x2 broadside microstrip patch array with symmetric in-phase H-tree corporate feed."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    f0 = max(0.5, float(f0_ghz))
    er = max(1.0, float(sub.er))
    h = max(0.05, float(sub.height_mm))

    w50_a, _, _ = _ms_line_dims(50.0, f0, sub, grid_mm=grid_mm)
    w70_a, lg70, _ = _ms_line_dims(70.71, f0, sub, grid_mm=grid_mm)
    w50 = snap_grid(w50_a if w50_mm is None else float(w50_mm), grid_mm)
    w70 = snap_grid(w70_a if w70_mm is None else float(w70_mm), grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))

    lam0 = _C_MM_GHZ / f0
    pw_auto = (_C_MM_GHZ / (2.0 * f0)) * math.sqrt(2.0 / (er + 1.0))
    pw = snap_grid(pw_auto if patch_w_mm is None else float(patch_w_mm), grid_mm)
    er_eff_p = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) / math.sqrt(1.0 + 12.0 * h / max(pw, 0.2))
    dl_p = _ms_open_end_dl(pw, sub, er_eff_p)
    pl_auto = _C_MM_GHZ / (2.0 * f0 * math.sqrt(er_eff_p)) - 2.0 * dl_p
    pl = max(2.0, snap_grid(pl_auto if patch_l_mm is None else float(patch_l_mm), grid_mm))

    ins_d = max(0.0, snap_grid(0.30 * pl if inset_depth_mm is None else float(inset_depth_mm), grid_mm))
    ins_g = max(0.2, snap_grid(max(0.3, 0.4 * w50) if inset_gap_mm is None else float(inset_gap_mm), grid_mm))

    l70 = max(1.5, snap_grid(0.25 * lg70 - 0.5 * w50, grid_mm))
    stub_p = 3.0
    stem_split = max(0.4, snap_grid(0.5 * w50 + 0.4, grid_mm))
    # Guarantee bottom patch top edge stays >= 2.5 mm below y=0 feed1 trunk, and left/right columns clear center trunk
    half_v_min = pl + stub_p + 0.5 * w50 + 2.5
    half_h_min = 0.5 * pw + 0.5 * w50 + 2.5
    d_min = snap_grid(2.0 * max(half_v_min, half_h_min, 0.5 * max(pl, pw) + 6.0), grid_mm)
    d_elem = snap_grid(max(0.65 * lam0, d_min) if elem_spacing_mm is None else max(d_min, float(elem_spacing_mm)), grid_mm)

    half_v = snap_grid(0.5 * d_elem, grid_mm)
    half_h = snap_grid(0.5 * d_elem, grid_mm)
    lv_arm = max(0.5, snap_grid(half_v - (0.5 * w50 + stem_split + l70 + 0.5 * w50), grid_mm))
    lh_arm = max(0.5, snap_grid(half_h - (0.5 * w50 + stem_split + l70 + 0.5 * w50), grid_mm))
    feed_tot = max(fl, snap_grid(half_h + fl, grid_mm))

    comps = [
        ComponentInstanceIR(id="feed1", pcell="straight", params={"length_mm": feed_tot, "width_mm": w50}, anchor={"x": -feed_tot, "y": 0.0, "angle_deg": 0.0}),
        ComponentInstanceIR(id="row_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_split}),
    ]
    conns = [ConnectionIR(src="feed1.o2", dst="row_split.o1")]

    # row_split.o2 points +Y (top row); row_split.o3 points -Y (bottom row)
    for tag, split_port, left_out, right_out, turn_left, turn_right in (
        ("top", "row_split.o2", "o2", "o3", "right", "left"),   # facing +Y: o2=-X (turn right -> +Y), o3=+X (turn left -> +Y)
        ("bot", "row_split.o3", "o3", "o2", "right", "left"),   # facing -Y: o3=-X (turn right -> +Y), o2=+X (turn left -> +Y)
    ):
        comps.extend([
            ComponentInstanceIR(id=f"{tag}_q", pcell="straight", params={"length_mm": l70, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_v", pcell="straight", params={"length_mm": lv_arm, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_split", pcell="tee", params={"w_in_mm": w50, "w_left_mm": w70, "w_right_mm": w70, "style": "split", "stem_mm": stem_split}),
            ComponentInstanceIR(id=f"{tag}_Lq", pcell="straight", params={"length_mm": l70, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_Lh", pcell="straight", params={"length_mm": lh_arm, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_Lb", pcell="bend90", params={"width_mm": w50, "direction": turn_left}),
            ComponentInstanceIR(id=f"{tag}_Ls", pcell="straight", params={"length_mm": stub_p, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_Lp", pcell="patch", params={"length_mm": pl, "width_mm": pw, "inset_depth_mm": ins_d, "inset_gap_mm": ins_g, "feed_width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_Rq", pcell="straight", params={"length_mm": l70, "width_mm": w70}),
            ComponentInstanceIR(id=f"{tag}_Rh", pcell="straight", params={"length_mm": lh_arm, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_Rb", pcell="bend90", params={"width_mm": w50, "direction": turn_right}),
            ComponentInstanceIR(id=f"{tag}_Rs", pcell="straight", params={"length_mm": stub_p, "width_mm": w50}),
            ComponentInstanceIR(id=f"{tag}_Rp", pcell="patch", params={"length_mm": pl, "width_mm": pw, "inset_depth_mm": ins_d, "inset_gap_mm": ins_g, "feed_width_mm": w50}),
        ])
        conns.extend([
            ConnectionIR(src=split_port, dst=f"{tag}_q.o1"),
            ConnectionIR(src=f"{tag}_q.o2", dst=f"{tag}_v.o1"),
            ConnectionIR(src=f"{tag}_v.o2", dst=f"{tag}_split.o1"),
            ConnectionIR(src=f"{tag}_split.{left_out}", dst=f"{tag}_Lq.o1"),
            ConnectionIR(src=f"{tag}_Lq.o2", dst=f"{tag}_Lh.o1"),
            ConnectionIR(src=f"{tag}_Lh.o2", dst=f"{tag}_Lb.o1"),
            ConnectionIR(src=f"{tag}_Lb.o2", dst=f"{tag}_Ls.o1"),
            ConnectionIR(src=f"{tag}_Ls.o2", dst=f"{tag}_Lp.o1"),
            ConnectionIR(src=f"{tag}_split.{right_out}", dst=f"{tag}_Rq.o1"),
            ConnectionIR(src=f"{tag}_Rq.o2", dst=f"{tag}_Rh.o1"),
            ConnectionIR(src=f"{tag}_Rh.o2", dst=f"{tag}_Rb.o1"),
            ConnectionIR(src=f"{tag}_Rb.o2", dst=f"{tag}_Rs.o1"),
            ConnectionIR(src=f"{tag}_Rs.o2", dst=f"{tag}_Rp.o1"),
        ])

    return PlanarGraphIR(
        board_margin_mm=8.0,
        grid_mm=grid_mm,
        auto_fill_corners=True,
        attach_sma_connectors=bool(attach_sma_connectors),
        substrate=sub,
        components=comps,
        connections=conns,
        ports=[ExternalPortBindIR(name="P1", target="feed1.o1", port_type="lumped", extend_to_board_edge=True)],
    )


def build_siw_coupler_graph(
    *,
    f0_ghz: float = 10.0,
    L_slot_mm: float | None = None,
    siw_ch_width_mm: float | None = None,
    w_taper_end_mm: float | None = None,
    w50_mm: float | None = None,
    feed_l_mm: float = 4.0,
    taper_l_mm: float = 4.0,
    wall_pitch_mm: float = 0.95,
    wall_drill_mm: float = 0.5,
    siw_max_freq_ghz: float | None = None,
    attach_sma_connectors: bool = False,
    substrate: dict[str, Any] | SubstrateSpecIR | None = None,
    grid_mm: float = 0.1,
) -> PlanarGraphIR:
    """Build a 4-port Riblet short-slot SIW directional quadrature (3 dB) coupler."""
    sub = substrate if isinstance(substrate, SubstrateSpecIR) else SubstrateSpecIR(**(substrate or {}))
    f0 = max(1.0, float(f0_ghz))
    er = max(1.0, float(sub.er))
    w50_a, _, _ = _ms_line_dims(50.0, f0, sub, grid_mm=grid_mm)
    w50 = snap_grid(w50_a if w50_mm is None else float(w50_mm), grid_mm)
    fl = max(1.0, snap_grid(feed_l_mm, grid_mm))
    tl = max(1.0, snap_grid(taper_l_mm, grid_mm))

    siw_fmax = float(siw_max_freq_ghz) if siw_max_freq_ghz is not None else round(1.2 * f0, 2)
    lg_top = _C_MM_GHZ / (siw_fmax * math.sqrt(er))
    max_p_lg = 0.095 * lg_top
    w_drill = float(wall_drill_mm) if max_p_lg >= 0.75 else max(0.25, round(max_p_lg * 0.65, 2))
    eff_pitch = max(round(w_drill + 0.15, 2), min(float(wall_pitch_mm), round(min(max_p_lg, 1.9 * w_drill), 2)))

    a_eff_target = _C_MM_GHZ / (2.0 * 0.68 * f0 * math.sqrt(er))
    via_comp = (w_drill**2) / (0.95 * max(eff_pitch, 0.2))
    ch_w = snap_grid((a_eff_target + via_comp + 0.7) if siw_ch_width_mm is None else float(siw_ch_width_mm), grid_mm)
    a_eff_1 = max(2.0, ch_w - 0.7 - via_comp)
    # Open coupling aperture has two outer via walls and no center via wall -> subtract via_comp only once
    a_eff_2 = max(4.0, 2.0 * (ch_w - 0.7) - via_comp)

    k_diel = (2.0 * math.pi * f0 * math.sqrt(er)) / _C_MM_GHZ
    beta10 = math.sqrt(max(k_diel**2 - (math.pi / a_eff_2) ** 2, 1e-6))
    beta20 = math.sqrt(max(k_diel**2 - (2.0 * math.pi / a_eff_2) ** 2, 1e-6))
    l_slot_auto = max(3.0, math.pi / (2.0 * max(beta10 - beta20, 1e-4)) - 0.14 * a_eff_1)
    l_slot = max(3.0, snap_grid(l_slot_auto if L_slot_mm is None else float(L_slot_mm), grid_mm))

    w_tap = max(w50 + 0.4, min(ch_w - 1.6, snap_grid((0.40 * a_eff_1) if w_taper_end_mm is None else float(w_taper_end_mm), grid_mm)))
    l_end = 4.4
    siw_l = snap_grid(l_slot + 2.0 * l_end, grid_mm)
    w_tot = snap_grid(2.0 * ch_w, grid_mm)

    x_siw0 = snap_grid(fl + tl, grid_mm)
    x_siw1 = snap_grid(x_siw0 + siw_l, grid_mm)
    x_slot0 = snap_grid(x_siw0 + l_end, grid_mm)
    x_slot1 = snap_grid(x_slot0 + l_slot, grid_mm)
    y_outer = snap_grid(ch_w - 0.7, grid_mm)
    y_ch = snap_grid(0.5 * y_outer, grid_mm)
    sep_pitch = max(round(w_drill + 0.10, 2), min(eff_pitch, round(min(0.085 * lg_top, 1.80 * w_drill), 2)))

    via_fences = [
        {
            "name": "SIW_Coupler_Bot",
            "role": "siw_wall",
            "points": [[snap_grid(x_siw0 + 0.8, grid_mm), -y_outer], [snap_grid(x_siw1 - 0.8, grid_mm), -y_outer]],
            "pitch_mm": eff_pitch,
            "drill_mm": w_drill,
            "solid": True,
            "siw_max_freq_ghz": siw_fmax,
            "er": float(sub.er),
        },
        {
            "name": "SIW_Coupler_Top",
            "role": "siw_wall",
            "points": [[snap_grid(x_siw0 + 0.8, grid_mm), y_outer], [snap_grid(x_siw1 - 0.8, grid_mm), y_outer]],
            "pitch_mm": eff_pitch,
            "drill_mm": w_drill,
            "solid": True,
            "siw_max_freq_ghz": siw_fmax,
            "er": float(sub.er),
        },
        {
            "name": "SIW_Sep_Left",
            "role": "siw_wall",
            "points": [[snap_grid(x_siw0 + 0.8, grid_mm), 0.0], [snap_grid(x_slot0, grid_mm), 0.0]],
            "pitch_mm": sep_pitch,
            "drill_mm": w_drill,
            "solid": True,
            "siw_max_freq_ghz": siw_fmax,
            "er": float(sub.er),
        },
        {
            "name": "SIW_Sep_Right",
            "role": "siw_wall",
            "points": [[snap_grid(x_slot1, grid_mm), 0.0], [snap_grid(x_siw1 - 0.8, grid_mm), 0.0]],
            "pitch_mm": sep_pitch,
            "drill_mm": w_drill,
            "solid": True,
            "siw_max_freq_ghz": siw_fmax,
            "er": float(sub.er),
        },
    ]

    comps = [
        ComponentInstanceIR(
            id="body",
            pcell="siw_coupler_body",
            params={"length_mm": siw_l, "width_mm": w_tot, "y_ch_mm": y_ch, "port_width_mm": w_tap},
            anchor={"x": x_siw0, "y": 0.0, "angle_deg": 0.0},
        ),
        ComponentInstanceIR(id="t1", pcell="taper", params={"length_mm": tl, "w1_mm": w50, "w2_mm": w_tap}),
        ComponentInstanceIR(id="f1", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="t4", pcell="taper", params={"length_mm": tl, "w1_mm": w50, "w2_mm": w_tap}),
        ComponentInstanceIR(id="f4", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="t2", pcell="taper", params={"length_mm": tl, "w1_mm": w_tap, "w2_mm": w50}),
        ComponentInstanceIR(id="f2", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
        ComponentInstanceIR(id="t3", pcell="taper", params={"length_mm": tl, "w1_mm": w_tap, "w2_mm": w50}),
        ComponentInstanceIR(id="f3", pcell="straight", params={"length_mm": fl, "width_mm": w50}),
    ]
    conns = [
        ConnectionIR(src="body.o1_t", dst="t1.o2"),
        ConnectionIR(src="t1.o1", dst="f1.o2"),
        ConnectionIR(src="body.o1_b", dst="t4.o2"),
        ConnectionIR(src="t4.o1", dst="f4.o2"),
        ConnectionIR(src="body.o2_t", dst="t2.o1"),
        ConnectionIR(src="t2.o2", dst="f2.o1"),
        ConnectionIR(src="body.o2_b", dst="t3.o1"),
        ConnectionIR(src="t3.o2", dst="f3.o1"),
    ]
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
            ExternalPortBindIR(name="P1", target="f1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="f2.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P3", target="f3.o2", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P4", target="f4.o1", port_type="lumped", extend_to_board_edge=True),
        ],
        via_fences=via_fences,
    )
