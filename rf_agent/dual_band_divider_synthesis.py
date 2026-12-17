"""Analytical dual-band unequal-split Wilkinson synthesis (circuit-level candidates only).

Implements closed-form dual-band two-section transformers (Monzon, IEEE MWCL 2003),
closed-form odd-mode two-resistor isolation synthesis, and planar open-stub-loaded
T-section dual-band unequal power dividers, with Hammerstad-Jensen + Kirschning-Jansen
microstrip sizing on a manufacturing grid and preflight-ready planar layout generation.

Per AGENTS.md §1, all outputs from this module are strictly circuit-level candidates
(`circuit_level_prediction_unverified_by_hfss=True`), never HFSS-verified performance.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .coupled_line import _eeff_single, _z0_single
from .rf_metrics import evaluate_s_bands

_C_MM_GHZ = 299.792458
_CIRCUIT_DISCLAIMER = "电路级预测，未经 HFSS 验证"


def _snap(val: float, grid_mm: float = 0.1) -> float:
    return round(round(float(val) / grid_mm) * grid_mm, 6)


def _extract_substrate(raw: dict[str, Any] | None) -> dict[str, float]:
    sub = dict(raw or {})
    return {
        "er": float(sub.get("er", 3.66)),
        "tand": float(sub.get("tand", 0.0037)),
        "h_mm": float(sub.get("h_mm", sub.get("height_mm", 0.762))),
        "copper_mm": float(sub.get("copper_mm", sub.get("copper_thickness_mm", sub.get("t_mm", 0.035)))),
    }


def _parse_dual_band_params(args: dict[str, Any]) -> tuple[float, float, float, float]:
    """Validate and extract (f1_ghz, f2_ghz, k2_p3_over_p2, z0_ohm)."""
    f1 = float(args.get("f1_ghz", 2.45))
    f2 = float(args.get("f2_ghz", 5.25))
    if f1 <= 0.0 or f2 <= 0.0:
        raise ValueError("f1_ghz and f2_ghz must be positive")
    if f2 < f1:
        f1, f2 = f2, f1
    if (f2 / f1) <= 1.05:
        raise ValueError(f"Dual-band ratio f2/f1={f2 / f1:.3f} must exceed 1.05")

    if "power_ratio_p3_over_p2" in args:
        k2 = float(args["power_ratio_p3_over_p2"])
    elif "k2" in args:
        k2 = float(args["k2"])
    elif "ratio_db" in args:
        k2 = 10.0 ** (-float(args["ratio_db"]) / 10.0)
    else:
        k2 = 2.0
    if k2 <= 0.0:
        raise ValueError(f"Power split ratio P3/P2={k2} must be > 0")

    z0 = float(args.get("z0_ohm", 50.0))
    if z0 <= 0.0:
        raise ValueError("z0_ohm must be > 0")
    return f1, f2, k2, z0


def monzon_two_section_transformer(
    z_in_ohm: float,
    z_out_ohm: float,
    f1_ghz: float,
    f2_ghz: float,
) -> dict[str, float]:
    """Exact Monzon (2003) dual-band two-section quarter-wave transformer impedances.

    Each section has equal electrical length theta1 = pi / (1 + f2/f1) at f1_ghz.
    """
    if z_in_ohm <= 0.0 or z_out_ohm <= 0.0:
        raise ValueError("z_in_ohm and z_out_ohm must be positive")
    f_lo, f_hi = min(float(f1_ghz), float(f2_ghz)), max(float(f1_ghz), float(f2_ghz))
    m = f_hi / f_lo
    if m <= 1.02:
        raise ValueError(f"Dual-band synthesis requires distinct f1, f2 (f2/f1={m:.3f})")
    theta1 = math.pi / (1.0 + m)
    alpha = math.tan(theta1) ** 2
    a_coef = float(z_out_ohm) * alpha
    b_coef = float(z_in_ohm) - float(z_out_ohm)
    c_coef = -float(z_in_ohm) * alpha
    disc = math.sqrt(max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef))
    u2 = (-b_coef + disc) / (2.0 * a_coef)
    z1 = math.sqrt(float(z_in_ohm) * float(z_out_ohm) * u2)
    z2 = (float(z_in_ohm) * float(z_out_ohm)) / z1
    return {
        "z1_ohm": round(z1, 4),
        "z2_ohm": round(z2, 4),
        "theta1_deg": round(math.degrees(theta1), 4),
        "f1_ghz": round(f_lo, 5),
        "f2_ghz": round(f_hi, 5),
        "freq_ratio": round(m, 4),
    }


def _solve_section_s_at_freqs(
    elements: list[dict[str, Any]],
    freqs_ghz: list[float],
    z_ref: float = 50.0,
) -> list[dict[str, Any]]:
    from .general_rf_tools import _solve_s_at_freq

    out: list[dict[str, Any]] = []
    for fg in freqs_ghz:
        s = _solve_s_at_freq(3, elements, float(fg), z_ref)
        s21 = abs(complex(s[1, 0]))
        s31 = abs(complex(s[2, 0]))
        p2_p3_db = (20.0 * math.log10(max(s21, 1e-12) / max(s31, 1e-12))) if s31 > 1e-12 else 99.0
        out.append({
            "freq_ghz": round(float(fg), 4),
            "s11_db": round(20.0 * math.log10(max(abs(complex(s[0, 0])), 1e-12)), 2),
            "s22_db": round(20.0 * math.log10(max(abs(complex(s[1, 1])), 1e-12)), 2),
            "s33_db": round(20.0 * math.log10(max(abs(complex(s[2, 2])), 1e-12)), 2),
            "s32_db": round(20.0 * math.log10(max(abs(complex(s[2, 1])), 1e-12)), 2),
            "s21_db": round(20.0 * math.log10(max(s21, 1e-12)), 3),
            "s31_db": round(20.0 * math.log10(max(s31, 1e-12)), 3),
            "p2_over_p3_db": round(p2_p3_db, 3),
        })
    return out


def _fallback_search_r1_r2(
    z_low_sec1: float,
    z_low_sec2: float,
    r_out_low: float,
    k2: float,
    f1_ghz: float,
    f2_ghz: float,
    theta1_deg: float,
) -> tuple[float, float]:
    """Bounded numerical search for odd-mode (R1, R2) when closed-form G1b/G2b hits limit."""
    from .general_rf_tools import _solve_s_at_freq

    z2a, z2b = z_low_sec1 * k2, z_low_sec2 * k2
    r_out2 = r_out_low * k2
    base_els = [
        {"type": "tline", "n1": "1", "n2": "m2", "z0_ohm": z2a, "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
        {"type": "tline", "n1": "m2", "n2": "o2", "z0_ohm": z2b, "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
        {"type": "tline", "n1": "1", "n2": "m3", "z0_ohm": z_low_sec1, "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
        {"type": "tline", "n1": "m3", "n2": "o3", "z0_ohm": z_low_sec2, "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
    ]
    z_node = math.sqrt(r_out2 * r_out_low)
    q1 = monzon_two_section_transformer(r_out2, z_node, f1_ghz, f2_ghz) if abs(r_out2 - z_node) > 1e-3 else None
    q2 = monzon_two_section_transformer(r_out_low, z_node, f1_ghz, f2_ghz) if abs(r_out_low - z_node) > 1e-3 else None
    if q1:
        base_els += [
            {"type": "tline", "n1": "o2", "n2": "o2m", "z0_ohm": q1["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
            {"type": "tline", "n1": "o2m", "n2": "2", "z0_ohm": q1["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
        ]
    else:
        base_els.append({"type": "tline", "n1": "o2", "n2": "2", "z0_ohm": r_out2, "elec_deg": 2.0, "f0_ghz": f1_ghz})
    if q2:
        base_els += [
            {"type": "tline", "n1": "o3", "n2": "o3m", "z0_ohm": q2["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
            {"type": "tline", "n1": "o3m", "n2": "3", "z0_ohm": q2["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1_ghz},
        ]
    else:
        base_els.append({"type": "tline", "n1": "o3", "n2": "3", "z0_ohm": r_out_low, "elec_deg": 2.0, "f0_ghz": f1_ghz})

    z_ref_base = z_node * k2 / (1.0 + k2)
    z_in_match = z_ref_base
    if abs(z_in_match - z_node) > 1e-3:
        _ = z_in_match

    best = (1e9, 100.0, 140.0)
    for r1 in np.linspace(40.0, 300.0, 14):
        for r2 in np.linspace(40.0, 350.0, 14):
            els = base_els + [
                {"type": "resistor", "n1": "m2", "n2": "m3", "ohm": float(r1)},
                {"type": "resistor", "n1": "o2", "n2": "o3", "ohm": float(r2)},
            ]
            worst = 0.0
            for fg in (f1_ghz, f2_ghz):
                s = _solve_s_at_freq(3, els, float(fg), z_node)
                worst = max(worst, abs(complex(s[1, 1])), abs(complex(s[2, 2])), abs(complex(s[2, 1])))
            if worst < best[0]:
                best = (worst, float(r1), float(r2))
    return round(best[1], 2), round(best[2], 2)


def exact_two_section_isolation_resistors(
    z_low_sec1: float,
    z_low_sec2: float,
    r_out_low: float,
    power_ratio_k2: float,
    f1_ghz: float,
    f2_ghz: float,
) -> dict[str, Any]:
    """Closed-form dual-band odd-mode isolation resistors (R1_mid, R2_end) at both f1 and f2.

    Solves Y_odd(f1) = Y_odd(f2) = 1/r_out_low along the lower-Z arm of an unequal divider
    whose arms satisfy Z2_i / Z3_i = R02 / R03 = k2.
    """
    m = max(f1_ghz, f2_ghz) / min(f1_ghz, f2_ghz)
    theta1 = math.pi / (1.0 + m)
    t = math.tan(theta1)
    y1 = 1.0 / float(z_low_sec1)
    y2 = 1.0 / float(z_low_sec2)
    g1b_sq = (y2 + y1) * (y2 - y1 / (t * t))
    k2 = float(power_ratio_k2)

    if g1b_sq > 1e-12:
        g1b = math.sqrt(g1b_sq)
        ym = complex(g1b, -y1 / t)
        yout2 = y2 * (ym + 1j * y2 * t) / (y2 + 1j * ym * t)
        g2b = (1.0 / float(r_out_low)) - float(yout2.real)
        if g1b > 1e-9 and g2b > 1e-9:
            return {
                "r1_mid_ohm": round((1.0 + k2) / g1b, 2),
                "r2_end_ohm": round((1.0 + k2) / g2b, 2),
                "exact_solution": True,
            }

    r1_fb, r2_fb = _fallback_search_r1_r2(
        z_low_sec1, z_low_sec2, r_out_low, k2, min(f1_ghz, f2_ghz), max(f1_ghz, f2_ghz), math.degrees(theta1)
    )
    return {"r1_mid_ohm": r1_fb, "r2_end_ohm": r2_fb, "exact_solution": False}


def stub_loaded_t_section(
    z_in_ohm: float,
    z_out_ohm: float,
    f1_ghz: float,
    f2_ghz: float,
) -> dict[str, Any]:
    """Closed-form planar open-stub T-section equivalent to 90-deg inverter at both f1 and f2.

    Each series half-section has characteristic impedance Za = sqrt(z_in*z_out)/tan(theta1) and
    electrical length theta1 = pi/(1 + f2/f1) at f1; center node carries an open stub of
    electrical length 2*theta1 at f1 and impedance Zs = 0.5*Za*tan(2*theta1)^2.
    """
    f_lo, f_hi = min(float(f1_ghz), float(f2_ghz)), max(float(f1_ghz), float(f2_ghz))
    m = f_hi / f_lo
    if abs(m - 3.0) < 1e-3:
        raise ValueError("Open-stub dual-band T-section has tan(2*theta1)->inf singular point at f2/f1=3.0")
    theta1 = math.pi / (1.0 + m)
    zc = math.sqrt(float(z_in_ohm) * float(z_out_ohm))
    za = zc / math.tan(theta1)
    t2 = math.tan(2.0 * theta1)
    zs_open = 0.5 * za * (t2 * t2)
    return {
        "zc_target_ohm": round(zc, 3),
        "za_series_ohm": round(za, 3),
        "theta_series_half_deg": round(math.degrees(theta1), 3),
        "stub_type": "open_stub",
        "zs_stub_ohm": round(zs_open, 3),
        "theta_stub_deg": round(2.0 * math.degrees(theta1), 3),
        "f1_ghz": round(f_lo, 5),
        "f2_ghz": round(f_hi, 5),
    }


def _size_section(
    name: str,
    target_z0: float,
    elec_deg_at_f1: float,
    *,
    f1_ghz: float,
    sub: dict[str, float],
    grid_mm: float,
    is_open_stub: bool = False,
) -> dict[str, Any]:
    """Size target (Z0, electrical length at f1) onto manufacturing grid."""
    from .general_rf_tools import _solve_z0_to_w

    w_res = _solve_z0_to_w(
        target_z0,
        er=sub["er"],
        tand=sub["tand"],
        h_mm=sub["h_mm"],
        copper_mm=sub["copper_mm"],
        freq_ghz=f1_ghz,
        grid_mm=grid_mm,
    )
    mc = w_res["continuous"]
    ms = w_res["snapped"]
    l_cont = float(mc["lambda_g_mm"]) * (float(elec_deg_at_f1) / 360.0)
    l_snap_base = float(ms["lambda_g_mm"]) * (float(elec_deg_at_f1) / 360.0)
    if is_open_stub:
        l_cont = max(0.2, l_cont - float(mc["open_end_dl_mm"]))
        l_snap = max(grid_mm, _snap(l_snap_base - float(ms["open_end_dl_mm"]), grid_mm))
    else:
        l_snap = max(grid_mm, _snap(l_snap_base, grid_mm))
    warnings = list(ms.get("warnings") or [])
    if target_z0 > float(_z0_single(max(0.2 / sub["h_mm"], 0.05), sub["er"])) + 2.0:
        warnings.append(f"{name}: target Z0={target_z0:.1f} ohm exceeds narrow-trace limit on h={sub['h_mm']}mm")
    return {
        "name": name,
        "z0_target_ohm": round(float(target_z0), 2),
        "elec_deg_f1": round(float(elec_deg_at_f1), 2),
        "width_cont_mm": round(float(mc["width_mm"]), 4),
        "length_cont_mm": round(l_cont, 4),
        "width_mm": float(ms["width_mm"]),
        "length_mm": float(l_snap),
        "z0_snapped_ohm": float(ms["z0_ohm"]),
        "eps_eff_f1": float(ms["eps_eff"]),
        "open_end_dl_mm": float(ms["open_end_dl_mm"]) if is_open_stub else 0.0,
        "warnings": list(dict.fromkeys(warnings)),
    }


def _route_meander_horiz(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    target_len: float,
    direction: float,
    grid_mm: float,
    lead_x: float = 0.0,
) -> list[list[float]]:
    """Route a clean rectangular arch from (x0, y0) to (x1, y1) matching target_len."""
    dx = abs(float(x1) - float(x0))
    dy = abs(float(y1) - float(y0))
    if dx + dy >= target_len - 0.15:
        if lead_x > 0.1 and abs(y1 - y0) > 0.15:
            x_j = _snap(x0 + lead_x, grid_mm)
            return [[_snap(x0, grid_mm), _snap(y0, grid_mm)], [x_j, _snap(y0, grid_mm)], [x_j, _snap(y1, grid_mm)], [_snap(x1, grid_mm), _snap(y1, grid_mm)]]
        if abs(y1 - y0) > 1e-4:
            return [[_snap(x0, grid_mm), _snap(y0, grid_mm)], [_snap(x0, grid_mm), _snap(y1, grid_mm)], [_snap(x1, grid_mm), _snap(y1, grid_mm)]]
        return [[_snap(x0, grid_mm), _snap(y0, grid_mm)], [_snap(x1, grid_mm), _snap(y1, grid_mm)]]

    if direction >= 0:
        y_arch = _snap(0.5 * (target_len - dx + y0 + y1), grid_mm)
    else:
        y_arch = _snap(0.5 * (y0 + y1 + dx - target_len), grid_mm)

    x_rise = _snap(x0 + lead_x, grid_mm) if lead_x > 0.1 else _snap(x0, grid_mm)
    pts = [[_snap(x0, grid_mm), _snap(y0, grid_mm)]]
    if abs(x_rise - x0) > 1e-4:
        pts.append([x_rise, _snap(y0, grid_mm)])
    pts.append([x_rise, y_arch])
    pts.append([_snap(x1, grid_mm), y_arch])
    if abs(y_arch - y1) > 1e-4:
        pts.append([_snap(x1, grid_mm), _snap(y1, grid_mm)])
    return pts


def _build_two_section_layout(
    *,
    variant: str,
    sections_by_name: dict[str, dict[str, Any]],
    r1_exact: float,
    r2_exact: float,
    sub: dict[str, float],
    grid_mm: float,
    board_mm: list[float],
    ports: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate a clean 0.1mm-gridded planar microstrip layout for two-section dual-band dividers."""
    bx0, by0, bx1, by1 = [float(v) for v in board_mm]
    p_by = {str(p["name"]): p for p in sorted(ports, key=lambda x: str(x["name"]))}
    p1, p2, p3 = p_by["P1"], p_by["P2"], p_by["P3"]
    w50 = float(p1.get("width", 1.6))
    y_c = float(p1["y"])
    y_p2, y_p3 = float(p2["y"]), float(p3["y"])
    x_right = float(p2["x"])

    s2a, s2b = sections_by_name["arm2_s1"], sections_by_name["arm2_s2"]
    s3a, s3b = sections_by_name["arm3_s1"], sections_by_name["arm3_s2"]
    so3a, so3b = sections_by_name["out3_s1"], sections_by_name["out3_s2"]
    so2a = sections_by_name.get("out2_s1")
    so2b = sections_by_name.get("out2_s2")
    sin1 = sections_by_name.get("in_s1")
    sin2 = sections_by_name.get("in_s2")

    w2a, l2a = float(s2a["width_mm"]), float(s2a["length_mm"])
    w2b, l2b = float(s2b["width_mm"]), float(s2b["length_mm"])
    w3a, l3a = float(s3a["width_mm"]), float(s3a["length_mm"])
    w3b, l3b = float(s3b["width_mm"]), float(s3b["length_mm"])
    wo3a, lo3a = float(so3a["width_mm"]), float(so3a["length_mm"])
    wo3b, lo3b = float(so3b["width_mm"]), float(so3b["length_mm"])

    gap1, gap2, ov, rw = 1.0, 1.0, 0.2, 0.4
    traces: list[dict[str, Any]] = []

    if sin1 and sin2:
        x_f = _snap(float(p1["x"]) + 2.0, grid_mm)
        traces.append({"name": "feed", "width_mm": w50, "points": [[float(p1["x"]), y_c], [x_f, y_c]]})
        # Compact L/meander on 50->Z_ref input if full horizontal would clip board_mm
        min_rem_x = l3a + l3b + lo3a + lo3b + 3.0
        avail_in = (x_right - float(p1["x"])) - 2.0 - min_rem_x
        li1, li2 = float(sin1["length_mm"]), float(sin2["length_mm"])
        if li1 + li2 <= avail_in:
            x_in1 = _snap(x_f + li1, grid_mm)
            x_split = _snap(x_in1 + li2, grid_mm)
            traces.append({"name": "in_s1", "width_mm": sin1["width_mm"], "points": [[x_f, y_c], [x_in1, y_c]]})
            traces.append({"name": "in_s2", "width_mm": sin2["width_mm"], "points": [[x_in1, y_c], [x_split, y_c]]})
        else:
            # Gentle symmetric vertical step up then back down to save horizontal span cleanly
            dx_in = _snap(max(4.0, 0.5 * avail_in), grid_mm)
            x_in1 = _snap(x_f + dx_in, grid_mm)
            x_split = _snap(x_in1 + dx_in, grid_mm)
            y_up = _snap(y_c + max(0.0, li1 - dx_in), grid_mm)
            dy_down = max(0.0, li2 - dx_in)
            pts_in1 = [[x_f, y_c], [x_f, y_up], [x_in1, y_up]] if y_up > y_c + 0.15 else [[x_f, y_c], [x_in1, y_c]]
            y_split_in = _snap(y_up - dy_down, grid_mm)
            pts_in2 = [[x_in1, y_up], [x_in1, y_split_in], [x_split, y_split_in]]
            if abs(y_split_in - y_c) > 1e-4:
                y_c = y_split_in
            traces.append({"name": "in_s1", "width_mm": sin1["width_mm"], "points": pts_in1})
            traces.append({"name": "in_s2", "width_mm": sin2["width_mm"], "points": pts_in2})
    else:
        x_split = _snap(float(p1["x"]) + 4.0, grid_mm)
        traces.append({"name": "feed", "width_mm": w50, "points": [[float(p1["x"]), y_c], [x_split, y_c]]})

    # Keep wide Arm 3 + Out 3 sections straight horizontally along y_e3
    w_o1_top = float(so2a["width_mm"]) if so2a else w50
    y_e3 = _snap(y_c - gap2 / 2.0 - max(w3b, wo3a) / 2.0, grid_mm)
    y_e2 = _snap(y_c + gap2 / 2.0 + max(w2b, w_o1_top) / 2.0, grid_mm)
    y_m2 = _snap(y_c + gap1 / 2.0 + max(w2a, w2b) / 2.0, grid_mm)
    y_m3 = y_e3

    dy3_1 = abs(y_c - y_m3)
    dx1 = _snap(max(2.0, l3a - dy3_1), grid_mm)
    x_m1 = _snap(x_split + dx1, grid_mm)
    pts_2a = _route_meander_horiz(x_split, y_c, x_m1, y_m2, l2a, +1.0, grid_mm)
    pts_3a = [[x_split, y_c], [x_split, y_m3], [x_m1, y_m3]]

    dx2 = _snap(l3b, grid_mm)
    x_m2 = _snap(x_m1 + dx2, grid_mm)
    pts_2b = _route_meander_horiz(x_m1, y_m2, x_m2, y_e2, l2b, +1.0, grid_mm, lead_x=1.6)
    pts_3b = [[x_m1, y_m3], [x_m2, y_e3]]

    # Outputs after x_m2
    x_o3a_end = _snap(x_m2 + lo3a, grid_mm)
    x_o3b_end = _snap(x_o3a_end + lo3b, grid_mm)
    if x_o3b_end <= x_right - 3.0:
        pts_o3a = [[x_m2, y_e3], [x_o3a_end, y_e3]]
        pts_o3b = [[x_o3a_end, y_e3], [x_o3b_end, y_e3]]
        pts_3out = [[x_o3b_end, y_e3], [x_o3b_end, y_p3], [x_right, y_p3]]
    else:
        # Turn down at x_m2 + 2.4 onto y_p3 inside out3_s1
        xt = _snap(x_m2 + 2.4, grid_mm)
        drop = abs(y_e3 - y_p3)
        rem_o3a = max(1.0, lo3a - 2.4 - drop)
        x_o3a_end = _snap(xt + rem_o3a, grid_mm)
        x_o3b_end = _snap(x_o3a_end + lo3b, grid_mm)
        pts_o3a = [[x_m2, y_e3], [xt, y_e3], [xt, y_p3], [x_o3a_end, y_p3]]
        pts_o3b = [[x_o3a_end, y_p3], [x_o3b_end, y_p3]]
        pts_3out = [[x_o3b_end, y_p3], [x_right, y_p3]]

    traces += [
        {"name": "b2_s1", "width_mm": w2a, "points": pts_2a},
        {"name": "b3_s1", "width_mm": w3a, "points": pts_3a},
        {"name": "b2_s2", "width_mm": w2b, "points": pts_2b},
        {"name": "b3_s2", "width_mm": w3b, "points": pts_3b},
    ]

    if so2a and so2b:
        lo2a, lo2b = float(so2a["length_mm"]), float(so2b["length_mm"])
        xt2 = _snap(x_m2 + 2.4, grid_mm)
        rise = abs(y_p2 - y_e2)
        if x_m2 + lo2a + lo2b <= x_right - 3.0:
            x_o2a = _snap(x_m2 + lo2a, grid_mm)
            x_o2b = _snap(x_o2a + lo2b, grid_mm)
            traces.append({"name": "b2_o1", "width_mm": so2a["width_mm"], "points": [[x_m2, y_e2], [x_o2a, y_e2]]})
            traces.append({"name": "b2_o2", "width_mm": so2b["width_mm"], "points": [[x_o2a, y_e2], [x_o2b, y_e2]]})
            traces.append({"name": "b2_out", "width_mm": w50, "points": [[x_o2b, y_e2], [x_o2b, y_p2], [x_right, y_p2]]})
        else:
            x_o2a = _snap(xt2 + max(1.0, lo2a - 2.4 - rise), grid_mm)
            x_o2b = _snap(x_o2a + lo2b, grid_mm)
            traces.append({"name": "b2_o1", "width_mm": so2a["width_mm"], "points": [[x_m2, y_e2], [xt2, y_e2], [xt2, y_p2], [x_o2a, y_p2]]})
            traces.append({"name": "b2_o2", "width_mm": so2b["width_mm"], "points": [[x_o2a, y_p2], [x_o2b, y_p2]]})
            traces.append({"name": "b2_out", "width_mm": w50, "points": [[x_o2b, y_p2], [x_right, y_p2]]})
    else:
        x_o2_turn = _snap(x_m2 + 2.4, grid_mm)
        traces.append({"name": "b2_out", "width_mm": w50, "points": [[x_m2, y_e2], [x_o2_turn, y_e2], [x_o2_turn, y_p2], [x_right, y_p2]]})

    traces += [
        {"name": "b3_o1", "width_mm": wo3a, "points": pts_o3a},
        {"name": "b3_o2", "width_mm": wo3b, "points": pts_o3b},
        {"name": "b3_out", "width_mm": w50, "points": pts_3out},
    ]

    # Resistors with 0.2 mm copper overlap each end -> exposed_frac >= 0.71, compensated nominal R
    r1_x = _snap(x_m1 + 0.4, grid_mm)
    r1_y0 = _snap(y_m3 + w3b / 2.0 - ov, grid_mm)
    r1_y1 = _snap(y_m2 - w2b / 2.0 + ov, grid_mm)
    r1_len = max(0.4, r1_y1 - r1_y0)
    r1_exp = max(0.3, (r1_len - 2.0 * ov) / r1_len)
    r1_nom = round((r1_exact / r1_exp) / 5.0) * 5.0

    r2_x = _snap(x_m2 + 0.4, grid_mm)
    r2_y0 = _snap(y_e3 + wo3a / 2.0 - ov, grid_mm)
    r2_y1 = _snap(y_e2 - w_o1_top / 2.0 + ov, grid_mm)
    r2_len = max(0.4, r2_y1 - r2_y0)
    r2_exp = max(0.3, (r2_len - 2.0 * ov) / r2_len)
    r2_nom = round((r2_exact / r2_exp) / 5.0) * 5.0

    geom = {
        "board_mm": [bx0, by0, bx1, by1],
        "traces": traces,
        "resistors": [
            {"name": "R_mid", "axis": "Y", "x0": _snap(r1_x - rw / 2, grid_mm), "y0": r1_y0, "x1": _snap(r1_x + rw / 2, grid_mm), "y1": r1_y1, "ohm": float(r1_nom)},
            {"name": "R_end", "axis": "Y", "x0": _snap(r2_x - rw / 2, grid_mm), "y0": r2_y0, "x1": _snap(r2_x + rw / 2, grid_mm), "y1": r2_y1, "ohm": float(r2_nom)},
        ],
        "ports": [dict(p) for p in ports],
    }
    res_meta = [
        {"name": "R_mid", "target_effective_ohm": round(r1_exact, 2), "sheet_nominal_ohm": float(r1_nom), "exposed_frac_est": round(r1_exp, 3)},
        {"name": "R_end", "target_effective_ohm": round(r2_exact, 2), "sheet_nominal_ohm": float(r2_nom), "exposed_frac_est": round(r2_exp, 3)},
    ]
    return geom, res_meta


def synthesize_dual_band_two_section_unequal_wilkinson(args: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a dual-band two-section (Monzon 2003) unequal-split Wilkinson power divider."""
    f1, f2, k2, z0 = _parse_dual_band_params(args)
    sub = _extract_substrate(args.get("substrate"))
    grid_mm = float(args.get("grid_mm", 0.1))
    variant = str(args.get("variant") or ("no_out2_scaled" if k2 >= 1.5 else "direct"))
    if variant not in ("no_out2_scaled", "direct", "scaled_junction"):
        raise ValueError(f"Unsupported two-section variant={variant!r}; choose 'no_out2_scaled', 'direct', or 'scaled_junction'")

    if variant == "direct":
        z_ref = z0
        r02 = z0 * math.sqrt(k2)
        r03 = z0 / math.sqrt(k2)
    elif variant == "no_out2_scaled":
        z_ref = z0
        r02 = z0 if k2 >= 1.0 else z0 * k2
        r03 = (z0 / k2) if k2 >= 1.0 else z0
    else:
        z_ref = float(args.get("z_junction_ohm", 38.0))
        r02 = z0 if k2 >= 1.0 else z0 * k2
        r03 = (z0 / k2) if k2 >= 1.0 else z0

    z2_in = z_ref * (1.0 + k2)
    z3_in = z_ref * (1.0 + 1.0 / k2)
    m2 = monzon_two_section_transformer(z2_in, r02, f1, f2)
    m3 = monzon_two_section_transformer(z3_in, r03, f1, f2)
    theta1_deg = float(m3["theta1_deg"])

    if k2 >= 1.0:
        r_sol = exact_two_section_isolation_resistors(m3["z1_ohm"], m3["z2_ohm"], r03, k2, f1, f2)
    else:
        r_sol = exact_two_section_isolation_resistors(m2["z1_ohm"], m2["z2_ohm"], r02, 1.0 / k2, f1, f2)

    sections: list[dict[str, Any]] = []
    els_1d: list[dict[str, Any]] = []
    if abs(z_ref - z0) > 1e-4:
        m_in = monzon_two_section_transformer(z0, z_ref, f1, f2)
        sections.append(_size_section("in_s1", m_in["z1_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        sections.append(_size_section("in_s2", m_in["z2_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        els_1d += [
            {"type": "tline", "n1": "1", "n2": "ji", "z0_ohm": m_in["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
            {"type": "tline", "n1": "ji", "n2": "j0", "z0_ohm": m_in["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        ]
        jn = "j0"
    else:
        jn = "1"

    p2_node = "2" if abs(r02 - z0) < 1e-4 else "o2a"
    p3_node = "3" if abs(r03 - z0) < 1e-4 else "o3a"
    sections.append(_size_section("arm2_s1", m2["z1_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
    sections.append(_size_section("arm2_s2", m2["z2_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
    sections.append(_size_section("arm3_s1", m3["z1_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
    sections.append(_size_section("arm3_s2", m3["z2_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
    els_1d += [
        {"type": "tline", "n1": jn, "n2": "m2", "z0_ohm": m2["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        {"type": "tline", "n1": "m2", "n2": p2_node, "z0_ohm": m2["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        {"type": "tline", "n1": jn, "n2": "m3", "z0_ohm": m3["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        {"type": "tline", "n1": "m3", "n2": p3_node, "z0_ohm": m3["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        {"type": "resistor", "n1": "m2", "n2": "m3", "ohm": r_sol["r1_mid_ohm"]},
        {"type": "resistor", "n1": p2_node, "n2": p3_node, "ohm": r_sol["r2_end_ohm"]},
    ]

    if p2_node != "2":
        mo2 = monzon_two_section_transformer(r02, z0, f1, f2)
        sections.append(_size_section("out2_s1", mo2["z1_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        sections.append(_size_section("out2_s2", mo2["z2_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        els_1d += [
            {"type": "tline", "n1": "o2a", "n2": "o2m", "z0_ohm": mo2["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
            {"type": "tline", "n1": "o2m", "n2": "2", "z0_ohm": mo2["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        ]
    if p3_node != "3":
        mo3 = monzon_two_section_transformer(r03, z0, f1, f2)
        sections.append(_size_section("out3_s1", mo3["z1_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        sections.append(_size_section("out3_s2", mo3["z2_ohm"], theta1_deg, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        els_1d += [
            {"type": "tline", "n1": "o3a", "n2": "o3m", "z0_ohm": mo3["z1_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
            {"type": "tline", "n1": "o3m", "n2": "3", "z0_ohm": mo3["z2_ohm"], "elec_deg": theta1_deg, "f0_ghz": f1},
        ]

    s_1d = _solve_section_s_at_freqs(els_1d, [f1, f2], z0)
    warnings = [w for sec in sections for w in sec.get("warnings", [])]

    out: dict[str, Any] = {
        "status": "CANDIDATE",
        "circuit_level_prediction_unverified_by_hfss": True,
        "disclaimer": _CIRCUIT_DISCLAIMER,
        "topology": "dual_band_two_section_unequal_wilkinson",
        "variant": variant,
        "spec": {
            "f1_ghz": round(f1, 4),
            "f2_ghz": round(f2, 4),
            "power_ratio_p3_over_p2": round(k2, 4),
            "ratio_target_db": round(-10.0 * math.log10(k2), 4),
            "z0_ohm": round(z0, 2),
            "z_junction_ohm": round(z_ref, 2),
            "r02_ohm": round(r02, 2),
            "r03_ohm": round(r03, 2),
            "theta1_deg": round(theta1_deg, 2),
            "grid_mm": grid_mm,
        },
        "resistors": r_sol,
        "sections": [{k: v for k, v in s.items() if k != "warnings"} for s in sections],
        "circuit_1d_check": s_1d,
        "circuit_elements_1d": els_1d,
        "warnings": list(dict.fromkeys(warnings)),
    }

    if args.get("generate_layout", True):
        board_mm = list(args.get("board_mm") or [0.0, 0.0, 60.0, 45.0])
        if len(board_mm) == 2:
            board_mm = [0.0, 0.0, float(board_mm[0]), float(board_mm[1])]
        bx1 = float(board_mm[2])
        ports = list(args.get("ports") or [
            {"name": "P1", "axis": "X", "x": float(board_mm[0]), "y": 22.5, "width": 1.6},
            {"name": "P2", "axis": "X", "x": bx1, "y": 35.0, "width": 1.6},
            {"name": "P3", "axis": "X", "x": bx1, "y": 10.0, "width": 1.6},
        ])
        sec_map = {s["name"]: s for s in sections}
        geom, res_meta = _build_two_section_layout(
            variant=variant,
            sections_by_name=sec_map,
            r1_exact=float(r_sol["r1_mid_ohm"]),
            r2_exact=float(r_sol["r2_end_ohm"]),
            sub=sub,
            grid_mm=grid_mm,
            board_mm=board_mm,
            ports=ports,
        )
        from .general_rf_tools import layout_preflight

        pf = layout_preflight(geom)
        out["geometry"] = geom
        out["resistor_compensation"] = res_meta
        out["preflight"] = {"passed": bool(pf["passed"]), "issues": pf["issues"], "warnings": pf["warnings"]}

        if args.get("prescreen_25d", False):
            from . import layout_circuit_25d

            bands = list(args.get("bands") or [])
            sim = layout_circuit_25d.simulate_layout_25d({
                "geometry": geom,
                "substrate": sub,
                "start_ghz": max(0.5, round(0.75 * f1, 2)),
                "stop_ghz": round(1.25 * f2, 2),
                "points": int(args.get("points", 81)),
                "bands": bands,
            })
            out["prescreen_25d"] = {
                "circuit_passed": sim.get("circuit_passed"),
                "gates_passed": sim.get("gates_passed"),
                "total_gates": sim.get("total_gates"),
                "worst_norm_margin": sim.get("worst_norm_margin"),
                "worst_gate_name": sim.get("worst_gate_name"),
                "bands": sim.get("bands"),
            }
    return out


def synthesize_dual_band_stub_unequal_wilkinson(args: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a dual-band open-stub-loaded T-section unequal-split Wilkinson divider."""
    f1, f2, k2, z0 = _parse_dual_band_params(args)
    sub = _extract_substrate(args.get("substrate"))
    grid_mm = float(args.get("grid_mm", 0.1))
    variant = str(args.get("variant") or ("no_out2_scaled" if k2 >= 1.5 else "direct"))
    if variant not in ("no_out2_scaled", "direct"):
        raise ValueError(f"Unsupported stub-loaded variant={variant!r}; choose 'no_out2_scaled' or 'direct'")

    if variant == "direct":
        r02 = z0 * math.sqrt(k2)
        r03 = z0 / math.sqrt(k2)
    else:
        r02 = z0 if k2 >= 1.0 else z0 * k2
        r03 = (z0 / k2) if k2 >= 1.0 else z0

    z2_in = z0 * (1.0 + k2)
    z3_in = z0 * (1.0 + 1.0 / k2)
    t2 = stub_loaded_t_section(z2_in, r02, f1, f2)
    t3 = stub_loaded_t_section(z3_in, r03, f1, f2)
    r_iso = round(r02 + r03, 2)

    p2_node = "2" if abs(r02 - z0) < 1e-4 else "o2"
    p3_node = "3" if abs(r03 - z0) < 1e-4 else "o3"
    th_s = float(t2["theta_series_half_deg"])
    th_st = float(t2["theta_stub_deg"])

    sections: list[dict[str, Any]] = [
        _size_section("arm2_half", t2["za_series_ohm"], th_s, f1_ghz=f1, sub=sub, grid_mm=grid_mm),
        _size_section("arm2_open_stub", t2["zs_stub_ohm"], th_st, f1_ghz=f1, sub=sub, grid_mm=grid_mm, is_open_stub=True),
        _size_section("arm3_half", t3["za_series_ohm"], th_s, f1_ghz=f1, sub=sub, grid_mm=grid_mm),
        _size_section("arm3_open_stub", t3["zs_stub_ohm"], th_st, f1_ghz=f1, sub=sub, grid_mm=grid_mm, is_open_stub=True),
    ]
    els_1d: list[dict[str, Any]] = [
        {"type": "tline", "n1": "1", "n2": "m2", "z0_ohm": t2["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        {"type": "open_stub", "n1": "m2", "n2": "0", "z0_ohm": t2["zs_stub_ohm"], "elec_deg": th_st, "f0_ghz": f1},
        {"type": "tline", "n1": "m2", "n2": p2_node, "z0_ohm": t2["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        {"type": "tline", "n1": "1", "n2": "m3", "z0_ohm": t3["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        {"type": "open_stub", "n1": "m3", "n2": "0", "z0_ohm": t3["zs_stub_ohm"], "elec_deg": th_st, "f0_ghz": f1},
        {"type": "tline", "n1": "m3", "n2": p3_node, "z0_ohm": t3["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        {"type": "resistor", "n1": p2_node, "n2": p3_node, "ohm": r_iso},
    ]

    if p2_node != "2":
        to2 = stub_loaded_t_section(r02, z0, f1, f2)
        sections.append(_size_section("out2_half", to2["za_series_ohm"], th_s, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        sections.append(_size_section("out2_open_stub", to2["zs_stub_ohm"], th_st, f1_ghz=f1, sub=sub, grid_mm=grid_mm, is_open_stub=True))
        els_1d += [
            {"type": "tline", "n1": "o2", "n2": "o2m", "z0_ohm": to2["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
            {"type": "open_stub", "n1": "o2m", "n2": "0", "z0_ohm": to2["zs_stub_ohm"], "elec_deg": th_st, "f0_ghz": f1},
            {"type": "tline", "n1": "o2m", "n2": "2", "z0_ohm": to2["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        ]
    if p3_node != "3":
        to3 = stub_loaded_t_section(r03, z0, f1, f2)
        sections.append(_size_section("out3_half", to3["za_series_ohm"], th_s, f1_ghz=f1, sub=sub, grid_mm=grid_mm))
        sections.append(_size_section("out3_open_stub", to3["zs_stub_ohm"], th_st, f1_ghz=f1, sub=sub, grid_mm=grid_mm, is_open_stub=True))
        els_1d += [
            {"type": "tline", "n1": "o3", "n2": "o3m", "z0_ohm": to3["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
            {"type": "open_stub", "n1": "o3m", "n2": "0", "z0_ohm": to3["zs_stub_ohm"], "elec_deg": th_st, "f0_ghz": f1},
            {"type": "tline", "n1": "o3m", "n2": "3", "z0_ohm": to3["za_series_ohm"], "elec_deg": th_s, "f0_ghz": f1},
        ]

    s_1d = _solve_section_s_at_freqs(els_1d, [f1, f2], z0)
    warnings = [w for sec in sections for w in sec.get("warnings", [])]
    res: dict[str, Any] = {
        "status": "CANDIDATE",
        "circuit_level_prediction_unverified_by_hfss": True,
        "disclaimer": _CIRCUIT_DISCLAIMER,
        "topology": "dual_band_stub_unequal_wilkinson",
        "variant": variant,
        "spec": {
            "f1_ghz": round(f1, 4),
            "f2_ghz": round(f2, 4),
            "power_ratio_p3_over_p2": round(k2, 4),
            "ratio_target_db": round(-10.0 * math.log10(k2), 4),
            "z0_ohm": round(z0, 2),
            "r02_ohm": round(r02, 2),
            "r03_ohm": round(r03, 2),
            "grid_mm": grid_mm,
        },
        "resistor": {"r_iso_ohm": r_iso},
        "sections": [{k: v for k, v in s.items() if k != "warnings"} for s in sections],
        "circuit_1d_check": s_1d,
        "circuit_elements_1d": els_1d,
        "warnings": list(dict.fromkeys(warnings)),
    }
    if isinstance(args.get("bands"), list) and args["bands"]:
        freqs = np.linspace(max(0.5, round(0.75 * f1, 2)), round(1.25 * f2, 2), 161)
        from .general_rf_tools import _solve_s_at_freq

        sm = np.stack([_solve_s_at_freq(3, els_1d, float(fg), z0) for fg in freqs], axis=0)
        res["band_eval_1d"] = evaluate_s_bands(freqs, sm, list(args["bands"]))
    return res


def _compact_synthesis_response(full: dict[str, Any], *, keep_geometry: bool = False) -> dict[str, Any]:
    """Enforce strict <= 3900-char budget (AGENTS.md Rule 7) while keeping essential synthesis params."""
    out = dict(full)
    if not keep_geometry:
        out.pop("geometry", None)
    if len(json.dumps(out, ensure_ascii=False)) <= 3880:
        return out

    out.pop("circuit_elements_1d", None)
    if isinstance(out.get("prescreen_25d"), dict):
        p25 = dict(out["prescreen_25d"])
        p25["bands"] = [
            {k: b[k] for k in ("name", "passed", "worst_rl_all_ports_db", "s32_max_db", "excess_loss_23_max_db", "p2_over_p3_db_range") if k in b}
            for b in (p25.get("bands") or [])
        ]
        out["prescreen_25d"] = p25
    if isinstance(out.get("band_eval_1d"), dict):
        be = dict(out["band_eval_1d"])
        be["bands"] = [
            {k: b[k] for k in ("name", "passed", "worst_rl_all_ports_db", "s32_max_db", "p2_over_p3_db_range") if k in b}
            for b in (be.get("bands") or [])
        ]
        out["band_eval_1d"] = be
    if len(json.dumps(out, ensure_ascii=False)) <= 3880:
        return out

    out["sections"] = [
        {k: s[k] for k in ("name", "z0_target_ohm", "width_mm", "length_mm", "elec_deg_f1") if k in s}
        for s in (out.get("sections") or [])
    ]
    if len(json.dumps(out, ensure_ascii=False)) <= 3880:
        return out

    if keep_geometry:
        out.pop("prescreen_25d", None)
        out.pop("circuit_1d_check", None)
        if len(json.dumps(out, ensure_ascii=False)) <= 3880:
            return out

    out.pop("geometry", None)
    out.pop("band_eval_1d", None)
    out.pop("prescreen_25d", None)
    return out


def synthesize_dual_band_divider(args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch dual-band unequal-split synthesis by requested topology."""
    raw_kind = str(args.get("synthesize") or args.get("topology") or "dual_band_unequal_wilkinson").lower()
    merged = dict(args)
    if isinstance(args.get("synthesis"), dict):
        merged.update(args["synthesis"])
        raw_kind = str(merged.get("synthesize") or merged.get("topology") or raw_kind).lower()

    if raw_kind in ("dual_band_stub_unequal", "stub_loaded", "dual_band_stub_unequal_wilkinson", "stub_t"):
        out = synthesize_dual_band_stub_unequal_wilkinson(merged)
    elif raw_kind in ("dual_band_unequal_wilkinson", "dual_band_two_section_unequal", "two_section", "monzon"):
        out = synthesize_dual_band_two_section_unequal_wilkinson(merged)
    else:
        raise ValueError(
            f"Unsupported synthesize={raw_kind!r}; choose 'dual_band_unequal_wilkinson' or 'dual_band_stub_unequal'"
        )

    if merged.get("compact", True):
        out = _compact_synthesis_response(out, keep_geometry=bool(merged.get("include_geometry", False)))
    return out
