"""Task B Turn 1 (rev. Turn 4): Frequency-Selective Dual-Bypass Coupling Absorptive Bandstop Filter (circuit level).

STRICT AGENTS.md section 1/4 COMPLIANCE:
- ZERO HFSS solves. Every number produced here is a CIRCUIT-LEVEL PREDICTION ONLY
  (circuit_level_prediction_unverified_by_hfss = True, status_label = "候选，电路级预测，未经 HFSS 验证").
- All optimizable dimensions snapped to the 0.1 mm grid, widths / gaps >= 0.2 mm.
- Read-only use of r3_route1_topology_screen.py / r4_r6_screen_all.py; nothing under task_b_r3/ is written.

Equivalent circuit:
  P1 -feed(w50,5.0)- P1i -[port match w_pm,l_pm]- A -off- s1 -mid- s2 -off- B -[port match]- P2i -feed(w50,5.0)- P2
  s1,s2 : open stubs; A,B : absorber arms la1 | sh1 | la2 | sh2 || Ra
  Path k (k = L, U): resonant bandpass forward bypass between tap nodes (t1, t2):
     t1 -[edge-coupled section (w_c, gap_c 0.2-0.7, l_c), open24]- x1 -[line l_b/2]- xm -[line l_b/2]- x2 -[coupled]- t2
     xm : open-stub stopband transmission zero (TZ) l_tz ~ lambda_g/4 @ 3.4-3.6 GHz
     Resonance: total electrical length l_b + 2*l_c (+ coupler end corrections) ~ lambda_g/2 at f_k.
  Y_total = Y_core + Y_bypass_L(t1,t2) + Y_bypass_U(t1,t2)  (exact nodal stamp superposition, MNA solve).
  "cut" option: midpoint of each path's line is opened (two open-ended half lines remain on the couplers),
  keeping the end couplers / tap pads attached -> isolates y11 loading from y21 forward transfer.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_exploration.r4_r6_screen_all import _snap, coupled_ms_props, microstrip_props  # noqa: E402
from research_exploration.r3_route1_topology_screen import (  # noqa: E402
    B9_PARAMS, FEED_MM, FREQS_301, KEY_FREQS, PB_HIGH_MASK_301, PB_LOW_MASK_301, SB_MASK_301, W50_MM, Z0_PORT,
    sim_b9_family_point,
)
from rf_agent.m3_coopt_and_routing import l4_realizability_gate  # noqa: E402
from rf_agent.m5_m6_research import normalized_jacobian_analysis  # noqa: E402

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT_JSON = OUT_DIR / "turn1_circuit_verification.json"
STATUS = "候选，电路级预测，未经 HFSS 验证"
C_MM_GHZ = 299.792458

OPT_FREQS = np.array([
    2.0, 2.15, 2.3, 2.45, 2.6, 2.7, 2.75, 2.8,
    3.3, 3.35, 3.4, 3.45, 3.5, 3.55, 3.6, 3.65, 3.7,
    4.2, 4.25, 4.3, 4.45, 4.6, 4.75, 4.9, 5.0,
    2.05, 2.1, 2.25, 2.38, 2.52, 4.38, 4.52, 4.68, 4.83, 4.95,  # dip guards (full-band worst-case IL)
])
OPT_SB = (OPT_FREQS >= 3.3 - 1e-9) & (OPT_FREQS <= 3.7 + 1e-9)
OPT_PB = ~OPT_SB
OPT_PB_LOW = OPT_FREQS < 3.0
OPT_PB_HIGH = OPT_FREQS > 4.0
I20, I28, I42, I50 = (int(np.argmin(np.abs(OPT_FREQS - f))) for f in (2.0, 2.8, 4.2, 5.0))

CLR_MM = 1.0
H_TAP_MM = 2.0

C0B_B9_REOPT = {"w50_mm": 1.7, "ws_mm": 0.2, "ls_mm": 13.5, "wm_mm": 1.9, "l_mid_mm": 12.1, "l_off_mm": 11.6,
                "wa1_mm": 0.5, "la1_mm": 12.9, "wsh1_mm": 3.9, "lsh1_mm": 11.9, "wa2_mm": 0.2, "la2_mm": 14.1,
                "wsh2_mm": 5.5, "lsh2_mm": 12.2, "ra_ohm": 113.0}
CORE_SEED = {"w50_mm": 1.7, "w_stub_mm": 0.2, "len_stub_mm": 13.7, "w_mid_mm": 1.9, "len_mid_mm": 11.3,
             "len_off_mm": 9.8, "w_a1_mm": 0.6, "len_a1_mm": 14.2, "w_sh1_mm": 4.9, "len_sh1_mm": 11.8,
             "w_a2_mm": 0.2, "len_a2_mm": 12.2, "w_sh2_mm": 5.5, "len_sh2_mm": 12.2, "ra_ohm": 133.0,
             "w_pm_mm": 1.7, "len_pm_mm": 0.0}

_MS_CACHE: dict[tuple, tuple[float, complex]] = {}
_CPL_CACHE: dict[tuple, tuple] = {}
LOSSLESS = False  # diagnostic switch only (loss-floor quantification); never used for reported candidate metrics


def ms(w: float, f: float) -> tuple[float, complex]:
    key = (round(w, 4), round(f, 6), LOSSLESS)
    v = _MS_CACHE.get(key)
    if v is None:
        z0, _, g = microstrip_props(w, f)
        v = (z0, complex(0.0, g.imag) if LOSSLESS else g)
        if len(_MS_CACHE) < 400000:
            _MS_CACHE[key] = v
    return v


def y_line(z0: float, g: complex, l_mm: float) -> np.ndarray:
    gl = g * l_mm
    a = 1.0 / (z0 * cmath.tanh(gl))
    b = -1.0 / (z0 * cmath.sinh(gl))
    return np.array([[a, b], [b, a]], dtype=np.complex128)


def y_coupled_open24(w: float, s: float, l_mm: float, f: float) -> np.ndarray:
    """Exact 2-port Y of a symmetric lossy coupled-line section, diagonal ports 1-3, ports 2/4 open."""
    key = (round(w, 4), round(s, 4), round(f, 6), LOSSLESS)
    v = _CPL_CACHE.get(key)
    if v is None:
        v = coupled_ms_props(w, s, f)
        if LOSSLESS:
            v = (v[0], v[1], complex(0.0, v[2].imag), complex(0.0, v[3].imag))
        if len(_CPL_CACHE) < 400000:
            _CPL_CACHE[key] = v
    ze, zo, ge, go = v
    ce, co = 1.0 / cmath.tanh(ge * l_mm), 1.0 / cmath.tanh(go * l_mm)
    se, so = 1.0 / cmath.sinh(ge * l_mm), 1.0 / cmath.sinh(go * l_mm)
    z11 = 0.5 * (ze * ce + zo * co)
    z13 = 0.5 * (ze * se - zo * so)
    return np.linalg.inv(np.array([[z11, z13], [z13, z11]], dtype=np.complex128))


def y_open(z0: float, g: complex, l_mm: float) -> complex:
    return cmath.tanh(g * l_mm) / z0


def y_short(z0: float, g: complex, l_mm: float) -> complex:
    return 1.0 / (z0 * cmath.tanh(g * l_mm))


# tap options: "s" = inner stub nodes (s1, s2), "A" = outer arm nodes (A, B)
CONFIGS: dict[str, dict[str, dict[str, Any]]] = {
    "R1_both_outer": {"L": {"tap": ("A", "B"), "side": "below"}, "U": {"tap": ("A", "B"), "side": "above"}},
    "R2_L_outer_U_inner": {"L": {"tap": ("A", "B"), "side": "below"}, "U": {"tap": ("s1", "s2"), "side": "above"}},
    "R3_L_inner_U_outer": {"L": {"tap": ("s1", "s2"), "side": "above"}, "U": {"tap": ("A", "B"), "side": "below"}},
    "R4_L_port_U_inner": {"L": {"tap": ("P1i", "P2i"), "side": "below"}, "U": {"tap": ("s1", "s2"), "side": "above"}},
    "R5_L_inner_U_port": {"L": {"tap": ("s1", "s2"), "side": "above"}, "U": {"tap": ("P1i", "P2i"), "side": "below"}},
    "R6_both_port": {"L": {"tap": ("P1i", "P2i"), "side": "below"}, "U": {"tap": ("P1i", "P2i"), "side": "above"}},
    # fundamental n=1 (lambda_g/2) bypasses: Path L outer (A,B) ~ lambda_g/2 @ 2.8 GHz, Path U inner (s1,s2) ~ lambda_g/2 @ 4.2 GHz
    "F1_fund_L_outer_U_inner": {"L": {"tap": ("A", "B"), "side": "below", "len_b": (14.0, 36.0)},
                                "U": {"tap": ("s1", "s2"), "side": "above", "len_b": (6.0, 26.0)}},
    # Turn 5b: high-Qu cores + short TZ-loaded even-mode Path L (no 2.0-2.6 GHz mode)
    "H1_3stub_Ls1s3_Uport": {"L": {"tap": ("s1", "s3"), "side": "above", "len_b": (16.0, 26.0), "len_tz": (12.0, 14.5)},
                             "U": {"tap": ("P1i", "P2i"), "side": "below"}},
    "H2_3stub_Ls1s3_UAB": {"L": {"tap": ("s1", "s3"), "side": "above", "len_b": (16.0, 26.0), "len_tz": (12.0, 14.5)},
                           "U": {"tap": ("A", "B"), "side": "below"}},
    "H3_2stub_wide_Ls1s2_Uport": {"L": {"tap": ("s1", "s2"), "side": "above", "len_b": (16.0, 26.0), "len_tz": (12.0, 14.5)},
                                  "U": {"tap": ("P1i", "P2i"), "side": "below"}},
}
PATHS = ("L", "U")
TARGET_F = {"L": 2.8, "U": 4.2}


def path_keys(pp: str) -> list[str]:
    return [f"w_b{pp}_mm", f"len_b{pp}_mm", f"w_tz{pp}_mm", f"len_tz{pp}_mm", f"w_c{pp}_mm", f"gap_c{pp}_mm", f"len_c{pp}_mm"]


def b9_to_core(b: dict[str, float]) -> dict[str, float]:
    return {
        "w50_mm": b["w50_mm"], "w_stub_mm": b["ws_mm"], "len_stub_mm": b["ls_mm"], "w_mid_mm": b["wm_mm"],
        "len_mid_mm": b["l_mid_mm"], "len_off_mm": b["l_off_mm"], "w_a1_mm": b["wa1_mm"], "len_a1_mm": b["la1_mm"],
        "w_sh1_mm": b["wsh1_mm"], "len_sh1_mm": b["lsh1_mm"], "w_a2_mm": b["wa2_mm"], "len_a2_mm": b["la2_mm"],
        "w_sh2_mm": b["wsh2_mm"], "len_sh2_mm": b["lsh2_mm"], "ra_ohm": b["ra_ohm"], "w_pm_mm": 1.7, "len_pm_mm": 0.0,
    }


def path_elements(p, f, pp, t1, t2, node, cut=False):
    """Elements of one resonant bypass between existing nodes t1, t2."""
    cat = f"bypass_{pp}"
    els = []
    x1, x2 = node(f"{pp}_x1"), node(f"{pp}_x2")
    yc = y_coupled_open24(p[f"w_c{pp}_mm"], p[f"gap_c{pp}_mm"], p[f"len_c{pp}_mm"], f)
    els.append((f"{pp}_cpl_in", cat, (t1, x1), yc))
    els.append((f"{pp}_cpl_out", cat, (x2, t2), yc))
    zb, gb = ms(p[f"w_b{pp}_mm"], f)
    half = 0.5 * p[f"len_b{pp}_mm"]
    zt, gt = ms(p[f"w_tz{pp}_mm"], f)
    ytz = y_open(zt, gt, p[f"len_tz{pp}_mm"])
    if cut:  # midpoint opened: each half becomes an open-ended stub; TZ stub kept on the input half
        els.append((f"{pp}_half_a_open", cat, (x1,), y_open(zb, gb, half)))
        els.append((f"{pp}_half_b_open", cat, (x2,), y_open(zb, gb, half)))
    else:
        xm = node(f"{pp}_xm")
        els.append((f"{pp}_line_a", cat, (x1, xm), y_line(zb, gb, half)))
        els.append((f"{pp}_line_b", cat, (xm, x2), y_line(zb, gb, half)))
        els.append((f"{pp}_tz_centre", cat, (xm,), ytz))
    return els


def build_netlist(p, f, cfg, *, use_L, use_U, cut=False):
    els: list[tuple[str, str, tuple[int, ...], Any]] = []
    nid = {"P1": 0, "P2": 1, "A": 2, "B": 3}
    cnt = [4]  # number of distinct electrical nodes (aliases do not count)

    def node(name: str) -> int:
        if name not in nid:
            nid[name] = cnt[0]
            cnt[0] += 1
        return nid[name]

    z50, g50 = ms(p["w50_mm"], f)
    if p.get("len_pm_mm", 0.0) > 0.0:
        p1i, p2i = node("P1i"), node("P2i")
        zp, gp = ms(p["w_pm_mm"], f)
        els.append(("feed_P1", "main", (0, p1i), y_line(z50, g50, FEED_MM)))
        els.append(("feed_P2", "main", (p2i, 1), y_line(z50, g50, FEED_MM)))
        els.append(("pm_L", "main", (p1i, 2), y_line(zp, gp, p["len_pm_mm"])))
        els.append(("pm_R", "main", (3, p2i), y_line(zp, gp, p["len_pm_mm"])))
    else:
        nid["P1i"], nid["P2i"] = 2, 3  # no port-match section: port-side tap coincides with A / B
        els.append(("feed_P1", "main", (0, 2), y_line(z50, g50, FEED_MM)))
        els.append(("feed_P2", "main", (3, 1), y_line(z50, g50, FEED_MM)))
    zo_, go_ = ms(p.get("w_off_mm", p["w50_mm"]), f)
    zm, gm = ms(p["w_mid_mm"], f)
    zs, gs = ms(p["w_stub_mm"], f)
    ys = y_open(zs, gs, p["len_stub_mm"])
    if "len_stub2_mm" in p:  # 3-stub high-Qu core: A-off-s1-mid-s2(centre stub)-mid-s3-off-B
        s1, s2, s3 = node("s1"), node("s2"), node("s3")
        z2_, g2_ = ms(p["w_stub2_mm"], f)
        els.append(("off_L", "main", (2, s1), y_line(zo_, go_, p["len_off_mm"])))
        els.append(("mid_L", "main", (s1, s2), y_line(zm, gm, p["len_mid_mm"])))
        els.append(("mid_R", "main", (s2, s3), y_line(zm, gm, p["len_mid_mm"])))
        els.append(("off_R", "main", (s3, 3), y_line(zo_, go_, p["len_off_mm"])))
        els.append(("stub_s1", "main", (s1,), ys))
        els.append(("stub_s2_centre", "main", (s2,), y_open(z2_, g2_, p["len_stub2_mm"])))
        els.append(("stub_s3", "main", (s3,), ys))
    else:
        s1, s2 = node("s1"), node("s2")
        els.append(("off_L", "main", (2, s1), y_line(zo_, go_, p["len_off_mm"])))
        els.append(("mid", "main", (s1, s2), y_line(zm, gm, p["len_mid_mm"])))
        els.append(("off_R", "main", (s2, 3), y_line(zo_, go_, p["len_off_mm"])))
        els.append(("stub_s1", "main", (s1,), ys))
        els.append(("stub_s2", "main", (s2,), ys))
    za1, ga1 = ms(p["w_a1_mm"], f)
    za2, ga2 = ms(p["w_a2_mm"], f)
    zh1, gh1 = ms(p["w_sh1_mm"], f)
    zh2, gh2 = ms(p["w_sh2_mm"], f)
    yh1 = y_short(zh1, gh1, p["len_sh1_mm"])
    yh2 = y_short(zh2, gh2, p["len_sh2_mm"])
    for side, root in (("L", 2), ("R", 3)):
        n1, n2 = node(f"arm{side}_1"), node(f"arm{side}_2")
        els.append((f"arm{side}_la1", "abs_nonR", (root, n1), y_line(za1, ga1, p["len_a1_mm"])))
        els.append((f"arm{side}_sh1", "abs_nonR", (n1,), yh1))
        els.append((f"arm{side}_la2", "abs_nonR", (n1, n2), y_line(za2, ga2, p["len_a2_mm"])))
        els.append((f"arm{side}_sh2", "abs_nonR", (n2,), yh2))
        els.append((f"Ra_{side}", "resistor", (n2,), 1.0 / p["ra_ohm"]))
    for pp, used in (("L", use_L), ("U", use_U)):
        if used:
            t1, t2 = nid[cfg[pp]["tap"][0]], nid[cfg[pp]["tap"][1]]
            els += path_elements(p, f, pp, t1, t2, node, cut=cut)
    return cnt[0], els


def assemble(n: int, els) -> np.ndarray:
    Y = np.zeros((n, n), dtype=np.complex128)
    for _, _, nodes, y in els:
        if len(nodes) == 1:
            Y[nodes[0], nodes[0]] += y
        else:
            i, j = nodes
            Y[i, i] += y[0, 0]; Y[i, j] += y[0, 1]; Y[j, i] += y[1, 0]; Y[j, j] += y[1, 1]
    return Y


def bypass_y2(p, f, pp) -> np.ndarray:
    """Exact 2x2 Schur-reduced admittance of a stand-alone bypass path on its tap pair (t1, t2)."""
    nid = {"t1": 0, "t2": 1}

    def node(name):
        if name not in nid:
            nid[name] = len(nid)
        return nid[name]
    els = path_elements(p, f, pp, 0, 1, node)
    Y = assemble(len(nid), els)
    a, b = [0, 1], list(range(2, len(nid)))
    return Y[np.ix_(a, a)] - Y[np.ix_(a, b)] @ np.linalg.solve(Y[np.ix_(b, b)], Y[np.ix_(b, a)])


def solve_point(p, f, cfg=None, *, use_L=True, use_U=True, cut=False, power=True) -> dict[str, Any]:
    if cfg is None:
        use_L = use_U = False
    n, els = build_netlist(p, f, cfg, use_L=use_L, use_U=use_U, cut=cut)
    Yt = assemble(n, els)
    g0 = 1.0 / Z0_PORT
    Yt[0, 0] += g0
    Yt[1, 1] += g0
    rhs = np.zeros((n, 2), dtype=np.complex128)
    isrc = 2.0 / math.sqrt(Z0_PORT)
    rhs[0, 0] = isrc
    rhs[1, 1] = isrc
    V = np.linalg.solve(Yt, rhs)
    sq = math.sqrt(Z0_PORT)
    s11 = V[0, 0] / sq - 1.0
    s21 = V[1, 0] / sq
    s12 = V[0, 1] / sq
    s22 = V[1, 1] / sq - 1.0
    out: dict[str, Any] = {"s": (s11, s21, s12, s22)}
    if not power:
        return out
    v = V[:, 0]
    acc = {"resistor": 0.0, "main": 0.0, "abs_nonR": 0.0, "bypass_L": 0.0, "bypass_U": 0.0}
    per_el: dict[str, float] = {}
    for tag, cat, nodes, y in els:
        if len(nodes) == 1:
            pw = float((abs(v[nodes[0]]) ** 2 * np.conj(y)).real)
        else:
            vv = v[list(nodes)]
            pw = float(np.real(np.vdot(y @ vv, vv)))
        acc[cat] += pw
        per_el[tag] = pw
    p_ref, p_tr = abs(s11) ** 2, abs(s21) ** 2
    total = p_ref + p_tr + sum(acc.values())
    out.update({
        "p_ref_pct": 100 * p_ref, "p_trans_pct": 100 * p_tr,
        "p_resistors_pct": 100 * acc["resistor"], "p_main_pct": 100 * acc["main"],
        "p_abs_nonR_pct": 100 * acc["abs_nonR"],
        "p_bypass_L_pct": 100 * acc["bypass_L"], "p_bypass_U_pct": 100 * acc["bypass_U"],
        "conservation_err_pct": 100 * (total - 1.0),
        "p_in_check_err_pct": 100 * (float((v[0] * np.conj(isrc - v[0] * g0)).real) - (1 - p_ref)),
        "per_element_pct": {k: 100 * x for k, x in per_el.items()},
    })
    return out


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


def sweep(p, freqs, cfg=None, **kw):
    rows = [solve_point(p, float(f), cfg, **kw) for f in freqs]
    return rows, np.array([r["s"] for r in rows], dtype=np.complex128)


# ---------------------------------------------------------------------------
# Feasibility, objective, optimisation
# ---------------------------------------------------------------------------

def core_span(p) -> float:
    return 2 * p["len_off_mm"] + (2 if "len_stub2_mm" in p else 1) * p["len_mid_mm"]


def tap_span(p, tap) -> float:
    if tap == ("s1", "s2"):
        return p["len_mid_mm"]
    if tap == ("s1", "s3"):
        return 2 * p["len_mid_mm"]
    if tap == ("P1i", "P2i"):
        return 2 * p.get("len_pm_mm", 0.0) + core_span(p)
    return core_span(p)


def path_len_req(p, pp, cfg) -> float:
    """Minimum routed centre-line length for a non-crossing compact route between the tap pads."""
    span = tap_span(p, cfg[pp]["tap"])
    if cfg[pp]["tap"] in (("s1", "s2"), ("s1", "s3")):  # route above, must clear stub roots (and centre stub)
        span -= 2 * (0.5 * p["w_stub_mm"] + CLR_MM + 0.5 * p[f"w_b{pp}_mm"])
    return max(span, 2.0) + 2 * H_TAP_MM


def path_len_have(p, pp) -> float:
    return p[f"len_b{pp}_mm"] + 2 * p[f"len_c{pp}_mm"]


def geom_penalty(p, cfg, use_L=True, use_U=True) -> float:
    pen = 0.0
    if cfg is not None:
        for pp, used in (("L", use_L), ("U", use_U)):
            if used:
                pen += max(0.0, path_len_req(p, pp, cfg) - path_len_have(p, pp)) ** 2
                if cfg[pp]["side"] == "below":  # pocket between main line and inward arm stubs sh1
                    need = H_TAP_MM + 0.5 * p[f"w_b{pp}_mm"] + CLR_MM + 0.5 * p["w_sh1_mm"]
                    pen += max(0.0, need - p["len_a1_mm"]) ** 2
    span = core_span(p)
    pen += max(0.0, 2 * max(p["len_sh1_mm"], p["len_sh2_mm"]) + CLR_MM - span) ** 2
    if "len_stub2_mm" in p:  # three open stubs side by side above the line must not touch (stub widths + gap)
        pen += max(0.0, 0.5 * (p["w_stub_mm"] + p["w_stub2_mm"]) + 0.2 - p["len_mid_mm"]) ** 2
    return pen


def spec_terms(S: np.ndarray) -> tuple[float, dict[str, float]]:
    s11, s21, s12, s22 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    s11d, s21d, s22d = db(s11), db(s21), db(s22)
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    sb_s21 = float(np.max(s21d[OPT_SB]))
    sb_ref = float(max(np.max(s11d[OPT_SB]), np.max(s22d[OPT_SB])))
    sb_abs = float(min(np.min(a1[OPT_SB]), np.min(a2[OPT_SB])))
    il = -s21d
    pb_max = float(np.max(il[OPT_PB]))
    pb_mean = float(np.mean(il[OPT_PB]))
    end_pen = max(0.0, il[I20] - il[I28] + 0.03) + max(0.0, il[I50] - il[I42] + 0.03)
    j = (
        30.0 * pb_max + 4.0 * pb_mean + 10.0 * end_pen
        + 15.0 * max(0.0, sb_ref + 17.0) ** 2 + 4.0 * max(0.0, sb_ref + 17.0)
        + 8.0 * max(0.0, sb_s21 + 22.0) ** 2 + 2.0 * max(0.0, sb_s21 + 22.0)
        + 3.0 * max(0.0, 97.5 - sb_abs) ** 2
    )
    return j, {"pb_max": pb_max, "sb_s21": sb_s21, "sb_ref": sb_ref, "sb_abs": sb_abs}


EDGE_PROBE = {"L": 2.9, "U": 4.1}   # skirt frequencies just outside the inner edges


def edge_shift_jac(p, cfg, h=0.5, df=0.01) -> np.ndarray:
    """2x2 linearised inner-edge shift (MHz/mm): rows (low edge, high edge), cols (len_bL, len_bU).
    edge shift = -(dS21/dL)/(dS21/df) at the skirt probe (constant-level contour)."""
    J = np.zeros((2, 2))
    for r, pe in enumerate(PATHS):
        fe = EDGE_PROBE[pe]
        sf = (float(db(solve_point(p, fe + df, cfg, power=False)["s"][1])) -
              float(db(solve_point(p, fe - df, cfg, power=False)["s"][1]))) / (2 * df)  # dB/GHz
        for c, pp in enumerate(PATHS):
            k = f"len_b{pp}_mm"
            sp = float(db(solve_point({**p, k: p[k] + h}, fe, cfg, power=False)["s"][1]))
            sm = float(db(solve_point({**p, k: p[k] - h}, fe, cfg, power=False)["s"][1]))
            J[r, c] = -1000.0 * ((sp - sm) / (2 * h)) / (sf if abs(sf) > 1e-6 else 1e-6)
    return J


def y21_targets(p) -> dict[str, float]:
    return {pp: float(abs(bypass_y2(p, TARGET_F[pp], pp)[0, 1]) * Z0_PORT) for pp in PATHS}


def angle_deg(J: np.ndarray) -> float:
    a, b = J[:, 0], J[:, 1]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)) / (na * nb))))


Y21_MIN = 0.06       # design margin above the 0.05 audit floor
EDGE_MIN_MHZ = 18.0  # design margin above the 15 MHz/mm audit floor
CUT_MIN_DB = 0.28    # cut-path IL penalty floor at 2.8 / 4.2 GHz (forward-transfer evidence)


class Obj:
    def __init__(self, base, keys, cfg, w_aux=1.0, il_ref=None):
        self.base, self.keys, self.cfg, self.w_aux, self.il_ref = base, keys, cfg, w_aux, il_ref

    def params(self, x) -> dict[str, float]:
        p = dict(self.base)
        p.update({k: float(v) for k, v in zip(self.keys, x)})
        if p.get("len_pm_mm", 0.0) < 0.3:
            p["len_pm_mm"] = 0.0
        return p

    def __call__(self, x) -> float:
        p = self.params(x)
        try:
            _, S = sweep(p, OPT_FREQS, self.cfg, power=False)
            if not np.all(np.isfinite(S)):
                return 1e6
            j, _ = spec_terms(S)
            if self.cfg is not None and self.w_aux > 0:
                y = y21_targets(p)
                j += self.w_aux * 200.0 * sum(max(0.0, Y21_MIN - y[pp]) for pp in PATHS)
                J = edge_shift_jac(p, self.cfg)
                own = (abs(J[0, 0]), abs(J[1, 1]))
                j += self.w_aux * 1.0 * sum(max(0.0, EDGE_MIN_MHZ - o) for o in own)
                j += self.w_aux * 3.0 * (abs(J[1, 0]) / (own[0] + 1.0) + abs(J[0, 1]) / (own[1] + 1.0))
                if self.il_ref is not None:  # must strictly beat the same-order core-only control at both inner edges
                    il_now = -db(S[:, 1])
                    j += self.w_aux * 40.0 * (max(0.0, il_now[I28] - (self.il_ref[0] - 0.03)) + max(0.0, il_now[I42] - (self.il_ref[1] - 0.03)))
                    j += self.w_aux * 40.0 * (max(0.0, float(np.max(il_now[OPT_PB_LOW])) - (self.il_ref[2] - 0.03)) + max(0.0, float(np.max(il_now[OPT_PB_HIGH])) - (self.il_ref[3] - 0.03)))
                # forward-transfer proof: cutting the path midpoints must cost >= CUT_MIN_DB at 2.8 and 4.2 GHz
                for fk in (2.8, 4.2):
                    il_f = -float(db(solve_point(p, fk, self.cfg, power=False)["s"][1]))
                    il_c = -float(db(solve_point(p, fk, self.cfg, cut=True, power=False)["s"][1]))
                    j += self.w_aux * 20.0 * max(0.0, CUT_MIN_DB - (il_c - il_f))
        except (np.linalg.LinAlgError, ZeroDivisionError, ValueError, OverflowError):
            return 1e6
        return j + 20.0 * geom_penalty(p, self.cfg)


CORE_BOUNDS = {
    "w_stub_mm": (0.2, 3.0), "len_stub_mm": (11.0, 16.0), "w_mid_mm": (0.6, 4.5), "len_mid_mm": (8.0, 18.0),
    "len_off_mm": (7.0, 16.0), "w_a1_mm": (0.2, 1.5), "len_a1_mm": (9.0, 17.0), "w_sh1_mm": (1.0, 5.5),
    "len_sh1_mm": (10.0, 14.5), "w_a2_mm": (0.2, 1.5), "len_a2_mm": (9.0, 16.0), "w_sh2_mm": (1.0, 5.5),
    "len_sh2_mm": (10.0, 14.5), "ra_ohm": (40.0, 220.0), "w_pm_mm": (0.6, 4.5), "len_pm_mm": (0.0, 12.0),
}


def path_bounds(pp: str, cfg: dict[str, Any] | None = None) -> dict[str, tuple[float, float]]:
    lb = (cfg or {}).get(pp, {}).get("len_b", (8.0, 90.0))
    lt = (cfg or {}).get(pp, {}).get("len_tz", (9.0, 16.0))
    return {f"w_b{pp}_mm": (0.2, 2.5), f"len_b{pp}_mm": lb, f"w_tz{pp}_mm": (0.2, 2.5),
            f"len_tz{pp}_mm": lt, f"w_c{pp}_mm": (0.2, 1.5), f"gap_c{pp}_mm": (0.2, 0.7),
            f"len_c{pp}_mm": (3.0, 16.0)}


CORE3_BOUNDS = {
    "w_stub_mm": (0.4, 2.0), "len_stub_mm": (11.5, 15.0), "w_stub2_mm": (0.4, 2.0), "len_stub2_mm": (11.0, 15.0),
    "w_mid_mm": (1.5, 4.5), "len_mid_mm": (8.0, 14.0), "w_off_mm": (1.2, 4.0), "len_off_mm": (8.0, 15.0),
    "w_a1_mm": (0.2, 1.5), "len_a1_mm": (9.0, 16.0), "w_sh1_mm": (2.0, 5.5), "len_sh1_mm": (10.5, 14.0),
    "w_a2_mm": (0.2, 1.2), "len_a2_mm": (9.0, 15.0), "w_sh2_mm": (2.0, 5.5), "len_sh2_mm": (10.5, 14.0),
    "ra_ohm": (60.0, 200.0), "w_pm_mm": (1.2, 4.0), "len_pm_mm": (0.0, 14.0),
}
D4_CORE3 = {"w50_mm": 1.7, "w_pm_mm": 2.3, "len_pm_mm": 9.7, "w_off_mm": 2.8, "len_off_mm": 11.4, "w_stub_mm": 0.4,
            "len_stub_mm": 13.5, "w_stub2_mm": 0.9, "len_stub2_mm": 12.9, "w_mid_mm": 3.4, "len_mid_mm": 11.4,
            "w_a1_mm": 0.8, "len_a1_mm": 12.2, "w_sh1_mm": 5.5, "len_sh1_mm": 12.5, "w_a2_mm": 0.2, "len_a2_mm": 11.9,
            "w_sh2_mm": 5.5, "len_sh2_mm": 12.2, "ra_ohm": 124.0}
CORE2W_BOUNDS = {**CORE_BOUNDS, "w_stub_mm": (0.4, 1.8), "w_mid_mm": (1.0, 4.5), "w_off_mm": (1.2, 4.0)}


def snap_params(p, bounds) -> dict[str, float]:
    out = {}
    for k, v in p.items():
        if k in bounds:
            v = min(max(v, bounds[k][0]), bounds[k][1])
        if k.endswith("_ohm"):
            out[k] = float(round(v))
        elif k == "len_pm_mm":
            out[k] = 0.0 if v < 0.3 else _snap(v, 0.1)
        else:
            out[k] = max(_snap(v, 0.1), 0.2)
    return out


def grid_refine(obj: Obj, p, bounds, passes=2):
    cur = dict(p)
    best = obj([cur[k] for k in obj.keys])
    for _ in range(passes):
        improved = False
        for k in obj.keys:
            step = 1.0 if k.endswith("_ohm") else 0.1
            for mult in (1, -1, 3, -3):
                trial = snap_params({**cur, k: cur[k] + mult * step}, bounds)
                val = obj([trial[kk] for kk in obj.keys])
                if val < best - 1e-9:
                    best, cur, improved = val, trial, True
                    break
        if not improved:
            break
    return cur, best


def _x0(base, keys, bounds):
    return np.array([min(max(base[k], bounds[k][0] + 1e-6), bounds[k][1] - 1e-6) for k in keys])


def resonant_seed(core: dict[str, float], cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Analytic seed: l_b + 2 l_c = lambda_g/2 at f_k (n=1); TZ stub = lambda_g/4 at 3.5 GHz; tight couplers."""
    s = dict(core)
    for pp in PATHS:
        w = 0.6
        _, ee, _ = microstrip_props(w, TARGET_F[pp])
        half = C_MM_GHZ / (2 * TARGET_F[pp] * math.sqrt(ee))
        lc = 0.5 * half * 0.5
        _, ee_tz, _ = microstrip_props(0.6, 3.5)
        s.update({f"w_b{pp}_mm": w, f"len_c{pp}_mm": lc, f"len_b{pp}_mm": half - 2 * lc, f"w_c{pp}_mm": 0.4,
                  f"gap_c{pp}_mm": 0.2, f"w_tz{pp}_mm": 0.6, f"len_tz{pp}_mm": C_MM_GHZ / (4 * 3.5 * math.sqrt(ee_tz))})
    return s


def optimize(cfg_name: str | None, *, maxiter: int, popsize: int, workers: int, seed: int, w_aux: float = 1.0,
             base: dict[str, float] | None = None, core_window: float | None = None,
             path_window: float | None = None, il_ref=None):
    cfg = CONFIGS[cfg_name] if cfg_name else None
    cb = CORE3_BOUNDS if (base is not None and "len_stub2_mm" in base) else (CORE2W_BOUNDS if (base is not None and "w_off_mm" in base) else CORE_BOUNDS)
    bounds = dict(cb)
    if core_window is not None and base is not None:  # local co-optimisation window around a warm-start core
        for k, (lo_, hi_) in cb.items():
            c = base[k]
            span = core_window * (hi_ - lo_)
            bounds[k] = (max(lo_, c - span), min(hi_, c + span))
    if cfg:
        for pp in PATHS:
            for k, (lo_, hi_) in path_bounds(pp, cfg).items():
                if path_window is not None and base is not None and k in base:
                    span = path_window * (hi_ - lo_)
                    bounds[k] = (max(lo_, base[k] - span), min(hi_, base[k] + span))
                else:
                    bounds[k] = (lo_, hi_)
    keys = list(bounds)
    base = base or (resonant_seed(CORE_SEED) if cfg else dict(CORE_SEED))
    obj = Obj(base, keys, cfg, w_aux, il_ref)
    lo = np.array([bounds[k][0] for k in keys]); hi = np.array([bounds[k][1] for k in keys])
    t0 = time.perf_counter()
    de = differential_evolution(obj, list(zip(lo, hi)), seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8,
                                mutation=(0.4, 0.9), recombination=0.9, polish=False, workers=workers,
                                updating="deferred", init="sobol", x0=_x0(base, keys, bounds))
    pw = minimize(obj, de.x, method="Powell", bounds=list(zip(lo, hi)), options={"maxfev": 1200, "xtol": 1e-3, "ftol": 1e-6})
    xb = pw.x if pw.fun <= de.fun else de.x
    p_cont = obj.params(np.clip(xb, lo, hi))
    p_snap, j_snap = grid_refine(obj, snap_params(p_cont, bounds), bounds)
    dt = time.perf_counter() - t0
    print(f"[OPT {cfg_name or 'Core_only_reopt_control'} seed={seed}] DE={de.fun:.3f} Powell={pw.fun:.3f} snapped={j_snap:.3f} t={dt:.1f}s", flush=True)
    return {"config": cfg_name or "Core_only_reopt_control", "seed": seed, "params": p_snap, "bounds": bounds,
            "obj_de": float(de.fun), "obj_powell_continuous": float(pw.fun), "obj_snapped_grid": float(j_snap),
            "params_continuous": {k: round(v, 5) for k, v in p_cont.items()}, "elapsed_s": round(dt, 1)}


def edge_freqs(p, cfg, level_db=1.0) -> tuple[float, float]:
    """Lower skirt (2.6-3.3 GHz) / upper skirt (3.7-4.4 GHz) frequency where IL crosses level_db (2 MHz grid + lin. interp.)."""
    out = []
    for lo, hi, rising in ((2.6, 3.3, True), (3.7, 4.4, False)):
        fs = np.arange(lo, hi + 1e-9, 0.002)
        il = -db(np.array([solve_point(p, float(f), cfg, power=False)["s"][1] for f in fs]))
        above = il > level_db
        if rising:
            idx = int(np.argmax(above)) if above.any() else len(fs) - 1
            if idx == 0:
                out.append(float(fs[0])); continue
            f0, f1, y0, y1 = fs[idx - 1], fs[idx], il[idx - 1], il[idx]
        else:
            idx = int(len(fs) - 1 - np.argmax(above[::-1])) if above.any() else 0
            if idx == len(fs) - 1:
                out.append(float(fs[-1])); continue
            f0, f1, y0, y1 = fs[idx], fs[idx + 1], il[idx], il[idx + 1]
        out.append(float(f0 + (level_db - y0) * (f1 - f0) / (y1 - y0)))
    return out[0], out[1]

def evaluate(p, cfg, *, use_L, use_U, label, cut=False) -> dict[str, Any]:
    rows, S = sweep(p, FREQS_301, cfg, use_L=use_L, use_U=use_U, cut=cut, power=True)
    s11, s21, s12, s22 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    s11d, s21d, s22d = db(s11), db(s21), db(s22)
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    cons = max(abs(r["conservation_err_pct"]) for r in rows)
    pin_err = max(abs(r["p_in_check_err_pct"]) for r in rows)
    max_sv = max(float(np.linalg.svd(np.array([[S[i, 0], S[i, 2]], [S[i, 1], S[i, 3]]]), compute_uv=False)[0]) for i in range(len(S)))
    recip = float(np.max(np.abs(s21 - s12)))
    symm = float(np.max(np.abs(s11 - s22)))

    def band(mask):
        i = int(np.argmin(s21d[mask]))
        return {"max_il_db": round(float(-s21d[mask][i]), 4), "max_il_freq_ghz": round(float(FREQS_301[mask][i]), 3),
                "mean_il_db": round(float(np.mean(-s21d[mask])), 4), "max_s11_db": round(float(np.max(s11d[mask])), 3)}

    sb = {
        "max_s21_db": round(float(np.max(s21d[SB_MASK_301])), 3),
        "max_s21_freq_ghz": round(float(FREQS_301[SB_MASK_301][np.argmax(s21d[SB_MASK_301])]), 3),
        "max_s11_db": round(float(np.max(s11d[SB_MASK_301])), 3),
        "max_s22_db": round(float(np.max(s22d[SB_MASK_301])), 3),
        "min_a1_pct": round(float(np.min(a1[SB_MASK_301])), 3),
        "min_a2_pct": round(float(np.min(a2[SB_MASK_301])), 3),
    }
    sb["margins"] = {
        "s21_margin_vs_neg20_db": round(-20.0 - sb["max_s21_db"], 3),
        "s11_margin_vs_neg15_db": round(-15.0 - sb["max_s11_db"], 3),
        "s22_margin_vs_neg15_db": round(-15.0 - sb["max_s22_db"], 3),
        "a1_margin_vs_95_pct": round(sb["min_a1_pct"] - 95.0, 3),
        "a2_margin_vs_95_pct": round(sb["min_a2_pct"] - 95.0, 3),
    }
    sb["all_stopband_specs_met"] = bool(min(sb["margins"].values()) >= 0.0)
    key = {}
    for ft in KEY_FREQS:
        i = int(np.argmin(np.abs(FREQS_301 - ft)))
        r = rows[i]
        key[f"{ft:.1f}G"] = {
            "s11_db": round(float(s11d[i]), 3), "s22_db": round(float(s22d[i]), 3), "s21_db": round(float(s21d[i]), 4),
            "s21_deg": round(math.degrees(cmath.phase(s21[i])), 2),
            "p_ref_pct": round(r["p_ref_pct"], 4), "p_trans_pct": round(r["p_trans_pct"], 4),
            "p_resistors_pct": round(r["p_resistors_pct"], 4), "p_main_pct": round(r["p_main_pct"], 4),
            "p_abs_nonR_pct": round(r["p_abs_nonR_pct"], 4),
            "p_bypass_L_pct": round(r["p_bypass_L_pct"], 4), "p_bypass_U_pct": round(r["p_bypass_U_pct"], 4),
            "sum_pct": round(r["p_ref_pct"] + r["p_trans_pct"] + r["p_resistors_pct"] + r["p_main_pct"] + r["p_abs_nonR_pct"] + r["p_bypass_L_pct"] + r["p_bypass_U_pct"], 9),
            "conservation_err_pct": float(f"{r['conservation_err_pct']:.3e}"),
        }
    lo_b, hi_b = band(PB_LOW_MASK_301), band(PB_HIGH_MASK_301)
    return {
        "label": label,
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": STATUS,
        "uses_path_L": use_L, "uses_path_U": use_U, "bypass_midpoints_cut_open": cut,
        "checks": {
            "max_abs_conservation_err_pct": float(f"{cons:.3e}"),
            "conservation_assert_lt_1e-6_pct": bool(cons < 1e-6),
            "max_abs_input_power_crosscheck_err_pct": float(f"{pin_err:.3e}"),
            "passive_max_sv": round(max_sv, 8), "passivity_ok": bool(max_sv <= 1.0 + 1e-12),
            "max_reciprocity_err": float(f"{recip:.3e}"), "reciprocity_ok": bool(recip < 1e-9),
            "max_symmetry_err_s11_s22": float(f"{symm:.3e}"), "symmetry_ok": bool(symm < 1e-9),
        },
        "stopband_3p3_3p7": sb,
        "passband_lower_2p0_2p8": lo_b, "passband_upper_4p2_5p0": hi_b,
        "passband_max_il_db": round(max(lo_b["max_il_db"], hi_b["max_il_db"]), 4),
        "key_points": key,
        "_arrays": {"s11_db": s11d, "s21_db": s21d, "s22_db": s22d},
    }


def assert_checks(ev: dict[str, Any]) -> None:
    c = ev["checks"]
    assert c["conservation_assert_lt_1e-6_pct"], (ev["label"], c)
    assert c["passivity_ok"], (ev["label"], c)
    assert c["reciprocity_ok"], (ev["label"], c)
    assert c["symmetry_ok"], (ev["label"], c)


DELTAS = (-1.0, -0.5, 0.0, 0.5, 1.0)
METRICS = ["s21_db_at_2p8", "s21_db_at_4p2", "edge1dB_low_ghz", "edge1dB_high_ghz", "sb_max_s21_db", "sb_max_s11_db"]
DY_TOL = [0.05, 0.05, 0.010, 0.010, 1.0, 1.0]


def point_metrics(p, cfg) -> dict[str, float]:
    s28 = solve_point(p, 2.8, cfg, power=False)["s"][1]
    s42 = solve_point(p, 4.2, cfg, power=False)["s"][1]
    e_lo, e_hi = edge_freqs(p, cfg, 1.0)
    fs = FREQS_301[SB_MASK_301]
    S = np.array([solve_point(p, float(f), cfg, power=False)["s"] for f in fs])
    return {
        "s21_db_at_2p8": float(db(s28)), "s21_db_at_4p2": float(db(s42)),
        "edge1dB_low_ghz": e_lo, "edge1dB_high_ghz": e_hi,
        "sb_max_s21_db": float(np.max(db(S[:, 1]))),
        "sb_max_s11_db": float(max(np.max(db(S[:, 0])), np.max(db(S[:, 3])))),
    }


def perturbation_study(p, cfg, primary: dict[str, str]) -> dict[str, Any]:
    """primary maps path name -> primary length key. Other path held fixed. Slopes are LS fits over +-1 mm."""
    sweeps = {}
    J_cols = []
    for pp in PATHS:
        key = primary[pp]
        rows = []
        for dlt in DELTAS:
            q = dict(p)
            q[key] = _snap(p[key] + dlt, 0.1)
            m = point_metrics(q, cfg)
            _, S = sweep(q, FREQS_301, cfg, power=False)
            s21d = db(S[:, 1])
            m["pb_low_max_il_db"] = float(-np.min(s21d[PB_LOW_MASK_301]))
            m["pb_high_max_il_db"] = float(-np.min(s21d[PB_HIGH_MASK_301]))
            rows.append({"delta_mm": dlt, key: q[key], **{k: round(v, 5) for k, v in m.items()}})
        sweeps[pp] = {"perturbed_variable": key, "held_fixed": [primary[o] for o in PATHS if o != pp], "rows": rows}
        dvec = np.array(DELTAS)
        J_cols.append([float(np.polyfit(dvec, np.array([r[mn] for r in rows]), 1)[0]) for mn in METRICS])
    return {"sweeps": sweeps, "J_raw_per_mm": np.array(J_cols).T}


def self_test() -> dict[str, Any]:
    out = {}
    for name, bp in (("C0_b9_aligned", B9_PARAMS), ("C0b_b9_reopt", C0B_B9_REOPT)):
        p = b9_to_core(bp)
        err = 0.0
        for f in FREQS_301[::10]:
            a = solve_point(p, float(f), None, power=False)["s"]
            b = sim_b9_family_point(bp, float(f))["s"]
            err = max(err, max(abs(complex(x) - complex(y)) for x, y in zip(a, b)))
        assert err < 1e-9, (name, err)
        ev = evaluate(p, None, use_L=False, use_U=False, label=name)
        assert_checks(ev)
        out[name] = {
            "max_abs_S_diff_vs_r3_cascade_solver": float(f"{err:.3e}"),
            "passband_lower_2p0_2p8": ev["passband_lower_2p0_2p8"], "passband_upper_4p2_5p0": ev["passband_upper_4p2_5p0"],
            "il_2p8_db": -ev["key_points"]["2.8G"]["s21_db"], "il_4p2_db": -ev["key_points"]["4.2G"]["s21_db"],
            "stopband_3p3_3p7": {k: v for k, v in ev["stopband_3p3_3p7"].items() if k != "margins"},
            "key_points": ev["key_points"],
        }
    return out


def var_meta(p):
    return {k: {"var": f"p_{k}", "unit": ("ohm" if k.endswith("_ohm") else "mm"), "role": ("locked" if k == "w50_mm" else "independent")} for k in p}


def strip(ev):
    return {k: v for k, v in ev.items() if k != "_arrays"}


def plot(evs: dict[str, dict[str, Any]], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for lbl, ev in evs.items():
        ax[0].plot(FREQS_301, ev["_arrays"]["s21_db"], label=lbl)
        ax[1].plot(FREQS_301, ev["_arrays"]["s11_db"], label=lbl)
    for a, t in zip(ax, ("|S21| (dB)", "|S11| (dB)")):
        a.axvspan(3.3, 3.7, color="0.9"); a.set_xlabel("GHz"); a.set_title(t + "  候选，电路级预测，未经 HFSS 验证", fontsize=9)
        a.grid(alpha=0.3); a.legend(fontsize=7)
    ax[0].set_ylim(-50, 1); ax[1].set_ylim(-50, 0)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
















# ---------------------------------------------------------------------------
# Frozen candidates (0.1 mm grid snapped outputs of the bounded Turn 4/5 optimisation runs, recorded in-code so that
# main() is standalone). Reproduce with: --reoptimize (runs optimize() for F1 from the analytic resonant seed).
# ---------------------------------------------------------------------------
CTRL_SAME_ORDER = {"w50_mm": 1.7, "w_stub_mm": 0.2, "len_stub_mm": 13.8, "w_mid_mm": 1.9, "len_mid_mm": 11.1, "len_off_mm": 10.0,
                   "w_a1_mm": 0.7, "len_a1_mm": 12.8, "w_sh1_mm": 5.5, "len_sh1_mm": 12.0, "w_a2_mm": 0.2, "len_a2_mm": 12.7,
                   "w_sh2_mm": 5.5, "len_sh2_mm": 12.2, "ra_ohm": 119.0, "w_pm_mm": 1.9, "len_pm_mm": 9.6}
FROZEN = {
    "R5_L_inner_U_port": {"w50_mm": 1.7, "w_stub_mm": 0.2, "len_stub_mm": 13.7, "w_mid_mm": 1.3, "len_mid_mm": 9.0, "len_off_mm": 11.2, "w_a1_mm": 0.7, "len_a1_mm": 14.3, "w_sh1_mm": 5.5, "len_sh1_mm": 11.9, "w_a2_mm": 0.2, "len_a2_mm": 12.5, "w_sh2_mm": 5.5, "len_sh2_mm": 12.2, "ra_ohm": 119.0, "w_pm_mm": 1.9, "len_pm_mm": 6.3, "w_bL_mm": 0.5, "len_cL_mm": 4.8, "len_bL_mm": 33.5, "w_cL_mm": 0.8, "gap_cL_mm": 0.2, "w_tzL_mm": 1.7, "len_tzL_mm": 9.4, "w_bU_mm": 1.5, "len_cU_mm": 3.2, "len_bU_mm": 59.8, "w_cU_mm": 0.4, "gap_cU_mm": 0.4, "w_tzU_mm": 1.8, "len_tzU_mm": 11.1},
    "F1_fund_L_outer_U_inner": {"w50_mm": 1.7, "w_stub_mm": 0.2, "len_stub_mm": 13.6, "w_mid_mm": 1.7, "len_mid_mm": 9.5, "len_off_mm": 9.1, "w_a1_mm": 0.7, "len_a1_mm": 12.3, "w_sh1_mm": 5.4, "len_sh1_mm": 12.1, "w_a2_mm": 0.2, "len_a2_mm": 13.6, "w_sh2_mm": 5.5, "len_sh2_mm": 12.2, "ra_ohm": 105.0, "w_pm_mm": 2.1, "len_pm_mm": 9.3, "w_bL_mm": 0.5, "len_cL_mm": 3.3, "len_bL_mm": 36.0, "w_cL_mm": 0.5, "gap_cL_mm": 0.4, "w_tzL_mm": 1.2, "len_tzL_mm": 11.6, "w_bU_mm": 2.0, "len_cU_mm": 5.4, "len_bU_mm": 14.6, "w_cU_mm": 0.8, "gap_cU_mm": 0.5, "w_tzU_mm": 1.4, "len_tzU_mm": 13.9},
    "F1b_fund_L_outer_U_inner_seeded": {"w50_mm": 1.7, "w_stub_mm": 0.2, "len_stub_mm": 13.5, "w_mid_mm": 1.6, "len_mid_mm": 8.7, "len_off_mm": 8.1, "w_a1_mm": 0.7, "len_a1_mm": 12.9, "w_sh1_mm": 5.3, "len_sh1_mm": 12.0, "w_a2_mm": 0.2, "len_a2_mm": 13.0, "w_sh2_mm": 5.5, "len_sh2_mm": 12.1, "ra_ohm": 102.0, "w_pm_mm": 2.2, "len_pm_mm": 10.7, "w_bL_mm": 0.3, "len_cL_mm": 6.1, "len_bL_mm": 16.8, "w_cL_mm": 0.5, "gap_cL_mm": 0.2, "w_tzL_mm": 1.4, "len_tzL_mm": 12.3, "w_bU_mm": 2.3, "len_cU_mm": 7.2, "len_bU_mm": 15.1, "w_cU_mm": 0.8, "gap_cU_mm": 0.5, "w_tzU_mm": 1.7, "len_tzU_mm": 14.6},
}
# Turn 5b: same-order 3-stub control (DE maxiter 40 / popsize 8 from D4, snapped) and 3-stub dual-bypass candidates
CORE3_CTRL_SAME_ORDER = {"w50_mm": 1.7, "w_pm_mm": 2.5, "len_pm_mm": 9.9, "w_off_mm": 3.5, "len_off_mm": 10.8, "w_stub_mm": 0.4, "len_stub_mm": 13.5, "w_stub2_mm": 0.9, "len_stub2_mm": 13.1, "w_mid_mm": 4.3, "len_mid_mm": 9.8, "w_a1_mm": 0.9, "len_a1_mm": 11.5, "w_sh1_mm": 5.5, "len_sh1_mm": 12.6, "w_a2_mm": 0.2, "len_a2_mm": 12.1, "w_sh2_mm": 5.5, "len_sh2_mm": 12.1, "ra_ohm": 126.0}
FROZEN.update({
    "H1_3stub_Ls1s3_Uport": {"w50_mm": 1.7, "w_pm_mm": 2.6, "len_pm_mm": 8.2, "w_off_mm": 3.8, "len_off_mm": 10.2, "w_stub_mm": 0.5, "len_stub_mm": 13.5, "w_stub2_mm": 1.0, "len_stub2_mm": 13.4, "w_mid_mm": 4.3, "len_mid_mm": 9.1, "w_a1_mm": 1.0, "len_a1_mm": 11.7, "w_sh1_mm": 5.5, "len_sh1_mm": 12.4, "w_a2_mm": 0.2, "len_a2_mm": 12.8, "w_sh2_mm": 5.5, "len_sh2_mm": 12.1, "ra_ohm": 120.0, "w_bL_mm": 0.4, "len_bL_mm": 23.6, "w_cL_mm": 0.4, "gap_cL_mm": 0.3, "len_cL_mm": 3.9, "w_tzL_mm": 0.5, "len_tzL_mm": 13.1, "w_bU_mm": 0.7, "len_bU_mm": 59.4, "w_cU_mm": 0.5, "gap_cU_mm": 0.2, "len_cU_mm": 3.6, "w_tzU_mm": 0.7, "len_tzU_mm": 13.3},
    "H2_3stub_Ls1s3_UAB": {"w50_mm": 1.7, "w_pm_mm": 2.6, "len_pm_mm": 10.8, "w_off_mm": 3.8, "len_off_mm": 10.0, "w_stub_mm": 0.4, "len_stub_mm": 13.4, "w_stub2_mm": 0.8, "len_stub2_mm": 13.6, "w_mid_mm": 4.5, "len_mid_mm": 9.3, "w_a1_mm": 1.0, "len_a1_mm": 11.4, "w_sh1_mm": 5.5, "len_sh1_mm": 12.5, "w_a2_mm": 0.2, "len_a2_mm": 12.5, "w_sh2_mm": 5.5, "len_sh2_mm": 12.1, "ra_ohm": 130.0, "w_bL_mm": 0.7, "len_bL_mm": 22.9, "w_cL_mm": 0.6, "gap_cL_mm": 0.3, "len_cL_mm": 4.5, "w_tzL_mm": 0.5, "len_tzL_mm": 13.1, "w_bU_mm": 0.8, "len_bU_mm": 53.2, "w_cU_mm": 0.6, "gap_cU_mm": 0.2, "len_cU_mm": 4.4, "w_tzU_mm": 0.9, "len_tzU_mm": 12.6},
    "H1_pathonly_on_core3_ctrl": {**CORE3_CTRL_SAME_ORDER, "w_bL_mm": 0.4, "len_bL_mm": 25.1, "w_cL_mm": 0.3, "gap_cL_mm": 0.2, "len_cL_mm": 3.1, "w_tzL_mm": 0.2, "len_tzL_mm": 14.0, "w_bU_mm": 0.6, "len_bU_mm": 62.9, "w_cU_mm": 0.2, "gap_cU_mm": 0.7, "len_cU_mm": 3.1, "w_tzU_mm": 0.3, "len_tzU_mm": 13.0},
})
FROZEN_CFG = {"R5_L_inner_U_port": "R5_L_inner_U_port", "F1_fund_L_outer_U_inner": "F1_fund_L_outer_U_inner",
              "F1b_fund_L_outer_U_inner_seeded": "F1_fund_L_outer_U_inner",
              "H1_3stub_Ls1s3_Uport": "H1_3stub_Ls1s3_Uport", "H2_3stub_Ls1s3_UAB": "H2_3stub_Ls1s3_UAB",
              "H1_pathonly_on_core3_ctrl": "H1_3stub_Ls1s3_Uport"}
D4_REPORTED = {"pb_low_worst_db": 0.966, "pb_high_worst_db": 0.940}


def step_a_diagnostics() -> dict[str, Any]:
    """DIAGNOSTIC ONLY: line-loss floors of D4 / widened 2-stub cores and even-mode Path L y21(f) scan."""
    out: dict[str, Any] = {"diagnostic_only_not_a_candidate_metric": True}
    out["floor_D4_3stub"] = loss_floor(D4_CORE3, None, "D4_3stub_highQ_diplexer")
    out["floor_Core3_ctrl"] = loss_floor(CORE3_CTRL_SAME_ORDER, None, "Core3_ctrl_same_order")
    wide = {}
    for ws in (0.6, 0.9, 1.2):
        q = dict(CTRL_SAME_ORDER)
        q["w_stub_mm"] = ws
        q["len_stub_mm"] = _snap(CTRL_SAME_ORDER["len_stub_mm"] * math.sqrt(microstrip_props(0.2, 3.5)[1] / microstrip_props(ws, 3.5)[1]), 0.1)
        fl = loss_floor(q, None, f"2stub_w{ws}")
        wide[f"w_stub_{ws}"] = {"len_stub_mm": q["len_stub_mm"],
                                **{f: {"il_lossy": fl[f]["lossy_RO4350B"]["il_db"], "il_lossless": fl[f]["lossless_lines"]["il_db"],
                                       "line_share_db": fl[f]["line_dissipation_share_of_il_db"]} for f in ("2.8G", "4.2G")}}
    out["floor_2stub_widened_stub_unreoptimised"] = wide
    fs = np.round(np.arange(2.0, 5.001, 0.05), 3)
    scan = []
    for lb in (10.0, 14.0, 18.0, 22.0, 23.0):
        q = {"w_bL_mm": 0.4, "len_bL_mm": lb, "w_cL_mm": 0.4, "gap_cL_mm": 0.4, "len_cL_mm": 5.0, "w_tzL_mm": 0.8, "len_tzL_mm": 13.5}
        y = np.array([abs(bypass_y2(q, float(f), "L")[0, 1]) * Z0_PORT for f in fs])
        scan.append({"len_bL_mm": lb, "peak_ghz": float(fs[np.argmax(y)]), "y21Z0_2p8": round(float(y[np.argmin(abs(fs - 2.8))]), 4),
                     "max_y21Z0_2p0_2p6": round(float(y[fs < 2.6].max()), 4), "max_y21Z0_3p3_3p7": round(float(y[(fs >= 3.3) & (fs <= 3.7)].max()), 4),
                     "max_y21Z0_4p2_5p0": round(float(y[fs >= 4.2].max()), 4)})
    out["even_mode_pathL_y21_scan"] = {"fixed": {"w_bL": 0.4, "w_cL": 0.4, "gap_cL": 0.4, "len_cL": 5.0, "w_tzL": 0.8, "len_tzL": 13.5}, "rows": scan}
    return out


def loss_floor(p, cfg, label) -> dict[str, Any]:
    """DIAGNOSTIC ONLY: same network with lossless lines (alpha=0), resistors unchanged."""
    global LOSSLESS
    out = {"label": label, "diagnostic_only_not_a_candidate_metric": True}
    for f in (2.8, 4.2):
        row = {}
        for ll in (False, True):
            LOSSLESS = ll
            r = solve_point(p, f, cfg)
            row["lossless_lines" if ll else "lossy_RO4350B"] = {
                "il_db": round(-float(db(r["s"][1])), 4), "p_ref_pct": round(r["p_ref_pct"], 3),
                "p_resistors_pct": round(r["p_resistors_pct"], 3),
                "p_line_loss_pct": round(r["p_main_pct"] + r["p_abs_nonR_pct"] + r["p_bypass_L_pct"] + r["p_bypass_U_pct"], 3),
                "top_dissipators_pct": {k: round(v, 3) for k, v in sorted(r["per_element_pct"].items(), key=lambda x: -x[1])[:5]}}
        LOSSLESS = False
        row["line_dissipation_share_of_il_db"] = round(row["lossy_RO4350B"]["il_db"] - row["lossless_lines"]["il_db"], 4)
        out[f"{f:.1f}G"] = row
    return out


def gate_eval(p, cfg, ref: dict[str, Any]) -> dict[str, Any]:
    full = evaluate(p, cfg, use_L=True, use_U=True, label="Full")
    core = evaluate(p, cfg, use_L=False, use_U=False, label="Core_only")
    cut = evaluate(p, cfg, use_L=True, use_U=True, cut=True, label="Cut_Midpoints")
    il = lambda e, k: -e["key_points"][k]["s21_db"]
    y = y21_targets(p)
    J = edge_shift_jac(p, cfg)
    sb = full["stopband_3p3_3p7"]
    g = {
        "G1_stopband": bool(sb["max_s21_db"] <= -20 and max(sb["max_s11_db"], sb["max_s22_db"]) <= -15 and min(sb["min_a1_pct"], sb["min_a2_pct"]) >= 95),
        "G2a_beats_own_core_only": bool(il(full, "2.8G") < il(core, "2.8G") and il(full, "4.2G") < il(core, "4.2G")
                                        and full["passband_lower_2p0_2p8"]["max_il_db"] < core["passband_lower_2p0_2p8"]["max_il_db"]
                                        and full["passband_upper_4p2_5p0"]["max_il_db"] < core["passband_upper_4p2_5p0"]["max_il_db"]),
        "G2b_beats_same_order_ctrl": bool(full["passband_lower_2p0_2p8"]["max_il_db"] < ref["passband_lower_2p0_2p8"]["max_il_db"]
                                          and full["passband_upper_4p2_5p0"]["max_il_db"] < ref["passband_upper_4p2_5p0"]["max_il_db"]),
        "G2c_beats_C0_C0b_D4": bool(full["passband_lower_2p0_2p8"]["max_il_db"] < min(1.174, D4_REPORTED["pb_low_worst_db"]) and full["passband_upper_4p2_5p0"]["max_il_db"] < min(1.155, D4_REPORTED["pb_high_worst_db"])),
        "G2d_no_dip_2p0_2p6_or_4p4_5p0": bool(full["passband_lower_2p0_2p8"]["max_il_freq_ghz"] > 2.6 and full["passband_upper_4p2_5p0"]["max_il_freq_ghz"] < 4.4),
        "G3a_y21_ge_0p05": bool(y["L"] >= 0.05 and y["U"] >= 0.05),
        "G3b_cut_degrades_ge_0p2dB": bool(il(cut, "2.8G") - il(full, "2.8G") >= 0.2 and il(cut, "4.2G") - il(full, "4.2G") >= 0.2),
        "G4a_authority_ge_15MHz_per_mm": bool(abs(J[0, 0]) >= 15 and abs(J[1, 1]) >= 15),
        "G4b_crosstalk_le_0p2": bool(abs(J[1, 0]) / max(abs(J[0, 0]), 1e-9) <= 0.2 and abs(J[0, 1]) / max(abs(J[1, 1]), 1e-9) <= 0.2),
        "G4c_angle_ge_80deg": bool(angle_deg(J) >= 80),
        "G5_consistency": bool(all(e["checks"][k] for e in (full, core, cut) for k in ("conservation_assert_lt_1e-6_pct", "passivity_ok", "reciprocity_ok", "symmetry_ok"))),
    }
    return {"gates": g, "n_pass": int(sum(g.values())), "all_pass": bool(all(g.values())),
            "y21_Z0": {"L_at_2p8": round(y["L"], 4), "U_at_4p2": round(y["U"], 4)},
            "edge_shift_J_MHz_per_mm_rows_[low,high]_cols_[L,U]": np.round(J, 3).tolist(), "angle_deg": round(angle_deg(J), 3),
            "il": {"full_2p8": round(il(full, "2.8G"), 4), "full_4p2": round(il(full, "4.2G"), 4), "core_2p8": round(il(core, "2.8G"), 4),
                   "core_4p2": round(il(core, "4.2G"), 4), "cut_2p8": round(il(cut, "2.8G"), 4), "cut_4p2": round(il(cut, "4.2G"), 4),
                   "full_low_worst": full["passband_lower_2p0_2p8"], "full_high_worst": full["passband_upper_4p2_5p0"],
                   "core_low_worst": core["passband_lower_2p0_2p8"], "core_high_worst": core["passband_upper_4p2_5p0"]},
            "stopband_full": sb, "_evs": (full, core, cut)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reoptimize", action="store_true", help="re-run one bounded F1 optimisation (maxiter 40, popsize 8)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    st = self_test()
    ref = evaluate(CTRL_SAME_ORDER, None, use_L=False, use_U=False, label="Core2_ctrl_same_order")
    ref3 = evaluate(CORE3_CTRL_SAME_ORDER, None, use_L=False, use_U=False, label="Core3_ctrl_same_order")
    assert_checks(ref)
    assert_checks(ref3)
    frozen = dict(FROZEN)
    if args.reoptimize:
        il_ref = (-ref["key_points"]["2.8G"]["s21_db"], -ref["key_points"]["4.2G"]["s21_db"],
                  ref["passband_lower_2p0_2p8"]["max_il_db"], ref["passband_upper_4p2_5p0"]["max_il_db"])
        r = optimize("F1_fund_L_outer_U_inner", maxiter=40, popsize=8, workers=16, seed=41, base=resonant_seed(CTRL_SAME_ORDER),
                     core_window=0.2, il_ref=il_ref)
        frozen["F1_reoptimized"] = r["params"]
        FROZEN_CFG["F1_reoptimized"] = "F1_fund_L_outer_U_inner"

    cands = {}
    for name, p in frozen.items():
        cfg = CONFIGS[FROZEN_CFG[name]]
        ge = gate_eval(p, cfg, ref3 if "len_stub2_mm" in p else ref)
        ge["same_order_control"] = "Core3_ctrl_same_order" if "len_stub2_mm" in p else "Core2_ctrl_same_order"
        cands[name] = ge
        print(f"[CAND {name}] pass {ge['n_pass']}/11 fails={[k for k, v in ge['gates'].items() if not v]}", flush=True)
    # selection: max gates passed, tie-break on worst passband IL
    sel = max(cands, key=lambda k: (cands[k]["n_pass"], -max(cands[k]["il"]["full_low_worst"]["max_il_db"], cands[k]["il"]["full_high_worst"]["max_il_db"])))
    p = frozen[sel]; cfg = CONFIGS[FROZEN_CFG[sel]]
    full, core, cut = cands[sel]["_evs"]
    abl = {"Core_only": core,
           "Core_plus_Path_L": evaluate(p, cfg, use_L=True, use_U=False, label="Core_plus_Path_L"),
           "Core_plus_Path_U": evaluate(p, cfg, use_L=False, use_U=True, label="Core_plus_Path_U"),
           "Cut_Midpoints_Keep_EndCouplers": cut, "Full_Dual_Bypass": full}
    for e in abl.values():
        assert_checks(e)

    pert = perturbation_study(p, cfg, {"L": "len_bL_mm", "U": "len_bU_mm"})
    J = pert["J_raw_per_mm"]
    J_edge = edge_shift_jac(p, cfg)
    metric_names = METRICS + ["edge_shift_low_MHz_linearised", "edge_shift_high_MHz_linearised"]
    J_all = np.vstack([J, J_edge])
    tol_all = DY_TOL + [10.0, 10.0]
    jac_full = normalized_jacobian_analysis(J_all.tolist(), [0.5, 0.5], tol_all, ["dL_L (len_bL_mm)", "dL_U (len_bU_mm)"], metric_names,
                                            source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    jac_edge = normalized_jacobian_analysis(J_edge.tolist(), [0.5, 0.5], [10.0, 10.0], ["dL_L", "dL_U"],
                                            ["edge_shift_low_MHz", "edge_shift_high_MHz"], source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    jac_s21 = normalized_jacobian_analysis(J[[0, 1], :].tolist(), [0.5, 0.5], [DY_TOL[0], DY_TOL[1]], ["dL_L", "dL_U"],
                                           ["s21_db_at_2p8", "s21_db_at_4p2"], source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    y_curve = {f"{f:.1f}": {pp: round(float(abs(bypass_y2(p, f, pp)[0, 1]) * Z0_PORT), 4) for pp in PATHS}
               for f in (2.0, 2.4, 2.8, 3.3, 3.5, 3.7, 4.2, 4.6, 5.0)}
    floors = {"ctrl_same_order": loss_floor(CTRL_SAME_ORDER, None, "ctrl_same_order"),
              "C0_b9_aligned": loss_floor(b9_to_core(B9_PARAMS), None, "C0_b9_aligned"),
              "C0b_b9_reopt": loss_floor(b9_to_core(C0B_B9_REOPT), None, "C0b_b9_reopt"),
              f"selected_{sel}": loss_floor(p, cfg, sel)}
    gate_in = l4_realizability_gate(p, var_meta=var_meta(p), grid_mm=0.1, min_trace_mm=0.2, min_gap_mm=0.2, f0_ghz=3.5)
    widths = {k: v for k, v in p.items() if k.startswith("w") or k.startswith("gap")}
    sel_ref = ref3 if "len_stub2_mm" in p else ref
    plot({"same_order_ctrl": sel_ref, **abl}, OUT_DIR / "turn1_circuit_ablation.png")
    diag_a = step_a_diagnostics()

    report = {
        "circuit_level_prediction_unverified_by_hfss": True,
        "status_label": STATUS,
        "hfss_solves_launched": 0,
        "case_id": "task_b_dual_bypass_turn5b",
        "revision_note": "Supersedes Turn 3 K4_outerL_innerU_coupled (y21*Z0<=0.0054, tap-loading only; rejected by Auditor Review #1).",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm); Hammerstad-Jensen + Kirschning-Jansen lossy microstrip; KJ-approx. coupled lines",
        "port_ref_plane": f"{FEED_MM:.1f} mm w50={W50_MM:.1f} mm microstrip feeds at P1 & P2, Z0=50 ohm",
        "freq_grid": "FREQS_301 = linspace(2.0, 5.0, 301)",
        "solver": "exact complex nodal (MNA), a=1 Norton excitation, per-element P = Re(sum V conj(I)) on the lossy network",
        "overall_verdict": ("ALL_GATES_PASS" if cands[sel]["all_pass"] else "NO_CANDIDATE_PASSES_ALL_GATES"),
        "selected_candidate": sel, "selected_config": FROZEN_CFG[sel],
        "selected_config_definition": {k: {"tap_nodes": list(v["tap"]), "route_side": v["side"]} for k, v in cfg.items()},
        "selection_rule": "max number of hard gates passed, tie-break on worst full-band passband IL",
        "final_snapped_params": p,
        "dfm_summary": {"grid_mm": 0.1, "all_mm_on_grid": all(abs(v * 10 - round(v * 10)) < 1e-6 for k, v in p.items() if k.endswith("_mm")),
                        "min_width_or_gap_mm": min(widths.values()), "min_trace_gap_ok_ge_0p2": bool(min(widths.values()) >= 0.2 - 1e-9),
                        "path_length_requirements_mm": {pp: {"required_min_routed": round(path_len_req(p, pp, cfg), 2), "available": round(path_len_have(p, pp), 2)} for pp in PATHS},
                        "geom_penalty": geom_penalty(p, cfg)},
        "hard_gate_table": {k: {kk: vv for kk, vv in v.items() if kk != "_evs"} for k, v in cands.items()},
        "same_order_core_only_controls": {"Core2_ctrl_same_order": strip(ref), "Core3_ctrl_same_order": strip(ref3),
                                          "Core3_ctrl_params": CORE3_CTRL_SAME_ORDER, "Core2_ctrl_params": CTRL_SAME_ORDER},
        "step_a_diagnostics": diag_a,
        "references_reported": {"C0_b9_aligned": {"pb_2p8_db": 1.385, "pb_4p2_db": 1.662},
                                "C0b_b9_reopt": {"pb_low_worst_db": 1.174, "pb_high_worst_db": 1.155, "pb_2p8_db": 1.127, "pb_4p2_db": 1.136},
                                "D4_3stub_highQ_diplexer": D4_REPORTED},
        "self_test_vs_r3_cascade_solver": {k: {kk: vv for kk, vv in v.items() if kk != "key_points"} for k, v in st.items()},
        "ablation_5way": {k: strip(v) for k, v in abl.items()},
        "bypass_y21_Z0_vs_freq": y_curve,
        "independent_tuning": {
            "perturbation_sweeps": {f"Path_{k}": v for k, v in pert["sweeps"].items()},
            "J_raw_per_mm_rows_metrics_cols_[Path_L,Path_U]": np.round(J_all, 6).tolist(), "metric_names": metric_names,
            "dy_tolerances": tol_all, "dx_scales_mm": [0.5, 0.5],
            "normalized_jacobian_full": jac_full, "normalized_jacobian_edge_shift": jac_edge, "normalized_jacobian_s21_2p8_4p2": jac_s21,
        },
        "loss_floor_diagnostic_lossless_lines": floors,
        "l4_realizability_gate_inscript": gate_in,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("[DONE]", OUT_JSON, report["overall_verdict"], sel, report["runtime_s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



