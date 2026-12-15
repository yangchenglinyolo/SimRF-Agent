"""Task B Turn 6: Complementary Dual-TZ (vialess open-stub trap) absorber-arm ABSF, circuit level.

STRICT AGENTS.md section 1/4/5/6 COMPLIANCE:
- ZERO HFSS solves. Every number is a CIRCUIT-LEVEL PREDICTION ONLY
  (circuit_level_prediction_unverified_by_hfss = True, status_label = "候选，电路级预测，未经 HFSS 验证").
- Architectural pivot (AGENTS.md section 5/6): external parallel bypasses (dual_bypass_circuit.py, Turn 5/5b, best 7/11
  gates) are superseded. The absorber arms' via-shorted stubs sh1/sh2 are replaced by complementary open-stub traps
  tz_L (lambda_g/4 @ ~2.8 GHz) || tz_U (lambda_g/4 @ ~4.2 GHz) at each arm node.
- 0.1 mm grid, min trace/gap >= 0.3 mm for all new trap/arm features, unified 5.0 mm w50=1.7 mm feeds, FREQS_301.
- Exact lossy line primitives (ms / y_line / y_open / y_short, Hammerstad-Jensen + Kirschning-Jansen) are imported
  from dual_bypass_circuit.py; the MNA solver, netlists, objective and gates below are self-contained.
  No %TEMP% dependency: final candidates are frozen in FROZEN_DTZ (outputs of `--optimize`, logged to
  runs/rf_agent/research_exp/task_b_dual_bypass/turn6_optimisation_log.json).

Arm (each side, root = A or B):
  root -[la1 (w_a1)]- T1 { tz_L1 open stub (outward) || tz_U1 open stub (inward) } -[la2 (w_a2)]- T2 { ... } - Ra -> GND via
  DTZ1: stage-2 traps identical lengths (single knobs len_tzL / len_tzU), separate widths.
  DTZ2: T2 = shorted stub sh2 (via) instead of traps.
  DTZ3: staggered lengths len_tzL1/len_tzL2, len_tzU1/len_tzU2 (knobs move each pair together).
  SH  : original all-pole control arm (sh1 at T1, sh2 at T2) -> Core3_ctrl.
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
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dual_bypass_circuit as dbc  # noqa: E402
from dual_bypass_circuit import ms, y_line, y_open, y_short, db  # noqa: E402
from research_exploration.r4_r6_screen_all import _snap, microstrip_props  # noqa: E402
from research_exploration.r3_route1_topology_screen import (  # noqa: E402
    B9_PARAMS, FEED_MM, FREQS_301, KEY_FREQS, PB_HIGH_MASK_301, PB_LOW_MASK_301, SB_MASK_301, W50_MM, Z0_PORT,
    sim_b9_family_point,
)
from rf_agent.m3_coopt_and_routing import l4_realizability_gate  # noqa: E402
from rf_agent.m5_m6_research import normalized_jacobian_analysis  # noqa: E402

OUT_DIR = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT_JSON = OUT_DIR / "turn6_dual_tz_verification.json"
OUT_MD = OUT_DIR / "turn6_dual_tz_mechanism_and_equations.md"
OUT_PNG = OUT_DIR / "turn6_dual_tz_ablation.png"
OPT_LOG = OUT_DIR / "turn6_optimisation_log.json"
STATUS = "候选，电路级预测，未经 HFSS 验证"
C_MM_GHZ = 299.792458
CLR = 0.3          # preferred min gap between separate copper features (mm)
WMIN = 0.3         # preferred min width for new arm / trap features (mm)

CORE3_CTRL = dict(dbc.CORE3_CTRL_SAME_ORDER)   # 0.853 / 0.853 dB same-order all-pole control
D4_REPORTED = {"pb_low_worst_db": 0.966, "pb_high_worst_db": 0.940}
C0B_REPORTED = {"pb_low_worst_db": 1.174, "pb_high_worst_db": 1.155}
C0_REPORTED = {"pb_2p8_db": 1.385, "pb_4p2_db": 1.662}
ARCHS = ("DTZ1_vialess_2stage", "DTZ2_hybrid_T1TZ_T2sh", "DTZ3_staggered_2stage")

OPT_FREQS = dbc.OPT_FREQS
OPT_SB, OPT_PB = dbc.OPT_SB, dbc.OPT_PB
I20, I28, I42, I50 = dbc.I20, dbc.I28, dbc.I42, dbc.I50


def tz_len(p, k, stage):
    return p.get(f"len_tz{k}{stage}_mm", p.get(f"len_tz{k}_mm"))


def tz_w(p, k, stage):
    return p.get(f"w_tz{k}{stage}_mm", p.get(f"w_tz{k}_mm"))


def build(p, f, arch, *, tzL=True, tzU=True):
    els: list[tuple[str, str, tuple[int, ...], Any]] = []
    nid = {"P1": 0, "P2": 1, "A": 2, "B": 3}
    cnt = [4]

    def node(name):
        if name not in nid:
            nid[name] = cnt[0]
            cnt[0] += 1
        return nid[name]

    z50, g50 = ms(p["w50_mm"], f)
    if p.get("len_pm_mm", 0.0) > 0.0:
        p1i, p2i = node("P1i"), node("P2i")
        zp, gp = ms(p["w_pm_mm"], f)
        els += [("feed_P1", "main", (0, p1i), y_line(z50, g50, FEED_MM)), ("feed_P2", "main", (p2i, 1), y_line(z50, g50, FEED_MM)),
                ("pm_L", "main", (p1i, 2), y_line(zp, gp, p["len_pm_mm"])), ("pm_R", "main", (3, p2i), y_line(zp, gp, p["len_pm_mm"]))]
    else:
        els += [("feed_P1", "main", (0, 2), y_line(z50, g50, FEED_MM)), ("feed_P2", "main", (3, 1), y_line(z50, g50, FEED_MM))]
    zo, go = ms(p.get("w_off_mm", p["w50_mm"]), f)
    zm, gm = ms(p["w_mid_mm"], f)
    zs, gs = ms(p["w_stub_mm"], f)
    ys = y_open(zs, gs, p["len_stub_mm"])
    if "len_stub2_mm" in p:
        s1, s2, s3 = node("s1"), node("s2"), node("s3")
        z2, g2 = ms(p["w_stub2_mm"], f)
        els += [("off_L", "main", (2, s1), y_line(zo, go, p["len_off_mm"])), ("mid_L", "main", (s1, s2), y_line(zm, gm, p["len_mid_mm"])),
                ("mid_R", "main", (s2, s3), y_line(zm, gm, p["len_mid_mm"])), ("off_R", "main", (s3, 3), y_line(zo, go, p["len_off_mm"])),
                ("stub_s1", "main", (s1,), ys), ("stub_s2_centre", "main", (s2,), y_open(z2, g2, p["len_stub2_mm"])), ("stub_s3", "main", (s3,), ys)]
    else:
        s1, s2 = node("s1"), node("s2")
        els += [("off_L", "main", (2, s1), y_line(zo, go, p["len_off_mm"])), ("mid", "main", (s1, s2), y_line(zm, gm, p["len_mid_mm"])),
                ("off_R", "main", (s2, 3), y_line(zo, go, p["len_off_mm"])), ("stub_s1", "main", (s1,), ys), ("stub_s2", "main", (s2,), ys)]
    if arch.startswith("PM_"):  # Turn 7 phase-matched spatially staggered Dual-TZ arms
        for side, root in (("L", 2), ("R", 3)):
            els += pm_arm_elements(p, f, arch, root, side, node, tzL=tzL, tzU=tzU)
        return cnt[0], els
    za1, ga1 = ms(p["w_a1_mm"], f)
    za2, ga2 = ms(p["w_a2_mm"], f)
    traps = {}
    if arch != "SH":
        for k in ("L", "U"):
            for st in (1, 2):
                if tz_len(p, k, st) is not None and tz_w(p, k, st) is not None:
                    zt, gt = ms(tz_w(p, k, st), f)
                    traps[(k, st)] = y_open(zt, gt, tz_len(p, k, st))
    if arch in ("SH", "DTZ2_hybrid_T1TZ_T2sh"):
        zh2, gh2 = ms(p["w_sh2_mm"], f)
        ysh2 = y_short(zh2, gh2, p["len_sh2_mm"])
    if arch == "SH":
        zh1, gh1 = ms(p["w_sh1_mm"], f)
        ysh1 = y_short(zh1, gh1, p["len_sh1_mm"])
    for side, root in (("L", 2), ("R", 3)):
        n1, n2 = node(f"arm{side}_T1"), node(f"arm{side}_T2")
        els.append((f"arm{side}_la1", "arm", (root, n1), y_line(za1, ga1, p["len_a1_mm"])))
        if arch == "SH":
            els.append((f"arm{side}_sh1", "arm", (n1,), ysh1))
        else:
            if tzL:
                els.append((f"arm{side}_tzL1", "trap_L", (n1,), traps[("L", 1)]))
            if tzU:
                els.append((f"arm{side}_tzU1", "trap_U", (n1,), traps[("U", 1)]))
        els.append((f"arm{side}_la2", "arm", (n1, n2), y_line(za2, ga2, p["len_a2_mm"])))
        if arch in ("SH", "DTZ2_hybrid_T1TZ_T2sh"):
            els.append((f"arm{side}_sh2", "arm", (n2,), ysh2))
        else:
            if tzL:
                els.append((f"arm{side}_tzL2", "trap_L", (n2,), traps[("L", 2)]))
            if tzU:
                els.append((f"arm{side}_tzU2", "trap_U", (n2,), traps[("U", 2)]))
        els.append((f"Ra_{side}", "resistor", (n2,), 1.0 / p["ra_ohm"]))
    return cnt[0], els


# ---------------------------------------------------------------- Turn 7: PM-DTZ (phase-matched spatially staggered traps)
PM_ARCHS = ("PM_DTZ1_staggered_sh2", "PM_DTZ2_vialess_staggered", "PM_DTZ3_coupled_staggered")


def _trap(p, k, st, f):
    z, g = ms(tz_w(p, k, st), f)
    return y_open(z, g, tz_len(p, k, st))


def pm_arm_elements(p, f, arch, root, side, node, *, tzL=True, tzU=True):
    """root -[la_U | coupled]- TU{tz_U} -[dL]- TL{tz_L} -[la2]- T2{sh2 | tz_U2 -[dL2]- TL2{tz_L2} | -} - Ra."""
    els = []
    tu, tl, t2 = node(f"arm{side}_TU"), node(f"arm{side}_TL"), node(f"arm{side}_T2")
    if arch == "PM_DTZ3_coupled_staggered":
        els.append((f"arm{side}_cpl_in", "arm", (root, tu), dbc.y_coupled_open24(p["w_c_mm"], p["gap_c_mm"], p["len_c_mm"], f)))
    else:
        z, g = ms(p["w_aU_mm"], f)
        els.append((f"arm{side}_laU", "arm", (root, tu), y_line(z, g, p["len_aU_mm"])))
    if tzU:
        els.append((f"arm{side}_tzU1", "trap_U", (tu,), _trap(p, "U", 1, f)))
    zd, gd = ms(p["w_dL_mm"], f)
    els.append((f"arm{side}_dL1", "arm", (tu, tl), y_line(zd, gd, p["len_dL_mm"])))
    if tzL:
        els.append((f"arm{side}_tzL1", "trap_L", (tl,), _trap(p, "L", 1, f)))
    z2, g2 = ms(p["w_a2_mm"], f)
    els.append((f"arm{side}_la2", "arm", (tl, t2), y_line(z2, g2, p["len_a2_mm"])))
    rnode = t2
    if arch == "PM_DTZ1_staggered_sh2":
        zh, gh = ms(p["w_sh2_mm"], f)
        els.append((f"arm{side}_sh2", "arm", (t2,), y_short(zh, gh, p["len_sh2_mm"])))
    elif arch == "PM_DTZ2_vialess_staggered":
        tl2 = node(f"arm{side}_TL2")
        if tzU:
            els.append((f"arm{side}_tzU2", "trap_U", (t2,), _trap(p, "U", 2, f)))
        els.append((f"arm{side}_dL2", "arm", (t2, tl2), y_line(zd, gd, p["len_dL2_mm"])))
        if tzL:
            els.append((f"arm{side}_tzL2", "trap_L", (tl2,), _trap(p, "L", 2, f)))
        rnode = tl2
    els.append((f"Ra_{side}", "resistor", (rnode,), 1.0 / p["ra_ohm"]))
    return els


def arm_y(p, f, arch, *, tzL=True, tzU=True) -> complex:
    """Exact input admittance of one absorber arm (incl. Ra) seen from node A (Schur reduction)."""
    nid = {"A": 0}
    cnt = [1]

    def node(name):
        if name not in nid:
            nid[name] = cnt[0]
            cnt[0] += 1
        return nid[name]
    els = pm_arm_elements(p, f, arch, 0, "X", node, tzL=tzL, tzU=tzU)
    Y = dbc.assemble(cnt[0], els)
    b = list(range(1, cnt[0]))
    return complex(Y[0, 0] - Y[0, b] @ np.linalg.solve(Y[np.ix_(b, b)], Y[b, 0]))


def dtz_arm_y(p, f) -> complex:
    """Turn 6 collocated DTZ arm (la1 - T1{tzL1||tzU1} - la2 - T2{tzL2||tzU2} - Ra) input admittance at A."""
    from research_exploration.r4_r6_screen_all import _y_loaded_line
    y2 = 1.0 / p["ra_ohm"] + _trap(p, "L", 2, f) + _trap(p, "U", 2, f)
    z, g = ms(p["w_a2_mm"], f)
    y1 = _y_loaded_line(z, g, p["len_a2_mm"], y2) + _trap(p, "L", 1, f) + _trap(p, "U", 1, f)
    z, g = ms(p["w_a1_mm"], f)
    return complex(_y_loaded_line(z, g, p["len_a1_mm"], y1))


def pm_bounds(arch) -> dict[str, tuple[float, float]]:
    b = {k: dbc.CORE3_BOUNDS[k] for k in CORE_KEYS}
    b["ra_ohm"] = (40.0, 250.0)
    if arch == "PM_DTZ3_coupled_staggered":
        b.update({"w_c_mm": (0.2, 1.5), "gap_c_mm": (0.2, 0.8), "len_c_mm": (6.0, 16.0)})
    else:
        b.update({"w_aU_mm": (0.2, 2.5), "len_aU_mm": (7.0, 14.0)})
    b.update({"w_dL_mm": (0.2, 2.5), "len_dL_mm": (2.5, 9.0), "w_a2_mm": (0.2, 2.5), "len_a2_mm": (2.0, 16.0)})
    if arch == "PM_DTZ2_vialess_staggered":
        b.update({"len_tzU1_mm": (8.5, 13.5), "len_tzU2_mm": (8.5, 13.5), "len_tzL1_mm": (13.0, 20.0), "len_tzL2_mm": (13.0, 20.0),
                  "w_tzU1_mm": (0.2, 1.5), "w_tzU2_mm": (0.2, 1.5), "w_tzL1_mm": (0.2, 1.5), "w_tzL2_mm": (0.2, 1.5), "len_dL2_mm": (2.5, 9.0)})
    else:
        b.update({"len_tzU_mm": (8.5, 13.5), "len_tzL_mm": (13.0, 20.0), "w_tzU_mm": (0.2, 1.5), "w_tzL_mm": (0.2, 1.5)})
    if arch == "PM_DTZ1_staggered_sh2":
        b.update({"w_sh2_mm": (1.0, 5.5), "len_sh2_mm": (10.5, 14.0)})
    return b


def pm_seed(arch) -> dict[str, float]:
    p = {k: CORE3_CTRL[k] for k in ["w50_mm"] + CORE_KEYS}
    wu, wl = 0.6, 0.8
    lU, lL = qw_len(wu, 4.2), qw_len(wl, 2.8)
    if arch == "PM_DTZ3_coupled_staggered":
        p.update({"w_c_mm": 0.4, "gap_c_mm": 0.3, "len_c_mm": qw_len(0.4, 4.2)})
    else:
        p.update({"w_aU_mm": 1.0, "len_aU_mm": qw_len(1.0, 4.2)})
    p.update({"w_dL_mm": 1.0, "len_dL_mm": 4.5, "w_a2_mm": 0.5, "len_a2_mm": CORE3_CTRL["len_a2_mm"]})
    if arch == "PM_DTZ2_vialess_staggered":
        p.update({"len_tzU1_mm": lU, "len_tzU2_mm": lU, "len_tzL1_mm": lL, "len_tzL2_mm": lL, "w_tzU1_mm": wu, "w_tzU2_mm": wu,
                  "w_tzL1_mm": wl, "w_tzL2_mm": wl, "len_dL2_mm": 4.5})
    else:
        p.update({"len_tzU_mm": lU, "len_tzL_mm": lL, "w_tzU_mm": wu, "w_tzL_mm": wl})
    if arch == "PM_DTZ1_staggered_sh2":
        p.update({"w_sh2_mm": CORE3_CTRL["w_sh2_mm"], "len_sh2_mm": CORE3_CTRL["len_sh2_mm"]})
    return p


def pm_geom_penalty(p, arch) -> float:
    """Planar non-crossing rules for the staggered arm (arm runs -y from A/B; tz_U and sh2/tz_U2 inward, tz_L outward)."""
    pen = 0.0
    wmain = max(p.get("w_off_mm", 1.7), p.get("w_pm_mm", 1.7), p["w50_mm"])
    w_arm = p["w_c_mm"] * 2 + p["gap_c_mm"] if arch == "PM_DTZ3_coupled_staggered" else p["w_aU_mm"]
    first = p["len_c_mm"] if arch == "PM_DTZ3_coupled_staggered" else p["len_aU_mm"]
    wU1, wL1 = tz_w(p, "U", 1), tz_w(p, "L", 1)
    pen += max(0.0, 0.5 * wmain + CLR + 0.5 * wU1 - first) ** 2
    pen += max(0.0, 0.5 * (wU1 + wL1) + CLR - p["len_dL_mm"]) ** 2
    if arch == "PM_DTZ1_staggered_sh2":
        w_t2, inward = p["w_sh2_mm"], [tz_len(p, "U", 1), p["len_sh2_mm"]]
    elif arch == "PM_DTZ2_vialess_staggered":
        w_t2, inward = tz_w(p, "U", 2), [tz_len(p, "U", 1), tz_len(p, "U", 2)]
        pen += max(0.0, 0.5 * (tz_w(p, "U", 2) + tz_w(p, "L", 2)) + CLR - p["len_dL2_mm"]) ** 2
    else:
        w_t2, inward = 2.6, [tz_len(p, "U", 1)]   # 0805 pad width at T2
    pen += max(0.0, 0.5 * (wL1 + w_t2) + CLR - p["len_a2_mm"]) ** 2
    pen += max(0.0, 2 * max(inward) + 2 * CLR + w_arm - core_span(p)) ** 2
    # outward tz_L stubs must stay on the board: x_A = FEED + len_pm
    outward = max(tz_len(p, "L", 1), tz_len(p, "L", 2) if arch == "PM_DTZ2_vialess_staggered" else 0.0)
    pen += max(0.0, outward + 0.5 * w_arm + CLR - (FEED_MM + p.get("len_pm_mm", 0.0))) ** 2
    if "len_stub2_mm" in p:
        pen += max(0.0, 0.5 * (p["w_stub_mm"] + p["w_stub2_mm"]) + CLR - p["len_mid_mm"]) ** 2
    return pen


def solve(p, f, arch, *, power=True, **flags) -> dict[str, Any]:
    n, els = build(p, f, arch, **flags)
    Y = dbc.assemble(n, els)
    g0 = 1.0 / Z0_PORT
    Y[0, 0] += g0
    Y[1, 1] += g0
    rhs = np.zeros((n, 2), dtype=np.complex128)
    isrc = 2.0 / math.sqrt(Z0_PORT)
    rhs[0, 0] = rhs[1, 1] = isrc
    V = np.linalg.solve(Y, rhs)
    sq = math.sqrt(Z0_PORT)
    s = (V[0, 0] / sq - 1.0, V[1, 0] / sq, V[0, 1] / sq, V[1, 1] / sq - 1.0)
    out: dict[str, Any] = {"s": s}
    if not power:
        return out
    v = V[:, 0]
    acc = {"main": 0.0, "resistor": 0.0, "arm": 0.0, "trap_L": 0.0, "trap_U": 0.0}
    per = {}
    for tag, cat, nodes, y in els:
        if len(nodes) == 1:
            pw = float((abs(v[nodes[0]]) ** 2 * np.conj(y)).real)
        else:
            vv = v[list(nodes)]
            pw = float(np.real(np.vdot(y @ vv, vv)))
        acc[cat] += pw
        per[tag] = pw
    pr, pt = abs(s[0]) ** 2, abs(s[1]) ** 2
    out.update({"p_ref_pct": 100 * pr, "p_trans_pct": 100 * pt, "p_resistors_pct": 100 * acc["resistor"],
                "p_main_pct": 100 * acc["main"], "p_arm_lines_pct": 100 * acc["arm"],
                "p_trap_L_pct": 100 * acc["trap_L"], "p_trap_U_pct": 100 * acc["trap_U"],
                "conservation_err_pct": 100 * (pr + pt + sum(acc.values()) - 1.0),
                "per_element_pct": {k: 100 * x for k, x in per.items()}})
    return out


def sweep(p, freqs, arch, **kw):
    rows = [solve(p, float(f), arch, **kw) for f in freqs]
    return rows, np.array([r["s"] for r in rows], dtype=np.complex128)


# ---------------------------------------------------------------- geometry / bounds / objective
def core_span(p):
    return 2 * p["len_off_mm"] + (2 if "len_stub2_mm" in p else 1) * p["len_mid_mm"]


def stage_widths(p, arch, st):
    if arch == "DTZ2_hybrid_T1TZ_T2sh" and st == 2:
        return [p["w_sh2_mm"]]
    return [tz_w(p, "L", st), tz_w(p, "U", st)]


def inward_reach(p, arch):
    r = [tz_len(p, "U", 1)]
    r.append(p["len_sh2_mm"] if arch == "DTZ2_hybrid_T1TZ_T2sh" else tz_len(p, "U", 2))
    return max(r)


def geom_penalty(p, arch) -> float:
    """Planar non-crossing rules: tz_L outward, tz_U (and sh2) inward, horizontal at T1 / T2; arms run -y from A / B."""
    pen = 0.0
    wmain = max(p.get("w_off_mm", 1.7), p.get("w_pm_mm", 1.7), p["w50_mm"])
    pen += max(0.0, 0.5 * wmain + CLR + 0.5 * max(stage_widths(p, arch, 1)) - p["len_a1_mm"]) ** 2
    pen += max(0.0, 0.5 * (max(stage_widths(p, arch, 1)) + max(stage_widths(p, arch, 2))) + CLR - p["len_a2_mm"]) ** 2
    pen += max(0.0, 2 * inward_reach(p, arch) + 2 * CLR + p["w_a1_mm"] - core_span(p)) ** 2
    if "len_stub2_mm" in p:
        pen += max(0.0, 0.5 * (p["w_stub_mm"] + p["w_stub2_mm"]) + CLR - p["len_mid_mm"]) ** 2
    return pen


CORE_KEYS = ["w_stub_mm", "len_stub_mm", "w_stub2_mm", "len_stub2_mm", "w_mid_mm", "len_mid_mm", "w_off_mm", "len_off_mm",
             "w_pm_mm", "len_pm_mm", "ra_ohm"]


def bounds_for(arch) -> dict[str, tuple[float, float]]:
    b = {k: dbc.CORE3_BOUNDS[k] for k in CORE_KEYS}
    b["ra_ohm"] = (40.0, 250.0)
    b.update({"w_a1_mm": (WMIN, 2.5), "len_a1_mm": (3.0, 18.0), "w_a2_mm": (WMIN, 2.5), "len_a2_mm": (2.0, 18.0)})
    if arch == "DTZ1_vialess_2stage":
        b.update({"len_tzL_mm": (13.0, 20.0), "len_tzU_mm": (8.5, 13.5), "w_tzL1_mm": (WMIN, 3.0), "w_tzL2_mm": (WMIN, 3.0),
                  "w_tzU1_mm": (WMIN, 3.0), "w_tzU2_mm": (WMIN, 3.0)})
    elif arch == "DTZ2_hybrid_T1TZ_T2sh":
        b.update({"len_tzL_mm": (13.0, 20.0), "len_tzU_mm": (8.5, 13.5), "w_tzL1_mm": (WMIN, 3.0), "w_tzU1_mm": (WMIN, 3.0),
                  "w_sh2_mm": (1.0, 5.5), "len_sh2_mm": (10.5, 14.0)})
    else:
        b.update({"len_tzL1_mm": (13.0, 20.0), "len_tzL2_mm": (13.0, 20.0), "len_tzU1_mm": (8.5, 13.5), "len_tzU2_mm": (8.5, 13.5),
                  "w_tzL1_mm": (WMIN, 3.0), "w_tzL2_mm": (WMIN, 3.0), "w_tzU1_mm": (WMIN, 3.0), "w_tzU2_mm": (WMIN, 3.0)})
    return b


def qw_len(w, f):
    return C_MM_GHZ / (4 * f * math.sqrt(microstrip_props(w, f)[1]))


def seed_for(arch) -> dict[str, float]:
    p = {k: CORE3_CTRL[k] for k in ["w50_mm"] + CORE_KEYS}
    p.update({"w_a1_mm": CORE3_CTRL["w_a1_mm"], "len_a1_mm": CORE3_CTRL["len_a1_mm"], "w_a2_mm": 0.3, "len_a2_mm": CORE3_CTRL["len_a2_mm"]})
    wl, wu = 1.7, 0.8   # Z_L ~ 48.7 ohm, Z_U ~ 74 ohm -> Z_U/Z_L ~ 1.52 (closed-form cancellation ratio 1.546)
    lL, lU = qw_len(wl, 2.8), qw_len(wu, 4.2)
    if arch == "DTZ3_staggered_2stage":
        p.update({"len_tzL1_mm": lL, "len_tzL2_mm": lL, "len_tzU1_mm": lU, "len_tzU2_mm": lU})
    else:
        p.update({"len_tzL_mm": lL, "len_tzU_mm": lU})
    p.update({"w_tzL1_mm": wl, "w_tzU1_mm": wu})
    if arch == "DTZ2_hybrid_T1TZ_T2sh":
        p.update({"w_sh2_mm": CORE3_CTRL["w_sh2_mm"], "len_sh2_mm": CORE3_CTRL["len_sh2_mm"]})
    else:
        p.update({"w_tzL2_mm": wl, "w_tzU2_mm": wu})
    return p


def pr_at(p, arch, f):
    return solve(p, f, arch)["p_resistors_pct"]


class Obj:
    def __init__(self, base, keys, arch):
        self.base, self.keys, self.arch = base, keys, arch

    def params(self, x):
        p = dict(self.base)
        p.update({k: float(v) for k, v in zip(self.keys, x)})
        if p.get("len_pm_mm", 0.0) < 0.3:
            p["len_pm_mm"] = 0.0
        return p

    def __call__(self, x):
        p = self.params(x)
        try:
            _, S = sweep(p, OPT_FREQS, self.arch, power=False)
            if not np.all(np.isfinite(S)):
                return 1e6
            j, _ = dbc.spec_terms(S)
            il = -db(S[:, 1])
            j += 15.0 * max(0.0, float(np.max(il[OPT_PB])) - 0.75)          # aim <= 0.75 dB
            j += 3.0 * (max(0.0, pr_at(p, self.arch, 2.8) - 1.0) + max(0.0, pr_at(p, self.arch, 4.2) - 1.0))
        except (np.linalg.LinAlgError, ZeroDivisionError, ValueError, OverflowError):
            return 1e6
        return j + 20.0 * geom_penalty(p, self.arch)


def snap(p, b):
    out = {}
    for k, v in p.items():
        if k in b:
            v = min(max(v, b[k][0]), b[k][1])
        if k.endswith("_ohm"):
            out[k] = float(round(v))
        elif k == "len_pm_mm":
            out[k] = 0.0 if v < 0.3 else _snap(v, 0.1)
        else:
            out[k] = max(_snap(v, 0.1), 0.2)
    return out


def grid_refine(obj, p, b, passes=2):
    cur = dict(p)
    best = obj([cur[k] for k in obj.keys])
    for _ in range(passes):
        imp = False
        for k in obj.keys:
            st = 1.0 if k.endswith("_ohm") else 0.1
            for m in (1, -1, 3, -3):
                t = snap({**cur, k: cur[k] + m * st}, b)
                v = obj([t[kk] for kk in obj.keys])
                if v < best - 1e-9:
                    best, cur, imp = v, t, True
                    break
        if not imp:
            break
    return cur, best


def optimize(arch, *, maxiter=40, popsize=8, workers=16, seed=61):
    b = bounds_for(arch)
    keys = list(b)
    base = seed_for(arch)
    obj = Obj(base, keys, arch)
    lo = np.array([b[k][0] for k in keys]); hi = np.array([b[k][1] for k in keys])
    x0 = np.clip(np.array([base[k] for k in keys]), lo + 1e-6, hi - 1e-6)
    t0 = time.perf_counter()
    de = differential_evolution(obj, list(zip(lo, hi)), seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8, mutation=(0.4, 0.9),
                                recombination=0.9, polish=False, workers=workers, updating="deferred", init="sobol", x0=x0)
    p, j = grid_refine(obj, snap(obj.params(de.x), b), b)
    dt = time.perf_counter() - t0
    print(f"[OPT {arch}] DE={de.fun:.3f} snapped={j:.3f} t={dt:.1f}s", flush=True)
    return {"arch": arch, "seed": seed, "maxiter": maxiter, "popsize": popsize, "obj_de": float(de.fun), "obj_snapped": float(j),
            "elapsed_s": round(dt, 1), "params": p, "bounds": b}


SB_PROBE = np.array([3.3, 3.4, 3.5, 3.6, 3.7])


class ObjPM(Obj):
    def __init__(self, base, keys, arch, il_ctrl=0.853):
        super().__init__(base, keys, arch)
        self.il_ctrl = il_ctrl

    def __call__(self, x):
        p = self.params(x)
        try:
            _, S = sweep(p, OPT_FREQS, self.arch, power=False)
            if not np.all(np.isfinite(S)):
                return 1e6
            j, _ = dbc.spec_terms(S)
            il = -db(S[:, 1])
            j += 25.0 * (max(0.0, float(np.max(il[dbc.OPT_PB_LOW])) - (self.il_ctrl - 0.05)) + max(0.0, float(np.max(il[dbc.OPT_PB_HIGH])) - (self.il_ctrl - 0.05)))
            j += 3.0 * (max(0.0, pr_at(p, self.arch, 2.8) - 1.0) + max(0.0, pr_at(p, self.arch, 4.2) - 1.0))
            for k in ("L", "U"):
                for d in (-0.5, 0.5):
                    _, Sp = sweep(shift(p, k, d), SB_PROBE, self.arch, power=False)
                    s11 = float(max(np.max(db(Sp[:, 0])), np.max(db(Sp[:, 3]))))
                    j += 4.0 * max(0.0, s11 + 15.8) + 2.0 * max(0.0, float(np.max(db(Sp[:, 1]))) + 21.0)
            J = edge_jac(p, self.arch)
            own = (abs(J[0, 0]), abs(J[1, 1]))
            j += 0.5 * sum(max(0.0, 12.0 - o) for o in own)
            j += 8.0 * (max(0.0, abs(J[1, 0]) / (own[0] + 1e-3) - 0.18) + max(0.0, abs(J[0, 1]) / (own[1] + 1e-3) - 0.18))
        except (np.linalg.LinAlgError, ZeroDivisionError, ValueError, OverflowError):
            return 1e6
        return j + 20.0 * pm_geom_penalty(p, self.arch)


def optimize_pm(arch, *, maxiter=50, popsize=10, workers=16, seed=71, powell_fev=500, base=None):
    from scipy.optimize import minimize
    b = pm_bounds(arch)
    keys = list(b)
    base = base or pm_seed(arch)
    obj = ObjPM(base, keys, arch)
    lo = np.array([b[k][0] for k in keys]); hi = np.array([b[k][1] for k in keys])
    x0 = np.clip(np.array([base[k] for k in keys]), lo + 1e-6, hi - 1e-6)
    t0 = time.perf_counter()
    de = differential_evolution(obj, list(zip(lo, hi)), seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8, mutation=(0.4, 0.9),
                                recombination=0.9, polish=False, workers=workers, updating="deferred", init="sobol", x0=x0)
    t1 = time.perf_counter()
    pw = minimize(obj, de.x, method="Powell", bounds=list(zip(lo, hi)), options={"maxfev": powell_fev, "xtol": 1e-3, "ftol": 1e-6})
    xb = pw.x if pw.fun <= de.fun else de.x
    p, j = grid_refine(obj, snap(obj.params(np.clip(xb, lo, hi)), b), b, passes=1)
    dt = time.perf_counter() - t0
    print(f"[OPT {arch}] DE={de.fun:.3f} ({t1 - t0:.1f}s) Powell={pw.fun:.3f} snapped={j:.3f} total={dt:.1f}s", flush=True)
    return {"arch": arch, "seed": seed, "maxiter": maxiter, "popsize": popsize, "powell_maxfev": powell_fev, "obj_de": float(de.fun),
            "obj_powell": float(pw.fun), "obj_snapped": float(j), "elapsed_s": round(dt, 1), "params": p, "bounds": b}


# ---------------------------------------------------------------- frozen candidates (snapped outputs of --optimize, seed 61,
# maxiter 40, popsize 8, 16 workers; ~8 s each; full log in turn6_optimisation_log.json)
FROZEN_DTZ = {
    "DTZ1_vialess_2stage": {"w50_mm": 1.7, "w_stub_mm": 0.6, "len_stub_mm": 13.0, "w_stub2_mm": 1.0, "len_stub2_mm": 13.5, "w_mid_mm": 3.3, "len_mid_mm": 12.3, "w_off_mm": 3.3, "len_off_mm": 12.4, "w_pm_mm": 2.3, "len_pm_mm": 11.7, "ra_ohm": 72.0, "w_a1_mm": 1.8, "len_a1_mm": 11.3, "w_a2_mm": 0.9, "len_a2_mm": 9.6, "len_tzL_mm": 19.7, "len_tzU_mm": 8.8, "w_tzL1_mm": 2.2, "w_tzU1_mm": 1.1, "w_tzL2_mm": 1.2, "w_tzU2_mm": 0.7},
    "DTZ2_hybrid_T1TZ_T2sh": {"w50_mm": 1.7, "w_stub_mm": 0.6, "len_stub_mm": 13.0, "w_stub2_mm": 1.2, "len_stub2_mm": 12.9, "w_mid_mm": 3.4, "len_mid_mm": 12.2, "w_off_mm": 3.7, "len_off_mm": 13.2, "w_pm_mm": 2.7, "len_pm_mm": 11.6, "ra_ohm": 84.0, "w_a1_mm": 2.4, "len_a1_mm": 12.0, "w_a2_mm": 0.9, "len_a2_mm": 9.7, "len_tzL_mm": 18.5, "len_tzU_mm": 9.3, "w_tzL1_mm": 2.7, "w_tzU1_mm": 1.2, "w_sh2_mm": 5.5, "len_sh2_mm": 13.1},
    "DTZ3_staggered_2stage": {"w50_mm": 1.7, "w_stub_mm": 0.7, "len_stub_mm": 13.9, "w_stub2_mm": 1.6, "len_stub2_mm": 12.5, "w_mid_mm": 4.0, "len_mid_mm": 11.4, "w_off_mm": 3.9, "len_off_mm": 9.3, "w_pm_mm": 3.4, "len_pm_mm": 9.3, "ra_ohm": 60.0, "w_a1_mm": 2.3, "len_a1_mm": 12.9, "w_a2_mm": 1.1, "len_a2_mm": 11.2, "len_tzL1_mm": 19.8, "len_tzL2_mm": 18.4, "len_tzU1_mm": 9.0, "len_tzU2_mm": 9.1, "w_tzL1_mm": 2.1, "w_tzU1_mm": 0.6, "w_tzL2_mm": 1.4, "w_tzU2_mm": 0.8},
}


def evaluate(p, arch, label, **flags) -> dict[str, Any]:
    rows, S = sweep(p, FREQS_301, arch, **flags)
    s11, s21, s12, s22 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    s11d, s21d, s22d = db(s11), db(s21), db(s22)
    a1 = 100 * (1 - abs(s11) ** 2 - abs(s21) ** 2)
    a2 = 100 * (1 - abs(s22) ** 2 - abs(s12) ** 2)
    cons = max(abs(r["conservation_err_pct"]) for r in rows)
    msv = max(float(np.linalg.svd(np.array([[S[i, 0], S[i, 2]], [S[i, 1], S[i, 3]]]), compute_uv=False)[0]) for i in range(len(S)))
    rec, sym = float(np.max(abs(s21 - s12))), float(np.max(abs(s11 - s22)))

    def band(m):
        i = int(np.argmin(s21d[m]))
        return {"max_il_db": round(float(-s21d[m][i]), 4), "max_il_freq_ghz": round(float(FREQS_301[m][i]), 3), "mean_il_db": round(float(np.mean(-s21d[m])), 4)}
    sb = {"max_s21_db": round(float(s21d[SB_MASK_301].max()), 3), "max_s11_db": round(float(s11d[SB_MASK_301].max()), 3),
          "max_s22_db": round(float(s22d[SB_MASK_301].max()), 3), "min_a1_pct": round(float(a1[SB_MASK_301].min()), 3),
          "min_a2_pct": round(float(a2[SB_MASK_301].min()), 3)}
    sb["specs_met"] = bool(sb["max_s21_db"] <= -20 and max(sb["max_s11_db"], sb["max_s22_db"]) <= -15 and min(sb["min_a1_pct"], sb["min_a2_pct"]) >= 95)
    key = {}
    for ft in KEY_FREQS:
        i = int(np.argmin(abs(FREQS_301 - ft)))
        r = rows[i]
        kp = {k: round(r[k], 4) for k in ("p_ref_pct", "p_trans_pct", "p_resistors_pct", "p_main_pct", "p_arm_lines_pct", "p_trap_L_pct", "p_trap_U_pct")}
        kp.update({"s21_db": round(float(s21d[i]), 4), "s11_db": round(float(s11d[i]), 3), "sum_pct": round(sum(kp.values()), 9),
                   "conservation_err_pct": float(f"{r['conservation_err_pct']:.3e}")})
        key[f"{ft:.1f}G"] = kp
    lo, hi = band(PB_LOW_MASK_301), band(PB_HIGH_MASK_301)
    return {"label": label, "circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS, "arch": arch, "flags": flags,
            "checks": {"max_abs_conservation_err_pct": float(f"{cons:.3e}"), "conservation_ok": bool(cons < 1e-6), "passive_max_sv": round(msv, 8),
                       "passivity_ok": bool(msv <= 1.0 + 1e-12), "max_reciprocity_err": float(f"{rec:.3e}"), "reciprocity_ok": bool(rec < 1e-9),
                       "max_symmetry_err": float(f"{sym:.3e}"), "symmetry_ok": bool(sym < 1e-9)},
            "stopband_3p3_3p7": sb, "passband_lower_2p0_2p8": lo, "passband_upper_4p2_5p0": hi,
            "passband_max_il_db": round(max(lo["max_il_db"], hi["max_il_db"]), 4), "key_points": key,
            "_arr": {"s21": s21d, "s11": s11d, "pr": np.array([r["p_resistors_pct"] for r in rows])}}


def strip(e):
    return {k: v for k, v in e.items() if k != "_arr"}


def knob_keys(p, k):
    return [kk for kk in (f"len_tz{k}_mm", f"len_tz{k}1_mm", f"len_tz{k}2_mm") if kk in p]


def shift(p, k, d):
    q = dict(p)
    for kk in knob_keys(p, k):
        q[kk] = _snap(p[kk] + d, 0.1)
    return q


def edge_jac(p, arch, h=0.5, df=0.01) -> np.ndarray:
    """Linearised inner-edge shift (MHz/mm) at skirt probes 2.9 / 4.1 GHz: rows (low, high), cols (dL_L, dL_U)."""
    J = np.zeros((2, 2))
    for r, fe in enumerate((2.9, 4.1)):
        sf = (float(db(solve(p, fe + df, arch, power=False)["s"][1])) - float(db(solve(p, fe - df, arch, power=False)["s"][1]))) / (2 * df)
        for c, k in enumerate(("L", "U")):
            sp = float(db(solve(shift(p, k, h), fe, arch, power=False)["s"][1]))
            sm = float(db(solve(shift(p, k, -h), fe, arch, power=False)["s"][1]))
            J[r, c] = -1000.0 * ((sp - sm) / (2 * h)) / (sf if abs(sf) > 1e-9 else 1e-9)
    return J


def edge_1db(p, arch):
    out = []
    for lo, hi, rising in ((2.6, 3.3, True), (3.7, 4.4, False)):
        fs = np.arange(lo, hi + 1e-9, 0.002)
        il = -db(np.array([solve(p, float(f), arch, power=False)["s"][1] for f in fs]))
        ab = il > 1.0
        if rising:
            i = int(np.argmax(ab)) if ab.any() else len(fs) - 1
            i = max(i, 1)
            f0, f1, y0, y1 = fs[i - 1], fs[i], il[i - 1], il[i]
        else:
            i = int(len(fs) - 1 - np.argmax(ab[::-1])) if ab.any() else 0
            i = min(i, len(fs) - 2)
            f0, f1, y0, y1 = fs[i], fs[i + 1], il[i], il[i + 1]
        out.append(float(f0 + (1.0 - y0) * (f1 - f0) / (y1 - y0)) if y1 != y0 else float(f0))
    return out


def perturbation(p, arch):
    sweeps = {}
    for k in ("L", "U"):
        rows = []
        for dlt in (-1.0, -0.5, 0.0, 0.5, 1.0):
            q = shift(p, k, dlt)
            e = evaluate(q, arch, f"pert_{k}_{dlt}")
            el, eh = edge_1db(q, arch)
            rows.append({"delta_mm": dlt, **{kk: q[kk] for kk in knob_keys(p, k)},
                         "s21_2p8_db": e["key_points"]["2.8G"]["s21_db"], "s21_4p2_db": e["key_points"]["4.2G"]["s21_db"],
                         "edge1dB_low_ghz": round(el, 5), "edge1dB_high_ghz": round(eh, 5),
                         "pb_low_worst_db": e["passband_lower_2p0_2p8"]["max_il_db"], "pb_high_worst_db": e["passband_upper_4p2_5p0"]["max_il_db"],
                         "sb_max_s21_db": e["stopband_3p3_3p7"]["max_s21_db"], "sb_max_s11_db": max(e["stopband_3p3_3p7"]["max_s11_db"], e["stopband_3p3_3p7"]["max_s22_db"]),
                         "sb_min_A_pct": min(e["stopband_3p3_3p7"]["min_a1_pct"], e["stopband_3p3_3p7"]["min_a2_pct"]),
                         "sb_specs_met": e["stopband_3p3_3p7"]["specs_met"], "_arr_s21": e["_arr"]["s21"]})
        sweeps[k] = rows
    return sweeps


def arm_phase_conflict() -> dict[str, Any]:
    """Closed-form: a trap short at T1 is transparent at node A only if beta*la1 = (2n+1) pi/2 at that frequency.
    Simultaneous transparency at f_L = 2.8 and f_U = 4.2 GHz needs f_U/f_L = (2m+1)/(2n+1) = 1.5 -> impossible for odd integers;
    nearest odd ratios 5/3 (=1.667) or 7/5 (=1.4) imply la1 >= 5 lambda_g/4 (~>= 70 mm)."""
    rows = []
    for n, m in ((0, 1), (1, 2), (2, 3), (3, 5)):
        ratio = (2 * m + 1) / (2 * n + 1)
        rows.append({"n": n, "m": m, "odd_ratio": round(ratio, 4), "err_vs_1p5": round(ratio - 1.5, 4),
                     "la1_mm_if_quarterwave_family_at_2p8_w1p7": round((2 * n + 1) * qw_len(1.7, 2.8), 2)})
    return {"condition": "beta(f_L)*la1 = (2n+1)pi/2 AND beta(f_U)*la1 = (2m+1)pi/2  ->  f_U/f_L = (2m+1)/(2n+1)", "required_ratio": 1.5, "rows": rows}


def trap_analysis() -> dict[str, Any]:
    fL, fU, f0 = 2.8, 4.2, 3.5
    ratio = -math.tan(math.pi / 2 * f0 / fU) / math.tan(math.pi / 2 * f0 / fL)
    res = {"closed_form_ZU_over_ZL": round(ratio, 5),
           "equation": "Im Y_trap(f0)=0 with lossless quarter-wave traps: tan(pi f0/(2 fL))/Z_L + tan(pi f0/(2 fU))/Z_U = 0 -> Z_U/Z_L = -tan(pi f0/(2 fU))/tan(pi f0/(2 fL))",
           "cases": []}
    fs = np.round(np.arange(2.0, 5.0001, 0.01), 3)
    for wl, wu in ((1.7, 0.8), (2.0, 0.9), (1.7, 0.7)):
        lL, lU = _snap(qw_len(wl, fL), 0.1), _snap(qw_len(wu, fU), 0.1)
        Y = np.array([y_open(*ms(wl, f), lL) + y_open(*ms(wu, f), lU) for f in fs])
        B = Y.imag
        zeros = [float(fs[i]) for i in range(len(fs) - 1) if B[i] * B[i + 1] < 0 and abs(B[i]) < 1 and abs(B[i + 1]) < 1]
        poles = [float(fs[i]) for i in range(1, len(fs) - 1) if abs(Y[i]) > abs(Y[i - 1]) and abs(Y[i]) > abs(Y[i + 1])]
        i35 = int(np.argmin(abs(fs - 3.5)))
        res["cases"].append({"w_tzL_mm": wl, "w_tzU_mm": wu, "Z_L": round(microstrip_props(wl, 3.5)[0], 2), "Z_U": round(microstrip_props(wu, 3.5)[0], 2),
                             "ZU_over_ZL": round(microstrip_props(wu, 3.5)[0] / microstrip_props(wl, 3.5)[0], 4), "len_tzL_mm": lL, "len_tzU_mm": lU,
                             "admittance_poles_ghz_2_5": poles, "Im_zero_crossings_ghz": zeros,
                             "Y_trap_3p5_times_Z0": [round(Y[i35].real * Z0_PORT, 4), round(Y[i35].imag * Z0_PORT, 4)]})
    return res


def gate_eval(p, arch, ctrl) -> dict[str, Any]:
    full = evaluate(p, arch, "Full_Dual_TZ")
    lo, hi = full["passband_lower_2p0_2p8"], full["passband_upper_4p2_5p0"]
    sb = full["stopband_3p3_3p7"]
    J = edge_jac(p, arch)
    ang = math.degrees(math.acos(min(1.0, abs(float(J[:, 0] @ J[:, 1])) / max(np.linalg.norm(J[:, 0]) * np.linalg.norm(J[:, 1]), 1e-12))))
    abl = {lab: evaluate(p, arch, lab, tzL=a, tzU=b) for lab, (a, b) in {"No_TZ_Arm": (False, False), "+TZ_L_only": (True, False), "+TZ_U_only": (False, True)}.items()}
    pr = lambda e, f: e["key_points"][f]["p_resistors_pct"]
    stop_ok_pm05 = all(evaluate(shift(p, k, d), arch, "chk")["stopband_3p3_3p7"]["specs_met"] for k in ("L", "U") for d in (-0.5, 0.5))
    g = {
        "G1_stopband": sb["specs_met"],
        "G2a_beats_Core3_ctrl_D4_C0b_C0": bool(lo["max_il_db"] < ctrl["passband_lower_2p0_2p8"]["max_il_db"] and hi["max_il_db"] < ctrl["passband_upper_4p2_5p0"]["max_il_db"]
                                                 and lo["max_il_db"] < D4_REPORTED["pb_low_worst_db"] and hi["max_il_db"] < D4_REPORTED["pb_high_worst_db"]),
        "G2b_dip_free": bool(lo["max_il_freq_ghz"] > 2.6 and hi["max_il_freq_ghz"] < 4.4),
        "G2c_resistor_leak_le_1p5pct": bool(pr(full, "2.8G") <= 1.5 and pr(full, "4.2G") <= 1.5),
        "G2c_ablation_TZL_targets_2p8_TZU_targets_4p2": bool(pr(abl["+TZ_L_only"], "2.8G") < pr(abl["No_TZ_Arm"], "2.8G") and pr(abl["+TZ_U_only"], "4.2G") < pr(abl["No_TZ_Arm"], "4.2G")),
        "G3a_authority_ge_10MHz_per_mm": bool(abs(J[0, 0]) >= 10 and abs(J[1, 1]) >= 10),
        "G3b_crosstalk_le_0p25": bool(abs(J[1, 0]) / max(abs(J[0, 0]), 1e-9) <= 0.25 and abs(J[0, 1]) / max(abs(J[1, 1]), 1e-9) <= 0.25),
        "G3c_angle_ge_75deg": bool(ang >= 75),
        "G3d_stopband_ok_over_pm0p5mm": bool(stop_ok_pm05),
        "G4_consistency": bool(all(e["checks"][c] for e in [full, *abl.values()] for c in ("conservation_ok", "passivity_ok", "reciprocity_ok", "symmetry_ok"))),
    }
    return {"gates": g, "n_pass": int(sum(g.values())), "n_total": len(g), "all_pass": bool(all(g.values())),
            "edge_J_MHz_per_mm": np.round(J, 3).tolist(), "angle_deg": round(ang, 3),
            "pr_2p8_4p2_pct": {lab: [pr(e, "2.8G"), pr(e, "4.2G")] for lab, e in {**abl, "Full_Dual_TZ": full}.items()},
            "full_summary": {"low": lo, "high": hi, "stopband": sb}, "_full": full, "_abl": abl}


def plot(ctrl, abl, sweeps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    curves = {"Core3_ctrl": ctrl, **abl}
    for lab, e in curves.items():
        ax[0, 0].plot(FREQS_301, e["_arr"]["s21"], label=lab)
        ax[0, 1].plot(FREQS_301, e["_arr"]["s11"], label=lab)
        ax[1, 0].plot(FREQS_301, e["_arr"]["pr"], label=lab)
    for k, ls in (("L", "-"), ("U", "--")):
        for r in sweeps[k]:
            ax[1, 1].plot(FREQS_301, r["_arr_s21"], ls, lw=1, label=f"dL_{k}={r['delta_mm']:+.1f}")
    ax[0, 0].set_ylim(-50, 1); ax[0, 1].set_ylim(-50, 0); ax[1, 1].set_ylim(-4, 0)
    for a, t in zip(ax.flat, ("|S21| (dB)", "|S11| (dB)", "P_resistors (% of incident)", "edge tuning |S21| (dB)")):
        a.axvspan(3.3, 3.7, color="0.9"); a.set_xlabel("GHz"); a.grid(alpha=0.3); a.legend(fontsize=7)
        a.set_title(t + "  候选，电路级预测，未经 HFSS 验证", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def var_meta(p):
    return {k: {"var": f"p_{k}", "unit": ("ohm" if k.endswith("_ohm") else "mm"), "role": ("locked" if k == "w50_mm" else "independent")} for k in p}


def main_turn6(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimize", action="store_true", help="re-run the 3 bounded DE runs (maxiter 40, popsize 8) and print snapped params")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frozen = dict(FROZEN_DTZ)
    if args.optimize:
        log = {a: optimize(a) for a in ARCHS}
        OPT_LOG.write_text(json.dumps(log, indent=1, default=float), encoding="utf-8")
        frozen = {a: log[a]["params"] for a in ARCHS}
    # self checks
    e_sh = max(max(abs(complex(a) - complex(b)) for a, b in zip(solve(CORE3_CTRL, float(f), "SH", power=False)["s"], dbc.solve_point(CORE3_CTRL, float(f), power=False)["s"])) for f in FREQS_301[::10])
    b9c = dbc.b9_to_core(B9_PARAMS)
    e_b9 = max(max(abs(complex(a) - complex(b)) for a, b in zip(solve({**b9c, "w_off_mm": 1.7}, float(f), "SH", power=False)["s"], sim_b9_family_point(B9_PARAMS, float(f))["s"])) for f in FREQS_301[::10])
    ctrl = evaluate(CORE3_CTRL, "SH", "Core3_ctrl")
    b9 = evaluate({**b9c, "w_off_mm": 1.7}, "SH", "C0_b9_aligned")
    c0b = evaluate({**dbc.b9_to_core(dbc.C0B_B9_REOPT), "w_off_mm": 1.7}, "SH", "C0b_b9_reopt")
    cands = {a: gate_eval(p, a, ctrl) for a, p in frozen.items()}
    for a, c in cands.items():
        print(f"[CAND {a}] {c['n_pass']}/{c['n_total']} fails={[k for k, v in c['gates'].items() if not v]} low={c['full_summary']['low']} high={c['full_summary']['high']}", flush=True)
    sel = max(cands, key=lambda a: (cands[a]["n_pass"], -cands[a]["_full"]["passband_max_il_db"]))
    p = frozen[sel]
    C = cands[sel]
    abl = {**C["_abl"], "Full_Dual_TZ": C["_full"]}
    sweeps = perturbation(p, sel)
    J = C["edge_J_MHz_per_mm"]
    rows_l, rows_u = sweeps["L"], sweeps["U"]
    dl = np.array([r["delta_mm"] for r in rows_l])
    J_sweep = np.array([[np.polyfit(dl, [r[m] for r in rows], 1)[0] for rows in (rows_l, rows_u)]
                        for m in ("edge1dB_low_ghz", "edge1dB_high_ghz", "s21_2p8_db", "s21_4p2_db", "sb_max_s21_db", "sb_max_s11_db")])
    J_sweep[0:2, :] *= 1000.0  # GHz -> MHz
    jac_full = normalized_jacobian_analysis(J_sweep.tolist(), [0.5, 0.5], [10.0, 10.0, 0.05, 0.05, 1.0, 1.0], ["dL_L (tz_L lengths)", "dL_U (tz_U lengths)"],
                                            ["edge1dB_low_MHz", "edge1dB_high_MHz", "s21_2p8_db", "s21_4p2_db", "sb_max_s21_db", "sb_max_s11_db"],
                                            source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    jac_edge = normalized_jacobian_analysis(np.array(J).tolist(), [0.5, 0.5], [10.0, 10.0], ["dL_L", "dL_U"], ["edge_low_MHz", "edge_high_MHz"],
                                            source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    floors = {}
    for lab, (pp, arch) in {"Core3_ctrl": (CORE3_CTRL, "SH"), f"selected_{sel}": (p, sel)}.items():
        d = {}
        for f in (2.8, 4.2):
            dbc.LOSSLESS = False
            r0 = solve(pp, f, arch)
            dbc.LOSSLESS = True
            r1 = solve(pp, f, arch)
            dbc.LOSSLESS = False
            d[f"{f:.1f}G"] = {"il_lossy_db": round(-float(db(r0["s"][1])), 4), "il_lossless_lines_db": round(-float(db(r1["s"][1])), 4),
                              "p_resistors_lossy_pct": round(r0["p_resistors_pct"], 3), "p_resistors_lossless_pct": round(r1["p_resistors_pct"], 3),
                              "p_ref_lossless_pct": round(r1["p_ref_pct"], 3)}
        floors[lab] = d
    widths = {k: v for k, v in p.items() if k.startswith("w") and k != "w50_mm"}
    gate = l4_realizability_gate(p, var_meta=var_meta(p), grid_mm=0.1, min_trace_mm=0.2, min_gap_mm=0.2, f0_ghz=3.5)
    plot(ctrl, abl, sweeps, OUT_PNG)
    for k in sweeps:
        for r in sweeps[k]:
            r.pop("_arr_s21", None)
    report = {
        "circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS, "hfss_solves_launched": 0, "layout_code_run": False,
        "case_id": "task_b_dual_tz_turn6",
        "pivot_note": "AGENTS.md section 5/6: supersedes the external dual-bypass family (dual_bypass_circuit.py; best R5 7/11 gates). Core3_ctrl kept as untouched same-order all-pole control.",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm), lossy HJ+KJ microstrip",
        "port_ref_plane": f"{FEED_MM} mm w50={W50_MM} mm feeds at P1/P2", "freq_grid": "FREQS_301 = linspace(2.0, 5.0, 301)",
        "overall_verdict": "ALL_GATES_PASS" if C["all_pass"] else "NO_CANDIDATE_PASSES_ALL_GATES",
        "selected_candidate": sel, "selection_rule": "max gates passed, tie-break worst passband IL", "final_snapped_params": p,
        "dfm_summary": {"grid_mm": 0.1, "all_mm_on_grid": all(abs(v * 10 - round(v * 10)) < 1e-6 for k, v in p.items() if k.endswith("_mm")),
                        "min_width_mm": min(widths.values()), "min_width_ge_0p3": bool(min(widths.values()) >= 0.3 - 1e-9),
                        "planar_geom_penalty": geom_penalty(p, sel), "vias_in_absorber_arm_traps": 0 if sel != "DTZ2_hybrid_T1TZ_T2sh" else "sh2 vias only"},
        "self_tests": {"SH_arch_vs_dual_bypass_solver_max_dS": float(f"{e_sh:.3e}"), "b9_vs_r3_cascade_max_dS": float(f"{e_b9:.3e}")},
        "step_a_trap_analysis": trap_analysis(),
        "arm_phase_conflict_closed_form": arm_phase_conflict(),
        "controls": {"Core3_ctrl": strip(ctrl), "C0_b9_aligned": strip(b9), "C0b_b9_reopt": strip(c0b), "D4_reported": D4_REPORTED},
        "candidates_gate_table": {a: {k: v for k, v in c.items() if not k.startswith("_")} for a, c in cands.items()},
        "ablation_4way_selected": {k: strip(v) for k, v in abl.items()},
        "resistor_leakage_comparison_pct_2p8_4p2": {"Core3_ctrl": [ctrl["key_points"]["2.8G"]["p_resistors_pct"], ctrl["key_points"]["4.2G"]["p_resistors_pct"]],
                                                    "C0_b9_aligned": [b9["key_points"]["2.8G"]["p_resistors_pct"], b9["key_points"]["4.2G"]["p_resistors_pct"]],
                                                    **{a: c["pr_2p8_4p2_pct"]["Full_Dual_TZ"] for a, c in cands.items()}},
        "independent_tuning": {"perturbation_sweeps": sweeps, "J_sweep_rows": ["edge1dB_low_MHz", "edge1dB_high_MHz", "s21_2p8_db", "s21_4p2_db", "sb_max_s21_db", "sb_max_s11_db"],
                               "J_sweep_per_mm": np.round(J_sweep, 5).tolist(), "edge_J_linearised_MHz_per_mm": J,
                               "normalized_jacobian_full": jac_full, "normalized_jacobian_edge": jac_edge},
        "loss_floor_diagnostic_lossless_lines": {"diagnostic_only_not_a_candidate_metric": True, **floors},
        "l4_realizability_gate_inscript": gate,
        "optimisation_log": str(OPT_LOG.relative_to(ROOT)),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("[DONE]", report["overall_verdict"], sel, report["runtime_s"], "s", flush=True)
    return 0


# ================================================================ Turn 7: PM-DTZ outputs
OUT7_JSON = OUT_DIR / "turn7_pm_dtz_verification.json"
OUT7_PNG = OUT_DIR / "turn7_pm_dtz_ablation.png"
OPT7_LOG = OUT_DIR / "turn7_optimisation_log.json"
# snapped outputs of optimize_pm (seed 71, DE popsize 10 maxiter 50 + Powell maxfev 150 + 1-pass 0.1 mm grid polish);
# wall times 23.4 s / 63.1 s / 26.6 s (PM_DTZ2 exceeded the 35 s budget; recorded, not re-run).
FROZEN_PM = {
    "PM_DTZ1_staggered_sh2": {"w50_mm": 1.7, "w_stub_mm": 0.6, "len_stub_mm": 13.1, "w_stub2_mm": 0.9, "len_stub2_mm": 13.5, "w_mid_mm": 4.0, "len_mid_mm": 12.9, "w_off_mm": 3.2, "len_off_mm": 13.6, "w_pm_mm": 2.4, "len_pm_mm": 12.4, "ra_ohm": 156.0, "w_aU_mm": 0.9, "len_aU_mm": 9.2, "w_dL_mm": 2.0, "len_dL_mm": 6.8, "w_a2_mm": 1.0, "len_a2_mm": 11.8, "len_tzU_mm": 8.5, "len_tzL_mm": 16.7, "w_tzU_mm": 0.2, "w_tzL_mm": 1.1, "w_sh2_mm": 3.0, "len_sh2_mm": 12.7},
    "PM_DTZ2_vialess_staggered": {"w50_mm": 1.7, "w_stub_mm": 0.7, "len_stub_mm": 13.0, "w_stub2_mm": 0.9, "len_stub2_mm": 13.5, "w_mid_mm": 4.0, "len_mid_mm": 13.3, "w_off_mm": 2.8, "len_off_mm": 13.9, "w_pm_mm": 2.4, "len_pm_mm": 14.0, "ra_ohm": 43.0, "w_aU_mm": 1.0, "len_aU_mm": 10.4, "w_dL_mm": 1.5, "len_dL_mm": 3.7, "w_a2_mm": 0.3, "len_a2_mm": 5.3, "len_tzU1_mm": 9.1, "len_tzU2_mm": 9.2, "len_tzL1_mm": 18.8, "len_tzL2_mm": 18.8, "w_tzU1_mm": 0.2, "w_tzU2_mm": 0.3, "w_tzL1_mm": 1.2, "w_tzL2_mm": 1.5, "len_dL2_mm": 4.9},
    "PM_DTZ3_coupled_staggered": {"w50_mm": 1.7, "w_stub_mm": 0.9, "len_stub_mm": 13.8, "w_stub2_mm": 0.6, "len_stub2_mm": 14.2, "w_mid_mm": 2.5, "len_mid_mm": 11.6, "w_off_mm": 3.9, "len_off_mm": 11.8, "w_pm_mm": 3.2, "len_pm_mm": 12.6, "ra_ohm": 231.0, "w_c_mm": 0.2, "gap_c_mm": 0.5, "len_c_mm": 13.5, "w_dL_mm": 1.8, "len_dL_mm": 3.6, "w_a2_mm": 2.0, "len_a2_mm": 10.8, "len_tzU_mm": 9.9, "len_tzL_mm": 17.8, "w_tzU_mm": 1.0, "w_tzL_mm": 0.4},
}
STEP_A_GEOM = {"len_aU_mm": 11.0, "len_dL_mm": 3.0}   # phase-match scan optimum on pm_seed(PM_DTZ1) (w_aU 1.0, w_dL 1.0, w_tzU 0.6, w_tzL 0.8)


def step_a_turn7() -> dict[str, Any]:
    a = "PM_DTZ1_staggered_sh2"
    p0 = pm_seed(a)
    scan = []
    for laU in np.arange(8.0, 13.01, 0.5):
        for dl in np.arange(2.5, 9.01, 0.5):
            q = {**p0, "len_aU_mm": float(laU), "len_dL_mm": float(dl)}
            scan.append((abs(arm_y(q, 2.8, a)) * Z0_PORT, abs(arm_y(q, 4.2, a)) * Z0_PORT, float(laU), float(dl)))
    best = min(scan, key=lambda r: max(r[0], r[1]))
    q = {**p0, "len_aU_mm": best[2], "len_dL_mm": best[3]}

    def ds(k, f, h=0.5):
        return (float(db(solve(shift(q, k, h), f, a, power=False)["s"][1])) - float(db(solve(shift(q, k, -h), f, a, power=False)["s"][1]))) / (2 * h)
    fs = np.round(np.arange(2.0, 5.001, 0.1), 2)
    d6 = FROZEN_DTZ["DTZ3_staggered_2stage"]
    d6_sel = {k: d6[k] for k in d6}
    return {
        "diagnostic_only_not_a_candidate_metric": True,
        "arm": "A -[la_U]- TU{tz_U} -[dL]- TL{tz_L} -[la2]- T2{sh2} - Ra (pm_seed widths: w_aU 1.0, w_dL 1.0, w_tzU 0.6, w_tzL 0.8, w_a2 0.5)",
        "trap_lengths_mm": {"len_tzU": round(q["len_tzU_mm"], 3), "len_tzL": round(q["len_tzL_mm"], 3)},
        "phase_match_scan_best": {"len_aU_mm": best[2], "len_dL_mm": best[3], "absY_arm_Z0_2p8": round(best[0], 4), "absY_arm_Z0_4p2": round(best[1], 4),
                                  "both_below_0p10": bool(best[0] < 0.10 and best[1] < 0.10)},
        "turn6_collocated_DTZ3_absY_arm_Z0": {"2p8": round(abs(dtz_arm_y(d6_sel, 2.8)) * Z0_PORT, 4), "4p2": round(abs(dtz_arm_y(d6_sel, 4.2)) * Z0_PORT, 4)},
        "absY_arm_Z0_vs_f": {f"{f:.1f}": round(abs(arm_y(q, float(f), a)) * Z0_PORT, 4) for f in fs},
        "shielding_dS21_dB_per_mm": {"tzL_at_2p8": round(ds("L", 2.8), 6), "tzL_at_4p2": round(ds("L", 4.2), 8),
                                     "tzU_at_4p2": round(ds("U", 4.2), 6), "tzU_at_2p8": round(ds("U", 2.8), 6)},
    }


def main_turn7() -> int:
    t0 = time.perf_counter()
    ctrl = evaluate(CORE3_CTRL, "SH", "Core3_ctrl")
    e_sh = max(max(abs(complex(x) - complex(y)) for x, y in zip(solve(CORE3_CTRL, float(f), "SH", power=False)["s"], dbc.solve_point(CORE3_CTRL, float(f), power=False)["s"])) for f in FREQS_301[::10])
    sa = step_a_turn7()
    cands = {a: gate_eval(p, a, ctrl) for a, p in FROZEN_PM.items()}
    for a, c in cands.items():  # G4 extended: planar non-crossing / on-board feasibility (penalty must be exactly 0)
        gp = pm_geom_penalty(FROZEN_PM[a], a)
        c["gates"]["G4b_planar_geometry_clean"] = bool(gp == 0.0)
        c["planar_geom_penalty"] = round(gp, 4)
        c["n_pass"], c["n_total"], c["all_pass"] = int(sum(c["gates"].values())), len(c["gates"]), bool(all(c["gates"].values()))
    for a, c in cands.items():
        print(f"[CAND {a}] {c['n_pass']}/{c['n_total']} fails={[k for k, v in c['gates'].items() if not v]}", flush=True)
    sel = max(cands, key=lambda a: (cands[a]["n_pass"], -cands[a]["_full"]["passband_max_il_db"]))
    best_il = min(cands, key=lambda a: cands[a]["_full"]["passband_max_il_db"])
    p = FROZEN_PM[sel]
    C = cands[sel]
    abl = {**C["_abl"], "Full_Dual_TZ": C["_full"]}
    sweeps = perturbation(p, sel)
    dl = np.array([r["delta_mm"] for r in sweeps["L"]])
    rows = ("edge1dB_low_ghz", "edge1dB_high_ghz", "s21_2p8_db", "s21_4p2_db", "sb_max_s21_db", "sb_max_s11_db")
    J_sweep = np.array([[np.polyfit(dl, [r[m] for r in sweeps[k]], 1)[0] for k in ("L", "U")] for m in rows])
    J_sweep[0:2, :] *= 1000.0
    jac_full = normalized_jacobian_analysis(J_sweep.tolist(), [0.5, 0.5], [10.0, 10.0, 0.05, 0.05, 1.0, 1.0], ["dL_L (tz_L lengths)", "dL_U (tz_U lengths)"],
                                            ["edge1dB_low_MHz", "edge1dB_high_MHz", "s21_2p8_db", "s21_4p2_db", "sb_max_s21_db", "sb_max_s11_db"],
                                            source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    jac_edge = normalized_jacobian_analysis(np.array(C["edge_J_MHz_per_mm"]).tolist(), [0.5, 0.5], [10.0, 10.0], ["dL_L", "dL_U"], ["edge_low_MHz", "edge_high_MHz"],
                                            source_label="CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS", signed_response=True)
    floors = {}
    for lab, (pp, arch) in {"Core3_ctrl": (CORE3_CTRL, "SH"), **{a: (FROZEN_PM[a], a) for a in FROZEN_PM}}.items():
        d = {}
        for f in (2.8, 4.2):
            dbc.LOSSLESS = False
            r0 = solve(pp, f, arch)
            dbc.LOSSLESS = True
            r1 = solve(pp, f, arch)
            dbc.LOSSLESS = False
            d[f"{f:.1f}G"] = {"il_lossy_db": round(-float(db(r0["s"][1])), 4), "il_lossless_lines_db": round(-float(db(r1["s"][1])), 4),
                              "p_resistors_lossy_pct": round(r0["p_resistors_pct"], 3), "p_ref_lossless_pct": round(r1["p_ref_pct"], 3),
                              "p_main_lossy_pct": round(r0["p_main_pct"], 3), "p_traps_lossy_pct": round(r0["p_trap_L_pct"] + r0["p_trap_U_pct"], 3)}
        floors[lab] = d
    yarm = {a: {f"{f:.1f}": round(abs(arm_y(FROZEN_PM[a], f, a)) * Z0_PORT, 4) for f in (2.0, 2.4, 2.8, 3.5, 4.2, 4.6, 5.0)} for a in FROZEN_PM}
    widths = {k: v for k, v in p.items() if (k.startswith("w") or k.startswith("gap")) and k != "w50_mm"}
    gate = l4_realizability_gate(p, var_meta=var_meta(p), grid_mm=0.1, min_trace_mm=0.2, min_gap_mm=0.2, f0_ghz=3.5)
    plot(ctrl, abl, sweeps, OUT7_PNG)
    for k in sweeps:
        for r in sweeps[k]:
            r.pop("_arr_s21", None)
    report = {
        "circuit_level_prediction_unverified_by_hfss": True, "status_label": STATUS, "hfss_solves_launched": 0, "layout_code_run": False,
        "case_id": "task_b_pm_dtz_turn7",
        "substrate": "RO4350B_0762 (er=3.66, tand=0.0037, h=0.762 mm, t=0.035 mm), lossy HJ+KJ microstrip",
        "port_ref_plane": f"{FEED_MM} mm w50={W50_MM} mm feeds at P1/P2", "freq_grid": "FREQS_301 = linspace(2.0, 5.0, 301)",
        "overall_verdict": "ALL_GATES_PASS" if C["all_pass"] else "NO_CANDIDATE_PASSES_ALL_GATES",
        "selected_candidate_max_gates": sel, "lowest_worst_IL_candidate": best_il, "final_snapped_params": p,
        "dfm_summary": {"grid_mm": 0.1, "all_mm_on_grid": all(abs(v * 10 - round(v * 10)) < 1e-6 for k, v in p.items() if k.endswith("_mm")),
                        "min_width_or_gap_mm": min(widths.values()), "min_ge_0p2": bool(min(widths.values()) >= 0.2 - 1e-9),
                        "planar_geom_penalty": pm_geom_penalty(p, sel)},
        "self_tests": {"SH_arch_vs_dual_bypass_solver_max_dS": float(f"{e_sh:.3e}")},
        "step_a_phase_match_and_shielding": sa,
        "absY_arm_Z0_optimised_candidates": yarm,
        "controls": {"Core3_ctrl": strip(ctrl), "D4_reported": D4_REPORTED, "C0b_reported": C0B_REPORTED, "C0_b9_reported": C0_REPORTED},
        "candidates_gate_table": {a: {k: v for k, v in c.items() if not k.startswith("_")} for a, c in cands.items()},
        "ablation_4way_selected": {k: strip(v) for k, v in abl.items()},
        "independent_tuning": {"perturbation_sweeps": sweeps, "J_sweep_rows": list(rows), "J_sweep_per_mm (edge rows MHz/mm)": np.round(J_sweep, 5).tolist(),
                               "edge_J_linearised_MHz_per_mm": C["edge_J_MHz_per_mm"], "normalized_jacobian_full": jac_full, "normalized_jacobian_edge": jac_edge},
        "loss_floor_diagnostic_lossless_lines": {"diagnostic_only_not_a_candidate_metric": True, **floors},
        "l4_realizability_gate_inscript": gate,
        "optimisation_log": str(OPT7_LOG.relative_to(ROOT)),
        "budget_note": "3 bounded two-stage runs: 23.4 s, 63.1 s (exceeded 35 s target), 26.6 s.",
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    OUT7_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("[DONE turn7]", report["overall_verdict"], "sel", sel, "best_IL", best_il, report["runtime_s"], "s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn", type=int, default=7, choices=(6, 7))
    ap.add_argument("--optimize", action="store_true")
    a, rest = ap.parse_known_args()
    if a.turn == 6:
        return main_turn6(["--optimize"] if a.optimize else [])
    return main_turn7()


if __name__ == "__main__":
    raise SystemExit(main())

