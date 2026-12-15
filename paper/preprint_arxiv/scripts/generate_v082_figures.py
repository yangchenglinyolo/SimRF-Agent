"""Publication-grade v0.8.2 figures for RFDesignBench arXiv preprint.

Generates:
  - fig_architecture (.pdf/.png): updated v0.8.2 4-action assistant & multi-family ledger
  - fig_tier1_adoption (.pdf/.png): N=162 zero-coercion voluntary adoption & actions
  - fig_tier2_evolution (.pdf/.png): 36-trajectory 4-arm real-HFSS matrix & ablation
  - fig_tier2_showcase (.pdf/.png): clean 2-section Wilkinson R1-Pass HFSS showcase
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import generate_figures as gf  # noqa: E402

ROOT = gf.ROOT
FACTS_PATH = ROOT / "runs" / "rf_agent" / "bench_v080" / "preprint_facts_v082.json"
OUT_DIR = ROOT / "paper" / "preprint_arxiv" / "figures"

gf.FIGURE_NAMES = tuple(
    list(gf.FIGURE_NAMES) + ["fig_tier1_adoption", "fig_tier2_evolution", "fig_tier2_showcase"]
)


def _load_facts() -> dict:
    return json.loads(FACTS_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# 1. Updated fig_architecture (v0.8.2 4-action assistant + cross-family LLMs)
# ----------------------------------------------------------------------------

def _arch_agent_v082(ax, x, y, w):
    gf._arch_box(ax, x, y + 57.0, w, 40.0, gf.COOL, "#C9D8E8", 0.7, 3.0, z=4)
    cols = (x + w * 0.34, x + w * 0.68)
    for lx in cols:
        gf._arch_line(ax, [(lx, y + 61), (lx, y + 93)], "#C6D6E6", 0.75, z=6)

    lanes = (
        (x + w * 0.17, "Claude", "Opus 5.5", gf.OXFORD),
        (x + w * 0.51, "DeepSeek", "v4.1 Flash", gf.DARK_TEAL),
        (x + w * 0.84, "GLM", "5.3 Flash", gf.SLATE),
    )
    for cx, fam, mod, col in lanes:
        gf._arch_text(ax, cx, y + 83.5, fam, 7.2, col, bold=True)
        gf._arch_text(ax, cx, y + 71.0, mod, 6.7, gf.INK, bold=True)

    gap = 10.0
    bw = (w - 2 * gap) / 3.0
    positions = [x + i * (bw + gap) for i in range(3)]
    states = (
        ("Propose", "JSON", gf.BLUE_TINT, gf.OXFORD),
        ("HFSS", "Eval", gf.TEAL_TINT, gf.TEAL),
        ("Revise", "/ HOLD", gf.AMBER_TINT, gf.TERRACOTTA),
    )
    for i, (first, second, fc, color) in enumerate(states):
        xx = positions[i]
        gf._arch_box(ax, xx, y + 18.0, bw, 26.0, fc, "none", 0, 3.0, z=5)
        gf._arch_line(ax, [(xx + 3.0, y + 43.0), (xx + bw - 3.0, y + 43.0)], color, 1.25, z=7)
        gf._arch_text(ax, xx + bw / 2, y + 34.5, first, 7.1, color, bold=True)
        gf._arch_text(ax, xx + bw / 2, y + 24.5, second, 7.0, color, bold=True)
        if i < 2:
            gf._arch_arrow(ax, (xx + bw + 1.0, y + 31.0), (positions[i + 1] - 1.0, y + 31.0), gf.OXFORD, 0.85, scale=6.0)

    mid = x + w / 2
    gf._arch_arrow(ax, (mid, y + 56.0), (mid, y + 45.0), gf.OXFORD, 0.85, scale=6.0)
    first_c, last_c = positions[0] + bw / 2, positions[2] + bw / 2
    gf._arch_line(ax, [(last_c, y + 17.0), (last_c, y + 7.0), (first_c, y + 7.0), (first_c, y + 12.0)], gf.OXFORD, 0.85, z=7)
    gf._arch_arrow(ax, (first_c, y + 11.0), (first_c, y + 17.0), gf.OXFORD, 0.85, scale=6.0)
    gf._arch_box(ax, mid - 19.5, y + 2.0, 39.0, 10.0, gf.WHITE, "none", 0, 1.0, z=9)
    gf._arch_text(ax, mid, y + 7.0, "iterate", 6.8, gf.OXFORD, bold=True)


def _arch_prescreen_v082(ax, x, y, w):
    """Clean 1D circuit + coordinate optimization icon without duplicate bottom pill text."""
    left, right = x + 9.0, x + w - 9.0
    cy = y + 41.0
    cx = x + w / 2
    node = cx + 13.0

    gf._arch_line(ax, [(left, cy), (cx - 24, cy)], gf.INK, 1.0)
    gf._arch_box(ax, cx - 24, cy - 5.5, 29.0, 11.0, gf.BLUE_TINT, gf.OXFORD, 0.8, 1.3, z=6)
    gf._arch_text(ax, cx - 9.5, cy, r"TL $Z_0,\theta$", 6.2, gf.OXFORD, bold=True)
    gf._arch_line(ax, [(cx + 5, cy), (right, cy)], gf.INK, 1.0)

    for xx in (left, right):
        gf._arch_dot(ax, xx, cy, 2.0, gf.WHITE, gf.INK, 0.9)
    gf._arch_dot(ax, node, cy, 1.65, gf.INK)

    gf._arch_line(ax, [(node, cy), (node, cy - 4.5)], gf.INK, 0.9)
    gf._arch_line(
        ax,
        [(node, cy - 4.5), (node - 2.6, cy - 6.5), (node + 2.6, cy - 9.2),
         (node - 2.6, cy - 11.9), (node + 2.6, cy - 14.6), (node, cy - 16.5), (node, cy - 19.5)],
        gf.INK, 0.9,
    )
    for j, half in enumerate((4.5, 2.9, 1.4)):
        yy = cy - 19.5 - j * 1.9
        gf._arch_line(ax, [(node - half, yy), (node + half, yy)], gf.INK, 0.8)

    gf._arch_text(ax, node + 6.0, cy - 10.0, r"$R$", 6.6, gf.INK, ha="left")
    gf._arch_text(ax, cx - 13.0, y + 23.0, "circuit opt.", 6.1, gf.SLATE)
    gf._arch_box(ax, x + 7.0, y + 0.7, w - 14.0, 10.5, "#FCE4D6", "none", 0, 2.2, z=7)
    gf._arch_text(ax, cx, y + 5.95, "1D + CoordOpt", 6.2, gf.TERRACOTTA, bold=True)


def _arch_diagnose_icon(ax, x, y, w):
    left, right = x + 9.0, x + w - 9.0
    bottom, top = y + 15.0, y + 50.0
    gf._arch_box(ax, left, bottom, right - left, top - bottom, "#F8FAFC", "#D1DBE5", 0.6, 1.2, z=4)
    xs = np.linspace(left + 3.0, right - 3.0, 40)
    ys = top - 7.0 - 16.0 * np.exp(-((xs - (left + right) / 2) / 9.0) ** 2)
    gf._arch_line(ax, list(zip(xs, ys)), gf.TEAL, 1.15, z=7)
    gf._arch_dot(ax, (left + right) / 2, top - 23.0, 1.6, gf.CRIMSON, gf.WHITE, 0.5, z=8)
    gf._arch_box(ax, x + 7.0, y + 0.7, w - 14.0, 10.5, "#E0F2FE", "none", 0, 2.2, z=7)
    gf._arch_text(ax, x + w / 2, y + 5.95, ".sNp · Alerts", 6.2, gf.OXFORD, bold=True)


def _arch_advisory_v082(ax, x, y, w, h):
    top = y + h
    gf._arch_box(ax, x, y, w, h, "#FFFAF5", gf.TERRACOTTA, 1.0, 4.5, z=2, ls=gf.DASH)
    gf._arch_text(ax, x + 9.0, top - 10.5, "Optional design assistance", 9.1, gf.TERRACOTTA, bold=True, ha="left")
    gf._arch_text(ax, x + w - 37.0, top - 10.5, "rf_design_assist v0.8.2", 7.5, gf.COPPER_EDGE, bold=True, ha="right")
    gf._arch_rule(ax, x + w - 17.0, top - 10.5, "G2", gf.TERRACOTTA)

    pad, gap = 6.0, 4.0
    sw = (w - 2 * pad - 3 * gap) / 4.0
    sy = y + 23.5
    sh = h - 44.5

    sections = (
        ("microstrip", gf._arch_microstrip),
        ("preflight", gf._arch_snapgrid),
        ("prescreen", _arch_prescreen_v082),
        ("diagnose", _arch_diagnose_icon),
    )
    for i, (title, draw) in enumerate(sections):
        sx = x + pad + i * (sw + gap)
        gf._arch_box(ax, sx, sy, sw, sh, gf.WHITE, "#E8CDBB", 0.65, 3.0, z=3)
        gf._arch_box(ax, sx + 0.7, sy + sh - 15.0, sw - 1.4, 14.3, gf.AMBER_TINT, "none", 0, 2.3, z=4)
        gf._arch_text(ax, sx + sw / 2, sy + sh - 7.5, title, 7.6, gf.COPPER_EDGE, bold=True)
        gf._arch_line(ax, [(sx + 4, sy + sh - 15.0), (sx + sw - 4, sy + sh - 15.0)], "#F0D7C5", 0.55, z=5)
        draw(ax, sx, sy + 3.0, sw)

    gf._arch_box(ax, x + 6.0, y + 4.0, w - 12.0, 15.0, "#FCE8DA", "none", 0, 2.5, z=5)
    gf._arch_poly(ax, [(x + 11.0, y + 7.0), (x + 16.0, y + 16.0), (x + 21.0, y + 7.0)], gf.TERRACOTTA, "none", z=7)
    gf._arch_text(ax, x + 16.0, y + 10.5, "!", 6.5, gf.WHITE, bold=True)
    gf._arch_text(
        ax, x + w / 2 + 7.0, y + 11.5,
        "Advisory only: circuit/extrapolated predictions are unverified by HFSS and barred from HFSS result tables.",
        6.55, gf.TERRACOTTA, bold=True,
    )


def _arch_ledger_v082(ax):
    gf._arch_text(ax, 436.0, 99.0, "Tier-2 audit ledgers (36 trajectories)", 7.0, gf.DARK_TEAL, bold=True, ha="left")
    gf._arch_ledger_strip(
        ax, 436.0, 82.0, 202.0, 36,
        (("Pass", 11, gf.TEAL), ("Fail", 25, "#B94C46")),
        legend_offsets=(7.0, 92.0),
    )
    gf._arch_line(ax, [(436.0, 65.0), (638.0, 65.0)], "#D3E5E2", 0.65)
    gf._arch_ledger_strip(
        ax, 436.0, 50.0, 202.0, 112,
        (("A", 31, gf.SLATE), ("A+", 19, "#79629B"), ("C081", 33, gf.OXFORD), ("C082", 29, gf.TEAL)),
        legend_offsets=(1.0, 46.0, 94.0, 150.0),
    )
    gf._arch_text(ax, 537.0, 30.5, "112 real HFSS solves · 0 cache hits", 6.5, gf.SLATE)


def make_fig_architecture_v082(facts: dict) -> None:
    gf._arch_agent = _arch_agent_v082
    gf._arch_advisory = _arch_advisory_v082
    gf._arch_ledger = _arch_ledger_v082
    raw = json.loads(gf.H06_LAYOUT_PATH.read_text(encoding="utf-8-sig"))
    layout = raw.get("layout", raw)
    ts4 = gf.load_snp(gf.H06_FILES[4], 4)
    gf.make_fig_architecture(ts4, layout)


# ----------------------------------------------------------------------------
# 2. fig_tier1_adoption (N=162 Cross-Family Zero-Coercion Ablation)
# ----------------------------------------------------------------------------

def make_fig_tier1_adoption(facts: dict) -> None:
    t1 = facts["tier1_v081"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.0), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.subplots_adjust(wspace=0.26, top=0.83, bottom=0.16, left=0.055, right=0.985)

    gf.style_ax(ax1, grid="y")
    gf.panel_title(ax1, "a", "Autonomous Tool Adoption (Zero-Coercion, N=162)")
    cats = ["Claude Opus 5.5\n(n=18/arm)", "DeepSeek v4.1\n(n=18/arm)", "GLM-5.3\n(n=18/arm)", "Overall Pooled\n(n=54/arm)"]
    x = np.arange(len(cats))
    w = 0.34

    def _wci(k: int, n: int) -> tuple[float, float, float]:
        z = 1.95996
        p = k / n
        den = 1.0 + z * z / n
        ctr = (p + z * z / (2 * n)) / den
        half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / den
        return p * 100.0, max(0.0, (p - max(0.0, ctr - half)) * 100.0), max(0.0, (min(1.0, ctr + half) - p) * 100.0)

    b_rates, b_lo, b_hi, c_rates, c_lo, c_hi = [], [], [], [], [], []
    for mk in ("opus", "ds", "glm"):
        nb, nc = t1["by_model_arm"][mk]["B"], t1["by_model_arm"][mk]["C"]
        p, lo, hi = _wci(nb["adopt_k"], nb["n"]); b_rates.append(p); b_lo.append(lo); b_hi.append(hi)
        p, lo, hi = _wci(nc["adopt_k"], nc["n"]); c_rates.append(p); c_lo.append(lo); c_hi.append(hi)
    for arm_k, rl, ll, hl in (("B", b_rates, b_lo, b_hi), ("C", c_rates, c_lo, c_hi)):
        a = t1["by_arm"][arm_k]
        p, lo, hi = _wci(a["adoption_k"], a["n"]); rl.append(p); ll.append(lo); hl.append(hi)

    bars_b = ax1.bar(x - w / 2, b_rates, width=w, color=gf.LIGHT_SLATE, edgecolor=gf.SLATE, linewidth=0.7, label="Arm B (Legacy 9 Tools)", zorder=3)
    bars_c = ax1.bar(x + w / 2, c_rates, width=w, color=gf.TEAL, edgecolor=gf.DARK_TEAL, linewidth=0.7, label="Arm C (rf_design_assist v0.8.1)", zorder=3)
    ax1.errorbar(x - w / 2, b_rates, yerr=[b_lo, b_hi], fmt="none", ecolor=gf.INK, elinewidth=0.9, capsize=2.8, zorder=4)
    ax1.errorbar(x + w / 2, c_rates, yerr=[c_lo, c_hi], fmt="none", ecolor=gf.INK, elinewidth=0.9, capsize=2.8, zorder=4)

    for idx, (rb, rc) in enumerate(zip(bars_b, bars_c)):
        ax1.text(rb.get_x() + rb.get_width() / 2, b_rates[idx] + b_hi[idx] + 2.2, f"{b_rates[idx]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=gf.INK, fontweight="bold")
        ax1.text(rc.get_x() + rc.get_width() / 2, c_rates[idx] + c_hi[idx] + 2.2, f"{c_rates[idx]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=gf.DARK_TEAL, fontweight="bold")

    ax1.axvline(2.5, color=gf.BORDER, linestyle="--", linewidth=0.8, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0, color=gf.INK)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Voluntary Tool Adoption (%)", color=gf.INK)
    ax1.legend(loc="upper left", ncol=1, fontsize=7.8)
    gf.pill(ax1, 2.86, 114.0, "+31.5 pp (CMH p=0.00024, OR=8.29)", fc=gf.TEAL_TINT, ec=gf.TEAL, color=gf.DARK_TEAL, size=7.1)

    gf.style_ax(ax2, grid="x")
    gf.panel_title(ax2, "b", "Tool-Action Mix & 1-Shot Strict Geometry Rate")
    y_rows = np.array([2.0, 1.0, 0.0])
    strict_vals = [t1["by_arm"][k]["strict_geom_rate"] * 100.0 for k in ("A", "B", "C")]
    strict_lbls = [
        f"Arm A (None) · 32/54 ({strict_vals[0]:.1f}%)",
        f"Arm B (Legacy) · 27/54 ({strict_vals[1]:.1f}%)",
        f"Arm C (v0.8.1) · 29/54 ({strict_vals[2]:.1f}%)",
    ]
    colors_s = [gf.OXFORD, gf.LIGHT_SLATE, gf.TEAL]
    gf.zebra(ax2, y_rows, half_height=0.38)
    for yi, val, lbl, col in zip(y_rows, strict_vals, strict_lbls, colors_s):
        gf.rounded_barh(ax2, yi + 0.16, val, color=col, linewidth=6.2)
        ax2.text(2.0, yi - 0.22, lbl, ha="left", va="center", fontsize=7.6, color=gf.INK, fontweight="bold")

    ax2.set_yticks([])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-1.35, 2.55)
    ax2.set_xlabel("Strict Grid + Builder Valid Geometry (%)", color=gf.INK)

    ax2.axhline(-0.42, color=gf.BORDER, linewidth=0.75)
    ax2.text(0.0, -0.58, "Total Autonomous Calls (n=54/arm):", fontsize=7.7, fontweight="bold", color=gf.INK)
    scale = 4.9
    bx = 0.0
    for cnt, col in ((71, gf.SLATE), (25, gf.LIGHT_SLATE), (1, gf.BORDER)):
        bw = cnt / scale
        ax2.barh(-0.83, bw, left=bx, height=0.16, color=col, edgecolor=gf.WHITE, linewidth=0.6)
        bx += bw
    ax2.text(bx + 1.5, -0.83, "Arm B: 97 (71 size, 25 val, 1 phys)", va="center", fontsize=7.1, color=gf.SLATE)

    cx = 0.0
    for cnt, col in ((87, gf.OXFORD), (135, gf.TEAL), (23, gf.TERRACOTTA)):
        cw = cnt / scale
        ax2.barh(-1.08, cw, left=cx, height=0.16, color=col, edgecolor=gf.WHITE, linewidth=0.6)
        cx += cw
    ax2.text(cx + 1.5, -1.08, "Arm C: 245 (87 μstrip, 135 prescr., 23 preflt)", va="center", fontsize=7.1, color=gf.DARK_TEAL, fontweight="bold")

    gf.export_figure(fig, "fig_tier1_adoption")


# ----------------------------------------------------------------------------
# 3. fig_tier2_evolution (36-Trajectory 4-Arm Real-HFSS Benchmark)
# ----------------------------------------------------------------------------

def make_fig_tier2_evolution(facts: dict) -> None:
    t2 = facts["tier2_combined"]
    lookup = {(t["task"], t["model_key"], t["arm_label"]): t for t in t2["trajectories"]}
    arms = ["A", "A+", "C_v081", "C_v082"]
    arm_headers = ["Arm A\n(None, n=10)", "Arm A+\n(Host Diag, n=6)", "Arm C v0.8.1\n(Baseline, n=10)", "Arm C v0.8.2\n(Upgraded, n=10)"]
    rows = [(tk, mk) for tk in ("T1", "T2", "T3", "T4", "T5") for mk in ("opus", "ds")]
    row_labels = [f"{tk} · {'Opus 5.5' if mk == 'opus' else 'DS v4.1'}" for tk, mk in rows]

    fig = plt.figure(figsize=(12.4, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.44, 1.0], height_ratios=[1.0, 1.0], wspace=0.25, hspace=0.44, top=0.82, bottom=0.09, left=0.09, right=0.98)
    ax_mat = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_ops = fig.add_subplot(gs[1, 1])

    # Raise title safely above top x-axis column headers!
    gf.panel_title(ax_mat, "a", "Tier-2 Closed-Loop HFSS Pass@4 & Margin Matrix (36 Trajectories)", y=1.14)
    ax_mat.set_xlim(-0.5, 3.5)
    ax_mat.set_ylim(-0.5, 9.5)
    ax_mat.invert_yaxis()
    for side in ("top", "right", "left", "bottom"):
        ax_mat.spines[side].set_visible(False)

    for r_i, (tk, mk) in enumerate(rows):
        for c_i, arm in enumerate(arms):
            t = lookup.get((tk, mk, arm))
            if t is None:
                rect = mpatches.FancyBboxPatch((c_i - 0.45, r_i - 0.40), 0.90, 0.80, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#F1F5F9", edgecolor="#E2E8F0", linewidth=0.7)
                ax_mat.add_patch(rect)
                ax_mat.text(c_i, r_i, "— (not run)", ha="center", va="center", fontsize=7.1, color=gf.SLATE)
                continue
            passed = bool(t["pass_all"])
            margin = t["best_norm_margin"]
            win_r = next((rd["round"] for rd in t["round_details"] if rd["pass_all"]), None)
            if passed:
                fc, ec, tc = "#D1FAE5", gf.TEAL, gf.DARK_TEAL
                badge = f"PASS r{win_r}" + (" (1-shot)" if t.get("r1_pass") else "")
                txt = f"+{margin:.3f} | {badge}"
            else:
                if margin is None:
                    fc, ec, tc = "#F1F5F9", gf.CRIMSON, gf.CRIMSON
                    txt = f"No Solve | {t['preflight_blocked_rounds']} blk"
                elif margin >= -1.0:
                    fc, ec, tc = "#FFF7ED", "#FDBA74", gf.OCHRE
                    txt = f"{margin:.3f} | {t['solves_used']}s, {t['preflight_blocked_rounds']}b"
                else:
                    fc, ec, tc = "#FEF2F2", "#FCA5A5", gf.CRIMSON
                    txt = f"{margin:.2f} | {t['solves_used']}s, {t['preflight_blocked_rounds']}b"
            rect = mpatches.FancyBboxPatch(
                (c_i - 0.45, r_i - 0.40), 0.90, 0.80,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor=ec, linewidth=1.2 if passed else 0.75,
            )
            ax_mat.add_patch(rect)
            ax_mat.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.05, fontweight="bold" if passed else "normal", color=tc)

    ax_mat.set_xticks(range(4))
    ax_mat.set_xticklabels(arm_headers, fontsize=7.8, color=gf.INK, fontweight="bold")
    ax_mat.xaxis.tick_top()
    ax_mat.set_yticks(range(10))
    ax_mat.set_yticklabels(row_labels, fontsize=7.9, color=gf.INK, fontweight="bold")
    ax_mat.tick_params(length=0, pad=6)

    gf.style_ax(ax_bar, grid="y")
    gf.panel_title(ax_bar, "b", "Pass@4 vs. 1-Shot R1-Pass Rate Across Arms", y=1.08)
    x4 = np.arange(4)
    p4_rates = [t2["by_arm"][a]["pass4_rate"] * 100.0 for a in arms]
    r1_rates = [t2["by_arm"][a]["r1_pass_rate"] * 100.0 for a in arms]
    cols4 = [gf.OXFORD, "#79629B", gf.LIGHT_BLUE, gf.TEAL]
    bars = ax_bar.bar(x4 - 0.16, p4_rates, width=0.30, color=cols4, edgecolor=gf.INK, linewidth=0.6, label="Pass@4 (%)")
    bars_r1 = ax_bar.bar(x4 + 0.16, r1_rates, width=0.30, color=gf.TERRACOTTA, edgecolor=gf.INK, linewidth=0.6, label="1-Shot R1-Pass (%)")
    for idx, b_obj in enumerate(bars):
        k = t2["by_arm"][arms[idx]]["pass4_k"]
        n = t2["by_arm"][arms[idx]]["n"]
        ax_bar.text(b_obj.get_x() + b_obj.get_width() / 2, p4_rates[idx] + 2.0, f"{k}/{n} ({p4_rates[idx]:.0f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=gf.INK)
    for idx, b_obj in enumerate(bars_r1):
        if r1_rates[idx] > 0:
            ax_bar.text(b_obj.get_x() + b_obj.get_width() / 2, r1_rates[idx] + 2.0, "1/10", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=gf.TERRACOTTA)
    ax_bar.set_xticks(x4)
    ax_bar.set_xticklabels(["Arm A", "Arm A+", "C (v0.8.1)", "C (v0.8.2)"], fontsize=7.8)
    ax_bar.set_ylim(0, 52)
    ax_bar.set_ylabel("Pass Rate (%)", color=gf.INK)
    ax_bar.legend(loc="upper left", fontsize=7.4)

    gf.style_ax(ax_ops, grid="y")
    gf.panel_title(ax_ops, "c", "Non-RF Operational Ledger (Timeouts, Blocks & Opt.)", y=1.08)
    empty_c = [t2["by_arm"][a]["empty_or_error_rounds"] for a in arms]
    blk_c = [t2["by_arm"][a]["preflight_blocked_rounds"] for a in arms]
    opt_c = [t2["by_arm"][a]["optimize_calls_total"] for a in arms]
    w3 = 0.25
    b1 = ax_ops.bar(x4 - w3, empty_c, width=w3, color=gf.CRIMSON, label="Empty / Timeout Rounds")
    b2 = ax_ops.bar(x4, blk_c, width=w3, color=gf.OCHRE, label="Preflight Blocked Rounds")
    b3 = ax_ops.bar(x4 + w3, opt_c, width=w3, color=gf.TEAL, label="Coordinate Opt. Calls")
    for arr, bar_grp in ((empty_c, b1), (blk_c, b2), (opt_c, b3)):
        for val, rect in zip(arr, bar_grp):
            ax_ops.text(rect.get_x() + rect.get_width() / 2, val + 0.6, str(val), ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=gf.INK)
    ax_ops.set_xticks(x4)
    ax_ops.set_xticklabels(["Arm A", "Arm A+", "C (v0.8.1)", "C (v0.8.2)"], fontsize=7.8)
    ax_ops.set_ylim(0, 42)
    ax_ops.set_ylabel("Count", color=gf.INK)
    ax_ops.legend(loc="upper left", fontsize=7.1)

    gf.export_figure(fig, "fig_tier2_evolution")


# ----------------------------------------------------------------------------
# 4. fig_tier2_showcase (T1_ds_c082 r1 Clean 2-Section Chebyshev Wilkinson)
# ----------------------------------------------------------------------------

def make_fig_tier2_showcase(facts: dict) -> None:
    case = [c for c in facts["tier2_passing_cases"] if c["traj_id"] == "T1_ds_c082"][0]
    ts = gf.load_snp(pathlib.Path(case["touchstone_path"]), 3)
    layout = case["geometry_submitted"]

    f = ts.frequency
    s11, s22, s21, s31, s32 = ts.db(1, 1), ts.db(2, 2), ts.db(2, 1), ts.db(3, 1), ts.db(3, 2)
    pb_mask = ts.band(3.20, 3.80)
    f_pb = f[pb_mask]
    ratio_err = np.abs(s21[pb_mask] - s31[pb_mask])
    ex_loss = -10.0 * np.log10(np.maximum(np.abs(ts.s[pb_mask, 1, 0]) ** 2 + np.abs(ts.s[pb_mask, 2, 0]) ** 2, 1e-18))
    phase_deg = np.angle(ts.s[pb_mask, 2, 0] / ts.s[pb_mask, 1, 0], deg=True)

    fig = plt.figure(figsize=(12.6, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.15], wspace=0.30, top=0.77, bottom=0.15, left=0.055, right=0.985)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    # Panel (a)
    gf.style_ax(ax1)
    gf.panel_title(ax1, "a", "Full-band HFSS response (native.s3p)", y=1.15)
    ax1.axvspan(3.20, 3.80, color=gf.PASS_TINT, alpha=0.9, zorder=0)
    ax1.plot(f, s21, color=gf.OXFORD, lw=gf.LINE_MAIN, label=r"$|S_{21}|$")
    ax1.plot(f, s31, color=gf.TEAL, lw=gf.LINE_MAIN, linestyle=gf.DASH, label=r"$|S_{31}|$")
    ax1.plot(f, s11, color=gf.TERRACOTTA, lw=gf.LINE_SECONDARY, linestyle=gf.DASH_DOT, label=r"$|S_{11}|$")
    ax1.plot(f, s22, color=gf.LIGHT_BLUE, lw=1.2, label=r"$|S_{22}|$")
    ax1.plot(f, s32, color=gf.SLATE, lw=gf.LINE_SECONDARY, linestyle=gf.DASH_FINE, label=r"$|S_{32}|$")
    ax1.plot([3.20, 3.80], [-16.0, -16.0], color=gf.TERRACOTTA, lw=1.0, linestyle="--")
    ax1.plot([3.20, 3.80], [-20.0, -20.0], color=gf.CRIMSON, lw=1.0, linestyle="--")
    ax1.set_xlim(2.0, 5.5)
    ax1.set_ylim(-55, 2)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.015), columnspacing=0.65, handlelength=1.25, fontsize=7.4)
    ax1.text(3.50, -52.5, "3.2–3.8 GHz Passband", ha="center", va="bottom", fontsize=7.1, color=gf.DARK_TEAL, fontweight="bold")
    ax1.text(3.88, -14.2, r"RL $\leq -16$", va="bottom", fontsize=7.0, color=gf.TERRACOTTA, fontweight="bold")
    ax1.text(3.88, -28.0, r"$|S_{32}| \leq -20$", va="top", fontsize=7.0, color=gf.CRIMSON, fontweight="bold")
    ax1.annotate("", xy=(3.80, -20.0), xytext=(3.88, -27.5), arrowprops=dict(arrowstyle="-", color=gf.CRIMSON, lw=0.6))

    # Panel (b)
    gf.style_ax(ax2)
    gf.panel_title(ax2, "b", "Passband balance, loss & phase", y=1.15)
    ax2.set_facecolor(gf.AMBER_TINT)
    ax2.plot(f_pb, ratio_err, color=gf.OXFORD, lw=gf.LINE_MAIN)
    ax2.plot(f_pb, ex_loss, color=gf.TEAL, lw=gf.LINE_MAIN, linestyle=gf.DASH)
    ax2.axhline(0.30, color=gf.OXFORD, lw=0.95, linestyle="--")
    ax2.axhline(0.50, color=gf.TEAL, lw=0.95, linestyle="--")
    ax2.text(3.78, 0.315, r"|P2:P3| $\leq 0.30$ dB", ha="right", va="bottom", fontsize=7.2, color=gf.OXFORD, fontweight="bold")
    ax2.text(3.78, 0.515, r"Ex. loss $\leq 0.50$ dB", ha="right", va="bottom", fontsize=7.2, color=gf.DARK_TEAL, fontweight="bold")
    ax2.set_xlim(3.20, 3.80)
    ax2.set_ylim(0.0, 0.62)
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Amplitude / Loss (dB)")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["left"].set_visible(False)
    ax2r.spines["right"].set_color(gf.TERRACOTTA)
    ax2r.plot(f_pb, phase_deg, color=gf.TERRACOTTA, lw=gf.LINE_MAIN, linestyle=gf.DASH_DOT)
    ax2r.axhline(3.0, color=gf.TERRACOTTA, lw=0.9, linestyle=":")
    ax2r.axhline(-3.0, color=gf.TERRACOTTA, lw=0.9, linestyle=":")
    ax2r.set_ylim(-3.6, 3.6)
    ax2r.tick_params(axis="y", colors=gf.TERRACOTTA, labelsize=gf.FONT_TICK)
    ax2r.set_ylabel(r"$\arg(S_{31}/S_{21})$ (deg)", color=gf.TERRACOTTA)
    ax2.legend(
        handles=[
            gf.line_key("|P2:P3| (≤0.007 dB)", gf.OXFORD),
            gf.line_key("Ex. loss (≤0.195 dB)", gf.TEAL, ls=gf.DASH),
            gf.line_key("Phase (≤0.02°)", gf.TERRACOTTA, ls=gf.DASH_DOT),
        ],
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.005), fontsize=7.1, columnspacing=0.75,
    )

    # Panel (c)
    gf.panel_title(ax3, "c", "2-section Chebyshev Wilkinson", y=1.15)
    gf.pill(ax3, 0.99, 1.055, "R1 · 5/5 PASS (ΔS=0.0069)", fc=gf.PASS_TINT, ec=gf.TEAL, color=gf.DARK_TEAL, size=7.1, transform=ax3.transAxes, ha="right")
    x0, y0, x1, y1 = [float(v) for v in layout["board_mm"]]
    copper = gf.copper_geometry(layout)
    polys = [orient(copper, sign=1.0)] if copper.geom_type == "Polygon" else [orient(g, sign=1.0) for g in copper.geoms]

    z_gb, z_gt, z_diel, z_cu, z_port = -0.05, 0.0, 2.5, 3.02, 3.38
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    sub_poly = orient(Polygon(corners), sign=1.0)
    top_p = gf._iso_project(corners, z_diel)
    bot_p = gf._iso_project(corners, z_gb)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlim(float(top_p[:, 0].min()) - 6.0, float(top_p[:, 0].max()) + 6.0)
    ax3.set_ylim(float(bot_p[:, 1].min()) - 8.5, float(top_p[:, 1].max()) + 6.5)
    ax3.axis("off")

    gf._iso_face(ax3, gf._iso_project(corners, z_gb), facecolor="#8B5A2B", edgecolor="#6E441E", linewidth=0.55, zorder=1.0)
    gf._iso_walls(ax3, [sub_poly], z_gt, z_diel, light_color="#EDE8DD", dark_color="#D9D2C4", edgecolor="#B7AE9D", linewidth=0.65, zorder=2.0)
    gf._iso_face(ax3, top_p, facecolor=gf.SUBSTRATE, edgecolor="#ACA290", linewidth=0.75, zorder=2.5)
    gf._iso_walls(ax3, polys, z_diel, z_cu, light_color=gf.COPPER, dark_color="#9E5E1E", edgecolor=gf.COPPER_EDGE, linewidth=0.55, zorder=4.0)
    for pg in polys:
        gf._iso_face(ax3, gf._iso_project(np.asarray(pg.exterior.coords), z_cu), facecolor=gf.COPPER, edgecolor=gf.COPPER_EDGE, linewidth=0.65, zorder=5.0)
        for interior in pg.interiors:
            gf._iso_face(ax3, gf._iso_project(np.asarray(interior.coords), z_cu), facecolor=gf.SUBSTRATE, edgecolor=gf.COPPER_EDGE, linewidth=0.6, zorder=5.1)

    for rspec in layout.get("resistors", []):
        rx = float(rspec["x0"])
        ry0, ry1 = float(rspec["y0"]), float(rspec["y1"])
        rbox = box(rx - 0.35, ry0, rx + 0.35, ry1)
        gf._iso_face(ax3, gf._iso_project(np.asarray(rbox.exterior.coords), z_cu + 0.25), facecolor="#1E3A8A", edgecolor=gf.INK, linewidth=0.7, zorder=7.5)

    for prt in layout["ports"]:
        px, py, pw = float(prt["x"]), float(prt["y"]), float(prt["width"])
        pbox = box(px - 0.3, py - pw / 2.0, px + 0.3, py + pw / 2.0)
        gf._iso_face(ax3, gf._iso_project(np.asarray(pbox.exterior.coords), z_port), facecolor=gf.CRIMSON, edgecolor=gf.INK, linewidth=0.6, zorder=8.5)
        proj = gf._iso_project(np.array([[px, py]]), z_port)[0]
        dx_off = -3.8 if px == x0 else 3.8
        ax3.text(proj[0] + dx_off, proj[1] + 0.8, prt["name"], ha="center", va="center", fontsize=8.0, fontweight="bold", color=gf.CRIMSON, zorder=10)

    gf._iso_dimension(ax3, start=(x0, y0), end=(x1, y0), offset=-4.15, label="50 mm", z=z_gb)
    gf._iso_dimension(ax3, start=(x1, y0), end=(x1, y1), offset=-4.15, label="40 mm", z=z_gb)

    r1_pt = gf._iso_project(np.array([[24.1, 20.0]]), z_cu + 0.25)[0]
    r2_pt = gf._iso_project(np.array([[36.2, 20.0]]), z_cu + 0.25)[0]
    ax3.annotate(r"$R_1=100\,\Omega$", xy=r1_pt, xytext=(r1_pt[0] - 9.0, r1_pt[1] + 10.5),
                 arrowprops=dict(arrowstyle="-", color=gf.OXFORD, lw=0.75), fontsize=7.4, fontweight="bold", color=gf.OXFORD, zorder=11)
    ax3.annotate(r"$R_2=340\,\Omega$", xy=r2_pt, xytext=(r2_pt[0] + 2.0, r2_pt[1] + 11.0),
                 arrowprops=dict(arrowstyle="-", color=gf.OXFORD, lw=0.75), fontsize=7.4, fontweight="bold", color=gf.OXFORD, zorder=11)
    ax3.text(0.5, -0.06, "RO4350B · T1_ds_c082 r1 (t1_ds_c082_r1c.aedt / native.s3p)",
             transform=ax3.transAxes, ha="center", va="top", fontsize=7.0, color=gf.SLATE)

    gf.export_figure(fig, "fig_tier2_showcase")


def main() -> None:
    gf.set_style()
    facts = _load_facts()
    make_fig_architecture_v082(facts)
    make_fig_tier1_adoption(facts)
    make_fig_tier2_evolution(facts)
    make_fig_tier2_showcase(facts)
    print("Regenerated clean fig_architecture, fig_tier1_adoption, fig_tier2_evolution, fig_tier2_showcase")


if __name__ == "__main__":
    main()
