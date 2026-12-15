"""Publication-grade v0.9.1 figures for RFDesignBench arXiv preprint.

Generates:
  - fig_architecture (.pdf/.png): v0.9.1 5-action assistant (incl. 2.5D prescreen & Space Mapping calibrate) + 74-traj ledger
  - fig_tier2_evolution (.pdf/.png): 74-trajectory 5-arm comparison & n=24 matched Arm A vs Arm D v0.9.1 paired matrix
  - fig_tier2_showcase (.pdf/.png): T4_ds_d091 Bandpass 90deg Quadrature Coupler HFSS showcase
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
import generate_v082_figures as g82  # noqa: E402

ROOT = gf.ROOT
FACTS_PATH = ROOT / "runs" / "rf_agent" / "bench_v080" / "preprint_facts_v091.json"
OUT_DIR = ROOT / "paper" / "preprint_arxiv" / "figures"


def _load_facts() -> dict:
    return json.loads(FACTS_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# 1. Updated fig_architecture (v0.9.1 5-action assistant + 74-traj ledger)
# ----------------------------------------------------------------------------

def _arch_prescreen_v091(ax, x, y, w):
    left, right = x + 7.5, x + w - 7.5
    cy = y + 40.5
    cx = x + w / 2
    node = cx + 10.5
    gf._arch_line(ax, [(left, cy), (cx - 19, cy)], gf.INK, 0.95)
    gf._arch_box(ax, cx - 19, cy - 5.0, 24.0, 10.0, gf.BLUE_TINT, gf.OXFORD, 0.75, 1.2, z=6)
    gf._arch_text(ax, cx - 7.0, cy, r"2.5D Y", 5.8, gf.OXFORD, bold=True)
    gf._arch_line(ax, [(cx + 5, cy), (right, cy)], gf.INK, 0.95)
    for xx in (left, right):
        gf._arch_dot(ax, xx, cy, 1.8, gf.WHITE, gf.INK, 0.85)
    gf._arch_dot(ax, node, cy, 1.5, gf.INK)
    gf._arch_line(ax, [(node, cy), (node, cy - 12.0)], gf.INK, 0.85)
    gf._arch_box(ax, node - 5.5, cy - 17.5, 11.0, 5.5, gf.AMBER_TINT, gf.TERRACOTTA, 0.7, 0.9, z=6)
    gf._arch_text(ax, node, cy - 14.8, r"$R_{\mathrm{eff}}$", 5.4, gf.TERRACOTTA, bold=True)
    gf._arch_text(ax, cx - 11.0, y + 23.0, "KJ + junc.", 5.6, gf.SLATE)
    gf._arch_box(ax, x + 4.5, y + 0.7, w - 9.0, 10.2, "#FCE4D6", "none", 0, 2.0, z=7)
    gf._arch_text(ax, cx, y + 5.8, "2.5D Layout", 5.8, gf.TERRACOTTA, bold=True)


def _arch_calibrate_v091(ax, x, y, w):
    left, right = x + 7.5, x + w - 7.5
    bottom, top = y + 15.0, y + 49.5
    gf._arch_box(ax, left, bottom, right - left, top - bottom, "#F8FAFC", "#D1DBE5", 0.6, 1.2, z=4)
    xs = np.linspace(left + 2.5, right - 2.5, 30)
    ys_cal = top - 8.0 - 15.0 * np.exp(-((xs - (left + right) / 2) / 7.5) ** 2)
    gf._arch_line(ax, list(zip(xs, ys_cal)), gf.OXFORD, 1.05, z=7)
    for px, py in zip(xs[::5], ys_cal[::5]):
        gf._arch_dot(ax, px, py, 1.25, gf.TERRACOTTA, gf.WHITE, 0.4, z=8)
    gf._arch_box(ax, x + 4.5, y + 0.7, w - 9.0, 10.2, "#DCFCE7", "none", 0, 2.0, z=7)
    gf._arch_text(ax, x + w / 2, y + 5.8, "Space Map", 5.8, gf.DARK_TEAL, bold=True)


def _arch_diagnose_v091(ax, x, y, w):
    left, right = x + 7.5, x + w - 7.5
    bottom, top = y + 15.0, y + 49.5
    gf._arch_box(ax, left, bottom, right - left, top - bottom, "#F8FAFC", "#D1DBE5", 0.6, 1.2, z=4)
    xs = np.linspace(left + 2.5, right - 2.5, 35)
    ys = top - 7.0 - 16.0 * np.exp(-((xs - (left + right) / 2) / 7.5) ** 2)
    gf._arch_line(ax, list(zip(xs, ys)), gf.TEAL, 1.1, z=7)
    gf._arch_dot(ax, (left + right) / 2, top - 23.0, 1.5, gf.CRIMSON, gf.WHITE, 0.45, z=8)
    gf._arch_box(ax, x + 4.5, y + 0.7, w - 9.0, 10.2, "#E0F2FE", "none", 0, 2.0, z=7)
    gf._arch_text(ax, x + w / 2, y + 5.8, ".sNp Alerts", 5.8, gf.OXFORD, bold=True)


def _arch_advisory_v091(ax, x, y, w, h):
    top = y + h
    gf._arch_box(ax, x, y, w, h, "#FFFAF5", gf.TERRACOTTA, 1.0, 4.5, z=2, ls=gf.DASH)
    gf._arch_text(ax, x + 9.0, top - 10.5, "Optional design assistance", 9.0, gf.TERRACOTTA, bold=True, ha="left")
    gf._arch_text(ax, x + w - 37.0, top - 10.5, "rf_design_assist v0.9.1", 7.4, gf.COPPER_EDGE, bold=True, ha="right")
    gf._arch_rule(ax, x + w - 17.0, top - 10.5, "G2", gf.TERRACOTTA)

    pad, gap = 5.5, 3.0
    sw = (w - 2 * pad - 4 * gap) / 5.0
    sy = y + 23.5
    sh = h - 44.5

    sections = (
        ("microstrip", gf._arch_microstrip),
        ("preflight", gf._arch_snapgrid),
        ("prescreen", _arch_prescreen_v091),
        ("diagnose", _arch_diagnose_v091),
        ("calibrate", _arch_calibrate_v091),
    )
    for i, (title, draw) in enumerate(sections):
        sx = x + pad + i * (sw + gap)
        gf._arch_box(ax, sx, sy, sw, sh, gf.WHITE, "#E8CDBB", 0.65, 3.0, z=3)
        gf._arch_box(ax, sx + 0.7, sy + sh - 15.0, sw - 1.4, 14.3, gf.AMBER_TINT, "none", 0, 2.3, z=4)
        gf._arch_text(ax, sx + sw / 2, sy + sh - 7.5, title, 7.1, gf.COPPER_EDGE, bold=True)
        gf._arch_line(ax, [(sx + 3.5, sy + sh - 15.0), (sx + sw - 3.5, sy + sh - 15.0)], "#F0D7C5", 0.55, z=5)
        draw(ax, sx, sy + 3.0, sw)

    gf._arch_box(ax, x + 6.0, y + 4.0, w - 12.0, 15.0, "#FCE8DA", "none", 0, 2.5, z=5)
    gf._arch_poly(ax, [(x + 11.0, y + 7.0), (x + 16.0, y + 16.0), (x + 21.0, y + 7.0)], gf.TERRACOTTA, "none", z=7)
    gf._arch_text(ax, x + 16.0, y + 10.5, "!", 6.5, gf.WHITE, bold=True)
    gf._arch_text(
        ax, x + w / 2 + 7.0, y + 11.5,
        "Advisory only: 1D/2.5D & Space-Mapping predictions are unverified by HFSS and barred from HFSS result tables.",
        6.35, gf.TERRACOTTA, bold=True,
    )


def _arch_ledger_v091(ax):
    gf._arch_text(ax, 436.0, 99.0, "Tier-2 audit ledgers (74 trajs, n=24 A vs D)", 6.8, gf.DARK_TEAL, bold=True, ha="left")
    gf._arch_ledger_strip(
        ax, 436.0, 82.0, 202.0, 74,
        (("Pass", 27, gf.TEAL), ("Fail", 47, "#B94C46")),
        legend_offsets=(7.0, 92.0),
    )
    gf._arch_line(ax, [(436.0, 65.0), (638.0, 65.0)], "#D3E5E2", 0.65)
    gf._arch_ledger_strip(
        ax, 436.0, 50.0, 202.0, 237,
        (("A", 70, gf.SLATE), ("A+", 19, "#79629B"), ("C81", 33, gf.OXFORD), ("C82", 29, gf.LIGHT_BLUE), ("D91", 86, gf.TEAL)),
        legend_offsets=(0.5, 36.0, 73.0, 114.0, 157.0),
    )
    gf._arch_text(ax, 537.0, 30.5, "237 real HFSS solves · 0 cache hits", 6.5, gf.SLATE)


def make_fig_architecture_v091(facts: dict) -> None:
    gf._arch_agent = g82._arch_agent_v082
    gf._arch_advisory = _arch_advisory_v091
    gf._arch_ledger = _arch_ledger_v091
    raw = json.loads(gf.H06_LAYOUT_PATH.read_text(encoding="utf-8-sig"))
    layout = raw.get("layout", raw)
    ts4 = gf.load_snp(gf.H06_FILES[4], 4)
    gf.make_fig_architecture(ts4, layout)


# ----------------------------------------------------------------------------
# 2. fig_tier2_evolution (74-Trajectory 5-Arm + n=24 Matched Paired Matrix)
# ----------------------------------------------------------------------------

def make_fig_tier2_evolution_v091(facts: dict) -> None:
    t2 = facts["tier2_n24"]
    arms = ["A", "A+", "C_v081", "C_v082", "D_v091"]
    arm_labels = ["Arm A\n(n=24)", "Arm A+\n(n=6)", "C v0.8.1\n(n=10)", "C v0.8.2\n(n=10)", "D v0.9.1\n(n=24)"]
    pairs = t2["paired_comparisons"]["D_v091_vs_A_n24"]["pairs"]

    fig = plt.figure(figsize=(12.8, 5.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.58, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.45, top=0.83, bottom=0.09, left=0.075, right=0.985)
    ax_mat = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_ops = fig.add_subplot(gs[1, 1])

    # Panel (a): 12 rows x 4 columns (left half: pairs 0..11 A/D; right half: pairs 12..23 A/D)
    gf.panel_title(ax_mat, "a", "Matched n=24 Paired Matrix: Arm A (None) vs. Arm D (v0.9.1)", y=1.105)
    ax_mat.set_xlim(-0.55, 4.15)
    ax_mat.set_ylim(-0.55, 11.55)
    ax_mat.invert_yaxis()
    for side in ("top", "right", "left", "bottom"):
        ax_mat.spines[side].set_visible(False)

    col_xs = [0.0, 0.92, 2.55, 3.47]
    headers = ["Arm A\n(Pairs 1–12)", "D v0.9.1\n(Pairs 1–12)", "Arm A\n(Pairs 13–24)", "D v0.9.1\n(Pairs 13–24)"]
    for cx, hd in zip(col_xs, headers):
        ax_mat.text(cx, -0.78, hd, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=gf.INK)

    def _draw_pair_cell(cx: float, ry: float, passed: bool, margin, solves: int, blocks: int) -> None:
        if passed:
            fc, ec, tc = "#D1FAE5", gf.TEAL, gf.DARK_TEAL
            txt = f"+{margin:.3f} | PASS"
        elif margin is None:
            fc, ec, tc = "#F1F5F9", gf.CRIMSON, gf.CRIMSON
            txt = "NoSolve / HOLD"
        elif margin >= -1.0:
            fc, ec, tc = "#FFF7ED", "#FDBA74", gf.OCHRE
            txt = f"{margin:.2f} | {solves}s,{blocks}b"
        else:
            fc, ec, tc = "#FEF2F2", "#FCA5A5", gf.CRIMSON
            txt = f"{margin:.2f} | {solves}s,{blocks}b"
        rect = mpatches.FancyBboxPatch(
            (cx - 0.42, ry - 0.39), 0.84, 0.78,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=fc, edgecolor=ec, linewidth=1.2 if passed else 0.7,
        )
        ax_mat.add_patch(rect)
        ax_mat.text(cx, ry, txt, ha="center", va="center", fontsize=6.6, fontweight="bold" if passed else "normal", color=tc)

    for i in range(12):
        # Left pair
        rL = pairs[i]
        ax_mat.text(-0.50, i, rL["pair"], ha="right", va="center", fontsize=7.0, fontweight="bold", color=gf.INK)
        _draw_pair_cell(col_xs[0], i, rL["A_pass4"], rL["A_margin"], rL["A_solves"], rL["A_blocks"])
        _draw_pair_cell(col_xs[1], i, rL["D_v091_pass4"], rL["D_v091_margin"], rL["D_v091_solves"], rL["D_v091_blocks"])
        # Right pair
        rR = pairs[i + 12]
        ax_mat.text(2.05, i, rR["pair"], ha="right", va="center", fontsize=7.0, fontweight="bold", color=gf.INK)
        _draw_pair_cell(col_xs[2], i, rR["A_pass4"], rR["A_margin"], rR["A_solves"], rR["A_blocks"])
        _draw_pair_cell(col_xs[3], i, rR["D_v091_pass4"], rR["D_v091_margin"], rR["D_v091_solves"], rR["D_v091_blocks"])

    ax_mat.set_xticks([])
    ax_mat.set_yticks([])

    # Panel (b): Pooled 5-Arm Pass@4 (with 95% Wilson CI) across 74 trajectories
    gf.style_ax(ax_bar, grid="y")
    gf.panel_title(ax_bar, "b", "Pooled Pass@4 Across All 5 Arms (74 Trajs, 95% CI)", y=1.08)
    x5 = np.arange(5)
    rates = [t2["by_arm"][a]["pass4_rate"] * 100.0 for a in arms]
    lo_e = [max(0.0, rates[i] - t2["by_arm"][arms[i]]["pass4_wilson_95"][0] * 100.0) for i in range(5)]
    hi_e = [max(0.0, t2["by_arm"][arms[i]]["pass4_wilson_95"][1] * 100.0 - rates[i]) for i in range(5)]
    cols5 = [gf.OXFORD, "#79629B", gf.LIGHT_BLUE, "#64748B", gf.TEAL]
    bars = ax_bar.bar(x5, rates, width=0.52, color=cols5, edgecolor=gf.INK, linewidth=0.65, zorder=3)
    ax_bar.errorbar(x5, rates, yerr=[lo_e, hi_e], fmt="none", ecolor=gf.INK, elinewidth=0.95, capsize=3.0, zorder=4)
    for idx, b_obj in enumerate(bars):
        a = t2["by_arm"][arms[idx]]
        ax_bar.text(
            b_obj.get_x() + b_obj.get_width() / 2,
            rates[idx] + hi_e[idx] + 2.2,
            f"{a['pass4_k']}/{a['n']}\n({rates[idx]:.1f}%)",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            color=gf.DARK_TEAL if arms[idx] == "D_v091" else gf.INK,
        )
    ax_bar.set_xticks(x5)
    ax_bar.set_xticklabels(arm_labels, fontsize=7.4)
    ax_bar.set_ylim(0, 100)
    ax_bar.set_ylabel("Pass@4 (%)", color=gf.INK)
    gf.pill(ax_bar, 2.0, 91.5, "Discordant D:A = 6:1 (p=0.125) · DS 4:0", fc=gf.TEAL_TINT, ec=gf.TEAL, color=gf.DARK_TEAL, size=6.8)

    # Panel (c): Blocks, Timeouts, and Median Margin across 5 arms
    gf.style_ax(ax_ops, grid="y")
    gf.panel_title(ax_ops, "c", "Operational Blocks, Timeouts & Median Margin", y=1.08)
    blk_c = [t2["by_arm"][a]["preflight_blocked_rounds"] for a in arms]
    emp_c = [t2["by_arm"][a]["empty_or_error_rounds"] for a in arms]
    med_m = [t2["by_arm"][a]["best_norm_margin_median"] for a in arms]
    w2 = 0.34
    b1 = ax_ops.bar(x5 - w2 / 2, blk_c, width=w2, color=gf.OCHRE, edgecolor=gf.INK, linewidth=0.55, label="Preflight Blocked")
    b2 = ax_ops.bar(x5 + w2 / 2, emp_c, width=w2, color=gf.CRIMSON, edgecolor=gf.INK, linewidth=0.55, label="Empty / Timeout")
    for arr, grp in ((blk_c, b1), (emp_c, b2)):
        for val, rect in zip(arr, grp):
            ax_ops.text(rect.get_x() + rect.get_width() / 2, val + 0.35, str(val), ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=gf.INK)
    ax_ops.set_xticks(x5)
    ax_ops.set_xticklabels(arm_labels, fontsize=7.4)
    ax_ops.set_ylim(0, 21.5)
    ax_ops.set_ylabel("Round Count", color=gf.INK)

    ax_ops_r = ax_ops.twinx()
    ax_ops_r.spines["top"].set_visible(False)
    ax_ops_r.spines["left"].set_visible(False)
    ax_ops_r.spines["right"].set_color(gf.DARK_TEAL)
    l_med, = ax_ops_r.plot(x5, med_m, color=gf.DARK_TEAL, marker="o", lw=1.6, markersize=5.0, label="Median Margin")
    ax_ops_r.axhline(0.0, color=gf.DARK_TEAL, lw=0.7, linestyle=":")
    ax_ops_r.set_ylim(-1.6, 0.85)
    ax_ops_r.tick_params(axis="y", colors=gf.DARK_TEAL, labelsize=gf.FONT_TICK)
    ax_ops_r.set_ylabel(r"Median $\tilde{m}_g$", color=gf.DARK_TEAL)
    ax_ops.legend(handles=[b1[0], b2[0], l_med], labels=["Preflight Blocked", "Empty / Timeout", "Median Margin"], loc="upper center", ncol=3, fontsize=6.4, columnspacing=0.8)

    gf.export_figure(fig, "fig_tier2_evolution")


# ----------------------------------------------------------------------------
# 3. fig_tier2_showcase (T4_ds_d091 Bandpass 90deg Quadrature Coupler Showcase)
# ----------------------------------------------------------------------------

def make_fig_tier2_showcase_v091(facts: dict) -> None:
    case = [c for c in facts["tier2_passing_cases"] if c["traj_id"] == "T4_ds_d091"][0]
    ts = gf.load_snp(pathlib.Path(case["touchstone_path"]), 4)
    layout = case["geometry_submitted"]

    f = ts.frequency
    s11, s21, s31, s41 = ts.db(1, 1), ts.db(2, 1), ts.db(3, 1), ts.db(4, 1)
    pb_mask = ts.band(3.40, 3.60)
    f_pb = f[pb_mask]
    ratio_err = np.abs(s21[pb_mask] - s31[pb_mask])
    ex_loss = -10.0 * np.log10(np.maximum(np.abs(ts.s[pb_mask, 1, 0]) ** 2 + np.abs(ts.s[pb_mask, 2, 0]) ** 2, 1e-18))
    phase_deg = np.angle(ts.s[pb_mask, 2, 0] / ts.s[pb_mask, 1, 0], deg=True)

    fig = plt.figure(figsize=(12.6, 4.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.15], wspace=0.30, top=0.77, bottom=0.15, left=0.055, right=0.985)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    # Panel (a): Full-band 2.0-7.0 GHz HFSS response (passband + stopband)
    gf.style_ax(ax1)
    gf.panel_title(ax1, "a", "Full-band HFSS response (native.s4p)", y=1.15)
    ax1.axvspan(3.40, 3.60, color=gf.PASS_TINT, alpha=0.9, zorder=0)
    ax1.axvspan(4.80, 5.20, color="#FEE2E2", alpha=0.7, zorder=0)
    ax1.plot(f, s21, color=gf.OXFORD, lw=gf.LINE_MAIN, label=r"$|S_{21}|$")
    ax1.plot(f, s31, color=gf.TEAL, lw=gf.LINE_MAIN, linestyle=gf.DASH, label=r"$|S_{31}|$")
    ax1.plot(f, s11, color=gf.TERRACOTTA, lw=gf.LINE_SECONDARY, linestyle=gf.DASH_DOT, label=r"$|S_{11}|$")
    ax1.plot(f, s41, color=gf.SLATE, lw=gf.LINE_SECONDARY, linestyle=gf.DASH_FINE, label=r"$|S_{41}|$")
    ax1.plot([3.40, 3.60], [-16.0, -16.0], color=gf.TERRACOTTA, lw=1.0, linestyle="--")
    ax1.plot([3.40, 3.60], [-18.0, -18.0], color=gf.SLATE, lw=1.0, linestyle="--")
    ax1.plot([4.80, 5.20], [-20.0, -20.0], color=gf.CRIMSON, lw=1.2, linestyle="--")
    ax1.set_xlim(2.0, 7.0)
    ax1.set_ylim(-55, 2)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Magnitude (dB)")
    ax1.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.015), columnspacing=0.8, handlelength=1.4, fontsize=7.5)
    ax1.text(3.50, -52.0, "Pass\n3.4–3.6", ha="center", va="bottom", fontsize=6.9, color=gf.DARK_TEAL, fontweight="bold")
    ax1.text(5.00, -52.0, "Stop\n4.8–5.2", ha="center", va="bottom", fontsize=6.9, color=gf.CRIMSON, fontweight="bold")
    ax1.annotate(r"Stop $|S_{21}|,|S_{31}|\leq -20$", xy=(5.18, -20.0), xytext=(5.55, -29.0),
                 arrowprops=dict(arrowstyle="->", color=gf.CRIMSON, lw=0.7), fontsize=6.7, color=gf.CRIMSON, fontweight="bold")

    # Panel (b): Passband balance, loss & quadrature phase
    gf.style_ax(ax2)
    gf.panel_title(ax2, "b", "Passband balance, loss & quadrature phase", y=1.15)
    ax2.set_facecolor(gf.AMBER_TINT)
    ax2.plot(f_pb, ratio_err, color=gf.OXFORD, lw=gf.LINE_MAIN)
    ax2.plot(f_pb, ex_loss, color=gf.TEAL, lw=gf.LINE_MAIN, linestyle=gf.DASH)
    ax2.axhline(0.50, color=gf.OXFORD, lw=0.95, linestyle="--")
    ax2.axhline(0.80, color=gf.TEAL, lw=0.95, linestyle="--")
    ax2.text(3.595, 0.515, r"|P2:P3| $\leq 0.50$ dB", ha="right", va="bottom", fontsize=7.0, color=gf.OXFORD, fontweight="bold")
    ax2.text(3.595, 0.785, r"Ex. loss $\leq 0.80$ dB", ha="right", va="top", fontsize=7.0, color=gf.DARK_TEAL, fontweight="bold")
    ax2.set_xlim(3.40, 3.60)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Amplitude / Loss (dB)")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["left"].set_visible(False)
    ax2r.spines["right"].set_color(gf.TERRACOTTA)
    ax2r.plot(f_pb, phase_deg, color=gf.TERRACOTTA, lw=gf.LINE_MAIN, linestyle=gf.DASH_DOT)
    ax2r.axhline(95.0, color=gf.TERRACOTTA, lw=0.9, linestyle=":")
    ax2r.axhline(85.0, color=gf.TERRACOTTA, lw=0.9, linestyle=":")
    ax2r.set_ylim(83.5, 96.5)
    ax2r.tick_params(axis="y", colors=gf.TERRACOTTA, labelsize=gf.FONT_TICK)
    ax2r.set_ylabel(r"$\arg(S_{31}/S_{21})$ (deg)", color=gf.TERRACOTTA)
    ax2.legend(
        handles=[
            gf.line_key("|P2:P3| (≤0.38 dB)", gf.OXFORD),
            gf.line_key("Ex. loss (≤0.51 dB)", gf.TEAL, ls=gf.DASH),
            gf.line_key(r"Phase (89.3–89.8°)", gf.TERRACOTTA, ls=gf.DASH_DOT),
        ],
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.005), fontsize=6.9, columnspacing=0.65,
    )

    # Panel (c): 3D isometric layout of T4_ds_d091 (Bandpass quadrature coupler)
    gf.panel_title(ax3, "c", "Bandpass 90° coupler layout (T4_ds_d091)", y=1.15)
    gf.pill(ax3, 0.99, 1.055, "6/6 PASS (17p, ΔS=0.0041)", fc=gf.PASS_TINT, ec=gf.TEAL, color=gf.DARK_TEAL, size=7.0, transform=ax3.transAxes, ha="right")
    x0, y0, x1, y1 = [float(v) for v in layout["board_mm"]]
    copper = gf.copper_geometry(layout)
    polys = [orient(copper, sign=1.0)] if copper.geom_type == "Polygon" else [orient(g, sign=1.0) for g in copper.geoms]

    z_gb, z_gt, z_diel, z_cu, z_port = -0.05, 0.0, 2.5, 3.02, 3.38
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    sub_poly = orient(Polygon(corners), sign=1.0)
    top_p = gf._iso_project(corners, z_diel)
    bot_p = gf._iso_project(corners, z_gb)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlim(float(top_p[:, 0].min()) - 6.5, float(top_p[:, 0].max()) + 6.5)
    ax3.set_ylim(float(bot_p[:, 1].min()) - 9.0, float(top_p[:, 1].max()) + 6.5)
    ax3.axis("off")

    gf._iso_face(ax3, gf._iso_project(corners, z_gb), facecolor="#8B5A2B", edgecolor="#6E441E", linewidth=0.55, zorder=1.0)
    gf._iso_walls(ax3, [sub_poly], z_gt, z_diel, light_color="#EDE8DD", dark_color="#D9D2C4", edgecolor="#B7AE9D", linewidth=0.65, zorder=2.0)
    gf._iso_face(ax3, top_p, facecolor=gf.SUBSTRATE, edgecolor="#ACA290", linewidth=0.75, zorder=2.5)
    gf._iso_walls(ax3, polys, z_diel, z_cu, light_color=gf.COPPER, dark_color="#9E5E1E", edgecolor=gf.COPPER_EDGE, linewidth=0.55, zorder=4.0)
    for pg in polys:
        gf._iso_face(ax3, gf._iso_project(np.asarray(pg.exterior.coords), z_cu), facecolor=gf.COPPER, edgecolor=gf.COPPER_EDGE, linewidth=0.65, zorder=5.0)
        for interior in pg.interiors:
            gf._iso_face(ax3, gf._iso_project(np.asarray(interior.coords), z_cu), facecolor=gf.SUBSTRATE, edgecolor=gf.COPPER_EDGE, linewidth=0.6, zorder=5.1)

    for prt in layout["ports"]:
        px, py, pw = float(prt["x"]), float(prt["y"]), float(prt["width"])
        pbox = box(px - 0.35, py - pw / 2.0, px + 0.35, py + pw / 2.0) if str(prt.get("axis", "X")).upper() == "X" else box(px - pw / 2.0, py - 0.35, px + pw / 2.0, py + 0.35)
        gf._iso_face(ax3, gf._iso_project(np.asarray(pbox.exterior.coords), z_port), facecolor=gf.CRIMSON, edgecolor=gf.INK, linewidth=0.6, zorder=8.5)
        proj = gf._iso_project(np.array([[px, py]]), z_port)[0]
        dx_off = -4.0 if px <= x0 + 0.5 else (4.0 if px >= x1 - 0.5 else 0.0)
        dy_off = 3.5 if py >= y1 - 0.5 else (-3.5 if py <= y0 + 0.5 else 0.8)
        ax3.text(proj[0] + dx_off, proj[1] + dy_off, prt["name"], ha="center", va="center", fontsize=8.0, fontweight="bold", color=gf.CRIMSON, zorder=10)

    gf._iso_dimension(ax3, start=(x0, y0), end=(x1, y0), offset=-4.2, label="60 mm", z=z_gb)
    gf._iso_dimension(ax3, start=(x1, y0), end=(x1, y1), offset=-4.2, label="50 mm", z=z_gb)
    ax3.text(0.5, -0.06, "RO4350B · T4_ds_d091 r3 (t4_ds_d091_r3c.aedt / native.s4p)",
             transform=ax3.transAxes, ha="center", va="top", fontsize=7.0, color=gf.SLATE)

    gf.export_figure(fig, "fig_tier2_showcase")


def main() -> None:
    gf.set_style()
    facts = _load_facts()
    make_fig_architecture_v091(facts)
    make_fig_tier2_evolution_v091(facts)
    make_fig_tier2_showcase_v091(facts)
    print("Regenerated v0.9.1 fig_architecture, fig_tier2_evolution, fig_tier2_showcase")


if __name__ == "__main__":
    main()
