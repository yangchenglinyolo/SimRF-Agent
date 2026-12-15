"""Generate transmission-line model, 2D footprint/layout, and HFSS S-parameter comparison figures."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rf_agent.devices_v3.parametric_hfss import fillet_path, trace_polygon

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_s5p(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(("!", "#"))]
    vals: list[float] = []
    for ln in lines:
        vals.extend(float(x) for x in ln.split())
    arr = np.array(vals, dtype=float).reshape(-1, 51)
    freqs = arr[:, 0]
    S = np.zeros((len(freqs), 5, 5), dtype=complex)
    for k in range(len(freqs)):
        row = arr[k, 1:].reshape(5, 5, 2)
        S[k] = row[:, :, 0] * np.exp(1j * np.deg2rad(row[:, :, 1]))
    return freqs, S


def db(x: np.ndarray | complex) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def ms_props(w_mm: float, h_mm: float = 0.508, er: float = 3.66, f_ghz: float = 5.8) -> tuple[float, float, float]:
    u = w_mm / h_mm
    a = 1.0 + (1.0 / 49.0) * math.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    eeff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
    f1 = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    z0 = (60.0 / math.sqrt(eeff)) * math.log(f1 / u + math.sqrt(1.0 + (2.0 / u) ** 2))
    lam_g = 299.792458 / (f_ghz * math.sqrt(eeff))
    return z0, eeff, lam_g


def _draw_tl_box(ax, x0, y0, w, h, label, sublabel="", fc="#EBF3FA", ec="#1D4E89", lw=1.4, fontsize=8.5):
    rect = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(rect)
    if sublabel:
        ax.text(x0 + w / 2, y0 + h * 0.63, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#102A43", zorder=4)
        ax.text(x0 + w / 2, y0 + h * 0.30, sublabel, ha="center", va="center", fontsize=fontsize - 1.2, color="#334E68", zorder=4)
    else:
        ax.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#102A43", zorder=4)


def _draw_resistor(ax, x_c, y0, y1, label="100 Ω", label_side="right"):
    # Vertical zig-zag resistor symbol between (x_c, y0) and (x_c, y1)
    ym = 0.5 * (y0 + y1)
    rh = min(0.55 * (y1 - y0), 0.75)
    ya, yb = ym - rh / 2, ym + rh / 2
    ax.plot([x_c, x_c], [y0, ya], color="#243B53", lw=1.4, zorder=3)
    ax.plot([x_c, x_c], [yb, y1], color="#243B53", lw=1.4, zorder=3)
    zs = np.linspace(ya, yb, 7)
    xs = [x_c, x_c - 0.14, x_c + 0.14, x_c - 0.14, x_c + 0.14, x_c - 0.14, x_c]
    ax.plot(xs, zs, color="#C0392B", lw=1.7, zorder=4)
    ax.scatter([x_c, x_c], [y0, y1], s=18, color="#1D4E89", zorder=5)
    dx = 0.24 if label_side == "right" else -0.24
    ha = "left" if label_side == "right" else "right"
    ax.text(x_c + dx, ym, label, ha=ha, va="center", fontsize=8.0, fontweight="bold", color="#9B2C2C", zorder=5)


def plot_transmission_line_model(target_dv: dict, target_name: str, out_path: Path) -> None:
    p = target_dv["params"]
    sub = target_dv["substrate"]
    w50, w70 = p["w50_mm"], p["w70_mm"]
    z50, ee50, lg50 = ms_props(w50, sub["height_mm"], sub["permittivity"], 5.8)
    z70, ee70, lg70 = ms_props(w70, sub["height_mm"], sub["permittivity"], 5.8)
    routes = target_dv["routes"]
    l_parent = routes["ParentArmL"]["filleted_length_mm"]
    inter_key = "InterStageL" if "InterStageL" in routes else "FeedToChildL"
    l_inter = routes[inter_key]["filleted_length_mm"]
    child_key = "ChildArmLO" if "ChildArmLO" in routes else "ChildArmLB"
    l_child = routes[child_key]["filleted_length_mm"]
    taper = p.get("taper_mm", 0.0)
    board_x, board_y = target_dv["board_mm"]

    fig = plt.figure(figsize=(14.5, 7.6), dpi=220)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.90])
    ax.set_xlim(-0.5, 16.0)
    ax.set_ylim(-1.6, 8.6)
    ax.axis("off")

    kind_str = "紧凑型" if board_x < 40 else "50×50 mm 子阵适配"
    ax.text(
        7.75,
        8.25,
        f"5.8 GHz {kind_str}一分四树形 Wilkinson 功分器等效传输线模型图 ({target_name})",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#102A43",
    )
    ax.text(
        7.75,
        7.80,
        f"RO4350B (εr={sub['permittivity']}, tanδ={sub['loss_tangent']}, h={sub['height_mm']} mm, Cu={sub['copper_thickness_mm']*1000:.0f} μm)  |  "
        f"板框 {board_x:.1f} × {board_y:.1f} mm  |  中心频率 f0 = 5.80 GHz",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#486581",
    )

    # Coordinate skeleton (X from left to right)
    # P1 -> InputFeed -> Stage1 Split -> Upper/Lower 70.7 arm -> Riso1 -> InterStage 50 -> Stage2 Split (Top/Bot) -> Output 70.7 arms -> RisoL/R -> P2..P5
    y_mid = 4.6
    y_s1 = [6.1, 3.1]
    y_s2 = [7.0, 5.2, 4.0, 2.2]

    # Port P1
    ax.scatter([0.35], [y_mid], s=65, facecolor="#FFFFFF", edgecolor="#0B3C5D", linewidth=2.0, zorder=5)
    ax.text(0.35, y_mid + 0.42, "P1 (输入)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0B3C5D")
    ax.text(0.35, y_mid - 0.38, "50 Ω", ha="center", va="top", fontsize=8.5, color="#334E68")
    ax.plot([0.35, 0.95], [y_mid, y_mid], color="#1D4E89", lw=2.0)

    # Input Feed TL
    _draw_tl_box(ax, 0.95, y_mid - 0.36, 1.85, 0.72, f"$Z_0$ = {z50:.1f} Ω", f"w={w50:.1f} mm  (50 Ω 馈线)")
    ax.plot([2.80, 3.30], [y_mid, y_mid], color="#1D4E89", lw=2.0)
    ax.scatter([3.30], [y_mid], s=32, color="#1D4E89", zorder=5)
    ax.text(3.15, y_mid + 0.36, "一级 T 结", ha="center", va="bottom", fontsize=8.0, color="#486581")

    # Stage 1 branches
    for ys, arm_lbl in zip(y_s1, ["上臂 ParentArmL", "下臂 ParentArmR"]):
        ax.plot([3.30, 3.30, 3.70], [y_mid, ys, ys], color="#1D4E89", lw=1.8)
        _draw_tl_box(
            ax,
            3.70,
            ys - 0.42,
            2.45,
            0.84,
            f"$Z_1$ = {z70:.1f} Ω, $\\theta_1$ ≈ 90°",
            f"w={w70:.1f} mm, L={l_parent:.2f} mm",
            fc="#FFF4E5",
            ec="#B45309",
        )
        ax.plot([6.15, 6.75], [ys, ys], color="#1D4E89", lw=1.8)
    res_fp = target_dv["resistors"][0].get("footprint", "0402 F")
    _draw_resistor(ax, 6.55, y_s1[1], y_s1[0], f"R_iso1 = 100 Ω\n({res_fp})", label_side="right")

    # Inter-stage 50-ohm lines + taper tag
    taper_str = f"含 {taper:.1f} mm 渐变 + " if taper > 0 else ""
    for ys in y_s1:
        ax.plot([6.75, 7.15], [ys, ys], color="#1D4E89", lw=1.8)
        _draw_tl_box(
            ax,
            7.15,
            ys - 0.38,
            2.25,
            0.76,
            f"$Z_0$ = {z50:.1f} Ω",
            f"{taper_str}L={l_inter:.2f} mm",
            fc="#EBF3FA",
            ec="#1D4E89",
        )
        ax.plot([9.40, 9.85], [ys, ys], color="#1D4E89", lw=1.8)
        ax.scatter([9.85], [ys], s=32, color="#1D4E89", zorder=5)

    # Stage 2 branches (Top cell -> P2, P3; Bottom cell -> P4, P5)
    stage2_pairs = [
        (y_s1[0], y_s2[0], y_s2[1], "R_isoL = 100 Ω", "二级左单元"),
        (y_s1[1], y_s2[2], y_s2[3], "R_isoR = 100 Ω", "二级右单元"),
    ]
    for y_parent, yt, yb, r_lbl, cell_lbl in stage2_pairs:
        ax.text(9.62, y_parent + 0.56, cell_lbl, ha="center", va="bottom", fontsize=7.8, color="#486581")
        for yc in (yt, yb):
            ax.plot([9.85, 9.85, 10.25], [y_parent, yc, yc], color="#1D4E89", lw=1.8)
            _draw_tl_box(
                ax,
                10.25,
                yc - 0.36,
                2.30,
                0.72,
                f"$Z_2$ = {z70:.1f} Ω, $\\theta_2$ ≈ 90°",
                f"w={w70:.1f} mm, L={l_child:.2f} mm",
                fc="#FFF4E5",
                ec="#B45309",
                fontsize=8.2,
            )
            ax.plot([12.55, 13.30], [yc, yc], color="#1D4E89", lw=1.8)
        _draw_resistor(ax, 13.05, yb, yt, r_lbl, label_side="right")

    # Output 50-ohm lines & P2..P5
    port_labels = ["P2 (左外)", "P3 (左内)", "P4 (右内)", "P5 (右外)"]
    for yc, plbl in zip(y_s2, port_labels):
        _draw_tl_box(ax, 13.30, yc - 0.30, 1.45, 0.60, f"50 Ω ({w50:.1f} mm)", "", fc="#EBF3FA", ec="#1D4E89", fontsize=8.0)
        ax.plot([14.75, 15.25], [yc, yc], color="#1D4E89", lw=1.8)
        ax.scatter([15.25], [yc], s=60, facecolor="#FFFFFF", edgecolor="#0B3C5D", linewidth=2.0, zorder=5)
        ax.text(15.42, yc, f"{plbl}\n50 Ω", ha="left", va="center", fontsize=8.5, fontweight="bold", color="#0B3C5D")

    # Parameter specification banner at bottom
    banner = FancyBboxPatch(
        (0.20, -1.35),
        15.45,
        2.55,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.2,
        zorder=2,
    )
    ax.add_patch(banner)
    col1 = (
        "【微带传输线参数 ($f_0$ = 5.80 GHz, RO4350B h=0.508 mm)】\n"
        f"• 50 Ω 馈线/级间/输出线：w = {w50:.1f} mm → $Z_0$ = {z50:.2f} Ω, $\\varepsilon_{{\\mathrm{{eff}}}}$ = {ee50:.3f}, $\\lambda_g$/4 = {lg50/4:.2f} mm\n"
        f"• 70.7 Ω 四分之一波支臂：w = {w70:.1f} mm → $Z_0$ = {z70:.2f} Ω, $\\varepsilon_{{\\mathrm{{eff}}}}$ = {ee70:.3f}, $\\lambda_g$/4 = {lg70/4:.2f} mm\n"
        f"• 渐变过渡段：{'w70 → w50 线性渐变 L_taper = ' + f'{taper:.1f} mm' if taper > 0 else '无渐变阶跃过渡'}"
    )
    topo = target_dv.get("topology", "folded")
    if topo == "all_smooth":
        col2 = (
            "【全平滑过渡结构与隔离网络参数 (0.1 mm 栅格)】\n"
            f"• 一级/二级 70.7 Ω 圆弧臂长：{l_parent:.2f} mm (R={p['arm_r_mm']:.1f} mm, 内凹 T 结 R_f={p['fillet_r_mm']:.2f} mm)\n"
            f"• 级间 45° S 弯 50 Ω 线长：{l_inter:.2f} mm (圆角 R={p['s_bend_radius_mm']:.1f} mm, 单元中心 ±{p['x_child_mm']:.1f} mm)\n"
            f"• 隔离电阻：3 × 100 Ω ({res_fp}, 直接跨接臂端 1.3 mm 间隙, 含 {taper:.1f} mm 渐变)"
        )
    elif topo == "baseline50_all_smooth":
        col2 = (
            "【50×50 mm 全平滑子阵级结构与隔离网络参数】\n"
            f"• 一级/二级 70.7 Ω 圆弧臂长：{l_parent:.2f} mm (R={p['arm_r_mm']:.1f} mm, 内凹 T 结 R_f={p['fillet_r_mm']:.2f} mm)\n"
            f"• 级间 50 Ω 绕行线长：{l_inter:.2f} mm (避让中心 2.4 GHz 区域, 适配 ±12.5 mm 探针端口)\n"
            f"• 隔离电阻：3 × 100 Ω ({res_fp}, 直接跨接臂端 1.3 mm 间隙, 含 {taper:.1f} mm 渐变)"
        )
    elif topo == "smooth":
        corner_str = "直角 T 结" if p.get("no_corner_fills") else "含 45° 内倒角补偿"
        if p.get("resistor_style") == "direct":
            res_desc = f"3 × 100 Ω ({res_fp}, 直接跨接臂端 1.3 mm 间隙)"
        else:
            res_desc = f"3 × 100 Ω ({res_fp}, 距臂端 {p['res_off_mm']:.1f} mm, 位于渐变后)"
        col2 = (
            "【平滑/直臂结构与隔离网络参数 (0.1 mm 栅格)】\n"
            f"• 一级/二级 70.7 Ω 臂等效长：{l_parent:.2f} mm (纵臂 {p['arm_len_mm']:.1f} mm + 横半距 {p['half_sep_mm']:.1f} mm, {corner_str})\n"
            f"• 级间 45° S 弯 50 Ω 线长：{l_inter:.2f} mm (圆角 R={p['s_bend_radius_mm']:.1f} mm, 单元中心 ±{p['x_child_mm']:.1f} mm)\n"
            f"• 隔离电阻：{res_desc}"
        )
    else:
        col2 = (
            "【物理折叠与隔离网络参数 (0.1 mm 栅格)】\n"
            f"• 一级折线臂物理中线长：{l_parent:.2f} mm (折宽 {p['parent_fold_x_mm']:.1f} mm, 圆角 R={p['r70_mm']:.1f} mm)\n"
            f"• 二级折线臂物理中线长：{l_child:.2f} mm (折宽 {p['child_fold_x_mm']:.1f} mm, 圆角 R={p['r70_mm']:.1f} mm)\n"
            f"• 级间 S 弯 50 Ω 线长：{l_inter:.2f} mm (圆角 R={p['r50_mm']:.1f} mm) | 隔离电阻：3 × 100 Ω (0402 F)"
        )
    ax.text(0.45, -0.08, col1, ha="left", va="center", fontsize=8.6, color="#1E293B", linespacing=1.45, zorder=3)
    ax.text(8.15, -0.08, col2, ha="left", va="center", fontsize=8.6, color="#1E293B", linespacing=1.45, zorder=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _baseline_polygons(base_dv: dict) -> list[list[tuple[float, float]]]:
    polys = []
    for name, r in base_dv["routes"].items():
        pts = r["path_mm"]
        rad = r["bend_radius_mm"]
        xy = fillet_path(pts, rad) if len(pts) > 2 and rad > 0 else pts
        polys.append(trace_polygon(xy, r["width_mm"]))
    return polys


def plot_microstrip_layout_2d(base_dv: dict, target_dv: dict, base_name: str, target_name: str, out_path: Path) -> None:
    fig, (ax_cmp, ax_zoom) = plt.subplots(1, 2, figsize=(14.5, 6.8), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left panel: true-to-scale footprint comparison
    bx, by = base_dv["board_mm"]
    tx, ty = target_dv["board_mm"]
    ax_cmp.add_patch(Rectangle((-bx / 2, -by / 2), bx, by, facecolor="#F1F5F9", edgecolor="#64748B", lw=1.6, ls="--", label=f"{base_name}: {bx:.0f}×{by:.0f} mm ({bx*by:.0f} mm²)"))
    for poly in _baseline_polygons(base_dv):
        ax_cmp.add_patch(MplPolygon(poly, closed=True, facecolor="#94A3B8", edgecolor="none", alpha=0.55))

    same_board = abs(bx - tx) < 1e-3 and abs(by - ty) < 1e-3
    tbb = target_dv["board_bounds_mm"]
    area_note = "同板框优化对比" if same_board else f"{(tx*ty - bx*by)/(bx*by)*100:+.1f}%"
    ax_cmp.add_patch(
        Rectangle(
            (tbb["x0"], tbb["y0"]),
            tx,
            ty,
            facecolor="none" if same_board else "#ECFDF5",
            edgecolor="#047857",
            lw=2.0,
            zorder=4,
            label=f"{target_name}: {tx:.1f}×{ty:.1f} mm ({tx*ty:.0f} mm², {area_note})",
        )
    )
    for r in target_dv["routes"].values():
        ax_cmp.add_patch(MplPolygon(r["outline_mm"], closed=True, facecolor="#C87528", edgecolor="none", zorder=5))
    for tp in target_dv.get("taper_polygons", []):
        ax_cmp.add_patch(MplPolygon(tp["outline_mm"], closed=True, facecolor="#C87528", edgecolor="none", zorder=5))
    for pad in target_dv.get("pads", []):
        ax_cmp.add_patch(Rectangle((pad["x0"], pad["y0"]), pad["x1"] - pad["x0"], pad["y1"] - pad["y0"], facecolor="#C87528", edgecolor="none", zorder=5))

    ax_cmp.set_xlim(-28, 28)
    ax_cmp.set_ylim(-28, 28)
    ax_cmp.set_aspect("equal")
    ax_cmp.grid(True, linestyle=":", alpha=0.45)
    ax_cmp.set_xlabel("X (mm)", fontsize=10)
    ax_cmp.set_ylabel("Y (mm)", fontsize=10)
    ax_cmp.set_title("同比例走线对比（灰：优化前，橙：优化后）" if same_board else "同比例板框与占板面积对比", fontsize=11.5, fontweight="bold", pad=10)
    ax_cmp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=8.5, frameon=True)

    # Right panel: detailed zoomed 2D layout with annotations
    ax_zoom.add_patch(Rectangle((tbb["x0"], tbb["y0"]), tx, ty, facecolor="#E6F4EA", edgecolor="#1E6B52", lw=2.0, zorder=1))
    for r in target_dv["routes"].values():
        ax_zoom.add_patch(MplPolygon(r["outline_mm"], closed=True, facecolor="#D27D2D", edgecolor="#7C3F00", lw=0.45, zorder=3))
    for tp in target_dv.get("taper_polygons", []):
        ax_zoom.add_patch(MplPolygon(tp["outline_mm"], closed=True, facecolor="#D27D2D", edgecolor="#7C3F00", lw=0.45, zorder=3))
    for pad in target_dv.get("pads", []):
        ax_zoom.add_patch(Rectangle((pad["x0"], pad["y0"]), pad["x1"] - pad["x0"], pad["y1"] - pad["y0"], facecolor="#D27D2D", edgecolor="#7C3F00", lw=0.45, zorder=3))
    for res in target_dv["resistors"]:
        ax_zoom.add_patch(
            Rectangle(
                (res["x0"], res["y0"]),
                res["x1"] - res["x0"],
                res["y1"] - res["y0"],
                facecolor="#1F2937",
                edgecolor="#DC2626",
                lw=0.9,
                zorder=5,
            )
        )
        cx, cy = res["center_mm"]
        if target_dv.get("topology") == "baseline50_all_smooth":
            if res["name"] == "Riso1":
                ax_zoom.text(cx, cy - 1.8, "Riso1 100 Ω", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#991B1B", zorder=6)
            else:
                dx_r = -1.8 if cx < 0 else 1.8
                ha_r = "right" if cx < 0 else "left"
                ax_zoom.text(cx + dx_r, cy, f"{res['name']}\n100 Ω", ha=ha_r, va="center", fontsize=7.5, fontweight="bold", color="#991B1B", zorder=6)
        else:
            y_txt = cy - 1.05 if target_dv.get("topology") in ("smooth", "all_smooth") else (cy - 0.9 if res["name"] == "Riso1" else cy + 0.85)
            ax_zoom.text(cx, y_txt, f"{res['name']}\n100 Ω", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B", zorder=6)

    for pt in target_dv["ports"]:
        px, py, pw = pt["x"], pt["y"], pt["width_mm"]
        if pt.get("axis") == "X":
            ax_zoom.plot([px, px], [py - pw / 2, py + pw / 2], color="#DC2626", lw=3.0, solid_capstyle="butt", zorder=6)
            dx_txt = 1.1 if px < 0 else -1.1
            ha_txt = "left" if px < 0 else "right"
            ax_zoom.text(px + dx_txt, py, f"{pt['name']} ({px:+.1f},{py:+.1f})", ha=ha_txt, va="center", fontsize=7.5, fontweight="bold", color="#B91C1C", zorder=6)
        else:
            ax_zoom.plot([px - pw / 2, px + pw / 2], [py, py], color="#DC2626", lw=3.0, solid_capstyle="butt", zorder=6)
            dy_txt = -1.35 if same_board else (-0.95 if pt["role"] == "input" else 0.95)
            lbl = f"{pt['name']} ({px:+.1f})" if pt["role"] == "input" else f"{pt['name']}\n({px:+.1f})"
            ax_zoom.text(px, py + dy_txt, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#B91C1C", zorder=6)

    # Dimension arrows for Lx and Ly
    off_x = 2.8 if same_board else 1.55
    off_y = 2.4 if same_board else 1.35
    ax_zoom.annotate("", xy=(tbb["x1"], tbb["y0"] - off_x), xytext=(tbb["x0"], tbb["y0"] - off_x), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.2))
    ax_zoom.text(0, tbb["y0"] - off_x - (0.7 if same_board else 0.4), f"Lx = {tx:.1f} mm", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_zoom.annotate("", xy=(tbb["x1"] + off_y, tbb["y1"]), xytext=(tbb["x1"] + off_y, tbb["y0"]), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.2))
    ax_zoom.text(tbb["x1"] + off_y + (0.7 if same_board else 0.35), 0, f"Ly = {ty:.1f} mm", ha="left", va="center", rotation=90, fontsize=9.0, fontweight="bold", color="#0F172A")

    p = target_dv["params"]
    topo = target_dv.get("topology", "folded")
    if topo == "all_smooth":
        info_txt = f"w50={p['w50_mm']:.1f} | w70={p['w70_mm']:.1f} | R_arm={p['arm_r_mm']:.1f} | R_f={p['fillet_r_mm']:.2f} | taper={p['taper_mm']:.1f} mm"
    elif topo == "baseline50_all_smooth":
        info_txt = f"w50={p['w50_mm']:.1f} | w70={p['w70_mm']:.1f} | R_arm={p['arm_r_mm']:.1f} | R_f={p['fillet_r_mm']:.2f} | taper={p['taper_mm']:.1f} | 探针接口不变"
    elif topo == "smooth":
        info_txt = f"w50={p['w50_mm']:.1f} mm | w70={p['w70_mm']:.1f} mm | arm_len={p['arm_len_mm']:.1f} mm | x_child=±{p['x_child_mm']:.1f} mm | taper={p.get('taper_mm',0):.1f} mm"
    else:
        info_txt = f"w50={p['w50_mm']:.1f} mm | w70={p['w70_mm']:.1f} mm | fold_x={p['parent_fold_x_mm']:.1f} mm | x_child=±{p['x_child_mm']:.1f} mm | taper={p.get('taper_mm',0):.1f} mm"
    ax_zoom.set_title(f"{target_name} 2D 微带走线尺寸图\n{info_txt}", fontsize=10.5, fontweight="bold", pad=10)
    pad_m = 4.5 if same_board else 2.2
    ax_zoom.set_xlim(tbb["x0"] - pad_m * 0.8, tbb["x1"] + pad_m * 1.4)
    ax_zoom.set_ylim(tbb["y0"] - pad_m * 1.3, tbb["y1"] + pad_m * 0.9)
    ax_zoom.set_aspect("equal")
    ax_zoom.grid(True, linestyle=":", alpha=0.45)
    ax_zoom.set_xlabel("X (mm)", fontsize=10)
    ax_zoom.set_ylabel("Y (mm)", fontsize=10)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_s_parameters_comparison(base_s5p: Path, target_s5p: Path, base_name: str, target_name: str, out_path: Path) -> None:
    f_b, S_b = load_s5p(base_s5p)
    f_t, S_t = load_s5p(target_s5p)
    broadband = len(f_t) > 30 and (f_t[-1] - f_t[0]) > 0.5

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=220)
    ax_rl, ax_il, ax_iso, ax_imb = axes.ravel()

    if broadband:
        for ax in axes.ravel():
            ax.axvspan(5.70, 5.90, color="#FEF3C7", alpha=0.55, zorder=0)

    # (a) Return loss: S11 & worst/individual output Sii
    ax_rl.plot(f_b, db(S_b[:, 0, 0]), "--", color="#64748B", lw=1.8, label=f"{base_name} S11")
    out_b = np.max([db(S_b[:, i, i]) for i in range(1, 5)], axis=0)
    ax_rl.plot(f_b, out_b, ":", color="#94A3B8", lw=1.8, label=f"{base_name} 输出最差 Sii")

    ax_rl.plot(f_t, db(S_t[:, 0, 0]), "-", color="#1D4E89", lw=2.0, label=f"{target_name} S11")
    for idx, clr, ls in ((1, "#D97706", "-."), (2, "#059669", ":")):
        ax_rl.plot(f_t, db(S_t[:, idx, idx]), ls, color=clr, lw=1.6, label=f"{target_name} S{idx+1}{idx+1}")
    out_t_w = np.max([db(S_t[:, i, i]) for i in range(1, 5)], axis=0)
    ax_rl.plot(f_t, out_t_w, "-", color="#DC2626", lw=2.0, alpha=0.88, label=f"{target_name} 输出最差 Sii")
    ax_rl.axhline(-20.0, color="#111827", ls="--", lw=1.0, alpha=0.65, label="−20 dB 目标线")
    ax_rl.set_title("(a) 输入与输出回波损耗 (dB)", fontsize=11, fontweight="bold")
    ax_rl.set_ylabel("幅度 (dB)")
    ax_rl.set_ylim(-45, -2 if broadband else -10)
    ax_rl.grid(True, ls=":", alpha=0.5)
    ax_rl.legend(fontsize=7.8, loc="lower left", ncol=2)

    # (b) Insertion loss S21..S51
    for i in range(1, 5):
        lbl_b = f"{base_name} S21..S51" if i == 1 else None
        ax_il.plot(f_b, db(S_b[:, i, 0]), "--", color="#94A3B8", lw=1.3, label=lbl_b)
    colors_ch = ["#1D4E89", "#059669", "#D97706", "#DC2626"]
    styles_ch = ["-", "--", "-.", ":"]
    tx_all = db(S_t[:, 1:5, 0])
    for i, (clr, ls) in enumerate(zip(colors_ch, styles_ch), start=1):
        ax_il.plot(f_t, tx_all[:, i - 1], ls, color=clr, lw=1.8, label=f"{target_name} S{i+1}1")
    ax_il.axhline(-6.0206, color="#111827", ls=":", lw=1.1, label="理想均分 (−6.02 dB)")
    ax_il.set_title("(b) 四路插入损耗 (dB)", fontsize=11, fontweight="bold")
    ax_il.set_ylabel("幅度 (dB)")
    ax_il.set_ylim(min(-6.6, float(np.floor(tx_all.min() * 2.0) / 2.0 - 0.3)), -5.85)
    ax_il.grid(True, ls=":", alpha=0.5)
    ax_il.legend(fontsize=7.8, loc="lower left", ncol=2)

    # (c) Isolation
    same_b = np.maximum(db(S_b[:, 1, 2]), db(S_b[:, 3, 4]))
    cross_b = np.max([db(S_b[:, i, j]) for i in (1, 2) for j in (3, 4)], axis=0)
    ax_iso.plot(f_b, same_b, "--", color="#64748B", lw=1.8, label=f"{base_name} 同级最差 (S23/S45)")
    ax_iso.plot(f_b, cross_b, ":", color="#94A3B8", lw=1.8, label=f"{base_name} 跨级最差")

    ax_iso.plot(f_t, db(S_t[:, 1, 2]), "-", color="#1D4E89", lw=1.9, label=f"{target_name} S23")
    ax_iso.plot(f_t, db(S_t[:, 3, 4]), "--", color="#D97706", lw=1.9, label=f"{target_name} S45")
    cross_t = np.max([db(S_t[:, i, j]) for i in (1, 2) for j in (3, 4)], axis=0)
    ax_iso.plot(f_t, cross_t, "-", color="#059669", lw=1.9, label=f"{target_name} 跨级最差")
    ax_iso.axhline(-20.0, color="#111827", ls="--", lw=1.0, alpha=0.65, label="−20 dB 目标线")
    ax_iso.set_title("(c) 同级与跨级端口隔离度 (dB)", fontsize=11, fontweight="bold")
    ax_iso.set_xlabel("频率 (GHz)")
    ax_iso.set_ylabel("幅度 (dB)")
    ax_iso.set_ylim(-50 if broadband else -45, -5 if broadband else -12)
    ax_iso.grid(True, ls=":", alpha=0.5)
    ax_iso.legend(fontsize=7.8, loc="lower left", ncol=2)

    # (d) Amplitude & Phase Imbalance (wrap-safe relative to P2)
    def imb(S):
        tx = db(S[:, 1:5, 0])
        rel = np.angle(S[:, 1:5, 0] / S[:, 1:2, 0], deg=True)
        return tx.max(axis=1) - tx.min(axis=1), rel.max(axis=1) - rel.min(axis=1)

    amp_b, ph_b = imb(S_b)
    amp_t, ph_t = imb(S_t)
    l1 = ax_imb.plot(f_b, amp_b, "--", color="#64748B", lw=1.7, label=f"{base_name} 幅度不平衡 (dB)")
    l2 = ax_imb.plot(f_t, amp_t, "-", color="#1D4E89", lw=2.0, label=f"{target_name} 幅度不平衡 (dB)")
    ax_imb.set_ylabel("幅度不平衡 (dB)", color="#1D4E89")
    ax_imb.set_ylim(0, max(0.20, float(max(amp_b.max(), amp_t.max())) * 1.35))
    ax_imb.set_xlabel("频率 (GHz)")
    ax_imb.grid(True, ls=":", alpha=0.5)

    ax_ph = ax_imb.twinx()
    l3 = ax_ph.plot(f_b, ph_b, ":", color="#B45309", lw=1.8, label=f"{base_name} 相位不平衡 (°)")
    l4 = ax_ph.plot(f_t, ph_t, "-", color="#DC2626", lw=2.0, label=f"{target_name} 相位不平衡 (°)")
    ax_ph.set_ylabel("相位不平衡 (°)", color="#DC2626")
    ax_ph.set_ylim(0, max(3.0, float(max(ph_b.max(), ph_t.max())) * 1.25))
    ax_imb.set_title("(d) 输出幅相不平衡度对比", fontsize=11, fontweight="bold")
    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax_imb.legend(lines, labels, fontsize=7.8, loc="upper left")

    span_str = f"{f_t[0]:.2f}–{f_t[-1]:.2f} GHz 宽带扫频（高亮 5.70–5.90 GHz）" if broadband else "5.70–5.90 GHz"
    fig.suptitle(f"HFSS 原生仿真 S 参数对比：{base_name} vs {target_name} ({span_str})", fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", default="corporate58_r2")
    p.add_argument("--target", required=True)
    args = p.parse_args()

    run_root = ROOT / "runs" / "subarray_20261201"
    base_dir = run_root / args.baseline
    target_dir = run_root / args.target
    fig_dir = target_dir / "figures"

    base_dv = json.loads((base_dir / "design_variables.json").read_text(encoding="utf-8"))
    target_dv = json.loads((target_dir / "design_variables.json").read_text(encoding="utf-8"))

    plot_transmission_line_model(target_dv, args.target, fig_dir / "transmission_line_model.png")
    plot_microstrip_layout_2d(base_dv, target_dv, args.baseline, args.target, fig_dir / "microstrip_layout_2d.png")
    plot_s_parameters_comparison(base_dir / "native.s5p", target_dir / "native.s5p", args.baseline, args.target, fig_dir / "s_parameters_comparison.png")
    print(f"Generated figures in {fig_dir}")


if __name__ == "__main__":
    main()
