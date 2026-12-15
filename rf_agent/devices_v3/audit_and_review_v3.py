"""Unified v3 audit report (13 parametric optimized devices), catalog_v3.json, and interactive review pack."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from rf_agent.evidence_reliability import parse_touchstone
from tools.hfss import hfss_common as hf

from .parametric_hfss import ARCHIVE_V3, BOARD_COPPER_MM, BOARD_ER, BOARD_HEIGHT_MM, BOARD_TAND

ALL_13_V3_IDS = [
    "stepped_lpf_v3",
    "branchline_single_v3",
    "branchline_two_section_v3",
    "wilkinson_0805_v3",
    "gysel_divider_0805_v3",
    "wilkinson_unequal_2to1_0805_v3",
    "wilkinson_1to4_0805_v3",
    "marchand_balun_v3",
    "coupled_bpf_v3",
    "hairpin_bpf_v3",
    "diplexer_2p4_3p5_v3",
    "ms_to_siw_v3",
    "patch_antenna_v3",
]


def _file_uri(path: Path) -> str:
    return "file:///" + quote(str(path.resolve()).replace("\\", "/"), safe=":/")


def _db(arr: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(arr), 1e-15))


def _same_edge_pitches(ports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for i in range(len(ports)):
        for j in range(i + 1, len(ports)):
            a, b = ports[i], ports[j]
            if a["axis"] == b["axis"] == "X" and abs(a["x"] - b["x"]) < 1e-4:
                pairs.append({"ports": f"{a['name']}-{b['name']}", "edge": f"X={a['x']}mm", "pitch_mm": round(abs(a["y"] - b["y"]), 2)})
            elif a["axis"] == b["axis"] == "Y" and abs(a["y"] - b["y"]) < 1e-4:
                pairs.append({"ports": f"{a['name']}-{b['name']}", "edge": f"Y={a['y']}mm", "pitch_mm": round(abs(a["x"] - b["x"]), 2)})
    return pairs


def _add_unified_copper(ax: Any, layout: dict[str, Any]) -> None:
    shapes = [box(x0, y0, x0 + dx, y0 + dy) for x0, y0, dx, dy in layout.get("rects", [])]
    shapes.extend(Polygon(pts) for pts in layout.get("polygons", []))
    if not shapes:
        return
    merged = unary_union(shapes)
    geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    labeled = False
    for g in geoms:
        if g.is_empty:
            continue
        verts: list[tuple[float, float]] = []
        codes: list[int] = []
        for ring in [g.exterior, *g.interiors]:
            coords = list(ring.coords)
            verts.extend((float(x), float(y)) for x, y in coords)
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY])
        patch = PathPatch(
            MplPath(verts, codes),
            facecolor="#ff8c00",
            edgecolor="#7c2d12",
            linewidth=0.7,
            alpha=0.92,
            zorder=2,
            label="Solid Copper (35 um)" if not labeled else None,
        )
        ax.add_patch(patch)
        labeled = True


def _render_v3_png(
    idx: int,
    cid: str,
    sp: dict[str, Any],
    ev: dict[str, Any],
    met: dict[str, Any],
    ts: dict[str, Any],
    out_png: Path,
    var_count: int,
) -> None:
    layout = sp["layout"]
    params = sp["params"]
    meta = sp["meta"]
    fig, (ax_lay, ax_sp) = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.0]})

    xmin, ymin, xmax, ymax = (float(v) for v in layout["board_mm"])
    bw, bh = xmax - xmin, ymax - ymin
    ax_lay.add_patch(
        Rectangle((xmin, ymin), bw, bh, facecolor="#e9f2e6", edgecolor="#334155", linewidth=1.2, zorder=1, label="RO4350B + Ground")
    )

    _add_unified_copper(ax_lay, layout)
    for v_i, via in enumerate(layout.get("vias", [])):
        vr = float(via.get("radius", 0.3))
        ax_lay.add_patch(
            Circle((float(via["x"]), float(via["y"])), vr, facecolor="#0f172a", edgecolor="#38bdf8", linewidth=0.8, zorder=4,
                   label=f"Via Phi {2*vr:.1f}mm" if v_i == 0 else None)
        )
        ax_lay.plot(float(via["x"]), float(via["y"]), ".", color="#ffffff", markersize=2.5, zorder=5)

    for r_i, res in enumerate(layout.get("resistors", [])):
        rx0, ry0, rx1, ry1 = (float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"]))
        r_ohm = float(params[res["param_key"]])
        ax_lay.add_patch(
            Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, facecolor="#ef4444", edgecolor="#881337", linewidth=1.3, linestyle="--", alpha=0.6, zorder=6,
                      label="0805 RLC (1.2x1.2mm)" if r_i == 0 else None)
        )
        if res.get("axis") == "Y":
            lbl_x, lbl_ha = rx1 + 0.9, "left"
        else:
            lbl_x, lbl_ha = 0.5 * (rx0 + rx1), "center"
        ax_lay.text(
            lbl_x, 0.5 * (ry0 + ry1), f"0805\n{r_ohm:g}Ω",
            fontsize=6.8, fontweight="bold", color="#fff", ha=lbl_ha, va="center", zorder=7,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#9f1239", "alpha": 0.85, "edgecolor": "none"},
        )

    for p in layout["ports"]:
        px, py, pw, axis = float(p["x"]), float(p["y"]), float(p["width"]), p["axis"]
        if axis == "X":
            ax_lay.plot([px, px], [py - 0.5 * pw, py + 0.5 * pw], color="#dc2626", linewidth=4.2, zorder=8)
            dx_off = -2.2 if abs(px - xmin) < 1e-4 else 2.2
            tx, ty, ha, va = px + dx_off, py, ("right" if dx_off < 0 else "left"), "center"
        else:
            ax_lay.plot([px - 0.5 * pw, px + 0.5 * pw], [py, py], color="#dc2626", linewidth=4.2, zorder=8)
            dy_off = -2.2 if abs(py - ymin) < 1e-4 else 2.2
            tx, ty, ha, va = px, py + dy_off, "center", ("top" if dy_off < 0 else "bottom")
        ax_lay.text(
            tx, ty, f"{p['name']}\n(w={pw:g})", fontsize=7.3, fontweight="bold", color="#7f1d1d", ha=ha, va=va, zorder=9,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#fee2e2", "edgecolor": "#dc2626", "linewidth": 0.8},
        )

    pad_x, pad_y = max(4.5, 0.14 * bw), max(4.5, 0.18 * bh)
    ax_lay.set_xlim(xmin - pad_x, xmax + pad_x)
    ax_lay.set_ylim(ymin - pad_y, ymax + pad_y)
    ax_lay.set_aspect("equal", adjustable="box")
    ax_lay.grid(True, linestyle=":", linewidth=0.5, alpha=0.65, zorder=0)
    ax_lay.set_xlabel("X (mm)", fontsize=9)
    ax_lay.set_ylabel("Y (mm)", fontsize=9)
    ax_lay.set_title(
        f"#{idx:02d} {cid} | {bw:.1f}x{bh:.1f}mm | Vars={var_count} | Vias={len(layout.get('vias', []))} | 0805={len(layout.get('resistors', []))}",
        fontsize=9.8, fontweight="bold",
    )
    h, l = ax_lay.get_legend_handles_labels()
    if h:
        ax_lay.legend(h, l, loc="upper right", fontsize=7.0, framealpha=0.88)

    f = ts["freqs_ghz"]
    s = ts["S"]
    n_ports = ts["n_ports"]
    fid = ev["family_id"]
    if n_ports == 1:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.9, color="#dc2626")
        ax_sp.axvline(3.5, color="#0ea5e9", linestyle=":", linewidth=1.1)
    elif n_ports == 2:
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 (dB)", linewidth=1.9, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.7, color="#2563eb")
        if fid == "ms_to_siw":
            ax_sp.axvspan(5.5, 6.1, color="#dcfce7", alpha=0.45, label="5.5-6.1 GHz")
        else:
            ax_sp.axvline(2.4, color="#0ea5e9", linestyle=":", linewidth=1.1, label="2.4 GHz")
    elif n_ports == 3:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.8, color="#2563eb")
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 (dB)", linewidth=1.8, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 2, 0]), label="S31 (dB)", linewidth=1.8, color="#ea580c")
        ax_sp.plot(f, _db(s[:, 1, 2]), label="S23 Iso (dB)", linewidth=1.6, linestyle="--", color="#9333ea")
        if fid == "diplexer":
            ax_sp.axvline(2.4, color="#0284c7", linestyle=":", linewidth=1.1)
            ax_sp.axvline(3.5, color="#0284c7", linestyle=":", linewidth=1.1)
        else:
            lo, hi = met["evaluation_band_ghz"]
            ax_sp.axvspan(lo, hi, color="#ede9fe", alpha=0.45, label=f"{lo}-{hi} GHz")
    elif n_ports == 4:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.8, color="#2563eb")
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 Thru (dB)", linewidth=1.8, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 2, 0]), label="S31 Cpl (dB)", linewidth=1.8, color="#ea580c")
        ax_sp.plot(f, _db(s[:, 3, 0]), label="S41 Iso (dB)", linewidth=1.7, linestyle="--", color="#9333ea")
        lo, hi = met["evaluation_band_ghz"]
        ax_sp.axvspan(lo, hi, color="#ede9fe", alpha=0.45, label=f"{lo}-{hi} GHz")
    elif n_ports == 5:
        worst_rl = np.max(np.abs(np.diagonal(s, axis1=1, axis2=2)), axis=1)
        worst_iso = np.max([np.abs(s[:, a, b]) for a in range(1, 5) for b in range(a + 1, 5)], axis=0)
        ax_sp.plot(f, _db(worst_rl), label="Worst Port Sii (dB)", linewidth=1.8, color="#2563eb")
        for k, col in zip(range(1, 5), ("#16a34a", "#15803d", "#ea580c", "#c2410c")):
            ax_sp.plot(f, _db(s[:, k, 0]), label=f"S{k+1}1 (dB)", linewidth=1.3, color=col)
        ax_sp.plot(f, _db(worst_iso), label="Worst Pair Iso (dB)", linewidth=1.7, linestyle="--", color="#9333ea")
        lo, hi = met["evaluation_band_ghz"]
        ax_sp.axvspan(lo, hi, color="#ede9fe", alpha=0.45, label=f"{lo}-{hi} GHz")

    conv = ev["convergence"]
    vol = ev["preflight"]["copper_volume_check"]
    lines = [f"HFSS: {conv['passes']} passes, dS={conv['delta_s']:.5f}, VolErr={vol['relative_error']:.2%}, PVS={met['pvs']:.4f}"]
    for m in met["metrics"][:4]:
        lines.append(f"{m['metric']}: {m['worst_value']:.2f} {m['unit']} (th {m['threshold']})")
    if ev.get("far_field"):
        lines.append(f"Broadside Gain: {ev['far_field']['broadside_realized_gain_dbi']:.2f} dBi")
    ax_sp.text(
        0.02, 0.03, "\n".join(lines), transform=ax_sp.transAxes, fontsize=7.2, va="bottom", ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff", "edgecolor": "#cbd5e1", "alpha": 0.9},
    )
    ax_sp.set_ylim(-50.0, 2.0)
    ax_sp.set_xlim(float(f[0]), float(f[-1]))
    ax_sp.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_sp.set_xlabel("Frequency (GHz)", fontsize=9)
    ax_sp.set_ylabel("Magnitude (dB)", fontsize=9)
    ax_sp.set_title(f"HFSS Full-Wave Response ({meta['topology']})", fontsize=9.8, fontweight="bold")
    ax_sp.legend(loc="upper right", fontsize=7.0, framealpha=0.88)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def build_v3_audit_and_review() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    fig_dir = ARCHIVE_V3 / "review_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for idx, cid in enumerate(ALL_13_V3_IDS, 1):
        cdir = ARCHIVE_V3 / cid
        sp = json.loads((cdir / "spec.json").read_text(encoding="utf-8-sig"))
        dv = json.loads((cdir / "design_variables.json").read_text(encoding="utf-8-sig"))
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        met = json.loads((cdir / "metrics.json").read_text(encoding="utf-8-sig"))
        n_ports = len(sp["layout"]["ports"])
        ts = parse_touchstone(Path(ev["touchstone_path"]), n_ports=n_ports)

        out_png = fig_dir / f"{idx:02d}_{cid}.png"
        _render_v3_png(idx, cid, sp, ev, met, ts, out_png, len(dv["variables"]))

        layout = sp["layout"]
        xmin, ymin, xmax, ymax = (float(v) for v in layout["board_mm"])
        pitches = _same_edge_pitches(layout["ports"])
        entries.append(
            {
                "case_id": cid,
                "family_id": ev["family_id"],
                "topology": ev["geometry_ir"]["topology"],
                "parameters": ev["geometry_ir"]["parameters"],
                "variable_count": len(dv["variables"]),
                "ports": n_ports,
                "port_convention": ev["preflight"]["port_convention"],
                "copper_volume_check": ev["preflight"]["copper_volume_check"],
                "resistors": ev["preflight"]["resistors"],
                "vias_count": len(ev["preflight"]["vias"]),
                "same_edge_pitches": pitches,
                "convergence": ev["convergence"],
                "physical_validity": ev["physical_validity"],
                "passed": bool(met["all_constraints_passed"]),
                "pvs": float(met["pvs"]),
                "metrics": met["metrics"],
                "far_field": ev.get("far_field"),
                "model_path": ev["model_path"],
                "model_sha256": ev["model_sha256"],
                "touchstone_path": ev["touchstone_path"],
                "touchstone_sha256": ev["touchstone_sha256"],
                "design_variables_path": str(cdir / "design_variables.json"),
                "png_path": str(out_png),
            }
        )
        review_items.append({"index": idx, **entries[-1], "variables": dv["variables"], "board_w_mm": round(xmax - xmin, 1), "board_h_mm": round(ymax - ymin, 1)})

    superseding = [
        {
            "superseded_id": "devices_v2_20261130/{open_match_v2,short_match_v2,two_section_v2}",
            "reason": "Too elementary for multi-variable RF benchmark evaluation; dropped per 2026-12-01 user directive.",
            "superseded_by": "Retained in v2 archive for historical traceability; removed from v3 active 13-device suite.",
        },
        {
            "superseded_id": "devices_v2_20261130/{stepped_lpf_v2..patch_antenna_v2} (12 non-parametric v2 models) & wilkinson_1to4/wk14_245_b",
            "reason": "v2 used fixed coordinates without AEDT symbolic variable bindings, unfilleted corners, narrow 10mm Wilkinson / 3.2mm Balun port pitches, 5th-order LPF (-14.6 dB stopband), and 90-ohm overlap sheet on Gysel.",
            "superseded_by": "devices_v3_20261201/* (13 native AEDT parametric models with D:/Users/admin/Desktop/com/srf/dv3 work dir, copper volume check, Section 10.2 appearance, 12mm SMA pitches, true 100/50-ohm 1.2x1.2mm 0805 sheets, 7th-order LPF, and new 1-to-4 0805 Wilkinson).",
        },
        {
            "superseded_id": "devices_v3_20261201 initial v3 #05/#09/#11 (sharp Gysel & overcoupled 0.3mm gap BPF/Diplexer)",
            "reason": "Manual visual layout review revealed sharp 90-deg corners on Gysel and overcoupled double-hump splitting (-4.6 dB on coupled_bpf_v3; -7/-8 dB on diplexer_2p4_3p5_v3) masked by single-frequency checks.",
            "superseded_by": "devices_v3_20261201 v3.1 (filleted Gysel R=1.0/1.5mm, critical-coupled single-passband gap_inner=1.2-1.3mm with passband_dip_db checks & unified copper review rendering).",
        },
    ]

    catalog = {
        "total_devices": len(entries),
        "all_passed": all(e["passed"] for e in entries),
        "parametric_modeling": True,
        "work_root": "D:\\Users\\admin\\Desktop\\com\\srf\\dv3",
        "port_convention": "flush_board_edge_Z_-0.797_to_+0.035_intline_-0.762_to_0",
        "substrate": f"RO4350B (er={BOARD_ER}, tand={BOARD_TAND}, h={BOARD_HEIGHT_MM}mm, Cu={BOARD_COPPER_MM}mm)",
        "grid_mm": 0.1,
        "devices": entries,
        "superseding_records": superseding,
    }
    hf.write_json(ARCHIVE_V3 / "catalog_v3.json", catalog)

    md_lines = [
        "# 全量 13 类参数化无源射频器件 HFSS 2026.1 v3 验收与审计总报告 (2026-12-01)",
        "",
        "- **建模规范**: 严格执行 [HFSS与ADS建模规范.md](file:///d:/Users/admin/Desktop/相控阵系统/RFDesignBench%20Evaluating%20Simulation-Grounded%20Language%20Agents%20for%20RF%20Engineering%20Design/docs/HFSS与ADS建模规范.md) —— 100% 原生 AEDT 变量驱动几何、实体铜 `solve_inside=False`、体积误差 `≤ 1%`、第 10.2 节显示配色、ASCII 工作路径 `D:\\Users\\admin\\Desktop\\com\\srf\\dv3`（零 C 盘写入）",
        "- **基板与封装**: RO4350B (`εr=3.66, tanδ=0.0037, h=0.762mm, Cu=0.035mm`)，0805 阻值均以真实 `100 / 106 / 50 Ω` 赋在 `1.0mm` 焊盘净距 + `0.1mm` 搭接 `1.2×1.2mm` 电阻片，所有新功分与巴伦同边 SMA 端口中心距均拓宽至 **`12.0 mm`**",
        "",
        "## 1. v3 全量 13 类器件 HFSS 全波性能验收表",
        "",
        "| # | 器件 ID | 变量数 | 铜体积误差 | Passes / ΔS | 验收 | PVS | 关键 HFSS 实测指标摘要 |",
        "|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for idx, e in enumerate(entries, 1):
        c = e["convergence"]
        vol_err = e["copper_volume_check"]["relative_error"]
        m_str = "; ".join(f"{r['metric']}={r['worst_value']:.2f}{r['unit']}({'OK' if r['passed'] else 'FAIL'})" for r in e["metrics"][:4])
        if e["far_field"]:
            m_str += f"; Gain={e['far_field']['broadside_realized_gain_dbi']:.2f}dBi"
        md_lines.append(
            f"| {idx} | `{e['case_id']}` | {e['variable_count']} | {vol_err:.4%} | {c['passes']} / {c['delta_s']:.5f} | "
            f"{'PASS' if e['passed'] else 'FAIL'} | {e['pvs']:.4f} | {m_str} |"
        )
    md_lines.extend(["", "## 2. AGENTS.md 第 5 条结论变更与废止记录", ""])
    for s in superseding:
        md_lines.append(f"- **作废 `{s['superseded_id']}`**: {s['reason']} → **由 `{s['superseded_by']}` 替代**。")
    md_lines.extend(["", "## 3. 原生 `.aedt`、Touchstone 与 `design_variables.json` 证据链", ""])
    for e in entries:
        md_lines.append(
            f"- `{e['case_id']}`: `.aedt`=`{e['model_path']}` (`{e['model_sha256']}`), "
            f"Touchstone=`{e['touchstone_path']}` (`{e['touchstone_sha256']}`), Vars=`{e['design_variables_path']}`"
        )
    rep_path = ARCHIVE_V3 / "FULL_13_DEVICE_V3_AUDIT_REPORT.md"
    rep_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build interactive HTML review pack
    cards = []
    for it in review_items:
        cid = it["case_id"]
        mets = "".join(
            f"<li><code>{html.escape(m['metric'])}</code>: <b>{m['worst_value']:.3f} {html.escape(m['unit'])}</b> "
            f"(th={m['threshold']}) — <span class='{'ok' if m['passed'] else 'fail'}'>{'PASS' if m['passed'] else 'FAIL'}</span></li>"
            for m in it["metrics"]
        )
        if it["far_field"]:
            ff = it["far_field"]
            mets += f"<li><code>far_field_3p5</code>: Broadside RealizedGain = <b>{ff['broadside_realized_gain_dbi']:.2f} dBi</b></li>"
        pitches = ", ".join(f"{x['ports']}={x['pitch_mm']}mm" for x in it["same_edge_pitches"]) or "无同边多端口"
        vars_str = ", ".join(f"{v['name']}={v['expression']}" for v in it["variables"] if v["category"] != "fixed_stackup")
        cards.append(
            f"""
            <section class="card">
              <div class="head">
                <div>
                  <h2>#{it['index']:02d} {html.escape(cid)} <span class="badge">{html.escape(it['family_id'])}</span></h2>
                  <div class="sub">拓扑: <code>{html.escape(it['topology'])}</code> | 板幅: <b>{it['board_w_mm']}x{it['board_h_mm']}mm</b> | 同边端口距: <b>{html.escape(pitches)}</b> | 体积误差: <b>{it['copper_volume_check']['relative_error']:.3%}</b> | AEDT 变量数: <b>{it['variable_count']}</b></div>
                </div>
                <div class="verdict">
                  <label><input type="radio" name="v_{html.escape(cid)}" value="PASS"> 通过</label>
                  <label><input type="radio" name="v_{html.escape(cid)}" value="MINOR"> 微调</label>
                  <label><input type="radio" name="v_{html.escape(cid)}" value="REJECT"> 重做</label>
                </div>
              </div>
              <img src="review_figs/{it['index']:02d}_{html.escape(cid)}.png" loading="lazy" />
              <div class="grid2">
                <div>
                  <h4>AEDT 参数化变量</h4>
                  <p class="vars"><code>{html.escape(vars_str)}</code></p>
                  <p class="links">
                    <a href="{_file_uri(Path(it['png_path']))}">[PNG大图]</a> ·
                    <a href="{_file_uri(Path(it['model_path']))}">[.aedt 模型]</a> ·
                    <a href="{_file_uri(Path(it['touchstone_path']))}">[Touchstone]</a> ·
                    <a href="{_file_uri(Path(it['design_variables_path']))}">[变量字典 JSON]</a>
                  </p>
                </div>
                <div>
                  <h4>HFSS 全波实测指标 (PVS = {it['pvs']:.4f})</h4>
                  <ul>{mets}</ul>
                </div>
              </div>
            </section>
            """
        )
    html_path = ARCHIVE_V3 / "MANUAL_LAYOUT_REVIEW_V3.html"
    html_path.write_text(
        f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/><title>RFDesignBench v3 全量 13 器件审核图册</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}
.card{{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin-bottom:20px}}
.head{{display:flex;justify-content:space-between;gap:16px;margin-bottom:10px}}
.head h2{{margin:0 0 4px 0;font-size:18px}}.badge{{background:#dbeafe;color:#1d4ed8;font-size:12px;padding:2px 8px;border-radius:999px}}
.sub{{font-size:13px;color:#475569}}.verdict{{display:flex;gap:10px;background:#f1f5f9;padding:8px 12px;border-radius:8px;white-space:nowrap;font-size:13px}}
.card img{{width:100%;border:1px solid #e2e8f0;border-radius:6px}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:10px}}
h4{{margin:0 0 6px 0;font-size:14px}}.vars,.links{{font-size:12px;word-break:break-all}}ul{{margin:0;padding-left:18px;font-size:13px;line-height:1.5}}
.ok{{color:#15803d;font-weight:700}}.fail{{color:#dc2626;font-weight:700}}
</style></head><body>
<h1>RFDesignBench v3 — 13 类全参数化射频器件审核图册</h1>
<p>100% AEDT 参数化建模 · D:\\Users\\admin\\Desktop\\com\\srf\\dv3 求解归档 · 实体铜体积校验 ≤ 1% · 12mm SMA 输出间距</p>
{''.join(cards)}
</body></html>""",
        encoding="utf-8",
    )
    return {
        "catalog": str(ARCHIVE_V3 / "catalog_v3.json"),
        "report": str(rep_path),
        "review_html": str(html_path),
        "all_passed": catalog["all_passed"],
    }


if __name__ == "__main__":
    print(json.dumps(build_v3_audit_and_review(), ensure_ascii=False, indent=2))
