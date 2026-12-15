"""Generate 1:1 annotated layout + HFSS S-parameter PNGs and interactive HTML for manual review."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle
import numpy as np

from rf_agent.evidence_reliability import _loaded_100ohm_gamma, parse_touchstone

from .audit_all import ALL_15_IDS, ARCHIVE_V2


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
                pairs.append(
                    {
                        "ports": f"{a['name']}-{b['name']}",
                        "edge": f"X={a['x']}mm",
                        "pitch_mm": round(abs(a["y"] - b["y"]), 2),
                    }
                )
            elif a["axis"] == b["axis"] == "Y" and abs(a["y"] - b["y"]) < 1e-4:
                pairs.append(
                    {
                        "ports": f"{a['name']}-{b['name']}",
                        "edge": f"Y={a['y']}mm",
                        "pitch_mm": round(abs(a["x"] - b["x"]), 2),
                    }
                )
    return pairs


def _dfm_notes(cid: str, spec: dict[str, Any], ir: dict[str, Any], pitches: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    params = ir["parameters"]
    geom_vals = [
        (k, float(v))
        for k, v in params.items()
        if not isinstance(v, bool)
        and isinstance(v, (int, float))
        and not (k.endswith("_ohm") or k.endswith("_ratio"))
        and v > 0
    ]
    small_params = [(k, v) for k, v in geom_vals if v < 0.5]
    if small_params:
        notes.append("细微工艺尺寸(<0.5mm): " + ", ".join(f"{k}={v}mm" for k, v in small_params))
    for p in pitches:
        if p["pitch_mm"] < 12.0:
            notes.append(f"同边端口中心距较紧凑: {p['ports']} ({p['edge']}) = {p['pitch_mm']}mm")
    for res in spec.get("resistors", []):
        dx = round(res["x1"] - res["x0"], 2)
        dy = round(res["y1"] - res["y0"], 2)
        notes.append(f"0805 贴片电阻 {res['name']}: {dx}x{dy}mm, R_sheet={res['resistance_ohm']} ohm")
    vias = spec.get("vias", [])
    if vias:
        d_mm = round(2.0 * float(vias[0].get("radius", 0.3)), 2)
        notes.append(f"金属化接地过孔: {len(vias)}x Phi {d_mm}mm 圆柱实体铜")
    if cid == "two_section_v2":
        notes.append("P2 端口接 100 ohm 负载参考线(w=0.4mm), 评判口径为实测 100 ohm |Gamma_in|")
    if not notes:
        notes.append("最小线宽 >= 0.5mm, 无过孔与贴片封装, 同边无密集端口干涉")
    return notes


def _render_device_png(
    idx: int,
    cid: str,
    spec: dict[str, Any],
    ir: dict[str, Any],
    ev: dict[str, Any],
    met: dict[str, Any],
    ts: dict[str, Any],
    out_png: Path,
) -> None:
    fig, (ax_lay, ax_sp) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.2),
        dpi=180,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    # --- Left panel: 1:1 Top-Down Layout ---
    xmin, ymin, xmax, ymax = (float(v) for v in spec["board_mm"])
    bw, bh = xmax - xmin, ymax - ymin
    ax_lay.add_patch(
        Rectangle(
            (xmin, ymin),
            bw,
            bh,
            facecolor="#f4ecd8",
            edgecolor="#475569",
            linewidth=1.2,
            zorder=1,
            label="RO4350B + Ground",
        )
    )

    for r_idx, (x0, y0, dx, dy) in enumerate(spec.get("rects", [])):
        ax_lay.add_patch(
            Rectangle(
                (x0, y0),
                dx,
                dy,
                facecolor="#d97724",
                edgecolor="#7c2d12",
                linewidth=0.65,
                alpha=0.92,
                zorder=2,
                label="Copper (0.035 mm)" if r_idx == 0 else None,
            )
        )

    for p_idx, pts in enumerate(spec.get("polygons", [])):
        ax_lay.add_patch(
            MplPolygon(
                pts,
                closed=True,
                facecolor="#d97724",
                edgecolor="#7c2d12",
                linewidth=0.65,
                alpha=0.92,
                zorder=2,
                label="Copper (0.035 mm)" if (p_idx == 0 and not spec.get("rects")) else None,
            )
        )

    for v_idx, via in enumerate(spec.get("vias", [])):
        vr = float(via.get("radius", 0.3))
        ax_lay.add_patch(
            Circle(
                (float(via["x"]), float(via["y"])),
                vr,
                facecolor="#0f172a",
                edgecolor="#38bdf8",
                linewidth=0.8,
                zorder=4,
                label=f"Via Phi {2*vr:.1f}mm" if v_idx == 0 else None,
            )
        )
        ax_lay.plot(float(via["x"]), float(via["y"]), ".", color="#ffffff", markersize=2.5, zorder=5)

    for res_idx, res in enumerate(spec.get("resistors", [])):
        rx0, ry0, rx1, ry1 = (float(res["x0"]), float(res["y0"]), float(res["x1"]), float(res["y1"]))
        ax_lay.add_patch(
            Rectangle(
                (rx0, ry0),
                rx1 - rx0,
                ry1 - ry0,
                facecolor="#e11d48",
                edgecolor="#881337",
                linewidth=1.4,
                linestyle="--",
                alpha=0.52,
                zorder=6,
                label="0805 SMD Resistor" if res_idx == 0 else None,
            )
        )
        cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        ax_lay.text(
            cx,
            cy,
            f"0805\n{res['resistance_ohm']:g}Ω",
            fontsize=7,
            fontweight="bold",
            color="#ffffff",
            ha="center",
            va="center",
            zorder=7,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#9f1239", "alpha": 0.78, "edgecolor": "none"},
        )

    for p in spec["ports"]:
        px, py, pw, axis = float(p["x"]), float(p["y"]), float(p["width"]), p["axis"]
        if axis == "X":
            ax_lay.plot([px, px], [py - pw / 2.0, py + pw / 2.0], color="#7c3aed", linewidth=4.0, zorder=8)
            dx_off = -2.2 if abs(px - xmin) < 1e-4 else 2.2
            ha = "right" if dx_off < 0 else "left"
            va = "center"
            tx, ty = px + dx_off, py
        else:
            ax_lay.plot([px - pw / 2.0, px + pw / 2.0], [py, py], color="#7c3aed", linewidth=4.0, zorder=8)
            dy_off = -2.2 if abs(py - ymin) < 1e-4 else 2.2
            ha = "center"
            va = "top" if dy_off < 0 else "bottom"
            tx, ty = px, py + dy_off
        ax_lay.text(
            tx,
            ty,
            f"{p['name']}\n(w={pw:g})",
            fontsize=7.5,
            fontweight="bold",
            color="#4c1d95",
            ha=ha,
            va=va,
            zorder=9,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#ede9fe", "edgecolor": "#7c3aed", "linewidth": 0.8},
        )

    pad_x = max(4.5, 0.14 * bw)
    pad_y = max(4.5, 0.18 * bh)
    ax_lay.set_xlim(xmin - pad_x, xmax + pad_x)
    ax_lay.set_ylim(ymin - pad_y, ymax + pad_y)
    ax_lay.set_aspect("equal", adjustable="box")
    ax_lay.grid(True, linestyle=":", linewidth=0.5, alpha=0.65, zorder=0)
    ax_lay.set_xlabel("X (mm)", fontsize=9)
    ax_lay.set_ylabel("Y (mm)", fontsize=9)
    ax_lay.set_title(
        f"#{idx:02d} {cid} | Board {bw:.1f} x {bh:.1f} mm | Vias={len(spec.get('vias', []))} | 0805={len(spec.get('resistors', []))}",
        fontsize=10,
        fontweight="bold",
    )
    handles, labels = ax_lay.get_legend_handles_labels()
    if handles:
        ax_lay.legend(handles, labels, loc="upper right", fontsize=7.2, framealpha=0.88)

    # --- Right panel: HFSS S-Parameters ---
    f = ts["freqs_ghz"]
    s = ts["S"]
    n_ports = ts["n_ports"]
    fid = ev["family_id"]

    if n_ports == 1:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.9, color="#dc2626")
        ax_sp.axhline(-15.0, color="#64748b", linestyle="--", linewidth=0.9, label="Target -15 dB")
        ax_sp.axvline(3.5, color="#0ea5e9", linestyle=":", linewidth=1.1)
    elif n_ports == 2 and fid in ("stub_matching", "two_section_transformer"):
        g100 = _loaded_100ohm_gamma(ts)
        ax_sp.plot(f, _db(g100), label="|Gamma_in| (100ohm load)", linewidth=2.0, color="#2563eb")
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (50ohm)", linewidth=1.2, linestyle="--", color="#94a3b8")
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 (50ohm)", linewidth=1.2, linestyle=":", color="#16a34a")
        ax_sp.axvspan(1.92, 2.88, color="#dbeafe", alpha=0.4, label="Eval Band (1.92-2.88 GHz)")
    elif n_ports == 2:
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 (dB)", linewidth=1.9, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.7, color="#2563eb")
        if fid == "ms_to_siw":
            ax_sp.axvspan(5.5, 6.1, color="#dcfce7", alpha=0.45, label="Passband (5.5-6.1 GHz)")
        else:
            ax_sp.axvline(2.4, color="#0ea5e9", linestyle=":", linewidth=1.1, label="f0 = 2.4 GHz")
    elif n_ports == 3:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.8, color="#2563eb")
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 (dB)", linewidth=1.8, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 2, 0]), label="S31 (dB)", linewidth=1.8, color="#ea580c")
        ax_sp.plot(f, _db(s[:, 1, 2]), label="S23 Iso (dB)", linewidth=1.6, linestyle="--", color="#9333ea")
        if fid == "diplexer":
            ax_sp.axvline(2.4, color="#0284c7", linestyle=":", linewidth=1.1)
            ax_sp.axvline(3.5, color="#0284c7", linestyle=":", linewidth=1.1)
        elif "evaluation_band_ghz" in met:
            lo, hi = met["evaluation_band_ghz"]
            ax_sp.axvspan(lo, hi, color="#ede9fe", alpha=0.45, label=f"Band {lo}-{hi} GHz")
    elif n_ports == 4:
        ax_sp.plot(f, _db(s[:, 0, 0]), label="S11 (dB)", linewidth=1.8, color="#2563eb")
        ax_sp.plot(f, _db(s[:, 1, 0]), label="S21 Thru (dB)", linewidth=1.8, color="#16a34a")
        ax_sp.plot(f, _db(s[:, 2, 0]), label="S31 Coupled (dB)", linewidth=1.8, color="#ea580c")
        ax_sp.plot(f, _db(s[:, 3, 0]), label="S41 Iso (dB)", linewidth=1.7, linestyle="--", color="#9333ea")
        lo, hi = met["evaluation_band_ghz"]
        ax_sp.axvspan(lo, hi, color="#ede9fe", alpha=0.45, label=f"Band {lo}-{hi} GHz")

    conv = ev["convergence"]
    summary_lines = [f"HFSS: {conv['passes']} passes, dS={conv['delta_s']:.5f}, PVS={met['pvs']:.4f}"]
    for m in met["metrics"][:4]:
        summary_lines.append(f"{m['metric']}: {m['worst_value']:.2f} {m['unit']} (th {m['threshold']})")
    if ev.get("far_field"):
        summary_lines.append(f"Broadside Gain: {ev['far_field']['broadside_realized_gain_dbi']:.2f} dBi")

    ax_sp.text(
        0.02,
        0.03,
        "\n".join(summary_lines),
        transform=ax_sp.transAxes,
        fontsize=7.3,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.9},
    )
    ax_sp.set_ylim(-50.0, 2.0)
    ax_sp.set_xlim(float(f[0]), float(f[-1]))
    ax_sp.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_sp.set_xlabel("Frequency (GHz)", fontsize=9)
    ax_sp.set_ylabel("Magnitude (dB)", fontsize=9)
    ax_sp.set_title(f"HFSS Full-Wave Response ({ir['topology']})", fontsize=10, fontweight="bold")
    ax_sp.legend(loc="upper right", fontsize=7.2, framealpha=0.88)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def generate_review_pack() -> dict[str, Any]:
    fig_dir = ARCHIVE_V2 / "review_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []

    for idx, cid in enumerate(ALL_15_IDS, 1):
        cdir = ARCHIVE_V2 / cid
        sp_json = json.loads((cdir / "spec.json").read_text(encoding="utf-8-sig"))
        spec, ir = sp_json["spec"], sp_json["geometry_ir"]
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        met = json.loads((cdir / "metrics.json").read_text(encoding="utf-8-sig"))
        n_ports = len(spec["ports"])
        ts_path = Path(ev["touchstone_path"])
        ts = parse_touchstone(ts_path, n_ports=n_ports)

        out_png = fig_dir / f"{idx:02d}_{cid}.png"
        _render_device_png(idx, cid, spec, ir, ev, met, ts, out_png)

        xmin, ymin, xmax, ymax = (float(v) for v in spec["board_mm"])
        pitches = _same_edge_pitches(spec["ports"])
        min_rect_dim = min(min(float(r[2]), float(r[3])) for r in spec.get("rects", []))
        items.append(
            {
                "index": idx,
                "case_id": cid,
                "family_id": ev["family_id"],
                "topology": ir["topology"],
                "board_w_mm": round(xmax - xmin, 1),
                "board_h_mm": round(ymax - ymin, 1),
                "min_rect_dim_mm": round(min_rect_dim, 2),
                "vias": len(spec.get("vias", [])),
                "resistors": len(spec.get("resistors", [])),
                "same_edge_pitches": pitches,
                "dfm_notes": _dfm_notes(cid, spec, ir, pitches),
                "parameters": ir["parameters"],
                "metrics": met["metrics"],
                "far_field": ev.get("far_field"),
                "passes": ev["convergence"]["passes"],
                "delta_s": ev["convergence"]["delta_s"],
                "png_path": str(out_png),
                "aedt_path": ev["model_path"],
                "touchstone_path": ev["touchstone_path"],
            }
        )

    cards_html: list[str] = []
    for it in items:
        cid = it["case_id"]
        rel_png = f"review_figs/{it['index']:02d}_{cid}.png"
        metrics_html = "".join(
            f"<li><code>{html.escape(m['metric'])}</code>: <b>{m['worst_value']:.3f} {html.escape(m['unit'])}</b> "
            f"(阈值 {m['threshold']}, @ {m['worst_frequency_ghz']} GHz) — "
            f"<span class='{'ok' if m['passed'] else 'fail'}'>{'PASS' if m['passed'] else 'FAIL'}</span></li>"
            for m in it["metrics"]
        )
        if it["far_field"]:
            ff = it["far_field"]
            metrics_html += (
                f"<li><code>far_field_3p5GHz</code>: Broadside RealizedGain = <b>{ff['broadside_realized_gain_dbi']:.2f} dBi</b>, "
                f"Peak = {ff['peak_realized_gain_dbi']:.2f} dBi</li>"
            )
        notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in it["dfm_notes"])
        params_str = ", ".join(f"{k}={v}" for k, v in it["parameters"].items())
        cards_html.append(
            f"""
            <section class="card" id="dev-{it['index']}">
              <div class="card-head">
                <div>
                  <h2>#{it['index']:02d} {html.escape(cid)} <span class="badge">{html.escape(it['family_id'])}</span></h2>
                  <div class="sub">拓扑: <code>{html.escape(it['topology'])}</code> | 板幅: <b>{it['board_w_mm']} x {it['board_h_mm']} mm</b> | 最小矩形边长: <b>{it['min_rect_dim_mm']} mm</b> | HFSS: {it['passes']} passes (ΔS={it['delta_s']:.5f})</div>
                </div>
                <div class="verdict-box" data-cid="{html.escape(cid)}">
                  <label><input type="radio" name="v_{html.escape(cid)}" value="PASS"> 通过</label>
                  <label><input type="radio" name="v_{html.escape(cid)}" value="MINOR"> 微调</label>
                  <label><input type="radio" name="v_{html.escape(cid)}" value="REJECT"> 重做</label>
                </div>
              </div>
              <img src="{html.escape(rel_png)}" alt="{html.escape(cid)}" loading="lazy" />
              <div class="grid2">
                <div>
                  <h4>DFM 与工艺核查点</h4>
                  <ul>{notes_html}</ul>
                  <p class="params"><b>0.1 mm 栅格参数</b>: <code>{html.escape(params_str)}</code></p>
                  <p class="links">
                    <a href="{_file_uri(Path(it['png_path']))}">[高清大图 PNG]</a> ·
                    <a href="{_file_uri(Path(it['aedt_path']))}">[HFSS 模型 .aedt]</a> ·
                    <a href="{_file_uri(Path(it['touchstone_path']))}">[Touchstone 数据]</a>
                  </p>
                </div>
                <div>
                  <h4>HFSS 全波实测指标</h4>
                  <ul>{metrics_html}</ul>
                  <input class="comment-input" type="text" data-cid="{html.escape(cid)}" placeholder="填写审核意见（如：端口间距太窄需加宽）..." />
                </div>
              </div>
            </section>
            """
        )

    html_path = ARCHIVE_V2 / "MANUAL_LAYOUT_REVIEW.html"
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>RFDesignBench v2 全量 15 器件版图与仿真人工审核图册</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 1280px; background: #f8fafc; color: #0f172a; padding: 0 16px; }}
  h1 {{ margin-bottom: 6px; }}
  .lead {{ color: #475569; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 12px; }}
  .card-head h2 {{ margin: 0 0 4px 0; font-size: 18px; }}
  .badge {{ font-size: 12px; background: #e0f2fe; color: #0369a1; padding: 2px 8px; border-radius: 999px; font-weight: 600; vertical-align: middle; }}
  .sub {{ font-size: 13px; color: #475569; }}
  .verdict-box {{ display: flex; gap: 10px; background: #f1f5f9; padding: 8px 12px; border-radius: 8px; white-space: nowrap; font-size: 13px; }}
  .card img {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; background: #fff; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 12px; }}
  h4 {{ margin: 0 0 6px 0; font-size: 14px; color: #334155; }}
  ul {{ margin: 0 0 8px 0; padding-left: 18px; font-size: 13px; line-height: 1.55; }}
  .params, .links {{ font-size: 12.5px; margin: 6px 0; word-break: break-all; }}
  .ok {{ color: #15803d; font-weight: 700; }}
  .fail {{ color: #dc2626; font-weight: 700; }}
  .comment-input {{ width: 100%; box-sizing: border-box; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; margin-top: 4px; }}
  .toolbar {{ position: sticky; top: 8px; z-index: 20; background: #0f172a; color: #fff; padding: 10px 16px; border-radius: 8px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center; }}
  button {{ background: #38bdf8; color: #0f172a; border: none; padding: 6px 12px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
</style>
</head>
<body>
  <h1>RFDesignBench v2 — 全量 15 类射频无源器件人工审核图册</h1>
  <p class="lead">基板 RO4350B (h=0.762mm, εr=3.66, Cu=0.035mm) | 1:1 实际几何比例俯视图 (左侧) + HFSS 2026.1 全波 S 参数响应 (右侧)</p>
  <div class="toolbar">
    <span id="summary-bar">已审: 0 / 15</span>
    <button onclick="exportVerdicts()">导出审核结果文本 (复制)</button>
  </div>
  {''.join(cards_html)}
<script>
const KEY = 'rfdesignbench_v2_review_20261201';
const state = JSON.parse(localStorage.getItem(KEY) || '{{}}');
function updateBar() {{
  const done = Object.values(state).filter(v => v && v.verdict).length;
  document.getElementById('summary-bar').textContent = `已审: ${{done}} / 15`;
}}
document.querySelectorAll('.verdict-box').forEach(box => {{
  const cid = box.dataset.cid;
  const saved = state[cid] || {{}};
  box.querySelectorAll('input[type=radio]').forEach(r => {{
    if (r.value === saved.verdict) r.checked = true;
    r.addEventListener('change', () => {{
      state[cid] = {{ ...(state[cid] || {{}}), verdict: r.value }};
      localStorage.setItem(KEY, JSON.stringify(state));
      updateBar();
    }});
  }});
}});
document.querySelectorAll('.comment-input').forEach(inp => {{
  const cid = inp.dataset.cid;
  if (state[cid] && state[cid].comment) inp.value = state[cid].comment;
  inp.addEventListener('input', () => {{
    state[cid] = {{ ...(state[cid] || {{}}), comment: inp.value }};
    localStorage.setItem(KEY, JSON.stringify(state));
  }});
}});
function exportVerdicts() {{
  const lines = Object.entries(state).map(([k, v]) => `${{k}}: ${{v.verdict || 'PENDING'}} | ${{v.comment || ''}}`);
  navigator.clipboard?.writeText(lines.join('\\n'));
  alert(lines.join('\\n') || '尚无记录');
}}
updateBar();
</script>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return {"html_path": str(html_path), "fig_dir": str(fig_dir), "items": items}


if __name__ == "__main__":
    out = generate_review_pack()
    print(json.dumps(out, ensure_ascii=False, indent=2))
