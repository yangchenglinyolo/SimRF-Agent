"""生成自包含 HTML 设计预览（inline SVG，无外部依赖）。

预览的所有几何都从当前参数派生，禁止写死与设计不一致的图。
"""

from __future__ import annotations

import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.agent import design as design_mod

STATUS_COLORS = {
    "PASS": "#1f8f4e",
    "WARNING": "#c98a00",
    "NEEDS_CONFIRMATION": "#b35c00",
    "FAIL": "#c62828",
    "INVALID": "#6a1b9a",
    "VALID": "#1f8f4e",
    "FAIL_METRIC": "#c62828",
}
STATUS_LABELS = {
    "PASS": "通过",
    "WARNING": "警告",
    "NEEDS_CONFIRMATION": "待确认",
    "FAIL": "违反",
    "INVALID": "无效",
}


def _mapper(bounds: tuple[float, float, float, float], width: int, height: int,
            margin: int = 26):
    x0, y0, x1, y1 = bounds
    scale = min((width - 2 * margin) / (x1 - x0), (height - 2 * margin) / (y1 - y0))

    def m(x: float, y: float) -> tuple[float, float]:
        return (margin + (x - x0) * scale, height - margin - (y - y0) * scale)

    return m, scale


def _rect(m, x0: float, y0: float, x1: float, y1: float, **attrs) -> str:
    px0, py1 = m(x0, y0)
    px1, py0 = m(x1, y1)
    attr = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (
        f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{abs(px1 - px0):.2f}" '
        f'height="{abs(py1 - py0):.2f}" {attr}/>'
    )


def _text(x: float, y: float, content: str, size: int = 12, fill: str = "#e8eef2",
          anchor: str = "start", weight: str = "400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{html.escape(content)}</text>'
    )


def _dim_h(m, x0: float, x1: float, y: float, label: str) -> str:
    """水平尺寸线。"""
    p0 = m(x0, y)
    p1 = m(x1, y)
    mid = (p0[0] + p1[0]) / 2
    return (
        f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" '
        f'stroke="#8fb3c7" stroke-width="1" stroke-dasharray="3 3"/>'
        f'<line x1="{p0[0]:.1f}" y1="{p0[1] - 4:.1f}" x2="{p0[0]:.1f}" y2="{p0[1] + 4:.1f}" stroke="#8fb3c7"/>'
        f'<line x1="{p1[0]:.1f}" y1="{p1[1] - 4:.1f}" x2="{p1[0]:.1f}" y2="{p1[1] + 4:.1f}" stroke="#8fb3c7"/>'
        + _text(mid, p0[1] - 6, label, 11, "#b8d3e2", "middle")
    )


def _dim_v(m, y0: float, y1: float, x: float, label: str) -> str:
    p0 = m(x, y0)
    p1 = m(x, y1)
    mid = (p0[1] + p1[1]) / 2
    return (
        f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" '
        f'stroke="#8fb3c7" stroke-width="1" stroke-dasharray="3 3"/>'
        + _text(p0[0] + 6, mid, label, 11, "#b8d3e2", "start")
    )


def _port_marker(m, x: float, y: float, name: str, width: float) -> str:
    px, py = m(x, y)
    half = width / 2
    top = m(x, y + half)
    bot = m(x, y - half)
    h = abs(bot[1] - top[1])
    return (
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#30d5c8"/>'
        f'<line x1="{px:.1f}" y1="{top[1]:.1f}" x2="{px:.1f}" y2="{bot[1]:.1f}" '
        f'stroke="#30d5c8" stroke-width="3"/>'
        + _text(px, top[1] - 6, f"{name} 50Ω", 12, "#7ff3e8", "middle", "600")
    )


def _layout_svg(layout: dict[str, Any], *, title: str, airbox: bool = False) -> str:
    board = layout["board"]
    bounds = (-12.0, -22.0, 40.0, 22.0) if airbox else (board["x0"], board["y0"], board["x1"], board["y1"])
    width, height = 760, 520
    m, scale = _mapper(bounds, width, height)
    parts = [
        f'<rect width="{width}" height="{height}" fill="#0b1620"/>',
        _text(14, 22, title, 13, "#9fc3d8", "start", "600"),
    ]
    if airbox:
        parts.append(_rect(m, bounds[0], bounds[1], bounds[2], bounds[3],
                           fill="none", stroke="#4d6d82", stroke_width="1.2",
                           stroke_dasharray="6 4"))
        parts.append(_text(*m(bounds[0] + 0.6, bounds[3] - 0.8), "辐射边界 / 空气盒",
                          11, "#6f93a8"))
    parts.append(_rect(m, board["x0"], board["y0"], board["x1"], board["y1"],
                       fill="#123f2f", stroke="#2f6b52", stroke_width="1.5"))
    for trace in layout["traces"]:
        parts.append(_rect(m, trace["x0"], trace["y0"], trace["x1"], trace["y1"],
                           fill="#d08a3e", stroke="#f0b066", stroke_width="0.7"))
    res = layout["resistor"]
    parts.append(_rect(m, res["x0"], res["y0"], res["x1"], res["y1"],
                       fill="#f3f4f6", stroke="#c62828", stroke_width="1.1"))
    rx, ry = m((res["x0"] + res["x1"]) / 2, (res["y0"] + res["y1"]) / 2)
    parts.append(_text(rx, ry + 3, f"{res['ohm']:.0f}Ω", 10, "#b71c1c", "middle", "700"))

    for port in layout["ports"]:
        parts.append(_port_marker(m, port["x"], port["y"], port["name"], port["width"]))

    # 关键尺寸标注
    p = layout["params"]
    parts.append(_dim_h(m, 0.0, p["input_len_mm"], -p["ysep_mm"] - 3.0,
                        f"输入线 {p['input_len_mm']:.2f} mm"))
    parts.append(_dim_h(m, layout["tee_x_mm"], layout["arm_end_x_mm"],
                        p["ysep_mm"] + 3.0, f"臂长 {layout['arm_len_mm']:.2f} mm"))
    parts.append(_dim_v(m, -p["ysep_mm"], p["ysep_mm"], p["board_x_mm"][1] - 1.2,
                        f"输出间距 {2 * p['ysep_mm']:.2f} mm"))
    parts.append(_text(14, height - 12,
                       f"线宽 W50={p['w50_mm']:.3f} mm，W70={p['w70_mm']:.3f} mm；"
                       f"比例尺 {scale:.1f} px/mm", 11, "#9fc3d8"))
    return f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def _topology_svg(layout: dict[str, Any]) -> str:
    """ADS 原理拓扑：端口—传输线—T 结—双臂—电阻。"""
    p = layout["params"]
    w, h = 760, 300
    y_in, y_top, y_bot = 150, 70, 230
    x_p1, x_tee, x_arm, x_p2 = 70, 280, 560, 700
    parts = [f'<rect width="{w}" height="{h}" fill="#0b1620"/>']
    parts.append(_text(14, 22, "ADS 原理拓扑（不按比例，参数与版图一致）", 13, "#9fc3d8", "start", "600"))
    parts += [
        f'<line x1="{x_p1}" y1="{y_in}" x2="{x_tee}" y2="{y_in}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_tee - 8}" y1="{y_top}" x2="{x_tee - 8}" y2="{y_bot}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_tee - 8}" y1="{y_top}" x2="{x_arm}" y2="{y_top}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_tee - 8}" y1="{y_bot}" x2="{x_arm}" y2="{y_bot}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_arm}" y1="{y_top}" x2="{x_p2}" y2="{y_top}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_arm}" y1="{y_bot}" x2="{x_p2}" y2="{y_bot}" stroke="#d08a3e" stroke-width="4"/>',
        f'<line x1="{x_arm}" y1="{y_top}" x2="{x_arm}" y2="{y_bot}" stroke="#c62828" stroke-width="2"/>',
        f'<rect x="{x_arm - 7}" y="{(y_top + y_bot) / 2 - 18}" width="14" height="36" fill="#f3f4f6" stroke="#c62828"/>',
    ]
    parts.append(_text(x_arm + 14, (y_top + y_bot) / 2 + 4,
                       f"R = {p['resistor_ohm']:.0f} Ω", 11, "#ff8a80"))
    labels = [
        (x_p1, y_in, "P1"),
        (x_p2, y_top, "P2"),
        (x_p2, y_bot, "P3"),
    ]
    for x, y, name in labels:
        parts.append(_text(x, y - 12, name, 13, "#7ff3e8", "middle", "700"))
        parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#30d5c8"/>')
    parts.append(_text((x_p1 + x_tee) / 2, y_in - 12,
                       f"MLIN W={p['w50_mm']:.3f} L={p['input_len_mm']:.2f} mm",
                       11, "#d7b98f", "middle"))
    parts.append(_text((x_tee + x_arm) / 2, y_top - 12,
                       f"MLIN W={p['w70_mm']:.3f} L={layout['arm_len_mm']:.2f} mm",
                       11, "#d7b98f", "middle"))
    parts.append(_text(x_tee + 8, y_in - 30, "MTEE", 11, "#d7b98f"))
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def _stackup_svg(material: dict[str, Any]) -> str:
    """层叠剖面：介质厚度是仿真值，成品板厚标为待确认。"""
    w, h = 760, 300
    x0, x1 = 90, 610
    grade = str(material.get("grade") or "Rogers RO4350B")
    dielectric = material.get("dielectric_height_mm", 0.762)
    layers = [
        ("空气 / 辐射边界", 26, 44, "#0b1620", "#4d6d82"),
        ("阻焊（绿色，未建模）", 18, 74, "#1c5b3a", "#2f8f5b"),
        ("铜箔 35 µm（顶层走线）", 22, 100, "#c67a35", "#f0b066"),
        (f"{grade} 介质 {dielectric} mm", 86, 128, "#2b4a3d", "#5f8f75"),
        ("铜箔 35 µm（地平面）", 22, 220, "#c67a35", "#f0b066"),
        ("阻焊（绿色，未建模）", 18, 248, "#1c5b3a", "#2f8f5b"),
    ]
    parts = [f'<rect width="{w}" height="{h}" fill="#0b1620"/>']
    parts.append(_text(14, 22, "层叠剖面（示意，非厂家已确认 stackup）", 13, "#9fc3d8", "start", "600"))
    for label, lh, y, fill, stroke in layers:
        parts.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{lh}" fill="{fill}" stroke="{stroke}"/>')
        parts.append(_text(x0 + 8, y + lh / 2 + 4, label, 11, "#e8eef2"))
    parts.append(_text(x1 + 12, 140, f"Dk={material.get('design_dk', 3.66)}（设计值）", 11, "#b8d3e2"))
    parts.append(_text(x1 + 12, 156, f"数据手册 Dk={material.get('datasheet_dk', 3.48)}", 11, "#b8d3e2"))
    parts.append(_text(x1 + 12, 172, f"tanδ={material.get('loss_tangent', 0.0037)}", 11, "#b8d3e2"))
    parts.append(_text(x1 + 12, 188,
                       f"{material.get('layers', 2)} 层 / {material.get('copper_oz', 1)} oz / "
                       f"{material.get('surface_finish', 'ENIG')}", 11, "#b8d3e2"))
    finished = material.get("finished_board_thickness_mm")
    finished_text = ("成品板厚 " + f"{finished} mm（未确认）") if finished is not None else "成品板厚：未确认"
    parts.append(_text(14, h - 14,
                       f"0.762 mm 是介质厚度，不是成品板厚；{finished_text}，须由厂家确认完整 stackup。",
                       11, "#e6b35c"))
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def _iso_svg(layout: dict[str, Any]) -> str:
    """简化等轴测：只表达板、铜层与端口位置。"""
    w, h = 760, 380
    board = layout["board"]
    bx, by = board["x1"] - board["x0"], board["y1"] - board["y0"]
    scale = min(520 / (bx + by), 240 / (0.5 * (bx + by)))
    ox, oy = 150, 290

    def iso(x: float, y: float, z: float = 0.0) -> tuple[float, float]:
        px = (x - board["x0"]) - (y - board["y0"]) * 0.0
        return (ox + (x - board["x0"]) * scale - (y - board["y0"]) * 0.35 * scale,
                oy - 0.20 * scale * (x - board["x0"]) - 0.20 * scale * (y - board["y0"]) - z * scale)

    def poly(points: list[tuple[float, float]], fill: str, stroke: str, width: float = 1.0) -> str:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'

    parts = [f'<rect width="{w}" height="{h}" fill="#0b1620"/>']
    parts.append(_text(14, 22, "简化 3D 等轴测（铜层与板框）", 13, "#9fc3d8", "start", "600"))
    top = [iso(board["x0"], board["y0"]), iso(board["x1"], board["y0"]),
           iso(board["x1"], board["y1"]), iso(board["x0"], board["y1"])]
    parts.append(poly(top, "#123f2f", "#2f6b52", 1.4))
    for trace in layout["traces"]:
        points = [iso(trace["x0"], trace["y0"]), iso(trace["x1"], trace["y0"]),
                  iso(trace["x1"], trace["y1"]), iso(trace["x0"], trace["y1"])]
        parts.append(poly(points, "#d08a3e", "#f0b066", 0.6))
    for port in layout["ports"]:
        x, y = iso(port["x"], port["y"])
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#30d5c8"/>')
        parts.append(_text(x, y - 8, port["name"], 11, "#7ff3e8", "middle", "600"))
    # 板厚侧面
    side = [iso(board["x0"], board["y0"]), iso(board["x1"], board["y0"]),
            iso(board["x1"], board["y0"], -0.8), iso(board["x0"], board["y0"], -0.8)]
    parts.append(poly(side, "#0d2f23", "#2f6b52", 1.0))
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def _status_chip(status: str) -> str:
    color = STATUS_COLORS.get(status, "#7f8c8d")
    label = STATUS_LABELS.get(status, status)
    return (
        f'<span class="chip" style="background:{color}22;border-color:{color};color:{color}">'
        f'{html.escape(label)} · {html.escape(status)}</span>'
    )


def _dfm_table(dfm: dict[str, Any] | None) -> str:
    if not dfm:
        return '<p class="muted">未执行 DFM 检查。</p>'

    def disp(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "是" if value else "否"
        return str(value)

    rows = []
    for item in dfm.get("checks", []):
        status = item.get("status", "")
        if item.get("applicable") is False:
            chip = ('<span class="chip" style="background:#7f8c8d22;border-color:#7f8c8d;'
                    'color:#7f8c8d">不适用</span>')
        else:
            chip = _status_chip(status)
        rows.append(
            "<tr>"
            f"<td>{chip}</td>"
            f"<td>{html.escape(str(item.get('title', '')))}</td>"
            f"<td>{html.escape(disp(item.get('observed')))}</td>"
            f"<td>{html.escape(disp(item.get('limit')))}</td>"
            f"<td>{html.escape(str(item.get('message', '')))}</td>"
            "</tr>"
        )
    return (
        f'<p>总体：{_status_chip(dfm.get("status", ""))} '
        f'<span class="muted">gate={html.escape(str(dfm.get("gate")))}，'
        f'rules={html.escape(str(dfm.get("rules_version")))}</span></p>'
        '<table><thead><tr><th>状态</th><th>检查项</th><th>实测</th><th>厂家/建议限值</th>'
        "<th>说明</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _param_table(params: dict[str, Any], previous: dict[str, Any] | None) -> str:
    rows = []
    for key, label in design_mod.PARAM_LABELS.items():
        value = params.get(key, design_mod.DEFAULT_PARAMS.get(key))
        if isinstance(value, list):
            value_text = ", ".join(f"{v:g}" for v in value)
        elif isinstance(value, (int, float)):
            value_text = f"{value:.4g}"
        else:
            value_text = str(value)
        delta = ""
        if previous is not None and key in previous:
            before = previous[key]
            if isinstance(before, (int, float)) and isinstance(value, (int, float)):
                diff = float(value) - float(before)
                if abs(diff) > 1e-9:
                    delta = f"{diff:+.4g}"
        rows.append(
            f"<tr><td>{html.escape(label)}</td><td><code>{html.escape(key)}</code></td>"
            f"<td>{html.escape(value_text)}</td><td>{html.escape(delta)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>参数</th><th>键</th><th>当前值</th><th>相对上一轮</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def _metric_table(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return '<p class="muted">本轮尚无仿真指标。</p>'
    rows = []
    for name, item in metrics.items():
        rows.append(
            "<tr>"
            f"<td>{html.escape(name)}</td><td>{item.get('value')}</td>"
            f"<td>{item.get('limit')}</td>"
            f"<td>{'满足' if item.get('passed') else '超限'}</td>"
            f"<td>{html.escape(item.get('role', ''))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>指标</th><th>值</th><th>限值</th><th>结论</th><th>角色</th></tr>"
        "</thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _svg_document(svg: str) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + svg


def _write_artifact(path: Path, text: str) -> dict[str, Any]:
    path.write_text(text, encoding="utf-8")
    data = path.read_bytes()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def write_manifest(
    preview_dir: Path,
    artifacts: dict[str, dict[str, Any]],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """为预览包写哈希清单；路径使用文件名，便于整体归档复验。

    清单按文件合并而不是覆盖：多轮 VCC 的 HTML/decision 都保留在同一个
    package manifest 中，最后一轮改动只会刷新同名文件的哈希。
    """
    path = preview_dir / "manifest.json"
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    merged_artifacts = dict(previous.get("artifacts") or {})
    merged_artifacts.update({
        name: {"sha256": item["sha256"], "bytes": item["bytes"]}
        for name, item in artifacts.items()
    })
    previous_extra = previous.get("extra") or {}
    rounds = list(previous_extra.get("rounds") or [])
    if extra and extra.get("round") is not None:
        entry = {key: extra.get(key) for key in ("round", "stage", "design_hash")}
        if entry not in rounds:
            rounds.append(entry)
    merged_extra = {**previous_extra, **(extra or {})}
    if rounds:
        merged_extra["rounds"] = rounds
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": dict(sorted(merged_artifacts.items())),
        "extra": merged_extra,
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "artifacts": {name: item["path"] for name, item in artifacts.items()}}


def refresh_manifest(preview_meta: dict[str, Any], *, extra_paths: list[Path] | None = None) -> dict[str, Any]:
    """在 VCC 写回决策后刷新清单，使 HTML/decision 的哈希都可复核。"""
    preview_dir = Path(preview_meta["path"]).parent
    artifacts: dict[str, dict[str, Any]] = {}
    for name, raw_path in (preview_meta.get("artifacts") or {}).items():
        path = Path(raw_path)
        if not path.exists():
            continue
        data = path.read_bytes()
        artifacts[path.name] = {
            "path": str(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    for path in extra_paths or []:
        path = Path(path)
        if path.exists():
            data = path.read_bytes()
            artifacts[path.name] = {
                "path": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
    return write_manifest(
        preview_dir,
        artifacts,
        extra={"round": preview_meta.get("round"), "stage": preview_meta.get("stage"),
               "design_hash": preview_meta.get("design_hash")},
    )


def generate_preview(
    params: dict[str, Any],
    *,
    run_dir: Path | str,
    round_index: int,
    stage: str,
    mode: str,
    limits: dict[str, float],
    dfm: dict[str, Any] | None = None,
    sim_settings: dict[str, Any] | None = None,
    previous_params: dict[str, Any] | None = None,
    last_metrics: dict[str, Any] | None = None,
    notes: str = "",
    design_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """写出 HTML + 独立 SVG + design_summary.json + manifest.json。"""
    run_dir = Path(run_dir)
    preview_dir = run_dir / "vcc"
    preview_dir.mkdir(parents=True, exist_ok=True)
    layout = design_mod.derive_layout(params)
    path = preview_dir / f"round_{round_index:02d}_{stage}_preview.html"
    generated_at = datetime.now(timezone.utc).isoformat()
    design = design_spec or {}
    payload = {
        "round": round_index,
        "stage": stage,
        "mode": mode,
        "params": params,
        "design_hash": design.get("design_hash"),
        "design_revision": design.get("revision"),
        "generated_at": generated_at,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    settings = sim_settings or {}
    material = (dfm or {}).get("material") or {}
    svg_texts = {
        "ads_schematic.svg": _topology_svg(layout),
        "ads_layout.svg": _layout_svg(layout, title="ADS 版图（含端口与电阻）"),
        "hfss_topview.svg": _layout_svg(layout, title="HFSS 顶视图", airbox=True),
        "cross_section.svg": _stackup_svg(material),
        "iso_3d.svg": _iso_svg(layout),
    }
    artifacts: dict[str, dict[str, Any]] = {
        name: _write_artifact(preview_dir / name, _svg_document(text))
        for name, text in svg_texts.items()
    }

    dfm_summary = None
    if dfm is not None:
        dfm_summary = {
            "status": dfm.get("status"),
            "gate": dfm.get("gate"),
            "counts": dfm.get("counts"),
            "rules_version": dfm.get("rules_version"),
            "rules_path": dfm.get("rules_path"),
            "profile_id": dfm.get("profile_id"),
            "material": dfm.get("material"),
            "sources": dfm.get("sources"),
            "checks": dfm.get("checks", []),
        }
    summary = {
        "design": design or None,
        "layout": layout,
        "dfm": dfm_summary,
        "limits": limits,
        "sim_settings": settings,
        "preview": {
            "round": round_index,
            "stage": stage,
            "mode": mode,
            "generated_at": generated_at,
            "digest": digest,
            "html": path.name,
        },
    }
    artifacts["design_summary.json"] = _write_artifact(
        preview_dir / "design_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
    )

    dfm_html = _dfm_table(dfm)
    limits_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value:g}</td>"
        f"<td>{'越小越好' if name in {'excess_il_db', 'split_ratio_error_db', 'phase_imbalance_deg'} else '越大越好'}</td></tr>"
        for name, value in limits.items()
    )
    settings_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in settings.items()
    )

    document = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>VCC · Wilkinson 3.5 GHz · 第 {round_index} 轮 · {html.escape(stage)}</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #08111a; color: #e8eef2;
       font: 14px/1.55 "Segoe UI", "Microsoft YaHei", sans-serif; }}
header {{ padding: 20px 28px; background: linear-gradient(120deg, #0d2536, #08111a);
         border-bottom: 1px solid #1d3a4d; }}
h1 {{ margin: 0 0 6px; font-size: 20px; }}
h2 {{ margin: 0 0 12px; font-size: 15px; color: #9fc3d8; letter-spacing: .04em; }}
main {{ padding: 22px 28px 48px; max-width: 1240px; margin: 0 auto; }}
section {{ background: #0d1b26; border: 1px solid #1d3a4d; border-radius: 10px;
           padding: 18px; margin-bottom: 18px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
@media (max-width: 980px) {{ .grid {{ grid-template-columns: 1fr; }} }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #17303f; vertical-align: top; }}
th {{ color: #8fb3c7; font-weight: 600; }}
code {{ color: #ffd79a; }}
.chip {{ display: inline-block; padding: 1px 8px; border: 1px solid; border-radius: 999px;
         font-size: 11px; white-space: nowrap; }}
.muted {{ color: #7f9aab; }}
.badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px;
          background: #123f2f; color: #7ff3e8; font-size: 12px; margin-left: 8px; }}
svg {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
.decision {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
.decision button {{ padding: 12px; border-radius: 8px; border: 1px solid #2b556d;
                    background: #10293a; color: #e8eef2; font-size: 14px; cursor: pointer; }}
.decision button.approve {{ border-color: #1f8f4e; }}
.decision button.revise {{ border-color: #c98a00; }}
.decision button.reject {{ border-color: #c62828; }}
textarea {{ width: 100%; min-height: 74px; margin-top: 12px; background: #081720;
            color: #e8eef2; border: 1px solid #2b556d; border-radius: 8px; padding: 10px; }}
pre {{ background: #081720; border: 1px solid #17303f; border-radius: 8px; padding: 10px;
       overflow: auto; font-size: 12px; }}
</style></head>
<body>
<header>
  <h1>Visual Confirmation Checkpoint · Wilkinson 3.5 GHz
    <span class="badge">{html.escape(mode)} · 第 {round_index} 轮 · {html.escape(stage)}</span></h1>
  <div class="muted">DesignSpec {html.escape(str(design.get("design_id", "—")))} ·
    revision {html.escape(str(design.get("revision", "—")))} ·
    hash {html.escape(str(design.get("design_hash", "—"))[:16])}</div>
  <div class="muted">预览哈希 {digest[:16]} · 生成于 {html.escape(generated_at)}</div>
</header>
<main>
  <section>
    <h2>1. 设计目标与判据</h2>
    <p>3.5 GHz 等分 Wilkinson 功分器；带内 [3.325, 3.675] GHz；全部硬指标满足才算 PASS，
       数据无效必须判 INVALID，不能把 INVALID 当成 FAIL。</p>
    <table><thead><tr><th>指标</th><th>冻结限值</th><th>方向</th></tr></thead>
      <tbody>{limits_rows}</tbody></table>
  </section>

  <section>
    <h2>2. 参数表</h2>
    {_param_table(params, previous_params)}
  </section>

  <section>
    <h2>3. ADS 原理拓扑</h2>
    {_topology_svg(layout)}
  </section>

  <div class="grid">
    <section><h2>4. 平面版图（ADS 侧）</h2>{_layout_svg(layout, title="ADS 版图（含端口与电阻）")}</section>
    <section><h2>5. HFSS 顶视图（含空气盒）</h2>{_layout_svg(layout, title="HFSS 顶视图", airbox=True)}</section>
  </div>

  <div class="grid">
    <section><h2>6. 层叠剖面</h2>{_stackup_svg((dfm or {}).get("material") or {})}</section>
    <section><h2>7. 简化 3D</h2>{_iso_svg(layout)}</section>
  </div>

  <div class="grid">
    <section>
      <h2>8. 拟执行仿真设置</h2>
      <table><tbody>{settings_rows}</tbody></table>
    </section>
    <section>
      <h2>9. 制造 DFM（嘉立创双面高频板）</h2>
      {dfm_html}
    </section>
  </div>

  <section>
    <h2>10. 上一轮指标</h2>
    {_metric_table(last_metrics)}
  </section>

  <section>
    <h2>11. 确认与批注</h2>
    <p class="muted">approve 才允许提交仿真；revise 填写参数修改，例如
      <code>w70_mm=0.93, arm_end_x_mm=22.4</code>；reject 终止本轮。</p>
    <div class="decision">
      <button class="approve" onclick="decide('approve')">Approve</button>
      <button class="revise" onclick="decide('revise')">Revise</button>
      <button class="reject" onclick="decide('reject')">Reject</button>
    </div>
    <textarea id="notes" placeholder="用户批注 / revise 参数…">{html.escape(notes)}</textarea>
    <pre id="decision-output">终端会记录决定；auto 模式将标记 decision_source=auto。</pre>
    <div id="decision-record">{_decision_placeholder()}</div>
  </section>
</main>
<script>
function decide(kind) {{
  const notes = document.getElementById('notes').value.trim();
  document.getElementById('decision-output').textContent =
    'decision=' + kind + (notes ? '\\nnotes=' + notes : '');
}}
</script>
</body></html>"""
    artifacts[path.name] = _write_artifact(path, document)
    manifest = write_manifest(
        preview_dir,
        artifacts,
        extra={
            "round": round_index,
            "stage": stage,
            "design_id": design.get("design_id"),
            "revision": design.get("revision"),
            "design_hash": design.get("design_hash"),
            "preview_digest": digest,
        },
    )
    return {
        "path": str(path),
        "sha256": digest,
        "html_sha256": artifacts[path.name]["sha256"],
        "round": round_index,
        "stage": stage,
        "generated_at": generated_at,
        "design": design or None,
        "design_id": design.get("design_id"),
        "revision": design.get("revision"),
        "design_hash": design.get("design_hash"),
        "artifacts": manifest["artifacts"],
        "manifest": manifest["path"],
        "manifest_sha256": manifest["sha256"],
    }


def _branchline_svg() -> str:
    """90° 分支线拓扑预览；不是 HFSS CAD 导出。"""
    return """<svg viewBox="0 0 700 470" xmlns="http://www.w3.org/2000/svg">
<rect width="700" height="470" fill="#091720"/><rect x="55" y="45" width="590" height="375" rx="10" fill="#102b36" stroke="#315466"/>
<text x="350" y="28" fill="#b9d9e8" text-anchor="middle">90° Branchline · 概念预览（非 CAD 导出）</text>
<g fill="#d5a84d" stroke="#ffe0a0" stroke-width="2">
<rect x="180" y="92" width="300" height="48"/><rect x="180" y="330" width="300" height="48"/>
<rect x="180" y="140" width="30" height="190"/><rect x="450" y="140" width="30" height="190"/>
<rect x="75" y="101" width="105" height="30"/><rect x="480" y="101" width="105" height="30"/>
<rect x="75" y="339" width="105" height="30"/><rect x="480" y="339" width="105" height="30"/>
</g>
<g fill="#dcecf4" font-size="16"><text x="90" y="88">P4 isolated</text><text x="490" y="88">P3 coupled</text>
<text x="90" y="400">P1 input</text><text x="490" y="400">P2 through</text>
<text x="330" y="122" text-anchor="middle">35.355 Ω · λg/4</text><text x="330" y="360" text-anchor="middle">35.355 Ω · λg/4</text>
<text x="202" y="245" text-anchor="middle" transform="rotate(-90 202 245)">50 Ω · λg/4</text>
<text x="458" y="245" text-anchor="middle" transform="rotate(90 458 245)">50 Ω · λg/4</text></g></svg>"""


def generate_branchline_preview(
    *,
    run_dir: Path | str,
    design_spec: dict[str, Any],
    task: dict[str, Any],
    dfm: dict[str, Any],
    sim_settings: dict[str, Any],
    mode: str,
    round_index: int = 1,
    stage: str = "hfss_baseline",
) -> dict[str, Any]:
    """生成分支线电桥 VCC 包，保留任务卡阻抗备注差异供审核。"""
    run_dir = Path(run_dir)
    preview_dir = run_dir / "vcc"
    preview_dir.mkdir(parents=True, exist_ok=True)
    path = preview_dir / f"round_{round_index:02d}_{stage}_preview.html"
    generated_at = datetime.now(timezone.utc).isoformat()
    params = design_spec.get("parameters") or {}
    payload = {
        "round": round_index, "stage": stage, "mode": mode,
        "design_hash": design_spec.get("design_hash"), "generated_at": generated_at,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    svg_texts = {
        "branchline_topview.svg": _branchline_svg(),
        "cross_section.svg": _stackup_svg(dfm.get("material") or {}),
    }
    artifacts = {
        name: _write_artifact(preview_dir / name, _svg_document(text))
        for name, text in svg_texts.items()
    }
    summary = {
        "design": design_spec,
        "dfm": dfm,
        "limits": task.get("limits"),
        "target_metrics": task.get("target_metrics"),
        "sim_settings": sim_settings,
        "topology_note": "3 dB 分支线模型采用 35.355 Ω 串联臂和 50 Ω 并联臂；冻结任务卡备注中的 70.7 Ω 未修改。",
        "preview": {"round": round_index, "stage": stage, "mode": mode,
                    "generated_at": generated_at, "digest": digest},
    }
    artifacts["design_summary.json"] = _write_artifact(
        preview_dir / "design_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
    )
    limits_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value}</td><td>{html.escape(str((task.get('roles') or {}).get(name)))}</td></tr>"
        for name, value in (task.get("limits") or {}).items()
    )
    settings_rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>"
        for key, value in sim_settings.items()
    )
    document = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/>
<title>VCC · 90° Branchline 3.5 GHz</title><style>
body{{margin:0;background:#08111a;color:#e8eef2;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1200px;margin:auto;padding:24px}}section{{background:#0d1b26;border:1px solid #1d3a4d;border-radius:10px;padding:18px;margin-bottom:18px}}h1{{font-size:22px}}h2{{font-size:16px;color:#9fc3d8}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:7px;border-bottom:1px solid #17303f;text-align:left;vertical-align:top}}svg{{width:100%;height:auto}}.muted{{color:#8aa5b5}}.warning{{color:#ffd38a}}.decision button{{padding:12px;margin-right:12px;background:#10293a;color:#e8eef2;border:1px solid #2b556d;border-radius:8px}}textarea{{width:100%;min-height:70px;background:#081720;color:#e8eef2}}@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>Visual Confirmation Checkpoint · 90° 分支线电桥</h1>
<p class="muted">revision {design_spec.get('revision')} · hash {html.escape(str(design_spec.get('design_hash')))} · mode={html.escape(mode)}</p>
<section><h2>1. 冻结目标</h2><p>3.5 GHz，P1 输入、P2 through、P3 coupled、P4 isolated；目标耦合 -3.0103 dB，相位差 90°。</p><table><tr><th>指标</th><th>限值</th><th>角色</th></tr>{limits_rows}</table></section>
<section><h2>2. 参数与阻抗口径</h2>{_param_table(params, None)}<p class="warning">任务卡备注含“50 Ω / 70.7 Ω”，但标准 3 dB 分支线及本 HFSS 几何为 35.355 Ω 串联臂 / 50 Ω 并联臂。此次不改冻结任务卡，差异显式保留。</p></section>
<section><h2>3. HFSS 顶视图预览</h2>{_branchline_svg()}</section>
<div class="grid"><section><h2>4. 层叠剖面</h2>{_stackup_svg(dfm.get('material') or {})}</section><section><h2>5. 求解设置</h2><table>{settings_rows}</table></section></div>
<section><h2>6. 制造 DFM</h2>{_dfm_table(dfm)}</section>
<section><h2>7. 确认与批注</h2><p class="muted">Approve / Revise / Reject 由终端记录；auto 不会伪装为 human。</p><div class="decision"><button onclick="decide('approve')">Approve</button><button onclick="decide('revise')">Revise</button><button onclick="decide('reject')">Reject</button></div><textarea id="notes"></textarea><pre id="decision-output">等待决策</pre><div id="decision-record">{_decision_placeholder()}</div></section>
</main><script>function decide(kind){{document.getElementById('decision-output').textContent='decision='+kind+'\\nnotes='+document.getElementById('notes').value;}}</script></body></html>"""
    artifacts[path.name] = _write_artifact(path, document)
    manifest = write_manifest(preview_dir, artifacts, extra={
        "round": round_index, "stage": stage,
        "design_id": design_spec.get("design_id"), "revision": design_spec.get("revision"),
        "design_hash": design_spec.get("design_hash"), "preview_digest": digest,
    })
    return {
        "path": str(path), "sha256": digest,
        "html_sha256": artifacts[path.name]["sha256"],
        "round": round_index, "stage": stage, "generated_at": generated_at,
        "design": design_spec, "design_id": design_spec.get("design_id"),
        "revision": design_spec.get("revision"), "design_hash": design_spec.get("design_hash"),
        "artifacts": manifest["artifacts"], "manifest": manifest["path"],
        "manifest_sha256": manifest["sha256"],
    }


def _filter_parameter_table(spec: dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td><code>{html.escape(str(key))}</code></td><td>{html.escape(str(value))}</td></tr>"
        for key, value in (spec.get("parameters") or {}).items()
    )
    return f"<table><thead><tr><th>DesignSpec 参数</th><th>当前值</th></tr></thead><tbody>{rows}</tbody></table>"


def _filter_schematic_svg(spec: dict[str, Any]) -> str:
    p = spec["parameters"]
    parts = [
        '<rect width="900" height="280" fill="#0b1620"/>',
        _text(18, 26, "三阶端耦合半波长谐振器 · 电路/耦合拓扑", 14, "#9fc3d8", weight="600"),
    ]
    xs = [105, 335, 565]
    resonator_width = 160
    for index, x in enumerate(xs, 1):
        parts.append(f'<rect x="{x}" y="118" width="{resonator_width}" height="44" fill="#d08a3e" stroke="#f0b066"/>')
        parts.append(_text(x + resonator_width / 2, 146, f"R{index} · λg/2", 13, "#17202a", "middle", "700"))
    parts.extend([
        '<line x1="28" y1="140" x2="88" y2="140" stroke="#d08a3e" stroke-width="7"/>',
        '<line x1="742" y1="140" x2="872" y2="140" stroke="#d08a3e" stroke-width="7"/>',
        _text(28, 112, "P1 input · 50Ω", 12, "#7ff3e8"),
        _text(872, 112, "P2 output · 50Ω", 12, "#7ff3e8", "end"),
        _text(76, 190, f"gext={p['external_gap_mm']} mm", 12, "#ffd38a", "middle"),
        _text(300, 190, f"g12={p['internal_gap_mm']} mm", 12, "#ffd38a", "middle"),
        _text(530, 190, f"g23={p['internal_gap_mm']} mm", 12, "#ffd38a", "middle"),
        _text(754, 190, f"gext={p['external_gap_mm']} mm", 12, "#ffd38a", "middle"),
        _text(450, 242, f"三个谐振器长度均为 {p['resonator_length_mm']} mm；宽度 {p['resonator_width_mm']} mm", 12, "#b8d3e2", "middle"),
    ])
    return '<svg viewBox="0 0 900 280" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def _filter_topview_svg(spec: dict[str, Any], *, title: str, airbox: bool = False) -> str:
    geometry = spec["derived_geometry"]
    layout = geometry["preview_layout"]
    board = layout["board"]
    outer = geometry["airbox_mm"]
    bounds = (outer[0], outer[1], outer[3], outer[4]) if airbox else (
        board["x0"] - 1.5, board["y0"] - 3.0, board["x1"] + 1.5, board["y1"] + 3.0
    )
    width, height = 1000, 430
    m, scale = _mapper(bounds, width, height, margin=44)
    parts = [f'<rect width="{width}" height="{height}" fill="#0b1620"/>']
    parts.append(_text(18, 26, title, 14, "#9fc3d8", weight="600"))
    if airbox:
        parts.append(_rect(m, outer[0], outer[1], outer[3], outer[4], fill="none",
                           stroke="#4d6d82", stroke_width="1.2", stroke_dasharray="6 4"))
        parts.append(_text(*m(outer[0] + 0.5, outer[4] - 0.6), "Radiation / AirBox", 11, "#6f93a8"))
    parts.append(_rect(m, board["x0"], board["y0"], board["x1"], board["y1"],
                       fill="#123f2f", stroke="#2f6b52", stroke_width="1.5"))
    for trace in layout["traces"]:
        parts.append(_rect(m, trace["x0"], trace["y0"], trace["x1"], trace["y1"],
                           fill="#d08a3e", stroke="#f0b066", stroke_width="0.7"))
        parts.append(_text(*m((trace["x0"] + trace["x1"]) / 2, 1.8), trace["name"], 11,
                           "#e8eef2", "middle"))
    for port in layout["ports"]:
        parts.append(_port_marker(m, port["x"], port["y"], port["name"], port["width"]))
    p = spec["parameters"]
    parts.append(_dim_h(m, 0.0, p["resonator_length_mm"], -3.0,
                        f"R1 = {p['resonator_length_mm']:.3f} mm"))
    parts.append(_text(18, height - 13,
                       f"gext={p['external_gap_mm']} mm · gint={p['internal_gap_mm']} mm · "
                       f"比例尺 {scale:.1f} px/mm · SVG_CONCEPT / UNVERIFIED_GEOMETRY",
                       11, "#e6b35c"))
    return f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"


def generate_filter_preview(
    *,
    run_dir: Path | str,
    design_spec: dict[str, Any],
    task: dict[str, Any],
    dfm: dict[str, Any],
    sim_settings: dict[str, Any],
    mode: str,
    round_index: int = 1,
    stage: str = "hfss_baseline",
) -> dict[str, Any]:
    """生成与 HFSS 共用 DesignSpec 几何的滤波器 VCC 预览包。"""
    run_dir = Path(run_dir)
    preview_dir = run_dir / "vcc"
    preview_dir.mkdir(parents=True, exist_ok=True)
    path = preview_dir / f"round_{round_index:02d}_{stage}_preview.html"
    generated_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "round": round_index, "stage": stage, "mode": mode,
        "design_hash": design_spec.get("design_hash"), "generated_at": generated_at,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    layout = design_spec["derived_geometry"]["preview_layout"]
    svg_texts = {
        "filter_schematic.svg": _filter_schematic_svg(design_spec),
        "filter_layout.svg": _filter_topview_svg(design_spec, title="ADS Layout / 微带版图"),
        "filter_topview.svg": _filter_topview_svg(design_spec, title="HFSS 顶视几何", airbox=True),
        "cross_section.svg": _stackup_svg(dfm.get("material") or {}),
        "iso_3d.svg": _iso_svg(layout),
    }
    artifacts = {
        name: _write_artifact(preview_dir / name, _svg_document(text))
        for name, text in svg_texts.items()
    }
    summary = {
        "design": design_spec, "dfm": dfm, "limits": task.get("limits"),
        "sim_settings": sim_settings,
        "source": "SVG_CONCEPT", "geometry_status": "UNVERIFIED_GEOMETRY",
        "preview": {"round": round_index, "stage": stage, "mode": mode,
                    "generated_at": generated_at, "digest": digest},
    }
    artifacts["design_summary.json"] = _write_artifact(
        preview_dir / "design_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
    )
    limits_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value}</td><td>{html.escape(str((task.get('roles') or {}).get(name)))}</td></tr>"
        for name, value in (task.get("limits") or {}).items()
    )
    settings_rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>"
        for key, value in sim_settings.items()
    )
    document = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"/>
<title>VCC · 3.5 GHz 三阶带通滤波器</title><style>
body{{margin:0;background:#08111a;color:#e8eef2;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1240px;margin:auto;padding:24px}}section{{background:#0d1b26;border:1px solid #1d3a4d;border-radius:10px;padding:18px;margin-bottom:18px}}h1{{font-size:22px}}h2{{font-size:16px;color:#9fc3d8}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:7px;border-bottom:1px solid #17303f;text-align:left;vertical-align:top}}svg{{width:100%;height:auto}}.muted{{color:#8aa5b5}}.warning{{color:#ffd38a}}code{{color:#ffd79a}}.decision button{{padding:12px;margin-right:12px;background:#10293a;color:#e8eef2;border:1px solid #2b556d;border-radius:8px}}textarea{{width:100%;min-height:70px;background:#081720;color:#e8eef2}}@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>Visual Confirmation Checkpoint · 三阶端耦合带通滤波器</h1>
<p class="muted">revision {design_spec.get('revision')} · hash {html.escape(str(design_spec.get('design_hash')))} · mode={html.escape(mode)}</p>
<p class="warning"><b>SVG_CONCEPT / UNVERIFIED_GEOMETRY：</b>以下图形由 DesignSpec 派生，不是 AEDT CAD 导出，不代表已创建或验证求解器几何。</p>
<section><h2>1. 冻结目标</h2><p>中心 3.5 GHz；通带 3.325–3.675 GHz；P1 input、P2 output；完整扫频 2–6 GHz / 401 点。指标阈值只读取冻结任务卡。</p><table><tr><th>指标</th><th>限值</th><th>角色</th></tr>{limits_rows}</table></section>
<section><h2>2. DesignSpec 参数</h2>{_filter_parameter_table(design_spec)}</section>
<section><h2>3. 电路与耦合拓扑</h2>{_filter_schematic_svg(design_spec)}</section>
<section><h2>4. ADS Layout / 参数化微带版图</h2>{_filter_topview_svg(design_spec, title='ADS Layout / 微带版图')}</section>
<section><h2>5. HFSS 顶视图与空气盒</h2>{_filter_topview_svg(design_spec, title='HFSS 顶视几何', airbox=True)}</section>
<div class="grid"><section><h2>6. 材料层叠剖面</h2>{_stackup_svg(dfm.get('material') or {})}</section><section><h2>7. 简化 3D</h2>{_iso_svg(layout)}</section></div>
<section><h2>8. 求解设置</h2><table>{settings_rows}</table></section>
<section><h2>9. 制造 DFM</h2>{_dfm_table(dfm)}</section>
<section><h2>10. 确认与批注</h2><p class="muted">Approve / Revise / Reject 由终端记录；auto 不会伪装为 human。DFM 待确认只放行流程，不等于制造通过。</p><div class="decision"><button onclick="decide('approve')">Approve</button><button onclick="decide('revise')">Revise</button><button onclick="decide('reject')">Reject</button></div><textarea id="notes"></textarea><pre id="decision-output">等待决策</pre><div id="decision-record">{_decision_placeholder()}</div></section>
</main><script>function decide(kind){{document.getElementById('decision-output').textContent='decision='+kind+'\\nnotes='+document.getElementById('notes').value;}}</script></body></html>"""
    artifacts[path.name] = _write_artifact(path, document)
    manifest = write_manifest(preview_dir, artifacts, extra={
        "round": round_index, "stage": stage,
        "design_id": design_spec.get("design_id"), "revision": design_spec.get("revision"),
        "design_hash": design_spec.get("design_hash"), "preview_digest": digest,
        "source": "SVG_CONCEPT", "geometry_status": "UNVERIFIED_GEOMETRY",
    })
    return {
        "path": str(path), "sha256": digest,
        "html_sha256": artifacts[path.name]["sha256"],
        "round": round_index, "stage": stage, "generated_at": generated_at,
        "design": design_spec, "design_id": design_spec.get("design_id"),
        "revision": design_spec.get("revision"), "design_hash": design_spec.get("design_hash"),
        "artifacts": manifest["artifacts"], "manifest": manifest["path"],
        "manifest_sha256": manifest["sha256"],
    }


def _decision_placeholder() -> str:
    return '<p class="muted">决策记录待写入（decision_source 只能是 human 或 auto）。</p>'


def apply_decision(path: Path | str, record: dict[str, Any]) -> None:
    """把最终决策写回 HTML，明确标注 human/auto。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    decision = record.get("decision")
    source = record.get("decision_source")
    notes = record.get("notes") or "—"
    color = {"approve": "#1f8f4e", "revise": "#c98a00", "reject": "#c62828",
             "blocked": "#6a1b9a"}.get(decision, "#7f8c8d")
    block = (
        '<h3 style="margin:14px 0 6px;font-size:14px;">已记录决策</h3>'
        f'<p><span class="chip" style="background:{color}22;border-color:{color};color:{color}">'
        f'{html.escape(str(decision))}</span> '
        f'<span class="muted">decision_source={html.escape(str(source))} · '
        f'{html.escape(str(record.get("timestamp", "")))}</span></p>'
        f'<pre>{html.escape(json.dumps({k: record.get(k) for k in ("decision", "decision_source", "dfm_status", "dfm_acknowledged", "dfm_acknowledgement_source", "notes", "patch", "reason")}, ensure_ascii=False, indent=2))}</pre>'
    )
    text = text.replace(_decision_placeholder(), block)
    path.write_text(text, encoding="utf-8")
