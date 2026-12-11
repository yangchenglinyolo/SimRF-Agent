"""从真实仿真产物生成自包含 Physics Feedback Workspace。"""

from __future__ import annotations

import argparse
import cmath
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.agent import protocol

ROOT = Path(__file__).resolve().parents[2]
TRACE_MAPS = {
    "power_divider": {"S11": (0, 0), "S21": (1, 0), "S31": (2, 0), "S23": (1, 2)},
    "coupler": {
        "S11": (0, 0), "S21": (1, 0), "S31": (2, 0),
        "S41": (3, 0), "S23": (1, 2),
    },
    "filter": {"S11": (0, 0), "S21": (1, 0)},
}
COLORS = ("#57d6ff", "#ffca68", "#8ef0b3", "#ff7f9f", "#c6a0ff", "#f5f5f5")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _task_for(observation: dict[str, Any]) -> dict[str, Any]:
    task_id = observation.get("task_id") or (observation.get("design") or {}).get("task_id")
    path = ROOT / "benchmarks" / "tasks" / f"{task_id}.json"
    return _read_json(path, {"task_id": task_id, "ports": len(observation.get("ports") or [])})


def _load_points(observation: dict[str, Any], ports: int) -> list[dict[str, Any]]:
    artifacts = observation.get("artifacts") or {}
    result_json = artifacts.get("result_json")
    if result_json and Path(result_json).is_file():
        result = _read_json(Path(result_json), {})
        return result.get("points") or []
    touchstone = artifacts.get("touchstone")
    if touchstone and Path(touchstone).is_file():
        from validation.independent_sparam_checker import parse_touchstone

        data = parse_touchstone(Path(touchstone), ports)
        return [
            {"freq_GHz": float(freq), "s": [list(row) for row in matrix]}
            for freq, matrix in zip(data.freqs, data.matrices)
        ]
    return []


def _simulation_dir(run_dir: Path, observation: dict[str, Any]) -> Path:
    artifacts = observation.get("artifacts") or {}
    if artifacts.get("run_dir"):
        return Path(artifacts["run_dir"])
    if artifacts.get("result_json"):
        return Path(artifacts["result_json"]).parent.parent
    if artifacts.get("touchstone"):
        return Path(artifacts["touchstone"]).parent
    return run_dir


def _complex(value: Any) -> complex:
    if isinstance(value, complex):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return complex(float(value[0]), float(value[1]))
    return complex(value)


def _db(value: complex) -> float:
    return 20.0 * math.log10(max(abs(value), 1e-12))


def _curve_series(
    observation: dict[str, Any], points: list[dict[str, Any]], device: str,
) -> dict[str, Any]:
    traces = TRACE_MAPS.get(device, TRACE_MAPS["power_divider"])
    series = {}
    for label, (row, col) in traces.items():
        values = []
        for point in points:
            if row < len(point["s"]) and col < len(point["s"][row]):
                values.append([float(point["freq_GHz"]), _db(_complex(point["s"][row][col]))])
        series[label] = values
    return {
        "round": observation.get("round"),
        "stage": observation.get("stage"),
        "simulator": observation.get("simulator"),
        "backend": observation.get("backend"),
        "fidelity": observation.get("fidelity"),
        "design_hash": (observation.get("design") or {}).get("design_hash"),
        "revision": (observation.get("design") or {}).get("revision"),
        "device": device,
        "status": observation.get("status"),
        "series_db": series,
    }


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else "—"))


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (float, int)):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return _esc(value)


def _status_badge(status: Any) -> str:
    value = str(status or "UNKNOWN")
    css = value.lower().replace("_", "-")
    return f'<span class="badge {css}">{_esc(value)}</span>'


def _xy(
    freq: float, value: float, x0: float, y0: float, width: float, height: float,
    fmin: float, fmax: float, vmin: float, vmax: float,
) -> tuple[float, float]:
    x = x0 + (freq - fmin) / (fmax - fmin) * width
    clipped = min(max(value, vmin), vmax)
    y = y0 + (vmax - clipped) / (vmax - vmin) * height
    return round(x, 2), round(y, 2)


def _line_plot(
    series: dict[str, list[list[float]]],
    *,
    title: str,
    subtitle: str,
    band: list[float],
    linear: bool = False,
) -> str:
    width, height = 920, 300
    x0, y0, plot_w, plot_h = 64, 48, 824, 205
    freqs = [p[0] for values in series.values() for p in values]
    if not freqs:
        return f'<section class="panel"><h2>{_esc(title)}</h2><p>无有效曲线数据。</p></section>'
    fmin, fmax = min(freqs), max(freqs)
    if linear:
        vmax = max(p[1] for values in series.values() for p in values)
        vmax = max(vmax * 1.1, 1e-6)
        vmin = 0.0
        ticks = [vmin + (vmax - vmin) * i / 4 for i in range(5)]
    else:
        vmin, vmax = -60.0, 0.0
        ticks = [-60, -50, -40, -30, -20, -10, 0]
    parts = [
        f'<section class="panel plot-panel"><h2>{_esc(title)}</h2>',
        f'<p class="subtitle">{_esc(subtitle)}</p>',
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f'<rect x="{x0}" y="{y0}" width="{plot_w}" height="{plot_h}" class="plot-bg"/>',
    ]
    if len(band) == 2:
        bx0, _ = _xy(band[0], vmin, x0, y0, plot_w, plot_h, fmin, fmax, vmin, vmax)
        bx1, _ = _xy(band[1], vmin, x0, y0, plot_w, plot_h, fmin, fmax, vmin, vmax)
        parts.append(f'<rect x="{bx0}" y="{y0}" width="{bx1-bx0}" height="{plot_h}" class="band"/>')
    for tick in ticks:
        _, y = _xy(fmin, tick, x0, y0, plot_w, plot_h, fmin, fmax, vmin, vmax)
        parts.append(f'<line x1="{x0}" y1="{y}" x2="{x0+plot_w}" y2="{y}" class="grid"/>')
        parts.append(f'<text x="{x0-9}" y="{y+4}" class="axis" text-anchor="end">{tick:.3g}</text>')
    for index in range(5):
        freq = fmin + (fmax - fmin) * index / 4
        x, _ = _xy(freq, vmin, x0, y0, plot_w, plot_h, fmin, fmax, vmin, vmax)
        parts.append(f'<text x="{x}" y="{y0+plot_h+22}" class="axis" text-anchor="middle">{freq:.3f}</text>')
    legend = []
    for index, (label, values) in enumerate(series.items()):
        if not values:
            continue
        color = COLORS[index % len(COLORS)]
        coords = [
            _xy(p[0], p[1], x0, y0, plot_w, plot_h, fmin, fmax, vmin, vmax)
            for p in values
        ]
        points = " ".join(f"{x},{y}" for x, y in coords)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        lx = x0 + index * 150
        legend.append(f'<line x1="{lx}" y1="278" x2="{lx+22}" y2="278" stroke="{color}" stroke-width="2"/>')
        legend.append(f'<text x="{lx+28}" y="282" class="legend">{_esc(label)}</text>')
    parts.extend(legend)
    unit = "线性 |ΔS|" if linear else "dB（低于 -60 dB 仅显示为 -60）"
    parts.append(f'<text x="{x0}" y="18" class="axis">{_esc(unit)}</text>')
    parts.append('</svg></section>')
    return "".join(parts)


def _gap_plot(curves: list[dict[str, Any]], raw_points: dict[int, list[dict[str, Any]]], band: list[float]) -> str:
    hfss = next((c for c in curves if c.get("simulator") == "hfss" and c.get("physics_available")), None)
    if hfss is None:
        return '<section class="panel"><h2>ADS–HFSS Model Gap</h2><p class="subtitle">尚无同版本双环境数据，不生成差异曲线。</p></section>'
    candidates = [
        c for c in curves
        if c.get("simulator") == "ads" and c.get("design_hash") == hfss.get("design_hash")
        and int(c.get("round") or 0) < int(hfss.get("round") or 0)
    ]
    if not candidates:
        return '<section class="panel"><h2>ADS–HFSS Model Gap</h2><p class="subtitle">没有相同 design_hash 的 ADS 前置结果。</p></section>'
    ads = max(candidates, key=lambda c: int(c.get("round") or 0))
    ads_by_freq = {round(p[0], 9): p[1] for p in raw_points[int(ads["round"])]}
    series: dict[str, list[list[float]]] = {}
    for label, ads_values in ads["series_db"].items():
        del ads_values
        series[label] = []
    traces = TRACE_MAPS.get(str(hfss.get("device")), TRACE_MAPS["power_divider"])
    for freq, hfss_point in raw_points[int(hfss["round"])]:
        key = round(freq, 9)
        if key not in ads_by_freq:
            continue
        ads_point = ads_by_freq[key]
        for label, (row, col) in traces.items():
            delta = abs(_complex(hfss_point["s"][row][col]) - _complex(ads_point["s"][row][col]))
            series[label].append([freq, delta])
    subtitle = f"HFSS round {hfss['round']} − ADS round {ads['round']} · design_hash={str(hfss['design_hash'])[:16]}"
    return _line_plot(series, title="ADS–HFSS Model Gap", subtitle=subtitle, band=band, linear=True)


def _parameter_table(design: dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{_esc(key)}</td><td>{_fmt(value, 6)}</td></tr>"
        for key, value in (design.get("parameters") or {}).items()
    )
    return f'<table><tbody>{rows}</tbody></table>'


def _metric_table(observation: dict[str, Any]) -> str:
    rows = []
    for name, item in (observation.get("raw_metrics") or {}).items():
        passed = item.get("passed")
        status = "PASS" if passed else "FAIL"
        if item.get("role") == "record":
            status = "RECORD"
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{_fmt(item.get('value'))}</td>"
            f"<td>{_fmt(item.get('limit'))}</td><td>{_status_badge(status)}</td></tr>"
        )
    return (
        '<table><thead><tr><th>指标</th><th>实测值</th><th>限值</th><th>状态</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def _timeline(events: list[dict[str, Any]]) -> str:
    rows = []
    for event in events:
        kind = event.get("event")
        if kind not in {"initialized", "action", "design_revision", "preview", "simulation", "vcc", "finished", "evaluator_mismatch"}:
            continue
        detail = ""
        if kind == "preview":
            detail = f"rev {event.get('revision')} · {event.get('stage')} · {event.get('preview_path')}"
        elif kind == "simulation":
            obs = event.get("observation") or {}
            detail = f"{obs.get('backend') or obs.get('simulator')} · {obs.get('stage')} · {obs.get('status')}"
        elif kind == "design_revision":
            detail = f"rev {event.get('parent_revision')} → {event.get('revision')} · {_esc(event.get('source'))}"
        elif kind == "action":
            action = event.get("action") or {}
            detail = str(action.get("reason") or action.get("strategy") or event.get("reason") or "")
        elif kind == "vcc":
            record = event.get("vcc") or {}
            detail = f"{record.get('decision')} · source={record.get('decision_source')}"
        elif kind == "finished":
            verdict = event.get("verdict") or {}
            detail = f"{verdict.get('status')} · {verdict.get('reason')}"
        else:
            detail = str(event.get("reason") or event.get("source") or "")
        rows.append(
            f"<tr><td>{_fmt(event.get('elapsed_s'), 2)} s</td><td>{_esc(kind)}</td><td>{_esc(detail)}</td></tr>"
        )
    return (
        '<table><thead><tr><th>耗时</th><th>事件</th><th>Action → Observation → Revision</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def _relative_link(run_dir: Path, raw: Any, label: str) -> str:
    if not raw:
        return ""
    path = Path(str(raw))
    try:
        href = path.relative_to(run_dir).as_posix()
    except ValueError:
        return f'<span class="path">{_esc(raw)}</span>'
    return f'<a href="{html.escape(href)}" target="_blank">{_esc(label)}</a>'


def _design_flow(run_dir: Path, observations: list[dict[str, Any]], verdict: dict[str, Any]) -> str:
    latest = observations[-1]
    design = verdict.get("design") or latest.get("design") or {}
    vcc = latest.get("vcc") or {}
    ads = next((obs for obs in observations if obs.get("simulator") == "ads"), None)
    hfss = next((obs for obs in observations if obs.get("simulator") == "hfss"), None)
    preview_link = _relative_link(run_dir, vcc.get("preview_path"), "打开本版 VCC 预览")
    design_link = _relative_link(run_dir, (latest.get("artifacts") or {}).get("design"), "DesignSpec")
    hfss_link = _relative_link(run_dir, (latest.get("artifacts") or {}).get("touchstone"), "真实 S 参数")
    hfss_state = f"{hfss.get('solver_status')} / {hfss.get('status')}" if hfss else "NOT_RUN"
    if hfss and hfss.get("reason"):
        hfss_state += f" · {hfss['reason']}"
    stages = [
        ("01", "理论设计 / DesignSpec", f"rev {design.get('revision')} · hash {str(design.get('design_hash'))[:12]}", design_link),
        ("02", "可视预览与 VCC", f"{vcc.get('decision')} · source={vcc.get('decision_source')}", preview_link),
        ("03", "ADS 求解与修正", f"{ads.get('solver_status')} / {ads.get('status')}" if ads else "本 HFSS 单环境基准未运行 ADS", ""),
        ("04", "HFSS 全波求解", hfss_state, hfss_link),
        ("05", "独立 Benchmark", str(verdict.get("status") or latest.get("status")), "冻结判据与独立复核"),
    ]
    cards = "".join(
        f'<div class="flow-step"><b>{number}</b><strong>{_esc(title)}</strong><span>{_esc(state)}</span><em>{link}</em></div>'
        for number, title, state, link in stages
    )
    return (
        '<section class="panel design-flow"><h2>可视化设计流程</h2>'
        '<p class="subtitle">DesignSpec、预览、审批和仿真均由同一 design_hash 关联；图像为 '
        'SVG_CONCEPT / UNVERIFIED_GEOMETRY，真实结果只来自求解器产物。</p>'
        f'<div class="flow-grid">{cards}</div></section>'
    )


def _html(run_dir: Path, data: dict[str, Any]) -> str:
    observations = data["observations"]
    latest = observations[-1]
    verdict = data.get("verdict") or {}
    design = verdict.get("design") or latest.get("design") or {}
    task = data["task"]
    band = (task.get("frequency_plan") or {}).get("band_GHz") or []
    plots = []
    for curve in data["curves"]:
        plots.append(_line_plot(
            curve["series_db"],
            title=f"Round {curve['round']} · {str(curve['backend']).upper()} · {curve['stage']}",
            subtitle=f"rev {curve['revision']} · {curve['status']} · hash={str(curve['design_hash'])[:16]}",
            band=band,
        ))
    plots.append(_gap_plot(data["curves"], data["raw_points"], band))
    actions = verdict.get("parameter_changes") or []
    action_html = "".join(
        f'<details open><summary>Round {a.get("round")} · {_esc(a.get("source"))} · {_esc(a.get("strategy"))}</summary>'
        f'<p>{_esc(a.get("reason"))}</p><pre>{_esc(json.dumps(a.get("changes"), ensure_ascii=False, indent=2))}</pre></details>'
        for a in actions
    ) or '<p class="subtitle">本轮没有 Agent 参数修改。</p>'
    manufacturing = latest.get("manufacturing") or protocol.manufacturing_assessment(latest)
    evidence_links = []
    for name, item in (latest.get("evidence", {}).get("files") or {}).items():
        if item.get("exists"):
            evidence_links.append(f'<li>{_relative_link(run_dir, item.get("path"), name)}</li>')
    metric_delta = ((latest.get("physics_evidence") or {}).get("metric_delta") or {})
    delta_rows = "".join(
        f"<tr><td>{_esc(name)}</td><td>{_fmt(item.get('current'))}</td><td>{_fmt(item.get('other'))}</td>"
        f"<td>{_fmt(item.get('delta_current_minus_other'))}</td></tr>"
        for name, item in metric_delta.items()
    )
    delta_table = (
        '<table><thead><tr><th>指标</th><th>当前</th><th>另一环境</th><th>差值</th></tr></thead>'
        f'<tbody>{delta_rows}</tbody></table>' if delta_rows else '<p class="subtitle">最新观测无 Model Gap 指标。</p>'
    )
    vcc = latest.get("vcc") or {}
    status = verdict.get("status") or latest.get("status")
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Physics Feedback Workspace · {_esc(data['task_id'])}</title>
<style>
:root {{ color-scheme: dark; --bg:#07111a; --panel:#0e1d29; --line:#244154; --text:#e5eef4; --muted:#8ca5b5; --accent:#57d6ff; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif; }}
header {{ padding:22px 28px; background:linear-gradient(125deg,#102c3e,#07111a); border-bottom:1px solid var(--line); }}
h1 {{ margin:0 0 8px; font-size:22px; }} h2 {{ margin:0 0 10px; font-size:15px; color:#a9c9da; }} h3 {{ font-size:13px; color:#a9c9da; }}
.workspace {{ display:grid; grid-template-columns:280px minmax(0,1fr) 350px; gap:16px; padding:18px; align-items:start; }}
.column {{ display:grid; gap:16px; min-width:0; }} .panel {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; overflow:hidden; }}
.timeline {{ margin:0 18px 24px; }} .subtitle,.path {{ color:var(--muted); font-size:12px; word-break:break-all; }} .hash {{ font-family:Consolas,monospace; color:#ffdc9b; word-break:break-all; }}
.badge {{ display:inline-block; padding:1px 8px; border-radius:999px; border:1px solid #6b8291; font-size:11px; font-weight:600; }}
.badge.pass,.badge.completed,.badge.valid {{ color:#8ef0b3; border-color:#2b8b57; }} .badge.fail,.badge.invalid,.badge.blocked {{ color:#ff9dad; border-color:#a94452; }}
.badge.record,.badge.needs-confirmation {{ color:#ffca68; border-color:#aa7a25; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }} th,td {{ text-align:left; padding:7px 6px; border-bottom:1px solid #1a3445; vertical-align:top; }} th {{ color:#8faec0; }}
.plot-panel svg {{ width:100%; height:auto; }} .plot-bg {{ fill:#09151f; stroke:#2b4658; }} .band {{ fill:#173d46; opacity:.55; }} .grid {{ stroke:#1d3545; stroke-width:1; }} .axis,.legend {{ fill:#8ca5b5; font-size:11px; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#09151f; border:1px solid #1d3545; border-radius:8px; padding:10px; font-size:11px; }}
details {{ margin:8px 0; }} summary {{ cursor:pointer; color:#b7d4e3; }} a {{ color:#6cdcff; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
.warning {{ border-left:4px solid #d59b38; padding:10px 12px; background:#2b2417; color:#f1d49b; margin-top:12px; }}
.design-flow {{ margin:18px 18px 0; }} .flow-grid {{ display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; }}
.flow-step {{ border:1px solid var(--line); border-radius:9px; padding:12px; display:grid; gap:5px; background:#0a1823; }}
.flow-step b {{ color:var(--accent); }} .flow-step strong {{ font-size:12px; }} .flow-step span {{ color:var(--muted); font-size:11px; word-break:break-word; }} .flow-step em {{ font-size:11px; font-style:normal; }}
ul {{ padding-left:18px; }} @media(max-width:1250px) {{ .workspace {{ grid-template-columns:250px minmax(0,1fr); }} .right {{ grid-column:1/-1; grid-template-columns:1fr 1fr; }} .flow-grid {{ grid-template-columns:repeat(3,minmax(0,1fr)); }} }}
@media(max-width:820px) {{ .workspace {{ grid-template-columns:1fr; }} .right {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header><h1>Physics Feedback Workspace {_status_badge(status)}</h1>
<div>{_esc(data['task_id'])} · {len(observations)} 次真实仿真 · design revision {_esc(design.get('revision'))}</div>
<div class="hash">{_esc(design.get('design_hash'))}</div>
<div class="warning">仿真评价与制造状态分离：当前 DFM={_esc(manufacturing.get('dfm_status'))}，manufacturing={_esc(manufacturing.get('status'))}。DFM 确认不等于可制造性 PASS。</div>
</header>
{_design_flow(run_dir, observations, verdict)}
<main class="workspace">
<aside class="column left">
<section class="panel"><h2>DesignSpec</h2><p>ID：{_esc(design.get('design_id'))}<br/>Revision：{_esc(design.get('revision'))}<br/>Fidelity：{_esc(latest.get('fidelity'))}</p>{_parameter_table(design)}</section>
<section class="panel"><h2>设计版本</h2><pre>{_esc(json.dumps(verdict.get('design_history') or [design], ensure_ascii=False, indent=2))}</pre></section>
<section class="panel"><h2>L0 证据索引</h2><ul>{''.join(evidence_links)}</ul><p class="subtitle">Touchstone/结果文件、日志、哈希均来自实际运行。</p></section>
</aside>
<section class="column center">{''.join(plots)}
<section class="panel"><h2>同版本指标差</h2>{delta_table}</section></section>
<aside class="column right">
<section class="panel"><h2>FeedbackPacket · L1/L2</h2><p>{_esc(latest.get('schema'))} · {_esc(latest.get('solver_status'))} / {_esc(latest.get('data_validity'))} / {_esc(latest.get('evaluation_status'))}</p>{_metric_table(latest)}<p class="subtitle">剩余预算：{_esc(json.dumps(latest.get('remaining_budget'), ensure_ascii=False))}</p></section>
<section class="panel"><h2>Agent 动作</h2>{action_html}</section>
<section class="panel"><h2>VCC / DFM</h2><p>decision={_esc(vcc.get('decision'))}<br/>source={_esc(vcc.get('decision_source'))}<br/>DFM acknowledged={_esc(vcc.get('dfm_acknowledged'))}</p><p>{_relative_link(run_dir, vcc.get('preview_path'), '打开本版可视化预览')}</p><p class="subtitle">auto/skip 均不是 human；NEEDS_CONFIRMATION 不作为制造通过。</p></section>
</aside></main>
<section class="panel timeline"><h2>Action → Observation → Revision 时间线</h2>{_timeline(data['events'])}</section>
</body></html>"""


def build_workspace(run_dir: Path | str) -> dict[str, Any]:
    """补齐协议记录并生成工作区；原始 observation 和 S 参数文件保持不变。"""
    run_dir = Path(run_dir).resolve()
    paths = sorted(run_dir.glob("*_observation.json"))
    if not paths and (run_dir / "feedback_packet.json").exists():
        paths = [run_dir / "feedback_packet.json"]
    if not paths:
        raise FileNotFoundError(f"没有找到 observation: {run_dir}")
    verdict = _read_json(run_dir / "verdict.json")
    baseline = _read_json(run_dir / "baseline_config.json", {})
    seed = ((baseline or {}).get("resolved") or {}).get("seed")
    observations = []
    curves = []
    raw_points: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    protocol_files = []
    for path in paths:
        original = _read_json(path)
        task = _task_for(original)
        sim_dir = _simulation_dir(run_dir, original)
        packet_path = sim_dir / "feedback_packet.json"
        job_path = sim_dir / "simulation_job.json"
        if packet_path.exists() and job_path.exists():
            obs = _read_json(packet_path)
        else:
            points = _load_points(original, int(task.get("ports") or 3))
            if points:
                original.setdefault("raw_evidence", {})["sweep_GHz"] = [
                    float(points[0]["freq_GHz"]), float(points[-1]["freq_GHz"]),
                ]
            obs, files = protocol.write_simulation_records(
                sim_dir,
                original,
                task=task,
                seed=seed,
                record_source="posthoc_from_observation",
            )
            protocol_files.append(files)
        obs["manufacturing"] = protocol.manufacturing_assessment(obs)
        points = _load_points(obs, int(task.get("ports") or 3))
        device = str(task.get("device") or "power_divider")
        curve = _curve_series(obs, points, device)
        curve["physics_available"] = bool((obs.get("physics_evidence") or {}).get("available"))
        curves.append(curve)
        tuples = []
        for point in points:
            freq = float(point["freq_GHz"])
            tuples.append((freq, point))
        raw_points[int(obs.get("round") or 0)] = tuples
        observations.append(obs)
    task = _task_for(observations[-1])
    events = []
    trajectory = run_dir / "trajectory.jsonl"
    if trajectory.exists():
        events = [json.loads(line) for line in trajectory.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = {
        "schema": "rf_physics_workspace.v1",
        "generated_at": _now(),
        "run_dir": str(run_dir),
        "task_id": observations[-1].get("task_id"),
        "task": task,
        "verdict": verdict,
        "observations": observations,
        "curves": curves,
        "raw_points": raw_points,
        "events": events,
        "protocol_files": protocol_files,
    }
    # raw_points 是绘图中使用的复数数据引用；JSON 中保留同样的真实频点和矩阵。
    json_data = dict(data)
    json_data["raw_points"] = {
        str(key): [{"freq_GHz": freq, "s": point["s"]} for freq, point in values]
        for key, values in raw_points.items()
    }
    json_path = run_dir / "physics_workspace.json"
    html_path = run_dir / "physics_workspace.html"
    _write_json(json_path, json_data)
    html_path.write_text(_html(run_dir, data), encoding="utf-8")
    return {
        "schema": data["schema"],
        "task_id": data["task_id"],
        "observations": len(observations),
        "curves": len(curves),
        "protocol_backfills": len(protocol_files),
        "html": str(html_path),
        "json": str(json_path),
        "bytes": html_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_workspace(args.run_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
