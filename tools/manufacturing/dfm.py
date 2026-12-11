"""嘉立创双面高频板 DFM 检查。

数据口径（重要）：
- 厂家公布能力与项目工程余量严格分开，阈值只从 YAML 引用，不在代码里复制数值；
- ``FAIL`` 表示违反已知的厂家能力，直接阻断仿真/下单；
- ``NEEDS_CONFIRMATION`` 表示公开资料无法确认（库存、实际 stackup、特殊工艺），
  必须由人显式确认，不能当成可加工；
- ``WARNING`` 表示接近限值或属于未建模的工艺细节，允许继续，但记录风险。

DFM 只判断可制造性，不替代电磁仿真。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = ROOT / "hub" / "standards" / "JLCPCB_RFDesignBench_DFM_v0_1.yaml"

SEVERITY_ORDER = {"PASS": 0, "WARNING": 1, "NEEDS_CONFIRMATION": 2, "FAIL": 3}
GATE_BY_STATUS = {
    "PASS": "allow",
    "WARNING": "allow",
    "NEEDS_CONFIRMATION": "confirm",
    "FAIL": "block",
}
VIA_OBSERVABLES = {
    "min_drill_mm",
    "min_via_pad_inner_mm",
    "min_via_pad_outer_mm",
    "min_hole_to_hole_mm",
}
_EPS = 1e-9
_DEFAULT_PROFILE = "wilkinson_3p5"


def load_rules(path: Path | str | None = None) -> dict[str, Any]:
    rules_path = Path(path) if path else DEFAULT_RULES_PATH
    with rules_path.open("r", encoding="utf-8") as fh:
        rules = yaml.safe_load(fh)
    required = ("fabrication_limits", "engineering_recommendations_not_vendor_guarantees", "dfm_rules")
    if not isinstance(rules, dict) or any(key not in rules for key in required):
        raise ValueError(f"DFM 规则文件格式不正确（缺少 {required}）: {rules_path}")
    rules["_path"] = str(rules_path)
    return rules


def resolve_path(document: dict[str, Any], dotted: str | None) -> Any:
    """解析 ``a.b.0`` 形式的引用；列表下标也走同一套语法。"""
    if not dotted:
        return None
    node: Any = document
    for part in str(dotted).split("."):
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict):
            if part not in node:
                raise KeyError(f"DFM 规则引用不存在: {dotted}（缺少 {part}）")
            node = node[part]
        else:
            raise KeyError(f"DFM 规则引用无法继续解析: {dotted}")
    return node


def _check(
    check_id: str,
    title: str,
    status: str,
    observed: Any,
    limit: Any,
    message: str,
    *,
    rule: str = "",
    authority: str = "",
    applicable: bool = True,
    impact: str = "",
    official: Any = None,
    recommended: Any = None,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "title": title,
        "status": status,
        "observed": observed,
        "limit": limit,
        "official": official,
        "recommended": recommended,
        "rule": rule,
        "authority": authority,
        "applicable": applicable,
        "message": message,
        "impact": impact,
    }


def _fmt(value: Any, unit: str = "mm") -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f} {unit}"


def _evaluate_numeric(
    spec: dict[str, Any],
    observed: float | None,
    *,
    official: float,
    recommended: float | None,
    applicable: bool = True,
) -> dict[str, Any]:
    """按 min/max 比较；边界值视为满足。未提供的几何量不算 PASS。"""
    title = spec.get("title", spec["id"])
    rule = spec.get("rule", "min")
    limit_text = _fmt(official)
    if recommended is not None:
        limit_text += f"（建议 ≥ {float(recommended):.3f} mm）" if rule == "min" else f"（建议 ≤ {float(recommended):.3f} mm）"

    if not applicable:
        return _check(spec["id"], title, "PASS", None, limit_text,
                      "本设计无该特征，规则不适用。", rule=rule,
                      authority="not_applicable", applicable=False,
                      official=official, recommended=recommended)
    if observed is None:
        return _check(spec["id"], title, "NEEDS_CONFIRMATION", None, limit_text,
                      "缺少必需几何量，无法判断可制造性。", rule=rule,
                      authority="missing_geometry", applicable=True,
                      official=official, recommended=recommended)
    value = float(observed)
    if not math.isfinite(value):
        return _check(spec["id"], title, "FAIL", str(value), limit_text,
                      "几何量包含 NaN/Inf。", rule=rule, authority="invalid_geometry",
                      official=official, recommended=recommended)
    if rule == "min":
        if value < official - _EPS:
            status = spec.get("severity_below_official", "FAIL")
            msg = f"{_fmt(value)} 低于厂家下限 {_fmt(official)}。"
            authority = "official"
        elif recommended is not None and value < float(recommended) - _EPS:
            status = spec.get("severity_below_recommended", "WARNING")
            msg = f"{_fmt(value)} 满足厂家下限 {_fmt(official)}，但低于项目建议余量 {_fmt(recommended)}。"
            authority = "recommended"
        else:
            status = "PASS"
            msg = f"{_fmt(value)} 满足项目建议余量 {_fmt(recommended or official)}。"
            authority = "recommended" if recommended is not None else "official"
    elif rule == "max":
        if value > official + _EPS:
            status = spec.get("severity_above_official", "FAIL")
            msg = f"{_fmt(value)} 超过厂家上限 {_fmt(official)}。"
            authority = "official"
        elif recommended is not None and value > float(recommended) + _EPS:
            status = "WARNING"
            msg = f"{_fmt(value)} 超过项目建议上限 {_fmt(recommended)}。"
            authority = "recommended"
        else:
            status = "PASS"
            msg = f"{_fmt(value)} 在厂家上限 {_fmt(official)} 内。"
            authority = "official"
    else:
        raise ValueError(f"未知 DFM 规则类型: {rule}")

    return _check(
        spec["id"], title, status, round(value, 4), limit_text,
        msg, rule=rule, authority=authority, applicable=True,
        impact=spec.get("impact", ""), official=official, recommended=recommended,
    )


def _profile_for(design: dict[str, Any], rules: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    profiles = rules.get("project_profiles") or {}
    profile_id = design.get("profile_id") or (next(iter(profiles)) if len(profiles) == 1 else _DEFAULT_PROFILE)
    profile = profiles.get(profile_id)
    if profile is None:
        raise ValueError(f"DFM 找不到项目 profile: {profile_id}")
    return profile_id, profile


def _confirmation(rules: dict[str, Any], key: str) -> dict[str, Any]:
    return (rules.get("dfm_confirmations") or {}).get(key, {})


def check_design(
    design: dict[str, Any],
    rules_path: Path | str | None = None,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """检查一个设计是否满足嘉立创双面高频板约束。

    ``design`` 结构::

        {
          "profile_id": "wilkinson_3p5",              # 可选，缺省用唯一 profile
          "substrate": {material, layers, copper_oz, dielectric_height_mm,
                        finished_board_thickness_mm, stackup_confirmed,
                        surface_finish, solder_mask},
          "geometry": {min_trace_width_mm, min_trace_spacing_mm,
                       min_edge_clearance_mm, board_width_mm, board_height_mm,
                       vias: [{drill_mm, pad_inner_mm, pad_outer_mm, hole_to_hole_mm}]},
          "process": {impedance_control_requested}
        }
    """
    rules = rules or load_rules(rules_path)
    profile_id, profile = _profile_for(design, rules)
    sub = design.get("substrate", {}) or {}
    geo = design.get("geometry", {}) or {}
    proc = design.get("process", {}) or {}
    vias = list(geo.get("vias") or [])

    checks: list[dict[str, Any]] = []

    def min_field(names: list[str]) -> float | None:
        values = [float(v) for v in (geo.get(n) for n in names) if v is not None]
        return min(values) if values else None

    observed_map = {
        "min_trace_width_mm": geo.get("min_trace_width_mm"),
        "min_trace_spacing_mm": geo.get("min_trace_spacing_mm"),
        "min_edge_clearance_mm": geo.get("min_edge_clearance_mm"),
        "min_drill_mm": min_field(["min_drill_mm"]) if vias else None,
        "min_via_pad_inner_mm": min_field(["min_via_pad_inner_mm"]) if vias else None,
        "min_via_pad_outer_mm": min_field(["min_via_pad_outer_mm"]) if vias else None,
        "min_hole_to_hole_mm": min_field(["min_hole_to_hole_mm"]) if vias else None,
        "board_width_mm": geo.get("board_width_mm"),
        "board_height_mm": geo.get("board_height_mm"),
    }

    for spec in rules.get("dfm_rules") or []:
        key = spec.get("observable")
        official = resolve_path(rules, spec.get("official_path"))
        recommended = resolve_path(rules, spec.get("recommended_path"))
        if official is None:
            raise ValueError(f"DFM 规则 {spec['id']} 的 official_path 未解析出阈值")
        checks.append(
            _evaluate_numeric(
                spec,
                observed_map.get(key),
                official=float(official),
                recommended=None if recommended is None else float(recommended),
                applicable=not (key in VIA_OBSERVABLES and not vias),
            )
        )

    # ---- 板材服务覆盖范围：超出公开服务范围时只能“待确认”，不能当成可加工 ----
    rogers = (rules.get("materials") or {}).get("rogers", {})
    service_layers = rogers.get("standard_high_frequency_service_layers")
    service_oz = rogers.get("finished_copper_oz_published")
    layers = sub.get("layers")
    checks.append(_check(
        "copper_layers", "铜层数",
        "PASS" if service_layers is not None and layers == service_layers else "NEEDS_CONFIRMATION",
        layers, service_layers,
        f"{layers} 层与公开高频双面服务一致。" if service_layers is not None and layers == service_layers
        else "公开 Rogers 高频服务为双面板；多层混压必须单独确认。",
        rule="equals", authority="official", official=service_layers,
    ))
    copper_oz = sub.get("copper_oz")
    checks.append(_check(
        "copper_weight", "铜厚",
        "PASS" if service_oz is not None and copper_oz == service_oz else "NEEDS_CONFIRMATION",
        copper_oz, service_oz,
        f"{copper_oz} oz 与公开高频板服务一致。" if service_oz is not None and copper_oz == service_oz
        else "公开高频板服务为 1 oz；其他铜厚需单独确认。",
        rule="equals", authority="official", official=service_oz,
    ))

    # 介质厚度：只能确认“接近某个历史档位”，不能据此声称可加工。
    dielectric = sub.get("dielectric_height_mm")
    laminate_options = [float(x) for x in (rogers.get("historical_core_or_laminate_thickness_mm") or [])]
    near_option = None
    if dielectric is not None and laminate_options:
        near_option = min(laminate_options, key=lambda v: abs(v - float(dielectric)))
    near = near_option is not None and abs(near_option - float(dielectric)) <= 0.02
    stackup_confirmed = bool(sub.get("stackup_confirmed", False))
    if stackup_confirmed and near:
        dielectric_status = "PASS"
        dielectric_msg = (
            f"{dielectric} mm 已随完整 stackup 确认（接近历史板材档 {near_option} mm）；"
            "注意介质厚度不是成品板厚。"
        )
    elif stackup_confirmed:
        dielectric_status = "NEEDS_CONFIRMATION"
        dielectric_msg = (
            f"介质厚度 {dielectric} mm 不在历史公开档 {laminate_options} 内；"
            "即使 stackup 已标为确认，仍需厂家书面确认该芯板可供货。"
        )
    else:
        dielectric_status = "NEEDS_CONFIRMATION"
        dielectric_msg = (
            f"{dielectric} mm 接近历史板材档 {near_option} mm；介质厚度不是成品板厚，"
            "必须确认实际型号与 stackup。" if near else
            f"介质厚度 {dielectric} mm 不在历史公开档 {laminate_options} 内；需厂家确认能否供货。"
        )
    checks.append(_check(
        "dielectric_thickness", "介质芯板厚度",
        dielectric_status,
        dielectric, laminate_options, dielectric_msg,
        rule="membership", authority="official" if dielectric_status == "PASS" else "confirmation",
        official=laminate_options,
    ))

    # 成品板厚：未提供或未确认时不能判定可加工。
    conf = _confirmation(rules, "stackup_finished_thickness")
    finished = sub.get("finished_board_thickness_mm")
    confirmed = bool(sub.get("stackup_confirmed", False))
    if finished is not None and confirmed:
        status, msg = "PASS", f"成品板厚 {finished} mm 已由厂家确认。"
    else:
        status = conf.get("severity", "NEEDS_CONFIRMATION")
        msg = conf.get("message", "成品板厚与介质厚度映射必须确认。")
        msg += f" 当前成品板厚={finished if finished is not None else '未提供'}，stackup_confirmed={confirmed}。"
    checks.append(_check(
        "stackup_finished_thickness", conf.get("title", "成品板厚与介质厚度映射"),
        status, finished, "厂家确认", msg, rule="presence", authority="confirmation",
    ))

    # Dk 口径提示：设计值与数据手册测试条件不同，属于可解释性信息。
    design_dk = sub.get("design_dk", (profile.get("substrate") or {}).get("design_dk"))
    datasheet_dk = (profile.get("substrate") or {}).get("datasheet_dk_10ghz")
    if design_dk is not None and datasheet_dk is not None and abs(float(design_dk) - float(datasheet_dk)) > 0.02:
        checks.append(_check(
            "dk_basis", "介电常数取值口径", "WARNING",
            design_dk, datasheet_dk,
            f"仿真使用 Dk={design_dk}（设计值），数据手册 10 GHz 规范为 {datasheet_dk}；两者测试条件不同，"
            "中心频率需按实际板材批次验证。",
            rule="info", authority="model_limitation",
        ))

    # 阻抗管控：双面高频板不保证，设计不能依赖厂家 ±10%。
    conf = _confirmation(rules, "impedance_control")
    requested = bool(proc.get("impedance_control_requested", False))
    checks.append(_check(
        "impedance_control", conf.get("title", "高频双面板阻抗管控"),
        conf.get("severity_needs_confirmation", "NEEDS_CONFIRMATION") if requested
        else conf.get("severity_warning", "WARNING"),
        requested, None, conf.get("message", "双面高频板阻抗管控未获保证。"),
        rule="bool", authority="official",
    ))

    # 未建模的工艺细节：不阻断，但必须留在记录里。
    conf = _confirmation(rules, "surface_finish_modeled")
    finish = (sub.get("surface_finish") or "").upper()
    checks.append(_check(
        "surface_finish_modeled", conf.get("title", "表面处理未建模"),
        conf.get("severity", "WARNING"), finish or None,
        rogers.get("finish_listed") or "ENIG", conf.get("message", "表面处理未建模。"),
        rule="info", authority="model_limitation",
    ))
    conf = _confirmation(rules, "solder_mask_modeled")
    checks.append(_check(
        "solder_mask_modeled", conf.get("title", "阻焊未建模"),
        conf.get("severity", "WARNING"), sub.get("solder_mask"),
        rogers.get("mask_color_listed") or "green", conf.get("message", "阻焊未建模。"),
        rule="info", authority="model_limitation",
    ))

    conf = _confirmation(rules, "line_width_tolerance")
    tol_pct = (rules.get("published_generic_tolerances") or {}).get("trace_width_pct")
    checks.append(_check(
        "line_width_tolerance", conf.get("title", "线宽公差敏感性"),
        conf.get("severity", "WARNING"), tol_pct, f"±{tol_pct}%",
        (conf.get("message", "线宽公差需做扰动实验。")
         + f" 设计扰动建议: {((rules.get('engineering_recommendations_not_vendor_guarantees') or {}).get('evaluate_width_variation_pct'))}"),
        rule="info", authority="official",
    ))

    counts = {key: 0 for key in SEVERITY_ORDER}
    for item in checks:
        if not item["applicable"]:
            continue
        counts[item["status"]] = counts.get(item["status"], 0) + 1

    overall = "PASS"
    for status in ("FAIL", "NEEDS_CONFIRMATION", "WARNING"):
        if counts.get(status, 0):
            overall = status
            break

    profile_sub = profile.get("substrate") or {}
    material = {
        "profile_id": profile_id,
        "grade": profile.get("laminate_brand_and_exact_grade", sub.get("material")),
        "dielectric_height_mm": sub.get("dielectric_height_mm", profile_sub.get("dielectric_height_mm")),
        "design_dk": design_dk,
        "datasheet_dk": datasheet_dk,
        "loss_tangent": profile_sub.get("loss_tangent_10ghz"),
        "copper_thickness_um": sub.get("copper_thickness_um", profile_sub.get("copper_thickness_um")),
        "layers": layers,
        "copper_oz": copper_oz,
        "surface_finish": sub.get("surface_finish"),
        "solder_mask": sub.get("solder_mask"),
        "finished_board_thickness_mm": finished,
        "stackup_confirmed": confirmed,
        "notes": profile.get("notes") or [],
    }

    return {
        "status": overall,
        "gate": GATE_BY_STATUS[overall],
        "checks": checks,
        "counts": counts,
        "rules_version": rules.get("schema_version"),
        "rules_path": rules.get("_path"),
        "profile_id": profile_id,
        "scope": (
            f"{rules.get('vendor', '嘉立创 PCB')} 双面高频板参考能力"
            f"（profile={rules.get('profile_id')}，status={rules.get('status')}）；"
            "不是下单承诺，实际选项以厂家审核为准。"
        ),
        "material": material,
        "sources": rules.get("sources") or {},
    }


def format_summary(result: dict[str, Any]) -> str:
    """终端一行摘要，便于日志检索。"""
    counts = result.get("counts", {})
    failed = [c["title"] for c in result.get("checks", []) if c.get("status") == "FAIL"]
    pending = [c["title"] for c in result.get("checks", []) if c.get("status") == "NEEDS_CONFIRMATION"]
    line = (
        f"DFM {result.get('status')} (gate={result.get('gate')}) "
        f"FAIL={counts.get('FAIL', 0)} "
        f"NEEDS_CONFIRMATION={counts.get('NEEDS_CONFIRMATION', 0)} "
        f"WARNING={counts.get('WARNING', 0)}"
    )
    if failed:
        line += " | 违规: " + ", ".join(failed)
    if pending:
        line += " | 待确认: " + ", ".join(pending)
    return line
