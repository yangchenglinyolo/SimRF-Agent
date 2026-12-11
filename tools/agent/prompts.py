"""LLM prompt 构造：把冻结任务、DesignSpec 与真实 observation 组织成可审计输入。

原则：
- 只喂真实数据；没有仿真结果时明确写“无仿真数据”，不让模型编造指标；
- Level raw / structured / physics 的差别只体现在 observation 载荷，不改变判据；
- 要求模型输出单个 JSON 对象，patch 只允许出现在可编辑参数白名单内；
- INVALID 是环境/数据问题，提示模型必须停止而不是改几何。
"""

from __future__ import annotations

import json
from typing import Any

from tools.agent import design as design_mod
from tools.agent import feedback as feedback_mod

SYSTEM_PROMPT = """你是射频/微波工程领域的自主设计 agent，负责优化一个 3.5 GHz 等分 Wilkinson 微带功分器。

必须遵守：
1. 只使用用户消息中给出的真实任务、DesignSpec、仿真 observation 和历史记录；绝对不要编造 S 参数、指标或仿真结论。
2. 输出必须是一个 JSON 对象，不要 markdown、不要代码围栏、不要额外解释。
3. status=PASS 时停止；status=INVALID 表示仿真/数据无效，必须停止，禁止据此修改几何。
4. 只允许修改 editable_parameters 中列出的参数，且必须在给定 [min, max] 内；不要修改板框、端口位置或未列出的键。
5. 每轮优先做最小必要修改，避免在相邻轮次来回震荡；修改理由必须引用 observation 中的具体指标或峰值位置。
6. 你不能运行任何工具、不能读写文件、不能请求新的仿真；你只输出下一轮设计建议。
7. 你的物理判断要区分“数据无效”和“性能不达标”：INVALID 不是 FAIL。
8. 新模型线宽 w50_mm/w70_mm 必须为 0.1 mm 的整数倍；禁止建议百分之一毫米调宽。每个量化候选必须重新仿真。

输出动作格式：
- 修改：{"action":"modify","patch":{全部可编辑参数},"reason":"引用证据的简短理由","strategy":"策略标签","confidence":0到1}
- 停止：{"action":"stop","patch":{全部可编辑参数（可复制当前值）},"reason":"停止原因","strategy":"none","confidence":0到1}
patch 必须给出完整参数向量；未修改的参数必须复制当前值，不能省略。
"""


def _limits_text(task: dict[str, Any]) -> str:
    limits = task.get("limits") or {}
    roles = task.get("roles") or {}
    lines = []
    for name, value in limits.items():
        direction = "越小越好" if name in {
            "excess_il_db", "split_ratio_error_db", "phase_imbalance_deg"
        } else "越大越好"
        lines.append(f"- {name}: 限值 {value}, {direction}, 角色 {roles.get(name, 'hard')}")
    return "\n".join(lines)


def task_brief(task: dict[str, Any]) -> str:
    fp = task.get("frequency_plan") or {}
    return (
        f"任务: {task.get('task_id')} / {task.get('device')} / {task.get('subtype')} 等分\n"
        f"中心频率: {fp.get('center_GHz')} GHz\n"
        f"判据频带: {fp.get('band_GHz')} GHz\n"
        f"仿真扫频: {fp.get('simulation_GHz')} GHz, 至少 {fp.get('grid_points_min')} 点\n"
        f"端口: P1 输入，P2/P3 输出；隔离度只取 P2-P3；参考阻抗 50 ohm\n"
        f"冻结判据（不得修改）:\n{_limits_text(task)}\n"
        "PASS 需要全部 hard 指标与 FBW 满足；phase_imbalance 是 soft 指标；"
        "INVALID 只表示数据无效，不等同于性能 FAIL。"
    )


def design_context(design_spec: dict[str, Any] | None,
                   params: dict[str, Any],
                   observation: dict[str, Any] | None = None) -> str:
    layout = design_mod.derive_layout(params)
    spec = design_spec or {}
    editable = (observation or {}).get("editable_parameters") or {
        key: {"value": float(params.get(key, design_mod.DEFAULT_PARAMS[key])),
              "min": lo, "max": hi,
              "unit": feedback_mod.PARAM_UNITS.get(key, ""),
              "label": design_mod.PARAM_LABELS.get(key, key)}
        for key, (lo, hi) in design_mod.EDITABLE_BOUNDS.items()
    }
    substrate = spec.get("substrate") or {}
    return (
        "===== 当前 DesignSpec =====\n"
        f"design_id={spec.get('design_id')} revision={spec.get('revision')} "
        f"design_hash={spec.get('design_hash')}\n"
        f"参数: {json.dumps(params, ensure_ascii=False)}\n"
        f"可编辑参数与边界: {json.dumps(editable, ensure_ascii=False)}\n"
        "派生几何（mm）:\n"
        f"- tee_x_mm={layout['tee_x_mm']}, arm_len_mm={layout['arm_len_mm']:.4f}, "
        f"arm_end_x_mm={layout['arm_end_x_mm']}, out_start_x_mm={layout['out_start_x_mm']:.4f}\n"
        f"- 70.7 ohm 臂宽 w70_mm={params.get('w70_mm')}, "
        f"50 ohm 线宽 w50_mm={params.get('w50_mm')}\n"
        f"- 隔离电阻 {params.get('resistor_ohm')} ohm，位于两输出臂之间\n"
        f"基板: {json.dumps(substrate, ensure_ascii=False)}\n"
        "几何关系：arm_len_mm = arm_end_x_mm - tee_x_mm + w70_mm/2；"
        "修改臂长必须换算回 arm_end_x_mm，并保持输出端口比臂端至少远 1 mm。\n"
        "设计参考：70.7 ohm 四分之一波长臂在 3.5 GHz 约为 12–13 mm；"
        "隔离零点频率随臂长近似按 L ∝ 1/f 移动。"
    )


def observation_payload(observation: dict[str, Any],
                        feedback_level: str) -> dict[str, Any]:
    design = observation.get("design") or {}
    payload: dict[str, Any] = {
        "status": observation.get("status"),
        "reason": observation.get("reason"),
        "simulator": observation.get("simulator"),
        "stage": observation.get("stage"),
        "round": observation.get("round"),
        "feedback_level": feedback_level,
        "design": {
            "design_id": design.get("design_id"),
            "revision": design.get("revision"),
            "design_hash": design.get("design_hash"),
            "parameter_hash": design.get("parameter_hash"),
            "parameters": design.get("parameters"),
            "derived_geometry": design.get("derived_geometry"),
        },
        "metrics": observation.get("raw_metrics"),
        "violations": observation.get("violations"),
        "bandwidth": observation.get("bandwidth"),
        "nulls": observation.get("nulls"),
        "center_snapshot": observation.get("center_snapshot"),
        "remaining_budget": observation.get("remaining_budget"),
        "dfm": observation.get("dfm"),
        "vcc": observation.get("vcc"),
        "raw_evidence": {
            key: value for key, value in (observation.get("raw_evidence") or {}).items()
            if key != "s_parameters_csv"
        },
        "point_count": observation.get("point_count"),
        "elapsed_s": observation.get("elapsed_s"),
    }
    raw = observation.get("raw_evidence") or {}
    if feedback_level == "raw" and raw.get("s_parameters_csv"):
        payload["raw_s_parameters_csv"] = raw["s_parameters_csv"]
    if feedback_level == "physics":
        payload["physics_evidence"] = observation.get("physics_evidence")
    return payload


def history_digest(history: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
    rows = []
    for observation in history[-limit:]:
        design = observation.get("design") or {}
        metrics = observation.get("raw_metrics") or {}
        rows.append({
            "round": observation.get("round"),
            "simulator": observation.get("simulator"),
            "stage": observation.get("stage"),
            "revision": design.get("revision"),
            "status": observation.get("status"),
            "metrics": {
                name: {"value": item.get("value"), "limit": item.get("limit"),
                       "passed": item.get("passed")}
                for name, item in metrics.items()
            },
            "nulls": observation.get("nulls"),
            "action": {
                "patch": (observation.get("patch") or {}),
                "reason": (observation.get("action") or {}).get("reason"),
                "strategy": (observation.get("action") or {}).get("strategy"),
            } if observation.get("action") else None,
        })
    return rows


def output_schema() -> dict[str, Any]:
    """动作 JSON schema；patch 必须是完整参数向量，兼容严格结构化输出。"""
    editable_keys = list(design_mod.EDITABLE_BOUNDS)
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["modify", "stop"]},
            "patch": {
                "type": "object",
                "properties": {
                    key: {"type": "number"} for key in editable_keys
                },
                "required": editable_keys,
                "additionalProperties": False,
            },
            "reason": {"type": "string"},
            "strategy": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["action", "patch", "reason", "strategy", "confidence"],
        "additionalProperties": False,
    }


def build_proposal_prompt(
    *,
    observation: dict[str, Any],
    history: list[dict[str, Any]],
    params: dict[str, Any],
    task: dict[str, Any],
    design_spec: dict[str, Any] | None,
    feedback_level: str,
) -> tuple[str, str, dict[str, Any]]:
    payload = observation_payload(observation, feedback_level)
    user = "\n\n".join([
        "===== 冻结任务 =====",
        task_brief(task),
        design_context(design_spec, params, observation),
        "===== 最新 observation（真实仿真反馈） =====",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "===== 最近历史（按时间顺序，最后一条是上一轮） =====",
        json.dumps(history_digest(history), ensure_ascii=False, indent=2),
        "===== 你的任务 =====",
        "根据最新 observation 给出下一轮设计修改。要求：\n"
        "- 只输出一个 JSON 对象，字段为 action/patch/reason/strategy/confidence；\n"
        "- patch 必须包含全部可编辑参数；未修改的键复制当前值，不能省略；\n"
        "- status=PASS 或 INVALID 时必须 action=stop；\n"
        "- 若 status=FAIL，选择最关键的违约指标，优先用物理关系做小幅修正；\n"
        "- patch 数值必须在边界内；\n"
        "- reason 必须引用 observation 中的具体数值或峰值位置，不要编造未给出的结果。",
    ])
    return SYSTEM_PROMPT, user, output_schema()


def initial_schema() -> dict[str, Any]:
    editable_keys = list(design_mod.EDITABLE_BOUNDS)
    return {
        "type": "object",
        "properties": {
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "number"} for key in editable_keys
                },
                "required": editable_keys,
                "additionalProperties": False,
            },
            "reason": {"type": "string"},
            "strategy": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["parameters", "reason", "strategy", "confidence"],
        "additionalProperties": False,
    }


def build_initial_prompt(
    *,
    task: dict[str, Any],
    design_spec: dict[str, Any],
    feedback_level: str = "structured",
) -> tuple[str, str, dict[str, Any]]:
    """零仿真反馈的 one-shot 初值设计；明确告知没有仿真数据。"""
    user = "\n\n".join([
        "===== 冻结任务 =====",
        task_brief(task),
        design_context(design_spec, design_spec.get("parameters") or {}, None),
        "===== 可用信息边界 =====",
        "当前没有任何 ADS 或 HFSS 仿真结果。不要声称某个结构已经达到指标；"
        "只能依据给出的微带公式、基板参数与几何约束给出初始设计。",
        "===== 你的任务 =====",
        "给出一个 3.5 GHz 等分 Wilkinson 功分器的初始参数。要求：\n"
        "- 只输出一个 JSON 对象，字段为 parameters/reason/strategy/confidence；\n"
        "- parameters 必须包含全部可编辑参数；未调整的键保持当前默认值；\n"
        "- 数值必须在边界内；\n"
        "- reason 只描述设计依据，不要编造仿真指标。",
    ])
    return SYSTEM_PROMPT, user, initial_schema()
