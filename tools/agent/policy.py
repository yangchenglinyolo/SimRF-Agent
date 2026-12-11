"""确定性修正策略 + LLM 策略。

确定性策略用于回归测试与可解释基线；LLM 策略只消费真实 observation，
调用失败或输出非法时显式终止，不伪造动作。
"""

from __future__ import annotations

import math
from typing import Any

from tools.agent import design as design_mod
from tools.agent import llm as llm_mod
from tools.agent import prompts

MIN_DFM_WIDTH_MM = 0.15
MAX_ARM_STEP = 0.15   # 每轮臂长最多调整 15%
MAX_WIDTH_STEP = 0.04  # 每轮线宽最多调整 4%


def microstrip_z0(w_mm: float, h_mm: float = 0.762, er: float = 3.66) -> float:
    """Hammerstad 近似，用于判断线宽应加宽还是收窄。"""
    u = max(w_mm / h_mm, 1e-6)
    er_eff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 12.0 / u) ** -0.5
    if u <= 1.0:
        shape = 8.0 / math.exp(2.0 * u) / (u + 0.25 * u * u)
        z0_air = 60.0 * math.log(shape + math.sqrt(shape * shape + (math.pi / 2.0) ** 2))
    else:
        z0_air = 120.0 * math.pi / (u + 1.393 + 0.667 * math.log(u + 1.444))
    return z0_air / math.sqrt(er_eff)


def _validated_patch(patch: Any, params: dict[str, Any]) -> dict[str, float]:
    """只接受可编辑、有限、在边界内的完整参数向量；非法输出显式报错。"""
    if not isinstance(patch, dict) or not patch:
        raise ValueError("patch 必须是非空 JSON 对象")
    cleaned: dict[str, float] = {}
    for key, value in patch.items():
        if key not in design_mod.EDITABLE_BOUNDS:
            raise ValueError(f"不可编辑参数: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"参数 {key} 必须是数值")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"参数 {key} 不是有限数值")
        lo, hi = design_mod.EDITABLE_BOUNDS[key]
        if not (lo <= number <= hi):
            raise ValueError(f"参数 {key}={number} 超出 [{lo}, {hi}]")
        cleaned[key] = round(number, 4)
    missing = [key for key in design_mod.EDITABLE_BOUNDS if key not in cleaned]
    if missing:
        raise ValueError(
            f"patch 缺少参数 {missing}；必须给出完整可编辑参数向量，未修改的键复制当前值"
        )
    design_mod.apply_patch(params, cleaned)
    return cleaned


def _parse_action(text: str, params: dict[str, Any]) -> dict[str, Any]:
    parsed = llm_mod.extract_json_object(text)
    action = parsed.get("action")
    if action not in {"modify", "stop"}:
        raise ValueError(f"action 必须是 modify 或 stop，实际为 {action!r}")
    reason = str(parsed.get("reason") or "").strip()
    if not reason:
        raise ValueError("reason 不能为空")
    strategy = str(parsed.get("strategy") or ("none" if action == "stop" else "llm"))
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence 必须是数值") from exc
    if not math.isfinite(confidence):
        raise ValueError("confidence 必须是有限数值")
    confidence = min(max(confidence, 0.0), 1.0)
    if action == "stop":
        return {"action": "stop", "reason": reason, "strategy": strategy,
                "confidence": confidence, "source": "llm"}
    patch = _validated_patch(parsed.get("patch"), params)
    return {"action": "modify", "patch": patch, "reason": reason,
            "strategy": strategy, "confidence": confidence, "source": "llm"}


def llm_propose(
    observation: dict[str, Any],
    history: list[dict[str, Any]],
    *,
    params: dict[str, Any],
    client: Any,
    task: dict[str, Any],
    design_spec: dict[str, Any],
    feedback_level: str = "structured",
    round_index: int = 1,
    stage: str = "policy",
) -> dict[str, Any]:
    """调用 LLM 产生一个动作，并在失败时最多修复一次。

    INVALID/PASS 由环境语义直接短路，避免模型在无效数据上改几何。
    """
    status = observation.get("status")
    if status == "PASS":
        return {"action": "stop", "reason": "全部硬指标已满足，停止修改。",
                "strategy": "none", "confidence": 1.0, "source": "policy_guard"}
    if status == "INVALID":
        return {"action": "stop",
                "reason": f"仿真/数据无效，不能据此修改几何：{observation.get('reason', '')}",
                "strategy": "invalid_guard", "confidence": 1.0,
                "source": "policy_guard"}
    if client is None:
        raise llm_mod.LLMError("LLM policy 需要显式创建客户端（provider=codex/openai）")

    system_prompt, user_prompt, schema = prompts.build_proposal_prompt(
        observation=observation, history=history, params=params, task=task,
        design_spec=design_spec, feedback_level=feedback_level,
    )
    first = client.complete(system_prompt=system_prompt, user_prompt=user_prompt,
                            response_schema=schema)
    attempts = [{"attempt": 1, "response_text": first.text}]
    try:
        action = _parse_action(first.text, params)
    except Exception as exc:
        attempts[0]["error"] = f"{type(exc).__name__}: {exc}"
        repair_prompt = (
            f"{user_prompt}\n\n===== 修正要求 =====\n"
            f"上一次输出不合格：{type(exc).__name__}: {exc}\n"
            f"上一次输出：\n{first.text[:4000]}\n"
            "请只输出一个合法 JSON 对象；patch 只能包含可编辑参数，"
            "数值必须在给定边界内。"
        )
        second = client.complete(system_prompt=system_prompt,
                                 user_prompt=repair_prompt,
                                 response_schema=schema)
        attempts.append({"attempt": 2, "response_text": second.text,
                         "error": None})
        try:
            action = _parse_action(second.text, params)
        except Exception as exc2:
            attempts[-1]["error"] = f"{type(exc2).__name__}: {exc2}"
            raise llm_mod.LLMError(
                f"LLM 连续两次输出非法动作: {type(exc2).__name__}: {exc2}"
            ) from exc2
        record = second.to_record(system_prompt=system_prompt,
                                  user_prompt=repair_prompt,
                                  parsed=action, attempts=attempts)
    else:
        record = first.to_record(system_prompt=system_prompt,
                                 user_prompt=user_prompt,
                                 parsed=action, attempts=attempts)
    record["round_index"] = round_index
    record["stage"] = stage
    action["llm_record"] = record
    return action


def propose_initial_design(
    *,
    client: Any,
    task: dict[str, Any],
    design_spec: dict[str, Any],
    feedback_level: str = "structured",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """零反馈的 one-shot 初始设计；返回 (params, llm_record)。"""
    if client is None:
        raise llm_mod.LLMError("one-shot 初始设计需要 LLM 客户端")
    system_prompt, user_prompt, schema = prompts.build_initial_prompt(
        task=task, design_spec=design_spec, feedback_level=feedback_level,
    )
    first = client.complete(system_prompt=system_prompt, user_prompt=user_prompt,
                            response_schema=schema)
    attempts = [{"attempt": 1, "response_text": first.text}]

    def _parse(text: str) -> dict[str, Any]:
        parsed = llm_mod.extract_json_object(text)
        parameters = parsed.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError("parameters 必须是 JSON 对象")
        cleaned = _validated_patch(parameters, design_mod.default_params())
        reason = str(parsed.get("reason") or "").strip()
        if not reason:
            raise ValueError("reason 不能为空")
        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence 必须是数值") from exc
        return {"parameters": cleaned, "reason": reason,
                "strategy": str(parsed.get("strategy") or "llm_initial"),
                "confidence": min(max(confidence, 0.0), 1.0)}

    try:
        parsed = _parse(first.text)
    except Exception as exc:
        attempts[0]["error"] = f"{type(exc).__name__}: {exc}"
        repair_prompt = (
            f"{user_prompt}\n\n===== 修正要求 =====\n"
            f"上一次输出不合格：{type(exc).__name__}: {exc}\n"
            f"上一次输出：\n{first.text[:4000]}\n"
            "请只输出一个合法 JSON 对象；parameters 只能包含可编辑参数。"
        )
        second = client.complete(system_prompt=system_prompt,
                                 user_prompt=repair_prompt,
                                 response_schema=schema)
        attempts.append({"attempt": 2, "response_text": second.text,
                         "error": None})
        try:
            parsed = _parse(second.text)
        except Exception as exc2:
            attempts[-1]["error"] = f"{type(exc2).__name__}: {exc2}"
            raise llm_mod.LLMError(
                f"LLM 连续两次给出非法初始设计: {type(exc2).__name__}: {exc2}"
            ) from exc2
        response = second
        used_prompt = repair_prompt
    else:
        response = first
        used_prompt = user_prompt

    params = design_mod.apply_patch(design_mod.default_params(),
                                    parsed["parameters"])
    record = response.to_record(system_prompt=system_prompt,
                                user_prompt=used_prompt,
                                parsed=parsed, attempts=attempts)
    record.update({"stage": "initial_design", "round_index": 0,
                   "design_proposal": parsed})
    return params, record


def _stop(reason: str, strategy: str) -> dict[str, Any]:
    return {"action": "stop", "reason": reason, "strategy": strategy,
            "source": "deterministic"}


def propose(
    observation: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    *,
    params: dict[str, Any] | None = None,
    f0_ghz: float = 3.5,
) -> dict[str, Any]:
    """根据 observation 给出下一步修改；不依赖 LLM。"""
    history = history or []
    status = observation.get("status")
    if status == "PASS":
        return _stop("全部硬指标已满足，停止修改。", "none")
    if status == "INVALID":
        return _stop(
            f"仿真/数据无效，不能据此修改几何：{observation.get('reason', '')}",
            "invalid",
        )

    params = params or {
        key: item["value"] for key, item in (observation.get("editable_parameters") or {}).items()
    }
    if not params:
        return _stop("observation 缺少可编辑参数。", "invalid")

    metrics = observation.get("raw_metrics") or {}
    failed = {
        name: item for name, item in metrics.items()
        if not item.get("passed", True)
    }
    patch: dict[str, float] = {}
    reasons: list[str] = []
    strategies: list[str] = []

    # 1) 隔离度：用全扫频隔离峰值位置判断臂长误差。
    #    峰值在 f_null，说明当前臂长对应 f_null 的四分之一波长；
    #    目标 f0 需要 L_new = L * f_null / f0。
    if "isolation_db" in failed:
        layout = design_mod.derive_layout(params)
        arm_len = float(layout["arm_len_mm"])
        nulls = observation.get("nulls") or {}
        f_null = float(nulls.get("isolation_null_GHz") or f0_ghz)
        at_edge = bool(nulls.get("isolation_null_at_edge")) or abs(f_null - 4.5) < 1e-6 \
            or abs(f_null - 2.5) < 1e-6
        if at_edge:
            # 峰值在扫频边界，真实零点可能在带外；不能做精确 1/f 换算。
            ratio = 1.12 if f_null > f0_ghz else .88
            direction = "延长" if ratio > 1 else "缩短"
            basis = f"隔离峰值落在扫频边界 {f_null:.3f} GHz，尝试{direction} 12%"
        else:
            ratio = f_null / f0_ghz
            basis = f"隔离峰值在 {f_null:.3f} GHz，按 L∝1/f 换算"
        ratio = min(max(ratio, 1.0 - MAX_ARM_STEP), 1.0 + MAX_ARM_STEP)
        new_arm_len = arm_len * ratio
        tee_x = float(layout["tee_x_mm"])
        w70 = float(params.get("w70_mm", design_mod.DEFAULT_PARAMS["w70_mm"]))
        new_arm_end = new_arm_len + tee_x - w70 / 2.0
        lo, hi = design_mod.EDITABLE_BOUNDS["arm_end_x_mm"]
        new_arm_end = min(max(new_arm_end, lo), hi)
        if abs(new_arm_end - float(params.get("arm_end_x_mm"))) > 0.01:
            patch["arm_end_x_mm"] = round(new_arm_end, 4)
            reasons.append(
                f"隔离 {failed['isolation_db']['value']} dB 低于 "
                f"{failed['isolation_db']['limit']} dB；{basis}，"
                f"臂端 x 调整到 {new_arm_end:.3f} mm。"
            )
            strategies.append("arm_length_from_isolation_null")

    # 2) 回波损耗：按 Hammerstad 估算当前 Z0，向 50 Ω 收敛。
    if "return_loss_db" in failed:
        w50 = float(params.get("w50_mm", design_mod.DEFAULT_PARAMS["w50_mm"]))
        z0 = microstrip_z0(w50)
        step = MAX_WIDTH_STEP if abs(z0 - 50.0) > 2.0 else MAX_WIDTH_STEP / 2.0
        new_w50 = w50 * (1.0 + step) if z0 > 50.0 else w50 * (1.0 - step)
        new_w50 = max(design_mod.EDITABLE_BOUNDS["w50_mm"][0], new_w50)
        new_w50 = max(MIN_DFM_WIDTH_MM, min(new_w50, design_mod.EDITABLE_BOUNDS["w50_mm"][1]))
        if abs(new_w50 - w50) > 1e-4:
            patch["w50_mm"] = round(new_w50, 4)
            reasons.append(
                f"回波损耗 {failed['return_loss_db']['value']} dB 低于 "
                f"{failed['return_loss_db']['limit']} dB；估计 Z0={z0:.2f} Ω，"
                f"线宽 {w50:.3f}→{new_w50:.3f} mm。"
            )
            strategies.append("line_width_toward_50ohm")

    # 3) 额外插损：匹配已满足时，适度加宽 50 Ω 线降低导体损耗。
    if "excess_il_db" in failed and "return_loss_db" not in failed:
        w50 = float(params.get("w50_mm", design_mod.DEFAULT_PARAMS["w50_mm"]))
        new_w50 = min(w50 * (1.0 + MAX_WIDTH_STEP), design_mod.EDITABLE_BOUNDS["w50_mm"][1])
        if abs(new_w50 - w50) > 1e-4:
            patch["w50_mm"] = round(new_w50, 4)
            reasons.append(
                f"额外插损 {failed['excess_il_db']['value']} dB 超限；"
                f"在匹配不变的前提下把线宽 {w50:.3f}→{new_w50:.3f} mm。"
            )
            strategies.append("widen_line_for_loss")

    # 4) 功分比误差：对称结构下小幅调整 70.7 Ω 线宽。
    if "split_ratio_error_db" in failed:
        w70 = float(params.get("w70_mm", design_mod.DEFAULT_PARAMS["w70_mm"]))
        new_w70 = w70 * (1.0 + MAX_WIDTH_STEP)
        new_w70 = max(MIN_DFM_WIDTH_MM, min(new_w70, design_mod.EDITABLE_BOUNDS["w70_mm"][1]))
        if abs(new_w70 - w70) > 1e-4:
            patch["w70_mm"] = round(new_w70, 4)
            reasons.append(
                f"功分比误差 {failed['split_ratio_error_db']['value']} dB 超限；"
                f"臂宽 {w70:.3f}→{new_w70:.3f} mm。"
            )
            strategies.append("arm_width_for_split")

    # 5) 带宽不足：中心点已满足判据但带边跌出，先微调匹配线宽。
    if "fbw_pct" in failed and not patch:
        w50 = float(params.get("w50_mm", design_mod.DEFAULT_PARAMS["w50_mm"]))
        z0 = microstrip_z0(w50)
        new_w50 = w50 * (1.0 + (MAX_WIDTH_STEP / 2.0 if z0 > 50.0 else -MAX_WIDTH_STEP / 2.0))
        new_w50 = max(MIN_DFM_WIDTH_MM, new_w50)
        patch["w50_mm"] = round(new_w50, 4)
        reasons.append(
            f"FBW {failed['fbw_pct']['value']}% 低于 {failed['fbw_pct']['limit']}%；"
            f"小幅调整 50 Ω 线宽以改善带边匹配。"
        )
        strategies.append("line_width_for_bandwidth")

    if not patch:
        return _stop("没有可执行的确定性修改规则。", "no_rule")

    # 防止来回震荡：若上一轮对同一参数做了反向修改且仍失败，减半步长。
    if history:
        last = history[-1]
        last_patch = last.get("patch") or {}
        for key in list(patch):
            if key in last_patch:
                before = float(last.get("params_before", {}).get(key, patch[key]))
                after = float(last.get("params_after", {}).get(key, patch[key]))
                direction_prev = after - before
                direction_now = patch[key] - float(params.get(key, patch[key]))
                if direction_prev * direction_now < 0:
                    patch[key] = round(
                        float(params.get(key, patch[key])) + 0.5 * direction_now, 4
                    )
                    reasons.append(f"{key} 上轮方向相反，步长减半以避免震荡。")

    # Quantize before submission, then simulate that exact candidate. A width
    # step smaller than the manufacturing grid moves by one grid cell.
    for key in ("w50_mm", "w70_mm"):
        if key in patch:
            previous = float(params[key])
            value = round(patch[key], 1)
            if abs(value-previous) < 1e-8 and abs(patch[key]-previous)>1e-8:
                value = round(previous + math.copysign(.1,patch[key]-previous),1)
            lo,hi = design_mod.EDITABLE_BOUNDS[key]
            patch[key] = max(lo,min(hi,value))
    return {
        "action": "modify",
        "patch": patch,
        "reason": " ".join(reasons),
        "strategy": "+".join(strategies),
        "source": "deterministic",
    }
