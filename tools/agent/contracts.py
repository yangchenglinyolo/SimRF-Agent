"""Shared, locally enforced contracts for chat and solver teams."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from tools.agent import design, design_spec, policy
from tools.manufacturing import dfm

VERSION = "team-v2"


def text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 12000:
        raise ValueError(f"{name} 必须为1–12000字符的非空字符串")
    return value.strip()


def strings(value, name, nonempty=False):
    if not isinstance(value, list) or len(value) > 40 or (nonempty and not value):
        raise ValueError(f"{name} 必须为字符串数组")
    return [text(item, name) for item in value]


def task_spec(task):
    return {"task_id": task["task_id"], "device": task["device"], "subtype": task["subtype"],
            "center_GHz": task["frequency_plan"]["center_GHz"], "substrate": "RO4350B",
            "band_GHz": list(task["frequency_plan"]["band_GHz"]), "ports": task["ports"],
            "reference_impedance_ohm": 50, "target_power_share": [0.5, 0.5],
            "dielectric_height_mm": 0.762, "limits": dict(task["limits"])}


def validate_task(value):
    keys = {"task_id", "device", "subtype", "center_GHz", "substrate", "dielectric_height_mm", "limits",
            "band_GHz", "ports", "reference_impedance_ohm", "target_power_share"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("requested_task 必须包含完整任务、频率、材料和验收指标")
    for key in ("task_id", "device", "subtype", "substrate"):
        text(value[key], key)
    for key in ("center_GHz", "dielectric_height_mm", "reference_impedance_ohm"):
        if type(value[key]) not in (float, int) or not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError(f"{key} 必须为正有限数值")
    if not isinstance(value["limits"], dict) or not value["limits"]:
        raise ValueError("limits 必须是非空指标对象")
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in value["limits"].values()):
        raise ValueError("limits 指标必须为有限数值")
    if type(value["ports"]) is not int or value["ports"] < 2:
        raise ValueError("ports 必须为至少2的整数")
    for key in ("band_GHz", "target_power_share"):
        items = value[key]
        if not isinstance(items, list) or not items or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in items):
            raise ValueError(f"{key} 必须为正有限数值数组")
    if len(value["band_GHz"]) != 2 or value["band_GHz"][0] >= value["band_GHz"][1]:
        raise ValueError("band_GHz 必须为递增的两元素频段")
    if len(value["target_power_share"]) != value["ports"] - 1 or not math.isclose(sum(value["target_power_share"]), 1):
        raise ValueError("target_power_share 必须对应各输出且总和为1")
    return value


def binding(analysis, task, requirement=""):
    """Structured capability matching, with an extra explicit-frequency contradiction guard."""
    expected = task_spec(task)
    requested = analysis["requested_task"]
    reasons = []
    if not analysis["supported"] or requested is None:
        reasons.append("需求尚未绑定已支持工具")
    elif requested != expected:
        reasons.append("TaskSpec 的器件、频率、材料或验收指标与已注册工具不一致")
    # This is an additional guard, not the task matching mechanism itself.
    pattern = (r"(?:设计|改为|改成|目标(?:频率)?|中心频率|工作频率|design|target|center\s*frequency|operating\s*frequency|change\s*to)"
               r"[^\n。；;]{0,32}?(\d+(?:\.\d+)?)\s*(GHz|MHz|吉赫兹|兆赫兹)")
    for number, unit in re.findall(pattern, requirement, flags=re.I):
        freq = float(number) / (1000 if unit.lower() in {"mhz", "兆赫兹"} else 1)
        if not math.isclose(freq, expected["center_GHz"], abs_tol=1e-9):
            reasons.append(f"消息明确要求 {freq:g} GHz，与当前工具 {expected['center_GHz']:g} GHz 矛盾")
    return {"status": "BOUND" if not reasons else "UNSUPPORTED", "reasons": reasons,
            "requested_task": requested, "tool_task": expected,
            "task_hash": design_spec.sha256_json(expected)}


def candidate_report(params, task):
    layout = design.derive_layout(params)
    report = dfm.check_design(design.dfm_design(params))
    return {"candidate_hash": design_spec.sha256_json({"task": task_spec(task), "parameters": params}),
            "parameter_hash": design_spec.sha256_json(params), "task_hash": design_spec.sha256_json(task_spec(task)),
            "parameters": params, "geometry": design.measure(layout), "ports": layout["ports"],
            "dfm": report, "hard_checks_passed": report["status"] not in {"FAIL", "INVALID"},
            "cad_verified": False, "geometry_status": "PARAMETRIC_CONCEPT_NOT_CAD_VERIFIED"}


def validate(role, value, *, mode, params=None):
    if not isinstance(value, dict):
        raise ValueError("角色输出必须为 JSON 对象")
    json.dumps(value, allow_nan=False)
    if role == "analyst":
        if mode == "chat":
            required = {"supported", "summary", "steps", "questions", "requested_task"}
            if type(value.get("supported")) is not bool:
                raise ValueError("supported 必须为布尔值")
            text(value.get("summary"), "summary")
            strings(value.get("steps"), "steps", True)
            strings(value.get("questions"), "questions")
            if value.get("requested_task") is not None:
                validate_task(value["requested_task"])
            if value["supported"] and value.get("requested_task") is None:
                raise ValueError("supported=true 时必须提供 requested_task")
        else:
            required = {"diagnosis", "recommendation"}
            for key in required:
                text(value.get(key), key)
    elif role == "designer":
        if mode == "chat":
            required = {"parameters", "rationale"}
            text(value.get("rationale"), "rationale")
            if value.get("parameters") is not None:
                policy._validated_patch(value["parameters"], params)
        else:
            required = {"action", "reason", "strategy", "confidence"}
            if value.get("action") == "modify":
                required.add("patch")
            if type(value.get("confidence")) not in (int, float) or not 0 <= value["confidence"] <= 1:
                raise ValueError("confidence 必须为0–1有限数值")
            text(value.get("strategy"), "strategy")
            policy._parse_action(json.dumps(value, allow_nan=False), params)
    elif role == "reviewer":
        required = {"approved", "reason", "checks", "candidate_hash"}
        if type(value.get("approved")) is not bool:
            raise ValueError("approved 必须为布尔值")
        text(value.get("reason"), "reason")
        strings(value.get("checks"), "checks", True)
        text(value.get("candidate_hash"), "candidate_hash")
    elif role == "coordinator":
        required = {"decision", "reason", "candidate_hash"}
        if mode == "chat":
            required |= {"reply", "next_steps"}
            text(value.get("reply"), "reply")
            strings(value.get("next_steps"), "next_steps")
        if value.get("decision") not in {"execute", "stop", "needs_input"}:
            raise ValueError("decision 必须为 execute / stop / needs_input")
        text(value.get("reason"), "reason")
        text(value.get("candidate_hash"), "candidate_hash")
    else:
        raise ValueError(f"未知角色 {role}")
    if not required.issubset(value):
        raise ValueError(f"{role} 缺少必填字段 {sorted(required - set(value))}")
    return value


def may_commit(review, decision, report, *, task_bound=True):
    expected = report["candidate_hash"]
    if review["candidate_hash"] != expected or decision["candidate_hash"] != expected:
        raise ValueError("审核/总控引用的 candidate_hash 与实际候选不一致")
    return bool(task_bound and report["hard_checks_passed"] and review["approved"]
                and decision["decision"] == "execute")


REVIEW_INSTRUCTION = ('审核 candidate_checks 中的确定性几何/DFM结果和证据，硬失败不得批准，CAD未验证不得宣称已验证。'
                      '输出 {"approved":布尔值,"reason":"理由","checks":["非空检查项"],'
                      '"candidate_hash":"原样复制 candidate_checks.candidate_hash"}。')
DECISION_INSTRUCTION = ('只能选择执行已审核候选、停止或请求补充。输出 decision(execute/stop/needs_input)、'
                        '非空 reason、candidate_hash（原样复制 candidate_checks.candidate_hash）。'
                        '审核拒绝/硬失败/任务不匹配时不得execute。')
