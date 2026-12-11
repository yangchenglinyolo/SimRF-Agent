"""把仿真结果整理成 Agent 可读的结构化 observation。

关键语义：
- INVALID：求解失败、数据缺失、端口/频点不对、无法计算指标；
- FAIL：数据有效，但硬指标超限；
- PASS：数据有效且全部硬指标满足。
INVALID 不是 FAIL，也不能被策略当成“性能不好”去修改几何。
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any

from tools.agent import design as design_mod
from tools.agent import protocol

FEEDBACK_LEVELS = ("raw", "structured", "physics")

METRIC_UNITS = {
    "excess_il_db": "dB",
    "return_loss_db": "dB",
    "isolation_db": "dB",
    "split_ratio_error_db": "dB",
    "phase_imbalance_deg": "deg",
    "fbw_pct": "%",
    "coupling_error_db": "dB",
    "amplitude_imbalance_db": "dB",
    "directivity_db": "dB",
}

PARAM_UNITS = {
    "w50_mm": "mm",
    "w70_mm": "mm",
    "arm_end_x_mm": "mm",
    "resistor_ohm": "ohm",
}


def _s_parameters_csv(points: list[dict[str, Any]], ports: int = 3) -> str:
    """把复数 S 参数写成 CSV；Level 1 原始反馈使用，避免再解释一层。"""
    if not points:
        return ""
    header = ["freq_GHz"]
    for i in range(1, ports + 1):
        for j in range(1, ports + 1):
            header.extend([f"S{i}{j}_re", f"S{i}{j}_im"])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for point in points:
        row: list[Any] = [round(float(point["freq_GHz"]), 9)]
        for i in range(ports):
            for j in range(ports):
                value = complex(point["s"][i][j])
                row.extend([round(value.real, 12), round(value.imag, 12)])
        writer.writerow(row)
    return buffer.getvalue()


def build_observation(
    *,
    simulator: str,
    result: dict[str, Any],
    metrics: dict[str, Any] | None,
    params: dict[str, Any],
    budget: dict[str, int],
    dfm: dict[str, Any] | None = None,
    vcc: dict[str, Any] | None = None,
    round_index: int = 1,
    design_spec: dict[str, Any] | None = None,
    feedback_level: str = "structured",
    physics_evidence: dict[str, Any] | None = None,
    task: dict[str, Any] | None = None,
    editable_parameters: dict[str, Any] | None = None,
    solver_version: str | None = None,
) -> dict[str, Any]:
    """统一 observation 结构；同一字段在 ADS 与 HFSS 下含义一致。

    ``feedback_level`` 只改变 Agent 能看到的环境信息量，不改变判据：
    - raw：原始 Touchstone 等价的复数 S 参数 CSV + 日志/数据集路径；
    - structured：峰值/最差指标、违约项、频点、端口、预算；
    - physics：在 structured 基础上增加同一 DesignSpec 的真实 ADS–HFSS 差异。
    """
    if feedback_level not in FEEDBACK_LEVELS:
        raise ValueError(f"未知 feedback_level: {feedback_level}")
    metrics = metrics or {}
    sim_invalid = result.get("status") == "INVALID"
    status = "INVALID" if sim_invalid else metrics.get("status", "INVALID")
    reason = result.get("reason") or metrics.get("reason") or ""
    if sim_invalid:
        reason = reason or "仿真未产生有效数据"

    if editable_parameters is None:
        editable = {}
        for key, (lo, hi) in design_mod.EDITABLE_BOUNDS.items():
            editable[key] = {
                "value": float(params.get(key, design_mod.DEFAULT_PARAMS[key])),
                "min": lo,
                "max": hi,
                "unit": PARAM_UNITS.get(key, ""),
                "label": design_mod.PARAM_LABELS.get(key, key),
            }
    else:
        editable = dict(editable_parameters)

    points = result.get("points") or []
    sweep = result.get("sweep_GHz")
    if sweep is None and points:
        sweep = [float(points[0]["freq_GHz"]), float(points[-1]["freq_GHz"])]
    raw_evidence = {
        "available": bool(points),
        "artifacts": result.get("artifacts", {}),
        "point_count": result.get("point_count") or len(points),
        "sweep_GHz": sweep,
        "note": "原始 Touchstone/dataset 与求解日志路径；Level raw 另附完整复数 S 参数 CSV。",
    }
    if feedback_level == "raw":
        port_count = int((task or {}).get("ports") or 3)
        raw_evidence["s_parameters_csv"] = _s_parameters_csv(points, ports=port_count)

    physics = None
    if feedback_level == "physics":
        physics = physics_evidence or {
            "source": "measured",
            "available": False,
            "reason": "尚无同一 DesignSpec 的 ADS–HFSS 双环境结果",
            "sensitivity": None,
        }

    task_id = (task or {}).get("task_id") or (design_spec or {}).get("task_id") \
        or "divider_3p5_wilkinson"
    device = (task or {}).get("device") or (design_spec or {}).get("device") \
        or "power_divider"
    observation = {
        "simulator": simulator,
        "device": device,
        "task_id": task_id,
        "round": round_index,
        "feedback_level": feedback_level,
        "design": design_spec,
        "status": status,
        "reason": reason,
        "violations": metrics.get("violations", []) if not sim_invalid else [],
        "editable_parameters": editable,
        "remaining_budget": dict(budget),
        "raw_metrics": {
            name: value for name, value in (metrics.get("metrics") or {}).items()
        },
        "bandwidth": metrics.get("bandwidth"),
        "nulls": metrics.get("nulls"),
        "center_snapshot": metrics.get("center_snapshot"),
        "dfm": None if dfm is None else {
            "status": dfm.get("status"),
            "gate": dfm.get("gate"),
            "checks": [
                {k: item.get(k) for k in ("id", "title", "status", "observed", "limit", "message")}
                for item in dfm.get("checks", [])
            ],
        },
        "vcc": vcc,
        "artifacts": result.get("artifacts", {}),
        "raw_evidence": raw_evidence,
        "physics_evidence": physics,
        "elapsed_s": result.get("elapsed_s"),
        "point_count": result.get("point_count") or len(points),
        "simulation_result_status": result.get("status"),
    }
    return protocol.enrich_feedback(
        observation,
        task=task,
        solver_version=solver_version,
    )


def build_physics_evidence(
    current_result: dict[str, Any],
    other_result: dict[str, Any] | None,
    task: dict[str, Any],
) -> dict[str, Any]:
    """只用真实同版本 ADS/HFSS 结果计算双环境差异，不生成敏感度。"""
    if not other_result:
        return {"source": "measured", "available": False,
                "reason": "另一仿真器尚无有效结果", "sensitivity": None}
    if current_result.get("status") != "VALID" or other_result.get("status") != "VALID":
        return {"source": "measured", "available": False,
                "reason": "至少一侧仿真数据无效", "sensitivity": None}
    cur_design = current_result.get("design") or {}
    oth_design = other_result.get("design") or {}
    if not cur_design or cur_design.get("design_hash") != oth_design.get("design_hash"):
        return {"source": "measured", "available": False,
                "reason": "两侧不是同一 DesignSpec revision，禁止计算差异",
                "current_revision": cur_design.get("revision"),
                "other_revision": oth_design.get("revision"),
                "sensitivity": None}

    from tools.ads import ads_metrics

    cur = ads_metrics.evaluate_wilkinson(current_result["points"], task)
    oth = ads_metrics.evaluate_wilkinson(other_result["points"], task)
    if cur.get("status") == "INVALID" or oth.get("status") == "INVALID":
        return {"source": "measured", "available": False,
                "reason": "指标无法计算，不能比较双环境差异", "sensitivity": None}

    metric_delta = {}
    for name, item in (cur.get("metrics") or {}).items():
        other_item = (oth.get("metrics") or {}).get(name)
        if other_item is None:
            continue
        metric_delta[name] = {
            "current": item["value"],
            "other": other_item["value"],
            "delta_current_minus_other": round(item["value"] - other_item["value"], 4),
            "unit": METRIC_UNITS.get(name, ""),
        }

    other_by_freq = {
        round(float(point["freq_GHz"]), 9): point
        for point in other_result.get("points") or []
    }
    common = []
    for point in current_result.get("points") or []:
        freq = round(float(point["freq_GHz"]), 9)
        if freq in other_by_freq:
            common.append((freq, point, other_by_freq[freq]))
    if not common:
        return {"source": "measured", "available": False,
                "reason": "两侧没有共同频点", "sensitivity": None}

    abs_deltas = []
    db_deltas = {name: [] for name in ("S11", "S21", "S31", "S23")}
    index = {"S11": (0, 0), "S21": (1, 0), "S31": (2, 0), "S23": (1, 2)}
    for _, cur_point, oth_point in common:
        for i in range(3):
            for j in range(3):
                abs_deltas.append(abs(complex(cur_point["s"][i][j])
                                      - complex(oth_point["s"][i][j])))
        for label, (i, j) in index.items():
            cur_mag = abs(complex(cur_point["s"][i][j]))
            oth_mag = abs(complex(oth_point["s"][i][j]))
            if cur_mag > 1e-15 and oth_mag > 1e-15:
                db_deltas[label].append(
                    20.0 * math.log10(cur_mag) - 20.0 * math.log10(oth_mag)
                )

    def stats(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "max_abs": round(max(abs(v) for v in values), 6),
            "mean": round(sum(values) / len(values), 6),
            "rms": round(math.sqrt(sum(v * v for v in values) / len(values)), 6),
        }

    return {
        "source": "measured",
        "available": True,
        "current_simulator": current_result.get("simulator"),
        "other_simulator": other_result.get("simulator"),
        "current_revision": cur_design.get("revision"),
        "other_revision": oth_design.get("revision"),
        "design_hash": cur_design.get("design_hash"),
        "common_points": len(common),
        "metric_delta": metric_delta,
        "s_parameter_abs_delta": {
            "max_abs": round(max(abs_deltas), 6),
            "rms": round((sum(v * v for v in abs_deltas) / len(abs_deltas)) ** 0.5, 6),
        },
        "s_parameter_db_delta": {k: stats(v) for k, v in db_deltas.items()},
        "sensitivity": None,
        "note": "仅使用同版本真实 ADS/HFSS 数据；本阶段未执行额外敏感度计算。",
    }


def format_observation(observation: dict[str, Any]) -> str:
    """短文本摘要；给 LLM hook 或终端日志使用，不替代结构化字段。"""
    design = observation.get("design") or {}
    lines = [
        f"[{observation['simulator']}] {observation['device']} "
        f"round={observation['round']} revision={design.get('revision', '?')} "
        f"status={observation['status']} feedback={observation.get('feedback_level', '?')}",
    ]
    if observation.get("reason"):
        lines.append(f"reason: {observation['reason']}")
    for name, item in (observation.get("raw_metrics") or {}).items():
        lines.append(
            f"  {name}: {item['value']} {METRIC_UNITS.get(name, '')} "
            f"(limit {item['limit']}, {'pass' if item['passed'] else 'FAIL'})"
        )
    nulls = observation.get("nulls") or {}
    if nulls:
        lines.append(
            f"  isolation peak {nulls['isolation_peak_db']} dB @ "
            f"{nulls['isolation_null_GHz']} GHz"
        )
    budget = observation.get("remaining_budget") or {}
    lines.append(f"  remaining budget: {budget}")
    return "\n".join(lines)
