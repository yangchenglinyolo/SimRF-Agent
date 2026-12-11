"""Wilkinson 设计的规范参数、版图派生与 DFM 输入。

ADS 与 HFSS 必须使用同一套参数：本模块是唯一来源，两个适配器只做几何派生，
不各自维护默认值。修改参数时只改 ``params`` 字典，避免两套模型漂移。
"""

from __future__ import annotations

import copy
import math
from typing import Any

# Current v3 candidate. Historical 1.668/0.907 mm inputs remain in saved runs.
DEFAULT_PARAMS: dict[str, Any] = {
    "w50_mm": 1.7,
    "w70_mm": 0.9,
    "ysep_mm": 4.0,
    "input_len_mm": 10.0,
    "arm_end_x_mm": 22.0,
    "out_end_x_mm": 28.0,
    "resistor_ohm": 100.0,
    "board_x_mm": [-5.0, 33.0],
    "board_y_mm": [-15.0, 15.0],
}

# 隔离电阻与输出线起点随臂端一起平移，保证 ADS 与 HFSS 拓扑一致。
RES_LEAD_MM = 0.2      # 电阻片起点相对臂端的回退量
RES_WIDTH_MM = 1.0     # 电阻片宽度
OUT_OVERLAP_MM = 0.1   # 输出线与臂端的重叠量

# 只有这些参数允许 Agent 修改；板框、端口位置与电阻位置由臂端派生。
EDITABLE_BOUNDS: dict[str, tuple[float, float]] = {
    "w50_mm": (0.20, 3.00),
    "w70_mm": (0.20, 2.50),
    "arm_end_x_mm": (14.0, 26.5),
    "resistor_ohm": (10.0, 500.0),
}

PARAM_LABELS = {
    "w50_mm": "50 Ω 线宽",
    "w70_mm": "70.7 Ω 臂宽",
    "ysep_mm": "输出间距（半）",
    "input_len_mm": "输入线长",
    "arm_end_x_mm": "臂端 x",
    "out_end_x_mm": "输出端口 x",
    "resistor_ohm": "隔离电阻",
}


def default_params() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_PARAMS)


def merge_known(params: dict[str, Any]) -> dict[str, Any]:
    """接受外部 JSON 中的已知参数（如初始错误设计），未知键直接忽略。"""
    merged = default_params()
    for key, value in (params or {}).items():
        if key in merged:
            merged[key] = value
    validate_params(merged)
    return merged


def validate_params(params: dict[str, Any]) -> None:
    merged = {**DEFAULT_PARAMS, **params}
    for key in DEFAULT_PARAMS:
        values = merged[key] if key in ("board_x_mm", "board_y_mm") else [merged[key]]
        if not isinstance(values, (list, tuple)) or (key.startswith("board_") and len(values) != 2):
            raise ValueError(f"参数 {key} 格式错误")
        if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"参数 {key} 必须为有限实数")
    bx0, bx1 = merged["board_x_mm"]
    by0, by1 = merged["board_y_mm"]
    if bx1 <= bx0 or by1 <= by0:
        raise ValueError("板框上下界必须严格递增")
    if merged["w70_mm"] <= 0 or merged["w50_mm"] <= 0:
        raise ValueError("线宽必须为正")
    for key in ("w50_mm", "w70_mm"):
        if abs(merged[key]*10-round(merged[key]*10))>1e-8:
            raise ValueError(f"新模型线宽 {key} 必须落在 0.1 mm 栅格；历史模型只用于归档复核")
    arm_end = float(merged["arm_end_x_mm"])
    out_end = float(merged["out_end_x_mm"])
    if merged["input_len_mm"] <= 0 or arm_end <= merged["input_len_mm"]:
        raise ValueError("输入线长必须为正，臂端必须在 T 结之后")
    if merged["ysep_mm"] <= max(merged["w50_mm"], merged["w70_mm"]) / 2:
        raise ValueError("输出半间距必须大于走线半宽")
    if out_end <= arm_end + 1.0:
        raise ValueError("输出端口必须比臂端至少远 1 mm")
    bx0, bx1 = merged["board_x_mm"]
    extent = merged["ysep_mm"] + max(merged["w50_mm"],merged["w70_mm"])/2
    if out_end >= bx1 or bx0 >= 0 or by0 >= -extent or by1 <= extent:
        raise ValueError("板框必须完整包住所有端口")
    for key, (lo, hi) in EDITABLE_BOUNDS.items():
        value = float(merged[key])
        if not math.isfinite(value) or not (lo <= value <= hi):
            raise ValueError(f"参数 {key}={value} 超出允许范围 [{lo}, {hi}]")


def derive_layout(params: dict[str, Any]) -> dict[str, Any]:
    """从参数派生 ADS/HFSS/预览共用的版图几何（单位 mm）。"""
    p = {**DEFAULT_PARAMS, **params}
    validate_params(p)
    tee_x = float(p["input_len_mm"])
    w50 = float(p["w50_mm"])
    w70 = float(p["w70_mm"])
    ysep = float(p["ysep_mm"])
    arm_end = float(p["arm_end_x_mm"])
    out_end = float(p["out_end_x_mm"])
    # 电阻片与输出线随臂端平移，两个仿真器因此共用同一套版图关系。
    res_x0 = arm_end - RES_LEAD_MM
    res_x1 = arm_end - RES_LEAD_MM + RES_WIDTH_MM
    out_start = arm_end - OUT_OVERLAP_MM

    # ADS 的臂长取 T 结到臂端的中心线长度；T 结横臂半宽计入。
    arm_len = arm_end - tee_x + w70 / 2.0
    traces = [
        {"name": "InputLine", "width": w50, "x0": 0.0, "x1": tee_x,
         "y0": -w50 / 2.0, "y1": w50 / 2.0},
        {"name": "SplitBar", "width": w70, "x0": tee_x - w70 / 2.0, "x1": tee_x + w70 / 2.0,
         "y0": -(ysep + w70 / 2.0), "y1": ysep + w70 / 2.0},
        {"name": "ArmTop", "width": w70, "x0": tee_x - w70 / 2.0, "x1": arm_end,
         "y0": ysep - w70 / 2.0, "y1": ysep + w70 / 2.0},
        {"name": "ArmBottom", "width": w70, "x0": tee_x - w70 / 2.0, "x1": arm_end,
         "y0": -ysep - w70 / 2.0, "y1": -ysep + w70 / 2.0},
        {"name": "OutputTop", "width": w50, "x0": out_start, "x1": out_end,
         "y0": ysep - w50 / 2.0, "y1": ysep + w50 / 2.0},
        {"name": "OutputBottom", "width": w50, "x0": out_start, "x1": out_end,
         "y0": -ysep - w50 / 2.0, "y1": -ysep + w50 / 2.0},
    ]
    resistor = {
        "x0": res_x0, "x1": res_x1,
        "y0": -(ysep - w50 / 2.0), "y1": ysep - w50 / 2.0,
        "ohm": float(p["resistor_ohm"]),
    }
    board = {
        "x0": float(p["board_x_mm"][0]), "x1": float(p["board_x_mm"][1]),
        "y0": float(p["board_y_mm"][0]), "y1": float(p["board_y_mm"][1]),
    }
    ports = [
        {"name": "P1", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
        {"name": "P2", "x": out_end, "y": ysep, "width": w50, "role": "output"},
        {"name": "P3", "x": out_end, "y": -ysep, "width": w50, "role": "output"},
    ]
    return {
        "params": p,
        "tee_x_mm": tee_x,
        "arm_len_mm": arm_len,
        "arm_end_x_mm": arm_end,
        "out_start_x_mm": out_start,
        "out_len_mm": out_end - out_start,
        "res_x0_mm": res_x0,
        "res_x1_mm": res_x1,
        "traces": traces,
        "resistor": resistor,
        "board": board,
        "ports": ports,
    }


def measure(layout: dict[str, Any]) -> dict[str, float]:
    """计算 DFM 需要的几何量；不把相连导体之间的“零间距”当成违规。"""
    traces = layout["traces"]
    board = layout["board"]
    widths = [t["width"] for t in traces]
    # 独立导体间距取最小值：输出线间距通常比双臂间距更小。
    by_name = {t["name"]: t for t in traces}
    spacing = min(
        by_name["ArmTop"]["y0"] - by_name["ArmBottom"]["y1"],
        by_name["OutputTop"]["y0"] - by_name["OutputBottom"]["y1"],
    )

    edge = min(
        min(t["x0"] - board["x0"] for t in traces),
        min(board["x1"] - t["x1"] for t in traces),
        min(t["y0"] - board["y0"] for t in traces),
        min(board["y1"] - t["y1"] for t in traces),
    )
    return {
        "min_trace_width_mm": round(min(widths), 4),
        "min_trace_spacing_mm": round(spacing, 4),
        "min_edge_clearance_mm": round(edge, 4),
        "board_width_mm": round(board["x1"] - board["x0"], 4),
        "board_height_mm": round(board["y1"] - board["y0"], 4),
    }


def dfm_design(params: dict[str, Any]) -> dict[str, Any]:
    """构造 DFM 检查输入；每个字段都来自当前参数，不使用固定值。"""
    layout = derive_layout(params)
    geo = measure(layout)
    geo["vias"] = []  # 当前微带基准无过孔
    return {
        "substrate": {
            "material": "Rogers RO4350B",
            "layers": 2,
            "copper_oz": 1,
            "copper_thickness_um": 35,
            "dielectric_height_mm": 0.762,
            "finished_board_thickness_mm": None,
            "stackup_confirmed": False,
            "surface_finish": "ENIG",
            "solder_mask": "green",
        },
        "geometry": geo,
        "process": {"impedance_control_requested": False},
    }


def hfss_overrides(params: dict[str, Any]) -> dict[str, Any]:
    """传给 HFSS builder 的参数覆盖；几何派生与 ADS 完全一致。"""
    layout = derive_layout(params)
    p = layout["params"]
    return {
        "w50_mm": float(p["w50_mm"]),
        "w70_mm": float(p["w70_mm"]),
        "ysep_mm": float(p["ysep_mm"]),
        "input_len_mm": float(p["input_len_mm"]),
        "arm_end_x_mm": float(layout["arm_end_x_mm"]),
        "out_start_x_mm": float(layout["out_start_x_mm"]),
        "out_end_x_mm": float(p["out_end_x_mm"]),
        "res_x0_mm": float(layout["res_x0_mm"]),
        "res_x1_mm": float(layout["res_x1_mm"]),
        "resistor_ohm": float(p["resistor_ohm"]),
        "board_x_mm": list(p["board_x_mm"]),
        "board_y_mm": list(p["board_y_mm"]),
    }


def apply_patch(params: dict[str, Any], patch: dict[str, float]) -> dict[str, Any]:
    """应用 Agent/人工修改；只允许可编辑参数，并检查边界。"""
    new = {**DEFAULT_PARAMS, **params}
    for key, value in patch.items():
        if key not in EDITABLE_BOUNDS:
            raise ValueError(f"未知或不可编辑参数: {key}")
        new[key] = float(value)
    validate_params(new)
    return new


def changed_parameters(prev: dict[str, Any], cur: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for key in EDITABLE_BOUNDS:
        before = float(prev.get(key, DEFAULT_PARAMS[key]))
        after = float(cur.get(key, DEFAULT_PARAMS[key]))
        if abs(after - before) > 1e-9:
            rows.append({"parameter": key, "before": before, "after": after,
                         "delta": round(after - before, 4)})
    return rows
