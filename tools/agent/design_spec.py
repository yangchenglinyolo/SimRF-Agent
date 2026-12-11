"""统一 DesignSpec：ADS、HFSS、预览、DFM 共用同一份设计状态。

设计约束：
- ``parameters`` 是唯一可编辑物理参数来源，几何只从它派生；
- ``revision`` 只在参数实际变化时递增，一次仿真/预览不产生新 revision；
- ``design_hash`` 覆盖器件、材料、端口映射、参数和派生几何，用于证明
  ADS、HFSS 与最终回验证使用的是同一版设计；
- 快照写入 ``design_revisions/rev_XXXX.json``，当前版本另存 ``design.json``。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.agent import design as design_mod

DESIGN_ID = "PD_3P5"
DEVICE = "wilkinson"
MODEL_MAPPING = {
    "topology": "wilkinson_microstrip_centerline_risers_v2",
    "hfss_model_revision": "solid_copper_v3",
    "minimum_converged_passes": 2,
    "ads_adapter": "tools/ads/ads_env.py",
    "hfss_builder": "tools/hfss/build_wilkinson.py",
    "layout_source": "tools/agent/design.py",
}


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def build_spec(
    params: dict[str, Any],
    *,
    revision: int,
    task: dict[str, Any],
    design_id: str = DESIGN_ID,
) -> dict[str, Any]:
    """构造完整 DesignSpec；所有字段均由参数或冻结任务卡派生。"""
    layout = design_mod.derive_layout(params)
    geo = design_mod.measure(layout)
    substrate = dict(design_mod.dfm_design(params)["substrate"])
    # DFM profile 里已有设计 Dk；补上数据手册值与损耗，避免两个模型口径漂移。
    substrate.update({
        "permittivity_design": 3.66,
        "permittivity_datasheet": 3.48,
        "loss_tangent": 0.0037,
    })
    plan = task["frequency_plan"]
    roles = task.get("port_roles", {})
    spec: dict[str, Any] = {
        "design_id": design_id,
        "revision": int(revision),
        "device": DEVICE,
        "task_id": task["task_id"],
        "frequency": {
            "center_GHz": float(plan["center_GHz"]),
            "band_GHz": [float(v) for v in plan["band_GHz"]],
            "simulation_GHz": [float(v) for v in plan["simulation_GHz"]],
            "reference_impedance_ohm": 50.0,
        },
        "substrate": substrate,
        "port_map": {
            "input": int(roles.get("input_port", 1)),
            "outputs": [int(v) for v in roles.get("output_ports", [2, 3])],
            "isolation_pair": [int(v) for v in roles.get("isolation_pair", [2, 3])],
        },
        "parameters": {k: v for k, v in layout["params"].items()},
        "derived_geometry": {
            "tee_x_mm": round(float(layout["tee_x_mm"]), 6),
            "arm_end_x_mm": round(float(layout["arm_end_x_mm"]), 6),
            "arm_len_mm": round(float(layout["arm_len_mm"]), 6),
            "out_start_x_mm": round(float(layout["out_start_x_mm"]), 6),
            "out_len_mm": round(float(layout["out_len_mm"]), 6),
            "resistor_x_mm": [round(float(layout["res_x0_mm"]), 6),
                              round(float(layout["res_x1_mm"]), 6)],
            "min_trace_width_mm": geo["min_trace_width_mm"],
            "min_trace_spacing_mm": geo["min_trace_spacing_mm"],
            "min_edge_clearance_mm": geo["min_edge_clearance_mm"],
        },
        "model_mapping": dict(MODEL_MAPPING),
    }
    spec["parameter_hash"] = sha256_json(spec["parameters"])
    spec["design_hash"] = sha256_json(spec)
    return spec


def build_device_spec(
    *,
    design_id: str,
    device: str,
    revision: int,
    task: dict[str, Any],
    parameters: dict[str, Any],
    derived_geometry: dict[str, Any],
    substrate: dict[str, Any],
    model_mapping: dict[str, Any],
) -> dict[str, Any]:
    """为非 Wilkinson 器件构造同一协议 DesignSpec，不放宽哈希覆盖范围。"""
    plan = task["frequency_plan"]
    band = plan.get("band_GHz", plan.get("passband_GHz"))
    if band is None:
        raise ValueError("任务卡缺少 band_GHz 或 passband_GHz")
    spec: dict[str, Any] = {
        "design_id": design_id,
        "revision": int(revision),
        "device": device,
        "task_id": task["task_id"],
        "frequency": {
            "center_GHz": float(plan["center_GHz"]),
            "band_GHz": [float(v) for v in band],
            "simulation_GHz": [float(v) for v in plan["simulation_GHz"]],
            "reference_impedance_ohm": float(task["hfss_setup"]["reference_impedance_ohm"]),
        },
        "substrate": dict(substrate),
        "port_map": dict(task.get("port_roles") or {}),
        "parameters": dict(parameters),
        "derived_geometry": dict(derived_geometry),
        "model_mapping": {**model_mapping, "hfss_model_revision": "solid_copper_v3",
                          "minimum_converged_passes": 2},
    }
    spec["parameter_hash"] = sha256_json(spec["parameters"])
    spec["design_hash"] = sha256_json(spec)
    return spec


def validate_spec(spec: dict[str, Any]) -> None:
    """检查 hash 未被篡改，且 revision 为合法整数。"""
    if isinstance(spec.get("revision"), bool) or not isinstance(spec.get("revision"), int) or spec["revision"] < 1:
        raise ValueError("DesignSpec revision 必须为正整数")
    body = {k: v for k, v in spec.items() if k != "design_hash"}
    if sha256_json(body) != spec.get("design_hash"):
        raise ValueError("DesignSpec design_hash 校验失败")
    if sha256_json(spec.get("parameters") or {}) != spec.get("parameter_hash"):
        raise ValueError("DesignSpec parameter_hash 校验失败")


def summarize(spec: dict[str, Any]) -> dict[str, Any]:
    """写入 state/verdict 的短摘要，避免重复整份几何。"""
    return {
        "design_id": spec.get("design_id"),
        "revision": spec.get("revision"),
        "device": spec.get("device"),
        "task_id": spec.get("task_id"),
        "design_hash": spec.get("design_hash"),
        "parameter_hash": spec.get("parameter_hash"),
        "parameters": spec.get("parameters"),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_snapshot(
    run_dir: Path | str,
    spec: dict[str, Any],
    *,
    source: str,
    parent_revision: int | None = None,
    reason: str = "",
) -> dict[str, str]:
    """写 revision 快照和当前 design.json；返回两个路径。"""
    validate_spec(spec)
    run_dir = Path(run_dir)
    rev_dir = run_dir / "design_revisions"
    rev_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "created_at": _now(),
        "source": source,
        "parent_revision": parent_revision,
        "reason": reason,
        "design": spec,
    }
    rev_path = rev_dir / f"rev_{int(spec['revision']):04d}.json"
    if rev_path.exists():
        previous = json.loads(rev_path.read_text(encoding="utf-8"))
        if previous.get("design") != spec:
            raise FileExistsError(f"禁止覆盖不同设计的既有 revision: {rev_path}")
    else:
        rev_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")
    current_path = run_dir / "design.json"
    current_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")
    return {"revision_snapshot": str(rev_path), "design_json": str(current_path)}


def write_run_design(run_dir: Path | str, spec: dict[str, Any]) -> dict[str, str]:
    """把同一份 DesignSpec 放进单次仿真目录，便于逐次核对。"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    design_path = run_dir / "design.json"
    design_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")
    hash_path = run_dir / "design_hash.txt"
    hash_path.write_text(spec["design_hash"] + "\n", encoding="utf-8")
    return {"design": str(design_path), "design_hash": str(hash_path)}


def same_design(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """两个 observation/result 中的 DesignSpec 是否为同一物理版本。"""
    if not a or not b:
        return False
    return (a.get("design_hash") == b.get("design_hash")
            and a.get("revision") == b.get("revision"))
