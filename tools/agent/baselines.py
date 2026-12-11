"""A–E LLM 基线骨架：配置、初始设计策略与真实运行入口。

A  one-shot LLM → 单次 HFSS 评估（无仿真反馈）
B  LLM + ADS 反馈 → 单次 HFSS 独立评估（不用 HFSS 反馈）
C  LLM + HFSS 反馈（无 ADS）
D  LLM + ADS/HFSS 双反馈 → 同版本 ADS 回验证（无 VCC 人工确认）
E  D + Level-3 物理反馈 + VCC（默认 auto，decision_source=auto）

所有基线都必须显式提供 LLM 客户端；没有模型结果时不会生成占位 verdict。
A–D 仍会生成 VCC 预览与 manifest，但决策来源记录为 skipped，避免把
“自动跳过确认”伪装成人工批准。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.agent import design as design_mod
from tools.agent import design_spec as spec_mod
from tools.agent import loop as loop_mod
from tools.agent import policy
from tools.agent.llm import BaseLLMClient

# 为 B–E 提供一个人为偏离目标的统一起点，确保必须发生真实参数修改。
BENCHMARK_SEED = {"arm_end_x_mm": 18.0}

BASELINES: dict[str, dict[str, Any]] = {
    "A": {
        "label": "one_shot_llm_hfss",
        "description": "LLM 零反馈给出初值，HFSS 只评估一次；不修改设计。",
        "has_ads": False,
        "has_hfss": True,
        "hfss_feedback": False,
        "vcc": False,
        "default_feedback_level": "structured",
        "default_max_ads": 0,
        "default_max_hfss": 1,
    },
    "B": {
        "label": "llm_ads_then_hfss_eval",
        "description": "LLM+ADS 闭环；ADS 达标后做一次 HFSS 独立评估。",
        "has_ads": True,
        "has_hfss": True,
        "hfss_feedback": False,
        "vcc": False,
        "default_feedback_level": "structured",
        "default_max_ads": 5,
        "default_max_hfss": 1,
    },
    "C": {
        "label": "llm_hfss_only",
        "description": "LLM+HFSS 闭环；不使用 ADS。",
        "has_ads": False,
        "has_hfss": True,
        "hfss_feedback": True,
        "vcc": False,
        "default_feedback_level": "structured",
        "default_max_ads": 0,
        "default_max_hfss": 3,
    },
    "D": {
        "label": "llm_ads_hfss_ads",
        "description": "LLM+ADS/HFSS 双反馈，HFSS 达标后同版本 ADS 回验证。",
        "has_ads": True,
        "has_hfss": True,
        "hfss_feedback": True,
        "vcc": False,
        "default_feedback_level": "structured",
        "default_max_ads": 6,
        "default_max_hfss": 3,
    },
    "E": {
        "label": "llm_dual_physics_vcc",
        "description": "D + Level-3 物理反馈 + VCC 自动确认（decision_source=auto）。",
        "has_ads": True,
        "has_hfss": True,
        "hfss_feedback": True,
        "vcc": True,
        "default_feedback_level": "physics",
        "default_max_ads": 6,
        "default_max_hfss": 3,
    },
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def baseline_config(baseline_id: str) -> dict[str, Any]:
    key = baseline_id.upper()
    if key not in BASELINES:
        raise ValueError(f"未知 baseline: {baseline_id}（可选 A/B/C/D/E）")
    return {"id": key, **BASELINES[key]}


def resolve_budgets(
    baseline_id: str,
    *,
    max_ads_rounds: int | None = None,
    max_hfss_rounds: int | None = None,
) -> tuple[int, int]:
    config = baseline_config(baseline_id)
    ads = config["default_max_ads"] if max_ads_rounds is None else max_ads_rounds
    hfss = config["default_max_hfss"] if max_hfss_rounds is None else max_hfss_rounds
    return int(ads), int(hfss)


def run_baseline(
    baseline_id: str,
    output_dir: Path | str,
    *,
    client: BaseLLMClient | None,
    mode: str = "auto",
    max_ads_rounds: int | None = None,
    max_hfss_rounds: int | None = None,
    acknowledge_dfm: bool = False,
    seed: int = 0,
    initial_params: dict[str, Any] | None = None,
    feedback_level: str | None = None,
) -> dict[str, Any]:
    """运行一个 LLM 基线并返回 verdict；不生成任何模拟的模型输出。"""
    config = baseline_config(baseline_id)
    baseline_key = config["id"]
    ads_budget, hfss_budget = resolve_budgets(
        baseline_key, max_ads_rounds=max_ads_rounds, max_hfss_rounds=max_hfss_rounds
    )
    level = feedback_level or config["default_feedback_level"]
    if baseline_key != "A" and client is None:
        raise ValueError("基线 B–E 需要 LLM 客户端；请显式指定 --llm-provider")

    initial_llm_record = None
    initial_source = "benchmark_seed"
    resolved_initial = dict(initial_params) if initial_params else None

    if baseline_key == "A":
        if resolved_initial is None:
            if client is None:
                raise ValueError("基线 A 需要 LLM 客户端生成 one-shot 初值，或显式提供 --parameters-json")
            base_task = json.loads(
                loop_mod.TASK_CARD.read_text(encoding="utf-8")
            )
            base_spec = spec_mod.build_spec(
                design_mod.default_params(), revision=1, task=base_task
            )
            resolved_initial, initial_llm_record = policy.propose_initial_design(
                client=client, task=base_task, design_spec=base_spec,
                feedback_level=level,
            )
            initial_source = "llm_initial"
        else:
            initial_source = "cli"
    elif resolved_initial is None:
        resolved_initial = dict(BENCHMARK_SEED)

    skip_vcc = not bool(config["vcc"])
    # E 的 VCC 默认 auto：预览、manifest、decision 记录齐全，但明确标记非人审。
    loop = loop_mod.Loop(
        Path(output_dir),
        with_hfss=True,
        max_ads_rounds=ads_budget,
        max_hfss_rounds=hfss_budget,
        mode=mode,
        auto_approve=not skip_vcc,
        skip_vcc=skip_vcc,
        acknowledge_dfm=acknowledge_dfm,
        seed=seed,
        initial_params=resolved_initial,
        policy_name="llm",
        feedback_level=level,
        llm_client=client,
        baseline_id=baseline_key,
        initial_source=initial_source,
        initial_llm_record=initial_llm_record,
    )
    _write_json(loop.out / "baseline_config.json", {
        "baseline": config,
        "resolved": {
            "feedback_level": level,
            "max_ads_rounds": ads_budget,
            "max_hfss_rounds": hfss_budget,
            "vcc_mode": "skipped" if skip_vcc else mode,
            "initial_source": initial_source,
            "initial_parameters": resolved_initial,
            "llm_provider": getattr(client, "provider", None),
            "llm_model": getattr(client, "model", None),
            "seed": seed,
        },
        "initial_llm_call": (loop.llm_records[-1] if initial_llm_record
                             and loop.llm_records else None),
    })

    if baseline_key == "A":
        return loop.run_one_shot_hfss()
    if baseline_key == "B":
        return loop.run_ads_then_hfss_eval()
    if baseline_key == "C":
        return loop.run_hfss_only()
    if baseline_key in {"D", "E"}:
        return loop.run()
    raise ValueError(f"基线 {baseline_key} 没有运行入口")
