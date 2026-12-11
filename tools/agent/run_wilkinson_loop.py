"""Wilkinson 3.5 GHz 闭环 CLI：ADS（可选 HFSS）自主修正 + A–E LLM 基线。

VCC 模式必须显式选择：``--interactive``、``--auto-approve`` 或 ``--skip-vcc``，
不存在“未指定就默认放行”的路径。基线运行会按协议设置 VCC：
A–D 生成预览但记录 decision_source=skipped；E 默认 auto，明确标记非人审。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.agent import baselines, design as design_mod
from tools.agent import llm as llm_mod
from tools.agent.loop import (
    HFSS_PYTHON,
    run_ads_hfss_ads,
    run_ads_only,
)

ROOT = Path(__file__).resolve().parents[2]


def _demo_seed() -> dict[str, float]:
    """故意缩短 70.7 Ω 臂：3.5 GHz 隔离度跌破 15 dB，留待策略修正。"""
    return {"arm_end_x_mm": 18.0}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=("dual_loop", "legacy"), default="dual_loop",
                        help="默认双闭环协调器；legacy 保留旧策略流程；A–E 基线始终使用旧协议")
    parser.add_argument("--max-modeling-attempts", type=int, default=20)
    parser.add_argument("--max-wall-s", type=float, default=14400)
    parser.add_argument("--baseline", type=str.upper, choices=tuple(baselines.BASELINES),
                        help="运行 A–E LLM 基线（自动选择反馈/预算/VCC 协议）")
    parser.add_argument("--with-hfss", action="store_true",
                        help="非基线模式：ADS 达标后进入 HFSS，并用同参数做 ADS 回验证")
    parser.add_argument("--max-ads-rounds", type=int, default=None)
    parser.add_argument("--max-hfss-rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--interactive", action="store_true",
                      help="每轮等待人工 approve/revise/reject")
    mode.add_argument("--auto-approve", action="store_true",
                      help="自动 approve，记录 decision_source=auto")
    mode.add_argument("--skip-vcc", action="store_true",
                      help="显式跳过 VCC，记录 decision_source=skipped")
    parser.add_argument("--acknowledge-dfm", action="store_true",
                        help="自动接受 DFM 的 NEEDS_CONFIRMATION；FAIL 仍会阻断")
    parser.add_argument("--policy", choices=("deterministic", "llm", "multi_agent"), default=None,
                        help="非基线模式默认 deterministic；基线固定 llm")
    parser.add_argument("--feedback-level", choices=("raw", "structured", "physics"),
                        default=None, help="Level 1 raw / Level 2 structured / Level 3 physics")
    parser.add_argument("--llm-provider", choices=("codex", "openai"), default=None,
                        help="LLM 客户端；multi_agent 默认 openai，其余默认 codex")
    parser.add_argument("--llm-model", default=None,
                        help="默认读取 RFDB_LLM_MODEL，否则 codex 使用 gpt-6.1-sol")
    parser.add_argument("--llm-timeout", type=int, default=600)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--parameters-json", type=Path)
    parser.add_argument("--demo-short-arm", action="store_true",
                        help="用臂长偏短的初始设计演示自主修正")
    return parser


def _resolve_mode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[str, bool, bool]:
    """返回 (mode, auto_approve, skip_vcc)，并拒绝含糊或与基线冲突的组合。"""
    explicit = ("interactive" if args.interactive else
                "auto" if args.auto_approve else
                "skip" if args.skip_vcc else None)
    if args.baseline:
        config = baselines.baseline_config(args.baseline)
        if not config["vcc"]:
            if explicit in {"interactive", "auto"}:
                parser.error("基线 A–D 按协议不使用 VCC 人工确认；如需 VCC 请用基线 E")
            return "auto", False, True
        if args.skip_vcc:
            parser.error("基线 E 必须保留 VCC；请用 --auto-approve 或 --interactive")
        if args.interactive:
            return "interactive", False, False
        return "auto", True, False
    if explicit is None:
        parser.error("非基线运行必须显式指定 --interactive、--auto-approve 或 --skip-vcc")
    if args.interactive:
        return "interactive", False, False
    if args.auto_approve:
        return "auto", True, False
    return "auto", False, True


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = _build_parser()
    args = parser.parse_args()
    mode, auto_approve, skip_vcc = _resolve_mode(parser, args)

    if args.interactive and not sys.stdin.isatty():
        parser.error("--interactive 需要 TTY；无终端时请用 --auto-approve 或 --skip-vcc")

    policy_name = "llm" if args.baseline else (args.policy or "deterministic")
    if args.baseline and args.policy not in {None, "llm"}:
        parser.error("A–E 基线固定单智能体 llm；多智能体请不传 --baseline")
    if not args.baseline and args.runtime == "dual_loop" and policy_name != "deterministic":
        parser.error("双闭环 v1 使用确定性竞争干预；LLM/multi_agent 策略请显式使用 --runtime legacy")
    if args.max_modeling_attempts < 1 or not (0 < args.max_wall_s < float("inf")):
        parser.error("建模次数和总时间预算必须为有限正值")

    if args.baseline:
        ads_budget, hfss_budget = baselines.resolve_budgets(
            args.baseline,
            max_ads_rounds=args.max_ads_rounds,
            max_hfss_rounds=args.max_hfss_rounds,
        )
        if hfss_budget < 1:
            parser.error("基线需要至少 1 轮 HFSS")
        if args.baseline in {"D", "E"} and ads_budget < 2:
            parser.error("基线 D/E 至少需要 2 轮 ADS（搜索 + 最终回验证）")
        if args.baseline == "A" and ads_budget != 0:
            parser.error("基线 A 不使用 ADS；请把 --max-ads-rounds 设为 0 或省略")
        if args.baseline == "B" and ads_budget < 1:
            parser.error("基线 B 需要至少 1 轮 ADS 搜索")
        if args.baseline == "C" and ads_budget != 0:
            parser.error("基线 C 不使用 ADS；请把 --max-ads-rounds 设为 0 或省略")
    else:
        ads_budget = 5 if args.max_ads_rounds is None else args.max_ads_rounds
        hfss_budget = 1 if args.max_hfss_rounds is None else args.max_hfss_rounds
        if ads_budget < 1:
            parser.error("--max-ads-rounds 至少为 1")
        if args.with_hfss and ads_budget < 2:
            parser.error("--with-hfss 至少需要 2 轮 ADS（搜索 + 最终回验证）")
        if args.with_hfss and hfss_budget < 1:
            parser.error("--with-hfss 时 --max-hfss-rounds 至少为 1")

    needs_hfss = bool(args.baseline) or args.with_hfss
    if needs_hfss and not HFSS_PYTHON.exists():
        parser.error(f"HFSS Python 不存在: {HFSS_PYTHON}")

    initial: dict[str, float] = {}
    if args.parameters_json:
        initial.update(json.loads(args.parameters_json.read_text(encoding="utf-8")))
    if args.demo_short_arm:
        initial.update(_demo_seed())
    if initial and (args.baseline or args.runtime == "legacy"):
        initial = design_mod.merge_known(initial)

    output = args.output_dir or (
        ROOT / "runs" / "agent_loops"
        / ("wilkinson_3p5_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    output = Path(output).resolve()
    if output.exists():
        parser.error(f"输出目录已存在，拒绝覆盖: {output}")

    client = None
    if policy_name in {"llm", "multi_agent"} or args.baseline:
        provider = args.llm_provider or ("openai" if policy_name == "multi_agent" else "codex")
        try:
            client = llm_mod.make_client(
                provider, model=args.llm_model, timeout_s=args.llm_timeout,
                workdir=ROOT / "runs" / "_llm_scratch",
            )
        except Exception as exc:
            parser.error(f"LLM 客户端初始化失败: {exc}")

    if args.baseline:
        verdict = baselines.run_baseline(
            args.baseline,
            output,
            client=client,
            mode=mode,
            max_ads_rounds=ads_budget,
            max_hfss_rounds=hfss_budget,
            acknowledge_dfm=args.acknowledge_dfm,
            seed=args.seed,
            initial_params=initial or None,
            feedback_level=args.feedback_level,
        )
    else:
        runner = run_ads_hfss_ads if args.with_hfss else run_ads_only
        runtime_kwargs = {}
        if args.runtime == "dual_loop":
            from tools.agent.dual_loop import run_dual_loop
            runner = run_dual_loop
            runtime_kwargs = {"with_hfss":args.with_hfss,
                              "max_modeling_attempts":args.max_modeling_attempts,
                              "max_wall_s":args.max_wall_s}
        verdict = runner(
            output,
            max_ads_rounds=ads_budget,
            max_hfss_rounds=hfss_budget,
            mode=mode,
            auto_approve=auto_approve,
            skip_vcc=skip_vcc,
            acknowledge_dfm=args.acknowledge_dfm,
            seed=args.seed,
            initial_params=initial or None,
            policy_name=policy_name,
            feedback_level=args.feedback_level or "structured",
            llm_client=client,
            **runtime_kwargs,
        )

    # 终端只打印摘要，完整记录在 trajectory.jsonl / verdict.json。
    summary = {
        "status": verdict["status"],
        "evaluation_status": verdict.get("evaluation_status"),
        "workflow_status": verdict.get("workflow_status"),
        "scope": verdict["scope"],
        "success": verdict.get("success"),
        "full_success": verdict.get("full_success"),
        "hfss_confirmed": verdict.get("hfss_confirmed"),
        "reason": verdict["reason"],
        "baseline": verdict.get("baseline_id"),
        "policy": verdict.get("policy"),
        "feedback_level": verdict.get("feedback_level"),
        "design_revision": (verdict.get("design") or {}).get("revision"),
        "design_hash": (verdict.get("design") or {}).get("design_hash"),
        "parameters": verdict["parameters"],
        "used_budget": verdict["used_budget"],
        "ads_status": verdict.get("ads_status"),
        "hfss_status": verdict.get("hfss_status"),
        "ads_revalidation_status": verdict.get("ads_revalidation_status"),
        "version_consistency": verdict.get("version_consistency"),
        "llm_usage": verdict.get("llm_usage"),
        "elapsed_s": verdict.get("elapsed_s"),
        "runtime": "legacy" if args.baseline else args.runtime,
        "dual_loop": verdict.get("dual_loop"),
        "artifacts": {
            "directory": str(output),
            "verdict": str(output / "verdict.json"),
            "trajectory": str(output / "trajectory.jsonl"),
            "vcc": str(output / "vcc"),
            "design_revisions": str(output / "design_revisions"),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if verdict["status"] in {"PASS", "ADS_ONLY_PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
