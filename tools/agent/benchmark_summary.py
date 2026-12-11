"""汇总 agent loop 运行结果：成功率、自主性、修改率、ADS–HFSS 差异与轨迹完整性。

用法：
    python -m tools.agent.benchmark_summary runs/agent_loops --output runs/benchmark_summary

语义约束：
- ``evaluation_status=INVALID`` 只统计真正无效的数据，不把 BLOCKED/未评估算进去；
- ``success`` 是本次 scope 内达标，``full_success`` 仅指 ADS→HFSS→ADS 完整闭环；
- VCC 出现过 human 决策即视为 human-assisted，auto/skipped 不伪装成人审；
- 所有数字来自 verdict/observation/vcc 文件，缺文件时明确标记 trace 不完整。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

METRIC_NAMES = (
    "excess_il_db", "return_loss_db", "isolation_db",
    "split_ratio_error_db", "phase_imbalance_deg", "fbw_pct",
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def discover_runs(inputs: Iterable[Path]) -> list[Path]:
    runs: dict[Path, None] = {}
    for raw in inputs:
        path = Path(raw).resolve()
        if (path / "verdict.json").exists():
            runs[path] = None
            continue
        if not path.exists():
            continue
        for child in sorted(path.iterdir()):
            if child.is_dir() and (child / "verdict.json").exists():
                runs[child] = None
    return sorted(runs)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 6) if values else None


def _counter_dict(counter: Counter[str]) -> dict[str, int]:
    return {key: int(value) for key, value in sorted(counter.items())}


def _vcc_records(run_dir: Path, verdict: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    vcc_dir = run_dir / "vcc"
    if vcc_dir.exists():
        for path in sorted(vcc_dir.glob("*_vcc.json")):
            record = _load_json(path)
            if record:
                record["_path"] = str(path)
                records.append(record)
    if not records:
        # 旧运行可能只在 verdict 里保留了精简记录。
        records = [dict(item) for item in verdict.get("vcc_records") or []]
    return records


def _trace_status(run_dir: Path, verdict: dict[str, Any]) -> dict[str, Any]:
    required = {
        "verdict": run_dir / "verdict.json",
        "trajectory": run_dir / "trajectory.jsonl",
        "design": run_dir / "design.json",
        "vcc_manifest": run_dir / "vcc" / "manifest.json",
    }
    revisions = run_dir / "design_revisions"
    missing = [name for name, path in required.items() if not path.exists()]
    if not revisions.exists() or not any(revisions.glob("rev_*.json")):
        missing.append("design_revisions")
    observations = sorted(run_dir.glob("*_observation.json"))
    has_simulation = bool(verdict.get("used_budget", {}).get("ads")
                          or verdict.get("used_budget", {}).get("hfss"))
    if has_simulation and not observations:
        missing.append("observations")
    baseline = verdict.get("baseline_id")
    if baseline and not (run_dir / "baseline_config.json").exists():
        missing.append("baseline_config")
    return {
        "trace_complete": not missing,
        "missing": missing,
        "observation_files": len(observations),
        "design_revisions": len(list(revisions.glob("rev_*.json"))) if revisions.exists() else 0,
    }


def _observations(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(run_dir.glob("*_observation.json")):
        record = _load_json(path)
        if record:
            record["_path"] = str(path)
            rows.append(record)
    return rows


def _event_counts(run_dir: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    path = run_dir / "trajectory.jsonl"
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("event"):
                counts[str(event["event"])] += 1
    return counts


def _metric_values(observation: dict[str, Any]) -> dict[str, float]:
    values = {}
    for name, item in (observation.get("raw_metrics") or {}).items():
        value = item.get("value") if isinstance(item, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values[name] = float(value)
    return values


def _ads_hfss_gap(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """按 design_hash 配对 ADS/HFSS，统计指标差与 Level-3 S 参数差。"""
    by_design: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for observation in observations:
        design = observation.get("design") or {}
        design_hash = design.get("design_hash")
        simulator = observation.get("simulator")
        if not design_hash or simulator not in {"ads", "hfss"}:
            continue
        if observation.get("status") == "INVALID":
            continue
        by_design[design_hash][simulator] = observation

    metric_deltas: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    s_abs: list[float] = []
    s_db: dict[str, list[float]] = {name: [] for name in ("S11", "S21", "S31", "S23")}
    pairs = []
    for design_hash, pair in sorted(by_design.items()):
        if "ads" not in pair or "hfss" not in pair:
            continue
        ads, hfss = pair["ads"], pair["hfss"]
        ads_values, hfss_values = _metric_values(ads), _metric_values(hfss)
        delta_row = {}
        for name in METRIC_NAMES:
            if name in ads_values and name in hfss_values:
                delta = hfss_values[name] - ads_values[name]
                metric_deltas[name].append(delta)
                delta_row[name] = round(delta, 6)
        physics = hfss.get("physics_evidence") or ads.get("physics_evidence") or {}
        if physics.get("available"):
            abs_stats = physics.get("s_parameter_abs_delta") or {}
            if isinstance(abs_stats.get("max_abs"), (int, float)):
                s_abs.append(float(abs_stats["max_abs"]))
            for label, stats in (physics.get("s_parameter_db_delta") or {}).items():
                if label in s_db and stats and isinstance(stats.get("max_abs"), (int, float)):
                    s_db[label].append(float(stats["max_abs"]))
        pairs.append({
            "design_hash": design_hash,
            "ads_revision": (ads.get("design") or {}).get("revision"),
            "hfss_revision": (hfss.get("design") or {}).get("revision"),
            "hfss_minus_ads": delta_row,
        })

    metric_summary = {}
    for name, values in metric_deltas.items():
        metric_summary[name] = {
            "pairs": len(values),
            "mean_signed_db_or_unit": _mean(values),
            "mean_abs": _mean([abs(value) for value in values]),
            "max_abs": round(max((abs(value) for value in values), default=0.0), 6)
            if values else None,
        }
    return {
        "paired_designs": len(pairs),
        "metric_delta_hfss_minus_ads": metric_summary,
        "s_parameter_abs_delta_max": {
            "samples": len(s_abs),
            "mean": _mean(s_abs),
            "max": round(max(s_abs), 6) if s_abs else None,
        },
        "s_parameter_db_delta_abs_max": {
            label: {
                "samples": len(values),
                "mean": _mean(values),
                "max": round(max(values), 6) if values else None,
            }
            for label, values in s_db.items()
        },
        "pairs": pairs,
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    verdict = _load_json(run_dir / "verdict.json")
    if verdict is None:
        return {"run": run_dir.name, "path": str(run_dir), "error": "verdict.json 不可读"}
    baseline_config = _load_json(run_dir / "baseline_config.json") or {}
    vcc = _vcc_records(run_dir, verdict)
    sources = Counter(str(item.get("decision_source")) for item in vcc)
    modes = Counter(str(item.get("mode")) for item in vcc)
    human_assisted = any(item.get("decision_source") == "human" for item in vcc)
    blocked_decisions = sum(1 for item in vcc if item.get("decision") == "blocked")
    trace = _trace_status(run_dir, verdict)
    observations = _observations(run_dir)
    events = _event_counts(run_dir)
    invalid_action_events = (events.get("policy_error", 0)
                             + events.get("action_invalid", 0)
                             + events.get("revision_invalid", 0))
    budget = verdict.get("used_budget") or {}
    changes = verdict.get("parameter_changes") or []
    design = verdict.get("design") or {}
    llm_usage = verdict.get("llm_usage") or {}
    return {
        "run": run_dir.name,
        "path": str(run_dir),
        "baseline": verdict.get("baseline_id"),
        "baseline_label": (baseline_config.get("baseline") or {}).get("label"),
        "status": verdict.get("status"),
        "evaluation_status": verdict.get("evaluation_status"),
        "workflow_status": verdict.get("workflow_status"),
        "scope": verdict.get("scope"),
        "success": bool(verdict.get("success")),
        "full_success": bool(verdict.get("full_success")),
        "hfss_confirmed": bool(verdict.get("hfss_confirmed")),
        "ads_status": verdict.get("ads_status"),
        "hfss_status": verdict.get("hfss_status"),
        "ads_revalidation_status": verdict.get("ads_revalidation_status"),
        "feedback_level": verdict.get("feedback_level"),
        "policy": verdict.get("policy"),
        "used_budget": {"ads": int(budget.get("ads") or 0),
                        "hfss": int(budget.get("hfss") or 0)},
        "design_revision": design.get("revision"),
        "design_hash": design.get("design_hash"),
        "design_revisions": trace["design_revisions"],
        "parameter_change_count": len(changes),
        "parameter_changes": changes,
        "events": _counter_dict(events),
        "invalid_action_events": invalid_action_events,
        "noop_revision_events": events.get("revision_noop", 0),
        "evaluator_mismatch_events": events.get("evaluator_mismatch", 0),
        "llm_usage": llm_usage,
        "llm_calls": int(llm_usage.get("calls") or 0),
        "vcc": {
            "records": len(vcc),
            "decision_sources": _counter_dict(sources),
            "modes": _counter_dict(modes),
            "human_assisted": human_assisted,
            "blocked_decisions": blocked_decisions,
        },
        "autonomous": not human_assisted,
        "trace": {**trace, "observations": len(observations)},
        "ads_hfss_gap": _ads_hfss_gap(observations),
    }


def aggregate(run_rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in run_rows if "error" not in row]
    evaluated = [row for row in valid if row.get("evaluation_status") is not None]
    successes = [row for row in valid if row.get("success")]
    full = [row for row in valid if row.get("full_success")]
    human = [row for row in valid if not row.get("autonomous")]
    invalid = [row for row in evaluated if row.get("evaluation_status") == "INVALID"]
    blocked = [row for row in valid
               if str(row.get("workflow_status") or "").startswith("BLOCKED_")]
    not_evaluated = [row for row in valid if row.get("evaluation_status") is None]
    modifications = [row for row in valid if row.get("parameter_change_count", 0) > 0]
    llm_modifications = [
        row for row in modifications
        if any(str(change.get("source", "")).startswith("llm")
               for change in row.get("parameter_changes", []))
    ]
    runs_with_invalid_action = [row for row in valid if row.get("invalid_action_events", 0) > 0]
    ads_rounds = [row["used_budget"]["ads"] for row in valid]
    hfss_rounds = [row["used_budget"]["hfss"] for row in valid]
    tokens = [int((row.get("llm_usage") or {}).get("total_tokens") or 0) for row in valid]

    gap_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    s_abs: list[float] = []
    s_db: dict[str, list[float]] = defaultdict(list)
    paired = 0
    for row in valid:
        gap = row.get("ads_hfss_gap") or {}
        paired += int(gap.get("paired_designs") or 0)
        for name, stats in (gap.get("metric_delta_hfss_minus_ads") or {}).items():
            if stats.get("mean_abs") is not None:
                gap_acc[name]["mean_abs"].append(float(stats["mean_abs"]))
            if stats.get("max_abs") is not None:
                gap_acc[name]["max_abs"].append(float(stats["max_abs"]))
        abs_stats = gap.get("s_parameter_abs_delta_max") or {}
        if abs_stats.get("max") is not None:
            s_abs.append(float(abs_stats["max"]))
        for label, stats in (gap.get("s_parameter_db_delta_abs_max") or {}).items():
            if stats.get("max") is not None:
                s_db[label].append(float(stats["max"]))

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "totals": {
            "runs": len(run_rows),
            "readable_runs": len(valid),
            "unreadable_runs": len(run_rows) - len(valid),
            "evaluated_runs": len(evaluated),
            "not_evaluated_runs": len(not_evaluated),
            "success_runs": len(successes),
            "full_success_runs": len(full),
            "hfss_confirmed_runs": sum(1 for row in valid if row.get("hfss_confirmed")),
            "invalid_evaluation_runs": len(invalid),
            "blocked_runs": len(blocked),
            "human_assisted_runs": len(human),
            "autonomous_runs": len(valid) - len(human),
            "runs_with_modifications": len(modifications),
            "runs_with_llm_modifications": len(llm_modifications),
            "runs_with_invalid_action": len(runs_with_invalid_action),
            "trace_complete_runs": sum(1 for row in valid if row["trace"]["trace_complete"]),
        },
        "rates": {
            "success_over_all": _mean([1.0 if row.get("success") else 0.0 for row in valid]),
            "success_over_evaluated": _mean(
                [1.0 if row.get("success") else 0.0 for row in evaluated]
            ),
            "invalid_over_evaluated": _mean(
                [1.0 if row.get("evaluation_status") == "INVALID" else 0.0
                 for row in evaluated]
            ),
            "modification_rate": _mean([1.0 if row.get("parameter_change_count", 0) > 0
                                        else 0.0 for row in valid]),
            "invalid_modification_rate": (
                round(len(runs_with_invalid_action) / len(valid), 6)
                if valid else None
            ),
            "autonomous_rate": _mean([1.0 if row.get("autonomous") else 0.0 for row in valid]),
            "trace_complete_rate": _mean(
                [1.0 if row["trace"]["trace_complete"] else 0.0 for row in valid]
            ),
        },
        "rate_definitions": {
            "invalid_modification_rate": "runs with rejected/invalid actions divided by all readable runs; run-level rate, not action rejection probability",
        },
        "breakdown": {
            "status": _counter_dict(Counter(str(row.get("status")) for row in valid)),
            "evaluation_status": _counter_dict(
                Counter(str(row.get("evaluation_status")) for row in valid)
            ),
            "workflow_status": _counter_dict(
                Counter(str(row.get("workflow_status")) for row in valid)
            ),
            "scope": _counter_dict(Counter(str(row.get("scope")) for row in valid)),
            "baseline": _counter_dict(
                Counter(str(row.get("baseline") or "none") for row in valid)
            ),
            "vcc_decision_sources": _counter_dict(
                Counter(source for row in valid
                        for source, count in row["vcc"]["decision_sources"].items()
                        for _ in range(count))
            ),
        },
        "budget": {
            "ads_rounds_total": sum(ads_rounds),
            "hfss_rounds_total": sum(hfss_rounds),
            "ads_rounds_mean": _mean([float(value) for value in ads_rounds]),
            "hfss_rounds_mean": _mean([float(value) for value in hfss_rounds]),
            "ads_rounds_median": _median([float(value) for value in ads_rounds]),
            "hfss_rounds_median": _median([float(value) for value in hfss_rounds]),
        },
        "parameters": {
            "total_parameter_changes": sum(row.get("parameter_change_count", 0) for row in valid),
            "mean_changes_per_run": _mean(
                [float(row.get("parameter_change_count", 0)) for row in valid]
            ),
            "mean_changes_per_ads_round": (
                round(sum(row.get("parameter_change_count", 0) for row in valid)
                      / sum(ads_rounds), 6)
                if sum(ads_rounds) else None
            ),
            "invalid_action_events": sum(row.get("invalid_action_events", 0) for row in valid),
            "noop_revision_events": sum(row.get("noop_revision_events", 0) for row in valid),
            "evaluator_mismatch_events": sum(
                row.get("evaluator_mismatch_events", 0) for row in valid
            ),
        },
        "llm": {
            "total_calls": sum(int((row.get("llm_usage") or {}).get("calls") or 0)
                               for row in valid),
            "total_tokens": sum(tokens),
            "mean_tokens_per_run": _mean([float(value) for value in tokens]),
            "runs_with_llm": sum(1 for row in valid if row.get("llm_calls")),
        },
        "ads_hfss_gap": {
            "paired_designs_total": paired,
            "metric_mean_abs_across_runs": {
                name: {
                    "runs": len(values["mean_abs"]),
                    "mean": _mean(values["mean_abs"]),
                    "max": round(max(values["max_abs"]), 6) if values["max_abs"] else None,
                }
                for name, values in sorted(gap_acc.items())
            },
            "s_parameter_abs_delta_max": {
                "runs": len(s_abs),
                "mean": _mean(s_abs),
                "max": round(max(s_abs), 6) if s_abs else None,
            },
            "s_parameter_db_delta_abs_max": {
                label: {
                    "runs": len(values),
                    "mean": _mean(values),
                    "max": round(max(values), 6) if values else None,
                }
                for label, values in sorted(s_db.items())
            },
        },
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    totals = summary["totals"]
    rates = summary["rates"]
    lines = [
        "# EMDesignArena / RFDesignBench Agent Benchmark Summary",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "## 结论概览",
        "",
        f"- 运行数: {totals['runs']}（可读 {totals['readable_runs']}，不可读 {totals['unreadable_runs']}）",
        f"- 成功: {totals['success_runs']} / {totals['readable_runs']}"
        f"（full ADS→HFSS→ADS: {totals['full_success_runs']}）",
        f"- 已评估: {totals['evaluated_runs']}；未评估（BLOCKED/预算前）: {totals['not_evaluated_runs']}",
        f"- 评测 INVALID: {totals['invalid_evaluation_runs']}；流程 BLOCKED: {totals['blocked_runs']}",
        f"- 自主运行: {totals['autonomous_runs']}；人工参与: {totals['human_assisted_runs']}",
        f"- 发生真实参数修改: {totals['runs_with_modifications']}（其中 LLM 修改 "
        f"{totals['runs_with_llm_modifications']}）",
        f"- 轨迹完整: {totals['trace_complete_runs']} / {totals['readable_runs']}"
        f"（{_fmt(rates['trace_complete_rate'])}）",
        "",
        "## 状态分布",
        "",
        "| 维度 | 分布 |",
        "|---|---|",
    ]
    for key, value in summary["breakdown"].items():
        lines.append(f"| {key} | {json.dumps(value, ensure_ascii=False)} |")
    lines.extend([
        "",
        "## 预算与修改",
        "",
        f"- ADS 轮次: total={summary['budget']['ads_rounds_total']}, "
        f"mean={_fmt(summary['budget']['ads_rounds_mean'])}",
        f"- HFSS 轮次: total={summary['budget']['hfss_rounds_total']}, "
        f"mean={_fmt(summary['budget']['hfss_rounds_mean'])}",
        f"- 参数修改总数: {summary['parameters']['total_parameter_changes']}；"
        f"mean/run={_fmt(summary['parameters']['mean_changes_per_run'])}；"
        f"mean/ADS round={_fmt(summary['parameters']['mean_changes_per_ads_round'])}",
        f"- 非法/无效修改: runs={totals['runs_with_invalid_action']}，"
        f"rate={_fmt(rates['invalid_modification_rate'])}，"
        f"events={summary['parameters']['invalid_action_events']}",
        f"- LLM 调用: {summary['llm']['total_calls']} 次，"
        f"{summary['llm']['total_tokens']} tokens",
        "",
        "## ADS–HFSS 差异（同 design_hash 配对）",
        "",
        f"- 配对数: {summary['ads_hfss_gap']['paired_designs_total']}",
    ])
    for name, stats in summary["ads_hfss_gap"]["metric_mean_abs_across_runs"].items():
        lines.append(f"- {name}: runs={stats['runs']}, mean|Δ|={_fmt(stats['mean'])}, "
                     f"max|Δ|={_fmt(stats['max'])}")
    s_abs = summary["ads_hfss_gap"]["s_parameter_abs_delta_max"]
    lines.append(f"- |ΔS|max: runs={s_abs['runs']}, mean={_fmt(s_abs['mean'])}, "
                 f"max={_fmt(s_abs['max'])}")
    for label, stats in summary["ads_hfss_gap"]["s_parameter_db_delta_abs_max"].items():
        if stats["runs"]:
            lines.append(f"- |Δ{label}|max: runs={stats['runs']}, mean={_fmt(stats['mean'])}, "
                         f"max={_fmt(stats['max'])}")
    lines.extend([
        "",
        "## 逐运行明细",
        "",
        "| run | baseline | status | eval | workflow | scope | success | full | "
        "ADS | HFSS | reval | rev | Δparams | LLM calls | VCC sources | trace |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for row in rows:
        if "error" in row:
            lines.append(f"| {row['run']} | — | — | — | — | — | — | — | — | — | — | — | — | — | — | "
                         f"ERROR: {row['error']} |")
            continue
        sources = ",".join(f"{key}:{value}" for key, value in row["vcc"]["decision_sources"].items())
        trace = "ok" if row["trace"]["trace_complete"] else "missing:" + ",".join(row["trace"]["missing"])
        lines.append(
            f"| {row['run']} | {_fmt(row.get('baseline'))} | {_fmt(row.get('status'))} | "
            f"{_fmt(row.get('evaluation_status'))} | {_fmt(row.get('workflow_status'))} | "
            f"{_fmt(row.get('scope'))} | {_fmt(row.get('success'))} | "
            f"{_fmt(row.get('full_success'))} | {_fmt(row.get('ads_status'))} | "
            f"{_fmt(row.get('hfss_status'))} | {_fmt(row.get('ads_revalidation_status'))} | "
            f"{_fmt(row.get('design_revision'))} | {row.get('parameter_change_count', 0)} | "
            f"{row.get('llm_calls', 0)} | {sources or '—'} | {trace} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="run 目录，或包含多个 run 的父目录")
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark_summary"))
    args = parser.parse_args()

    runs = discover_runs(args.inputs)
    if not runs:
        parser.error("没有找到包含 verdict.json 的运行目录")
    rows = [summarize_run(run_dir) for run_dir in runs]
    summary = aggregate(rows)
    summary["inputs"] = [str(path) for path in args.inputs]
    summary["runs"] = rows
    _write_json(args.output / "benchmark_summary.json", summary)
    markdown = render_markdown(summary, rows)
    (args.output / "benchmark_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
