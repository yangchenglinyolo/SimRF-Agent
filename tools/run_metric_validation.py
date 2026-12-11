"""生成 metric_validation_report.json。

这个脚本只做“指标口径”验证，不启动 AEDT/HFSS，也不消耗许可证。
它把三件事分开记录：

1. Metric correctness：协议 schema、任务卡阈值、聚合语义、合成 S 参数测试；
2. Simulation validity：四份 3.5 GHz HFSS 基准是否已有真实 Touchstone 与求解日志；
3. Agent capability：Agent 能否在冻结任务上通过，当前尚未评测。

因此，即使 52 项合成测试全过，只要 HFSS 基准仍是 pending，
报告的 ``freeze_ready`` 就必须为 false，不能把 v0.1.1 当成 v0.2 冻结。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import platform
import re
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emdesignarena.metrics import (  # noqa: E402
    METRIC_DIRECTIONS,
    Status,
    TaskResult,
    evaluate_suite,
)

PROTOCOL_PATH = ROOT / "hub" / "standards" / "thresholds_v0.yaml"
DIFF_PATH = ROOT / "benchmarks" / "protocol" / "v0_1_v0_1_1_diff.json"
TASKS_DIR = ROOT / "benchmarks" / "tasks"
REPORT_PATH = ROOT / "metric_validation_report.json"

ALLOWED_ROLES = {"hard", "soft", "record"}
ALLOWED_DIRECTIONS = {"lower_is_better", "higher_is_better", "exact"}
ALLOWED_PROVENANCE = {"literature_calibrated", "project_definition", "hfss_calibrated"}
TASK_DEFINITION_ONLY_METRICS = {"split_ratio"}  # record 字段，不进入数值判定


class CheckLog:
    """收集静态检查结果；任何 FAIL 都会让 metric correctness 失败。"""

    def __init__(self):
        self.items: list[dict] = []

    def add(self, check_id: str, ok: bool, detail: str) -> None:
        self.items.append(
            {
                "id": check_id,
                "status": "PASS" if ok else "FAIL",
                "detail": detail,
            }
        )

    @property
    def passed(self) -> bool:
        return all(item["status"] == "PASS" for item in self.items)

    def failures(self) -> list[str]:
        return [item["id"] for item in self.items if item["status"] != "PASS"]


def _is_touchstone(name: str) -> bool:
    """识别 .s1p ... .s9p；耦合器基准是 4 端口，不能只认 s2p/s3p。"""
    lower = name.lower()
    return any(lower.endswith(f".s{ports}p") for ports in range(1, 10))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol() -> dict:
    with PROTOCOL_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_task_cards() -> list[dict]:
    cards = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            card = json.load(handle)
        card["_path"] = str(path.relative_to(ROOT)).replace("\\", "/")
        cards.append(card)
    return cards


def check_protocol(protocol: dict, log: CheckLog) -> dict:
    """检查 YAML 顶层版本、指标 schema、scope/aggregation 引用。"""
    log.add(
        "protocol.version",
        protocol.get("version") == "0.1.1"
        and protocol.get("revision") == "r2-candidate"
        and protocol.get("freeze_target") == "0.2",
        f"version={protocol.get('version')}, revision={protocol.get('revision')}, "
        f"freeze_target={protocol.get('freeze_target')}",
    )
    log.add(
        "protocol.not_frozen",
        protocol.get("frozen") is False
        and protocol.get("numbers_changed") is False
        and protocol.get("schema_changed") is True,
        f"frozen={protocol.get('frozen')}, numbers_changed={protocol.get('numbers_changed')}, "
        f"schema_changed={protocol.get('schema_changed')}",
    )

    scopes = protocol.get("evaluation_scopes", {})
    aggregations = protocol.get("aggregations", {})
    devices = protocol.get("devices", {})
    required = set(protocol.get("metric_schema", {}).get("required_fields", []))

    metric_count = 0
    missing_fields: list[str] = []
    bad_direction: list[str] = []
    bad_role: list[str] = []
    bad_limit: list[str] = []
    bad_scope: list[str] = []
    bad_aggregation: list[str] = []
    bad_provenance: list[str] = []
    direction_mismatch: list[str] = []

    for device, spec in devices.items():
        subtypes = set(spec.get("subtypes", {}))
        for name, metric in (spec.get("metrics") or {}).items():
            metric_count += 1
            label = f"{device}.{name}"
            absent = required - set(metric)
            if absent:
                missing_fields.append(f"{label}: {sorted(absent)}")
            if metric.get("role") not in ALLOWED_ROLES:
                bad_role.append(f"{label}: {metric.get('role')}")
            if metric.get("direction") not in ALLOWED_DIRECTIONS:
                bad_direction.append(f"{label}: {metric.get('direction')}")
            limit = metric.get("limit")
            if not isinstance(limit, dict) or set(limit) != {"easy", "medium", "hard"}:
                bad_limit.append(label)
            if metric.get("evaluation_scope") not in scopes:
                bad_scope.append(f"{label}: {metric.get('evaluation_scope')}")
            if metric.get("aggregation") not in aggregations:
                bad_aggregation.append(f"{label}: {metric.get('aggregation')}")
            if metric.get("provenance") not in ALLOWED_PROVENANCE:
                bad_provenance.append(f"{label}: {metric.get('provenance')}")
            applies = metric.get("applies_to")
            if applies is not None:
                values = applies if isinstance(applies, list) else [applies]
                for value in values:
                    if value not in subtypes:
                        bad_scope.append(f"{label}: applies_to={value}")
            code_direction = METRIC_DIRECTIONS.get(name)
            if code_direction is not None and code_direction != metric.get("direction"):
                direction_mismatch.append(
                    f"{label}: yaml={metric.get('direction')} code={code_direction}"
                )
            if name not in METRIC_DIRECTIONS and name not in TASK_DEFINITION_ONLY_METRICS:
                direction_mismatch.append(f"{label}: 代码没有定义该指标")

    log.add("schema.required_fields", not missing_fields, "; ".join(missing_fields) or "全部指标字段齐全")
    log.add("schema.roles", not bad_role, "; ".join(bad_role) or "role 只取 hard/soft/record")
    log.add("schema.directions", not bad_direction, "; ".join(bad_direction) or "direction 合法")
    log.add("schema.limits", not bad_limit, "; ".join(bad_limit) or "limit 均含 easy/medium/hard")
    log.add(
        "schema.scope_refs",
        not bad_scope,
        "; ".join(bad_scope) or f"{len(scopes)} 个命名 scope 全部可解析",
    )
    log.add(
        "schema.aggregation_refs",
        not bad_aggregation,
        "; ".join(bad_aggregation) or f"{len(aggregations)} 个聚合函数全部可解析",
    )
    log.add(
        "schema.provenance",
        not bad_provenance,
        "; ".join(bad_provenance) or "provenance 合法",
    )
    log.add(
        "schema.code_direction_consistency",
        not direction_mismatch,
        "; ".join(direction_mismatch) or "YAML 方向与参考实现一致",
    )

    # scope 内引用的 subtype 必须是已定义子类型；避免拼写错误悄悄失效。
    all_subtypes = {s for spec in devices.values() for s in spec.get("subtypes", {})}
    bad_scope_subtype = []
    for scope_name, scope in scopes.items():
        applies = scope.get("applies_to_subtype")
        if applies is None:
            continue
        values = applies if isinstance(applies, list) else [applies]
        for value in values:
            if value not in all_subtypes:
                bad_scope_subtype.append(f"{scope_name}: {value}")
    log.add(
        "schema.scope_subtypes",
        not bad_scope_subtype,
        "; ".join(bad_scope_subtype) or "scope 的 applies_to_subtype 均可解析",
    )

    # 协议里的验证状态必须与报告文件位置一致，避免 README/YAML 指向旧路径。
    status = protocol.get("validation_status", {})
    report_ref = status.get("report")
    resolved = (PROTOCOL_PATH.parent / report_ref).resolve() if report_ref else None
    log.add(
        "protocol.report_path",
        resolved == REPORT_PATH.resolve(),
        f"validation_status.report={report_ref} -> {resolved}",
    )
    log.add(
        "protocol.synthetic_status",
        bool(
            re.search(
                r"pass_\d+_of_\d+",
                str(status.get("synthetic_metric_tests", "")),
            )
        ),
        f"synthetic_metric_tests={status.get('synthetic_metric_tests')}",
    )
    log.add(
        "protocol.freeze_status",
        status.get("frozen") is False
        and status.get("hfss_benchmarks") in {"pending", "in_progress", "completed"}
        and status.get("independent_review") in {"pending", "in_progress", "completed"}
        and status.get("hard_constraint_acknowledgement", "").startswith("accepted"),
        f"frozen={status.get('frozen')}, hfss={status.get('hfss_benchmarks')}, "
        f"review={status.get('independent_review')}, "
        f"ack={status.get('hard_constraint_acknowledgement')}",
    )

    return {
        "versions": {
            "version": protocol.get("version"),
            "revision": protocol.get("revision"),
            "status": protocol.get("status"),
            "freeze_target": protocol.get("freeze_target"),
            "frozen": protocol.get("frozen"),
            "numbers_changed": protocol.get("numbers_changed"),
            "schema_changed": protocol.get("schema_changed"),
        },
        "counts": {
            "devices": len(devices),
            "metrics": metric_count,
            "scopes": len(scopes),
            "aggregations": len(aggregations),
        },
    }


def _limit_equal(task_value, protocol_value) -> bool:
    """布尔与数值分开比较，避免 True == 1 的 Python 陷阱。"""
    if isinstance(task_value, bool) or isinstance(protocol_value, bool):
        return task_value is protocol_value
    if isinstance(task_value, (int, float)) and isinstance(protocol_value, (int, float)):
        return math.isclose(float(task_value), float(protocol_value), abs_tol=1e-12)
    return task_value == protocol_value


def check_task_cards(protocol: dict, cards: list[dict], log: CheckLog) -> dict:
    """逐卡核对：字段、子类型、Easy 阈值、role、端口、频率计划和 HFSS 状态。"""
    required_fields = protocol.get("task_card_schema", {}).get("required_fields", [])
    devices = protocol.get("devices", {})
    per_card = []

    for card in cards:
        task_id = card.get("task_id", "unknown")
        problems: list[str] = []
        missing = [field for field in required_fields if field not in card]
        if missing:
            problems.append(f"缺字段 {missing}")

        device = card.get("device")
        spec = devices.get(device)
        if spec is None:
            problems.append(f"未知 device={device}")
            per_card.append(
                {"task_id": task_id, "status": "FAIL", "problems": problems}
            )
            continue

        subtype = card.get("subtype")
        if subtype not in spec.get("subtypes", {}):
            problems.append(f"subtype={subtype} 不在 {list(spec.get('subtypes', {}))}")

        if card.get("ports") != spec.get("ports"):
            problems.append(f"ports={card.get('ports')} != YAML {spec.get('ports')}")

        anchor = spec.get("anchor_band_GHz", [])
        center = card.get("frequency_plan", {}).get("center_GHz")
        if anchor and center is not None and not (anchor[0] <= center <= anchor[1]):
            problems.append(f"center_GHz={center} 不在 {anchor}")

        # 任务卡的每个 limit/role 必须能在 YAML 的同一 device 下找到 Easy 口径。
        for metric_name, limit in card.get("limits", {}).items():
            metric = spec.get("metrics", {}).get(metric_name)
            if metric is None:
                problems.append(f"limit {metric_name} 在 YAML 中不存在")
                continue
            easy = metric.get("limit", {}).get("easy")
            if not _limit_equal(limit, easy):
                problems.append(f"{metric_name}: task={limit} != easy={easy}")
            role = card.get("roles", {}).get(metric_name)
            if role != metric.get("role"):
                problems.append(f"{metric_name}: task role={role} != yaml role={metric.get('role')}")

        # 频率计划必须覆盖评测区间；阻带/通带不能落在仿真范围之外。
        plan = card.get("frequency_plan", {})
        sim = plan.get("simulation_GHz")
        if not sim or len(sim) != 2:
            problems.append("缺 simulation_GHz")
        else:
            bands = []
            if "passband_GHz" in plan:
                bands.append(plan["passband_GHz"])
            if "evaluation_band_GHz" in plan:
                bands.append(plan["evaluation_band_GHz"])
            if "band_GHz" in plan:
                bands.append(plan["band_GHz"])
            bands.extend(plan.get("stopbands_GHz", []))
            for band in bands:
                if band[0] < sim[0] or band[1] > sim[1]:
                    problems.append(f"band {band} 超出 simulation {sim}")

        if card.get("device") == "phase_shifter":
            if card.get("reference_state") not in card.get("target_metrics", {}).get("states", []):
                problems.append("reference_state 不在 states 中")
            states = card.get("target_metrics", {}).get("states", [])
            state_limit = card.get("limits", {}).get("phase_states_min")
            if state_limit is not None and len(states) < state_limit:
                problems.append(f"实际状态数 {len(states)} < phase_states_min {state_limit}")
            if card.get("target_metrics", {}).get("phase_bits") is not None:
                bits = card["target_metrics"]["phase_bits"]
                bit_limit = card.get("limits", {}).get("phase_bits_min", 0)
                if bits < bit_limit:
                    problems.append(f"phase_bits={bits} < phase_bits_min={bit_limit}")

            # 评价带与扫描范围必须分开；评价带太窄会让 20% FBW 要求无法自洽。
            eval_band = plan.get("evaluation_band_GHz")
            if not eval_band or len(eval_band) != 2:
                problems.append("移相器缺 evaluation_band_GHz")
            elif sim and len(sim) == 2:
                if not (sim[0] <= eval_band[0] < eval_band[1] <= sim[1]):
                    problems.append(f"evaluation_band {eval_band} 不在 simulation {sim} 内")
                fbw_limit = card.get("limits", {}).get("fbw_pct")
                if fbw_limit is not None:
                    rel = (
                        2.0
                        * (eval_band[1] - eval_band[0])
                        / (eval_band[1] + eval_band[0])
                        * 100.0
                    )
                    if rel < float(fbw_limit) - 1e-9:
                        problems.append(
                            f"evaluation_band 相对带宽 {rel:.3f}% < fbw_pct {fbw_limit}"
                        )
            if subtype == "analog":
                for field in (
                    "control_step_max_deg",
                    "max_phase_gap_deg",
                    "coverage_min_pct",
                ):
                    if field not in card.get("target_metrics", {}):
                        problems.append(f"模拟移相器缺 {field}")
        elif card.get("reference_state") is not None:
            problems.append("非移相器 reference_state 应为 null")

        if card.get("device") == "power_divider":
            eta = card.get("target_metrics", {}).get("target_power_share", [])
            outputs = card.get("port_roles", {}).get("output_ports", [])
            if len(eta) != len(outputs):
                problems.append("输出端口数与 eta 数量不一致")
            if abs(sum(float(x) for x in eta) - 1.0) > 1e-9:
                problems.append("target_power_share 之和不为 1")

        expected = {item.get("name") for item in card.get("expected_datasets", [])}
        required_sets = {"expected_pass", "expected_fail", "boundary", "invalid", "hfss_baseline"}
        if not required_sets.issubset(expected):
            problems.append(f"expected_datasets 缺 {sorted(required_sets - expected)}")
        for dataset in card.get("expected_datasets", []):
            if dataset.get("name") in {"expected_pass", "expected_fail", "boundary", "invalid"}:
                if not dataset.get("test_ids"):
                    problems.append(f"{dataset.get('name')} 缺 test_ids 映射")

        hfss = card.get("hfss_setup", {})
        if hfss.get("hfss_status") != "pending":
            problems.append("HFSS 未运行前 hfss_status 必须为 pending")
        artifacts = hfss.get("required_artifacts", [])
        if not any(str(name).endswith(".aedt") for name in artifacts):
            problems.append("required_artifacts 缺 .aedt")
        if not any(_is_touchstone(str(name)) for name in artifacts):
            problems.append("required_artifacts 缺 Touchstone")

        status = "PASS" if not problems else "FAIL"
        per_card.append(
            {
                "task_id": task_id,
                "device": device,
                "difficulty": card.get("difficulty"),
                "subtype": subtype,
                "status": status,
                "problems": problems,
            }
        )

    ok = len(cards) == 4 and all(item["status"] == "PASS" for item in per_card)
    log.add(
        "task_cards.easy_alignment",
        ok,
        f"{len(cards)} 张任务卡；问题: "
        + "; ".join(f"{c['task_id']} {c['problems']}" for c in per_card if c["problems"])
        if not ok
        else "4 张任务卡的 limit/role 与 YAML Easy 口径一致，端口/频率/HFSS 状态齐全",
    )
    return {"checked": len(cards), "cards": per_card, "status": "PASS" if ok else "FAIL"}


def check_diff(protocol: dict, diff: dict, log: CheckLog) -> dict:
    """核对 v0.1↔v0.1.1 差异记录，确保没有悄悄改数值。"""
    numeric = diff.get("numeric_threshold_changes", [])
    log.add(
        "diff.no_numeric_changes",
        numeric == [] and protocol.get("numbers_changed") is False,
        f"numeric_threshold_changes={numeric}, numbers_changed={protocol.get('numbers_changed')}",
    )
    log.add(
        "diff.version_alignment",
        str(diff.get("to_version", "")).startswith(str(protocol.get("version"))),
        f"diff.to_version={diff.get('to_version')}, yaml.version={protocol.get('version')}",
    )

    hard_changes = diff.get("hard_constraint_changes", [])
    ack_required = [c for c in hard_changes if c.get("requires_acknowledgement")]
    summary = diff.get("summary", {})
    log.add(
        "diff.hard_change_count",
        len(hard_changes) == summary.get("intentional_hard_constraint_changes"),
        f"hard_constraint_changes={len(hard_changes)}, "
        f"summary={summary.get('intentional_hard_constraint_changes')}",
    )

    ack = diff.get("acknowledgement", {})
    decisions = ack.get("decisions", [])
    decision_by_id = {item.get("id"): item for item in decisions}
    required_ids = {item.get("id") for item in ack_required}
    phase_conditions = (
        decision_by_id.get("phase_analog_continuity", {}).get("conditions", {})
    )
    phase_conditions_ok = all(
        field in phase_conditions
        for field in ("control_sampling", "max_phase_hole", "coverage", "classification")
    )
    every_change_decided = all(
        str(item.get("decision", "")).startswith("accepted") for item in ack_required
    )
    log.add(
        "diff.ack_recorded",
        ack.get("status") in {"accepted", "accepted_with_conditions"}
        and required_ids == set(decision_by_id)
        and phase_conditions_ok
        and every_change_decided,
        f"status={ack.get('status')}, decisions={sorted(decision_by_id)}, "
        f"required={sorted(required_ids)}, phase_conditions={phase_conditions_ok}",
    )

    fixed = diff.get("unintended_changes_found_and_fixed", [])
    log.add(
        "diff.unintended_documented",
        len(fixed) == summary.get("unintended_changes_found_and_fixed"),
        f"documented={len(fixed)}, summary={summary.get('unintended_changes_found_and_fixed')}",
    )

    # 公式修正必须同时出现在 diff 与 YAML，避免“代码改了、规范没改”。
    corrections = diff.get("metric_definition_corrections", [])
    yaml_formula = (
        protocol.get("devices", {})
        .get("power_divider", {})
        .get("metrics", {})
        .get("split_ratio_error_db", {})
        .get("formula", "")
    )
    correction = corrections[0] if corrections else {}
    corrected = correction.get("corrected_formula", "")
    log.add(
        "diff.formula_correction_synced",
        bool(correction) and yaml_formula.startswith(corrected),
        f"diff={corrected!r}, yaml={yaml_formula!r}",
    )

    semantics = {item.get("id") for item in diff.get("statistical_semantics_changes", [])}
    log.add(
        "diff.semantics_recorded",
        {"task_vs_suite", "invalid_vs_fail"}.issubset(semantics),
        f"statistical_semantics_changes={sorted(semantics)}",
    )

    return {
        "from_version": diff.get("from_version"),
        "to_version": diff.get("to_version"),
        "numeric_threshold_changes": numeric,
        "intentional_hard_changes": hard_changes,
        "loosened_hard_constraints": diff.get("loosened_hard_constraints", []),
        "unintended_changes_found_and_fixed": fixed,
        "metric_definition_corrections": corrections,
        "acknowledgement": diff.get("acknowledgement", {}),
    }


def check_aggregation(protocol: dict, log: CheckLog) -> dict:
    """核对任务级独立判定、套件成功率、同任务 worst 与 INVALID 语义。"""
    model = protocol.get("evaluation_model", {})
    task_agg = model.get("task_aggregation", {})
    suite_agg = model.get("suite_aggregation", {})
    trial_agg = model.get("robustness_trial_aggregation", {})

    log.add(
        "aggregation.task_independent",
        task_agg.get("function") == "independent_pass_fail"
        and "不同任务" in str(task_agg.get("rule", "")),
        f"function={task_agg.get('function')}, rule={task_agg.get('rule')}",
    )
    log.add(
        "aggregation.suite_success_rate",
        suite_agg.get("function") == "success_rate"
        and suite_agg.get("numerator") == "passed_tasks"
        and suite_agg.get("denominator") == "total_tasks",
        f"function={suite_agg.get('function')}, numerator={suite_agg.get('numerator')}, "
        f"denominator={suite_agg.get('denominator')}",
    )
    log.add(
        "aggregation.trial_worst_only",
        trial_agg.get("function") == "worst"
        and "跨 task_id" in str(trial_agg.get("forbidden", "")),
        f"function={trial_agg.get('function')}, forbidden={trial_agg.get('forbidden')}",
    )
    log.add(
        "aggregation.order",
        model.get("aggregation_order")
        == ["frequency", "port", "state", "robustness_trial"],
        f"aggregation_order={model.get('aggregation_order')}",
    )
    status_model = model.get("status_model", {})
    log.add(
        "status.precedence",
        status_model.get("precedence") == ["invalid", "fail", "pass"],
        f"precedence={status_model.get('precedence')}",
    )

    # 参考实现必须真的按“独立任务 + 成功率”统计，而不是跨任务取 worst。
    fake = [
        TaskResult("t_pass", "filter", Status.PASS, []),
        TaskResult("t_fail", "filter", Status.FAIL, []),
        TaskResult("t_invalid", "filter", Status.INVALID, []),
    ]
    suite = evaluate_suite(fake)
    log.add(
        "aggregation.suite_reference_impl",
        suite["pass_count"] == 1
        and suite["fail_count"] == 1
        and suite["invalid_count"] == 1
        and math.isclose(suite["success_rate"], 1 / 3),
        json.dumps(suite, ensure_ascii=False, sort_keys=True),
    )

    # 旧字段名必须已经清理，否则评测脚本仍可能按“实例”跨任务聚合。
    protocol_text = PROTOCOL_PATH.read_text(encoding="utf-8")
    legacy_tokens = [
        token
        for token in ("scalar_worst_instance", "worst_frequency_state_instance", "instances: all")
        if token in protocol_text
    ]
    log.add(
        "aggregation.legacy_names_removed",
        not legacy_tokens,
        f"残留旧字段: {legacy_tokens or 'none'}",
    )

    ok = log.passed  # 只表示本函数新增检查是否通过；总状态由汇总统一判断
    return {
        "status": "PASS" if ok else "FAIL",
        "task_level_independent": task_agg.get("function") == "independent_pass_fail",
        "suite_formula": "success_rate = passed_tasks / total_tasks",
        "cross_task_worst_forbidden": "跨 task_id" in str(trial_agg.get("forbidden", "")),
        "same_task_trials_worst": trial_agg.get("function") == "worst",
        "invalid_separate_from_fail": status_model.get("precedence")
        == ["invalid", "fail", "pass"],
        "reference_impl": suite,
    }


def _flatten(suite: unittest.TestSuite):
    for item in suite:
        if item is None:
            continue
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def run_synthetic_tests() -> dict:
    """运行 unittest，并逐条记录 PASS/FAIL/ERROR/SKIP。"""
    loader = unittest.TestLoader()
    # tests/ 没有 __init__.py，因此把 tests 自身作为 top_level_dir，
    # 生成与 `python -m unittest discover -s tests` 相同的测试 id。
    suite = loader.discover(
        str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT / "tests")
    )
    # 必须先收集测试对象：unittest 运行后会清理 suite 中的引用。
    tests = list(_flatten(suite))
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=0)
    result = runner.run(suite)

    failed = {test.id().removeprefix("tests."): trace for test, trace in result.failures}
    errored = {test.id().removeprefix("tests."): trace for test, trace in result.errors}
    skipped = {
        test.id().removeprefix("tests."): reason for test, reason in result.skipped
    }

    cases = []
    for test in tests:
        # 统一去掉可能的 tests. 前缀，让报告 id 与 discover -s tests 一致。
        test_id = test.id().removeprefix("tests.")
        if test_id in failed:
            status = "FAIL"
            message = failed[test_id].strip().splitlines()[-1][:500]
        elif test_id in errored:
            status = "ERROR"
            message = errored[test_id].strip().splitlines()[-1][:500]
        elif test_id in skipped:
            status = "SKIP"
            message = skipped[test_id]
        else:
            status = "PASS"
            message = ""
        cases.append(
            {
                "id": test_id,
                "status": status,
                "message": message,
            }
        )

    counts = {
        "total": len(cases),
        "passed": sum(1 for case in cases if case["status"] == "PASS"),
        "failed": len(failed),
        "errors": len(errored),
        "skipped": len(skipped),
    }
    counts["status"] = (
        "PASS" if counts["failed"] == 0 and counts["errors"] == 0 else "FAIL"
    )
    counts["cases"] = cases
    counts["stdout_tail"] = stream.getvalue().strip().splitlines()[-3:]
    return counts


def check_test_coverage(test_result: dict, log: CheckLog) -> list[str]:
    """用户点名的边界测试必须真实存在，不能只靠总通过数。"""
    ids = {case["id"] for case in test_result["cases"]}
    required = {
        "test_metrics.TestFilterMetrics.test_3db_interpolation_is_not_nearest_sample": "3 dB 交叉点线性插值",
        "test_metrics.TestFilterMetrics.test_sparse_passband_is_invalid": "稀疏通带采样",
        "test_metrics.TestFilterMetrics.test_no_3db_crossing_is_invalid_not_fail": "无 3 dB 交叉点 -> INVALID",
        "test_metrics.TestCouplerMetrics.test_phase_wrap_near_180": "耦合器 ±180° 相位折叠",
        "test_metrics.TestPhaseShifterMetrics.test_phase_wrap_range": "移相器解缠范围",
        "test_metrics.TestPhaseShifterMetrics.test_rms_wrap_350_and_minus_10": "RMS ±180° 折叠",
        "test_metrics.TestPhaseShifterMetrics.test_undeclared_reference_state_is_invalid": "参考态不得静默回退",
        "test_metrics.TestPhaseShifterMetrics.test_missing_reference_dataset_is_invalid": "参考态数据缺失 -> INVALID",
        "test_metrics.TestPhaseShifterMetrics.test_evaluation_band_excludes_sweep_margin": "评价带与扫描余量分离",
        "test_metrics.TestPhaseShifterMetrics.test_analog_coarse_control_sampling_is_invalid": "模拟控制采样过粗 -> INVALID",
        "test_metrics.TestPhaseShifterMetrics.test_analog_measured_phase_hole_fails": "模拟实测相位空洞 -> FAIL",
        "test_metrics.TestSuiteAndTrials.test_suite_success_rate_does_not_take_cross_task_worst": "套件成功率不跨任务取 worst",
        "test_metrics.TestSuiteAndTrials.test_same_task_trials_use_worst": "同任务重复试验取 worst",
        "test_metrics.TestSuiteAndTrials.test_suite_counts_invalid_separately": "INVALID 单独计数",
        "test_metrics.TestDividerMetrics.test_unequal_ratio_uses_target_not_absolute_amplitude": "不等分功分比相对目标 eta",
        "test_metrics.TestTouchstone.test_three_port_row_major_order": "Touchstone 三端口行序",
    }
    missing = [f"{test_id} ({label})" for test_id, label in required.items() if test_id not in ids]
    log.add(
        "tests.required_boundary_coverage",
        not missing,
        "; ".join(missing) or f"{len(required)} 个指定边界测试全部存在",
    )
    return sorted(required)


def check_dataset_traceability(cards: list[dict], test_result: dict, log: CheckLog) -> dict:
    """每类器件的 synthetic 数据集必须能追到实际执行且通过的测试。"""
    status_by_id = {case["id"]: case["status"] for case in test_result["cases"]}
    per_card = []
    for card in cards:
        missing = []
        not_passed = []
        mapped = 0
        for dataset in card.get("expected_datasets", []):
            if dataset.get("kind") != "synthetic":
                continue
            for test_id in dataset.get("test_ids", []):
                mapped += 1
                if test_id not in status_by_id:
                    missing.append(test_id)
                elif status_by_id[test_id] != "PASS":
                    not_passed.append(f"{test_id}={status_by_id[test_id]}")
        per_card.append(
            {
                "task_id": card["task_id"],
                "mapped_test_cases": mapped,
                "missing": missing,
                "not_passed": not_passed,
                "status": "PASS" if not missing and not not_passed else "FAIL",
            }
        )
    ok = all(item["status"] == "PASS" for item in per_card)
    log.add(
        "tests.dataset_traceability",
        ok,
        f"{len(per_card)} 张任务卡的 synthetic 数据集 -> 测试映射: "
        + ("全部存在且 PASS" if ok else json.dumps(per_card, ensure_ascii=False)),
    )
    return {"status": "PASS" if ok else "FAIL", "cards": per_card}


RUN_ROOT = ROOT / "runs" / "hfss_baselines_v011"
VALIDITY_REPORT_PATH = ROOT / "validation" / "simulation_validity_report.json"
RUN_DIR_BY_TASK = {
    "divider_3p5_wilkinson": "wilkinson_3p5",
    "coupler_3p5_branchline": "branchline_3p5_protocol_v1",
    "filter_3p5_3rd_order_bpf": "bpf_3p5_protocol_v1",
    "phase_shifter_3p5_reflective": "rtps_3p5",
}


def _load_validity_report() -> dict[str, dict]:
    if not VALIDITY_REPORT_PATH.is_file():
        return {}
    data = json.loads(VALIDITY_REPORT_PATH.read_text(encoding="utf-8"))
    return {item.get("task_id"): item for item in data.get("benchmarks", [])}


def check_hfss_benchmarks(cards: list[dict]) -> dict:
    """只读取产物与独立复核报告，绝不启动 AEDT。"""
    validity = _load_validity_report()
    benchmarks = []
    for card in cards:
        task_id = card["task_id"]
        run_name = RUN_DIR_BY_TASK.get(task_id, task_id)
        artifact_dir = RUN_ROOT / run_name
        required = card.get("hfss_setup", {}).get("required_artifacts", [])
        present = []
        if artifact_dir.is_dir():
            present = sorted(path.name for path in artifact_dir.rglob("*") if path.is_file())
        present_set = set(present)
        missing_required = [
            name for name in required if Path(name).name not in present_set
        ]
        touchstone = [name for name in present if _is_touchstone(name)]
        entry = validity.get(task_id)
        if entry:
            status = entry.get("status", "PENDING")
            simulation_validity = entry.get("simulation_validity", status)
            independent_review = entry.get("independent_review", "PENDING")
            blocking_reason = entry.get("blocking_reason", "")
        else:
            status = "PENDING"
            simulation_validity = "PENDING"
            independent_review = "PENDING"
            blocking_reason = (
                "尚无 validation/simulation_validity_report.json 的独立复核条目；"
                "不能把合成测试通过当成仿真有效性。"
            )
        benchmarks.append(
            {
                "task_id": task_id,
                "device": card.get("device"),
                "difficulty": card.get("difficulty"),
                "subtype": card.get("subtype"),
                "run_name": run_name,
                "artifact_dir": str(artifact_dir.relative_to(ROOT)).replace("\\", "/"),
                "hfss_status": card.get("hfss_setup", {}).get("hfss_status"),
                "required_artifacts": required,
                "present_artifacts": present,
                "missing_required_artifacts": missing_required,
                "touchstone_present": bool(touchstone),
                "metric_evaluator": "ready",
                "independent_review": independent_review,
                "simulation_validity": simulation_validity,
                "agent_capability": "NOT_EVALUATED",
                "status": status,
                "blocking_reason": blocking_reason,
            }
        )

    statuses = [item["status"] for item in benchmarks]
    if all(status in {"VALID_PASS", "VALID_FAIL"} for status in statuses):
        overall = "PASS"
    elif any(status == "INVALID" for status in statuses):
        overall = "FAIL"
    else:
        overall = "PENDING"
    return {
        "status": overall,
        "hfss_launched": any(
            any(name.lower().endswith(".aedt") for name in item["present_artifacts"])
            for item in benchmarks
        ),
        "run_authorized": True,
        "validity_report": str(VALIDITY_REPORT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "validity_report_present": VALIDITY_REPORT_PATH.is_file(),
        "note": "本脚本只读取 runs/hfss_baselines_v011 与 validation/ 的产物；"
        "VALID_FAIL 是有效证据，INVALID 不是。",
        "benchmarks": benchmarks,
    }


def source_hashes(cards: list[dict]) -> dict:
    paths = [
        PROTOCOL_PATH,
        DIFF_PATH,
        ROOT / "src" / "emdesignarena" / "metrics.py",
        ROOT / "src" / "emdesignarena" / "touchstone.py",
        ROOT / "tests" / "test_metrics.py",
    ]
    paths.extend(TASKS_DIR / Path(card["_path"]).name for card in cards)
    return {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
        for path in paths
        if path.exists()
    }


def main() -> int:
    protocol = load_protocol()
    cards = load_task_cards()
    diff = json.loads(DIFF_PATH.read_text(encoding="utf-8"))

    log = CheckLog()
    protocol_info = check_protocol(protocol, log)
    task_info = check_task_cards(protocol, cards, log)
    diff_info = check_diff(protocol, diff, log)
    aggregation_info = check_aggregation(protocol, log)
    test_result = run_synthetic_tests()
    status_text = (
        protocol.get("validation_status", {}).get("synthetic_metric_tests", "")
    )
    count_match = re.search(r"pass_(\d+)_of_(\d+)", str(status_text))
    log.add(
        "protocol.synthetic_count_matches",
        bool(count_match)
        and int(count_match.group(1)) == test_result["passed"]
        and int(count_match.group(2)) == test_result["total"],
        f"yaml={status_text}, actual={test_result['passed']}/{test_result['total']}",
    )
    coverage = check_test_coverage(test_result, log)
    traceability = check_dataset_traceability(cards, test_result, log)
    task_info["dataset_traceability"] = traceability
    hfss_info = check_hfss_benchmarks(cards)

    static_ok = log.passed
    metric_correctness = static_ok and test_result["status"] == "PASS"

    blockers = []
    if hfss_info["status"] == "PENDING":
        blockers.append(
            "四份 3.5 GHz HFSS 基准尚未全部完成独立复核（runs/hfss_baselines_v011 + validation/）。"
        )
    if hfss_info["status"] == "FAIL":
        blockers.append(
            "至少一份 HFSS 基准为 INVALID；INVALID 不能作为模拟有效性证据。"
        )
    review_pending = [
        item["task_id"]
        for item in hfss_info["benchmarks"]
        if item["independent_review"] != "PASS"
    ]
    if review_pending:
        blockers.append(f"独立复核未通过: {review_pending}")
    if protocol.get("frozen") is not True:
        blockers.append("协议仍是 candidate-protocol-not-frozen，冻结目标为 v0.2。")

    per_benchmark_status = {
        item["task_id"]: item["status"] for item in hfss_info["benchmarks"]
    }
    if hfss_info["status"] == "PASS":
        simulation_status = "PASS"
        simulation_reason = (
            "四份基准均达到 VALID_PASS 或 VALID_FAIL：求解收敛、数据完整、"
            "独立脚本复核一致。基准性能可以是 FAIL，但仿真有效性成立。"
        )
    elif hfss_info["status"] == "FAIL":
        simulation_status = "FAIL"
        simulation_reason = "至少一份基准为 INVALID，不能证明仿真有效性。"
    else:
        simulation_status = "PENDING"
        simulation_reason = "四份 HFSS 基准尚未全部完成真实求解与独立复核。"

    report = {
        "report_version": "1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "report_path": str(REPORT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "protocol": {
            **protocol_info,
            "path": str(PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
        "trust_layers": {
            "metric_correctness": {
                "status": "PASS" if metric_correctness else "FAIL",
                "evidence": (
                    f"静态检查 {sum(1 for item in log.items if item['status'] == 'PASS')}/"
                    f"{len(log.items)} 通过；合成测试 {test_result['passed']}/"
                    f"{test_result['total']} 通过。"
                ),
                "scope": "指标公式、阈值边界、端口/状态/频率插值、聚合语义、Touchstone 解析。",
            },
            "simulation_validity": {
                "status": simulation_status,
                "reason": simulation_reason,
                "per_benchmark_status": per_benchmark_status,
                "required_evidence": [
                    "可重跑的 .aedt 工程",
                    "真实 .sNp Touchstone（按器件端口数）",
                    "求解日志与收敛信息",
                    "设计变量、端口映射、去嵌设置",
                    "独立脚本复核结果与 SHA256",
                ],
                "acceptance": "VALID_PASS 与 VALID_FAIL 均为有效证据；INVALID 不是。",
            },
            "agent_capability": {
                "status": "NOT_EVALUATED",
                "reason": "Agent 尚未在冻结任务上运行；不能用指标参考实现的测试结果替代 Agent 能力评测。",
            },
        },
        "static_checks": {
            "status": "PASS" if static_ok else "FAIL",
            "checks": log.items,
            "failure_ids": log.failures(),
        },
        "synthetic_tests": {
            **test_result,
            "required_boundary_coverage": coverage,
            "runner": "python -m unittest discover -s tests -v",
        },
        "constraint_diff": diff_info,
        "review_findings": [
            {
                "id": "power_divider_split_ratio_sign",
                "layer": "metric_correctness",
                "status": "fixed_before_hfss",
                "detail": "功分比公式的目标比值方向写反；已改为 10log10(eta_out1/eta_out2)，并用 2:1 不等分测试锁定。",
            },
            {
                "id": "invalid_precedence",
                "layer": "metric_correctness",
                "status": "fixed",
                "detail": "任务只要有一个指标 INVALID，就不再同时报告 hard_failures；避免把“无法判定”误读成“性能失败”。",
            },
            {
                "id": "phase_rms_fixture_semantics",
                "layer": "test_fixture",
                "status": "fixed",
                "detail": "RMS 是相对参考态的差分误差；给所有状态加同一绝对偏移会被抵消，测试改为注入差分误差。",
            },
            {
                "id": "band_edge_interpolation",
                "layer": "test_fixture",
                "status": "fixed",
                "detail": "合成通带显式包含冻结边缘并加入缓变峰值；避免平坦通带的中心峰值由浮点噪声决定、边缘被过渡带插值污染。",
            },
            {
                "id": "task_vs_suite",
                "layer": "aggregation",
                "status": "implemented",
                "detail": "任务独立 Pass/Fail；套件只统计成功率与 INVALID 率；worst 仅用于同一 task_id 的重复试验。",
            },
            {
                "id": "phase_reference_fallback",
                "layer": "metric_correctness",
                "status": "fixed_before_hfss",
                "detail": "移相器不再静默改选参考态；reference_state 缺失、未声明或数据缺失一律 INVALID。",
            },
            {
                "id": "phase_evaluation_band",
                "layer": "metric_correctness",
                "status": "fixed_before_hfss",
                "detail": "相移/RMS/IL/RL 只在 evaluation_band_GHz（3.15-3.85 GHz，20% 相对带宽）内统计；2.5-4.5 GHz 扫描余量只用于 FBW 提取。",
            },
            {
                "id": "phase_analog_continuity_conditions",
                "layer": "protocol",
                "status": "approved_with_conditions",
                "detail": "模拟型连续性：control_step_max_deg 约束声明采样，max_phase_gap_deg 约束实测空洞，coverage_min_pct 约束覆盖率；声明过粗 INVALID，实测空洞 FAIL。",
            },
            {
                "id": "freeze_allows_valid_fail",
                "layer": "simulation_validity",
                "status": "documented",
                "detail": "v0.2 冻结不再要求四份基准工程性能 PASS；VALID_PASS 与 VALID_FAIL 都可作为模拟有效性证据，INVALID 不可。",
            },
        ],
        "task_cards": task_info,
        "aggregation_checks": aggregation_info,
        "hfss_benchmarks": hfss_info,
        "freeze_readiness": {
            "ready": bool(
                metric_correctness
                and hfss_info["status"] == "PASS"
                and not review_pending
            ),
            "protocol_frozen": protocol.get("frozen") is True,
            "target_version": "0.2",
            "blockers": blockers,
            "rule": "metric correctness PASS；四份基准均为 VALID_PASS 或 VALID_FAIL，"
            "求解收敛、数据完整且独立复核一致；三项 Hard 变更审批已记录。"
            "达到后才考虑冻结 v0.2；INVALID 不能作为证据，性能 FAIL 可以。",
        },
        "methodology": {
            "frequency_interpolation": "幅度类指标在冻结区间边界做线性 dB 插值；相位类指标只使用原始频点，避免 ±180° 附近插值。",
            "sparse_sampling": "通带少于 5 个原始频点或相邻间隔超过中位间隔 5 倍时判 INVALID。",
            "bandwidth": "3 dB 带宽由峰值两侧线性插值提取；找不到交叉点或判据在扫频边界仍成立时判 INVALID。",
            "phase_rms": "同一频率下相对冻结参考态计算差分相位；wrap_180 后对全部声明状态取 RMS；再在 evaluation_band 内取最差。",
            "phase_evaluation_band": "evaluation_band_GHz 与 simulation_GHz 分离；评价带不得窄于 fbw_pct 要求，扫描两侧留余量。",
            "phase_reference_state": "reference_state 必须由任务卡冻结且存在于声明状态与数据中；任何缺失均判 INVALID，不静默回退。",
            "phase_analog_continuity": "声明目标间隔<=control_step_max_deg；实测排序后最大相邻空洞<=max_phase_gap_deg；coverage>=coverage_min_pct。",
            "invalid_vs_fail": "求解未收敛、端口/状态缺失、NaN、频率网格不一致等只判 INVALID；任务有 INVALID 指标时不列 hard_failures。",
            "task_vs_suite": "每个 task_id 独立 Pass/Fail；套件只统计 success_rate 与 invalid_rate；worst 仅用于同一 task_id 的重复试验。",
            "simulation_validity": "真实 HFSS Touchstone 由第二套独立脚本复核；VALID_FAIL 计入证据，INVALID 不计入。",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cwd": str(ROOT),
        },
        "source_sha256": source_hashes(cards),
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "report": str(REPORT_PATH),
            "metric_correctness": report["trust_layers"]["metric_correctness"]["status"],
            "static_failures": log.failures(),
            "synthetic_tests": {
                "total": test_result["total"],
                "passed": test_result["passed"],
                "failed": test_result["failed"],
                "errors": test_result["errors"],
            },
            "simulation_validity": simulation_status,
            "hfss_status": hfss_info["status"],
            "freeze_ready": report["freeze_readiness"]["ready"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0 if metric_correctness else 1


if __name__ == "__main__":
    raise SystemExit(main())
