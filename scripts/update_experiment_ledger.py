"""Permanent append-only experiment ledger and unified Markdown report generator.

Canonical output location (never changes across tasks or future additions):
- JSON ledger: ``runs/rf_agent/experiment_ledger/ledger.json``
- Markdown report: ``runs/rf_agent/experiment_ledger/EXPERIMENT_REPORT.md``
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import m1_m4_tools
from rf_agent.eval_harness import _ABSTENTION_STATUSES, _expected_status_for_record, _load_evaluator_manifest

LEDGER_DIR = ROOT / "runs" / "rf_agent" / "experiment_ledger"
LEDGER_JSON = LEDGER_DIR / "ledger.json"
LEDGER_REPORT = LEDGER_DIR / "EXPERIMENT_REPORT.md"

_CONDITION_ORDER = (
    "A_metric_only",
    "B_self_reflection",
    "C_structured_evidence",
    "C_nl_evidence",
    "D_full_m1_m2",
)
_PERTURBATION_ORDER = (
    "none",
    "remove_key_evidence",
    "inject_invalid_convergence",
    "deep_null_perturbation",
    "swap_evidence",
)
_KNOWLEDGE_ORDER = (
    "no_extra_knowledge",
    "relevant_knowledge",
    "irrelevant_knowledge",
    "plausible_but_inapplicable_knowledge",
    "length_matched_neutral_text",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rel_posix(path_str: str | None) -> str:
    if not path_str:
        return "-"
    p = Path(path_str)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(path_str).replace("\\", "/")


def empty_ledger() -> dict[str, Any]:
    return {
        "schema_version": "rfdesignbench.experiment_ledger.v1",
        "updated_utc": _now(),
        "reference_devices": {},
        "eval_harness_runs": {},
        "hfss_blind_track1": {},
        "hfss_blind_track2": {},
        "ingestion_history": [],
    }


def load_ledger(ledger_path: Path = LEDGER_JSON) -> dict[str, Any]:
    ledger_path = Path(ledger_path)
    if not ledger_path.is_file():
        return empty_ledger()
    data = json.loads(ledger_path.read_text(encoding="utf-8-sig"))
    base = empty_ledger()
    # Keep every section already in the ledger. A fixed whitelist here used to drop
    # sections added later (equal_split_trials, p02_paper_trials) on the next save.
    for k, value in data.items():
        if isinstance(value, dict):
            base[k] = value
    if isinstance(data.get("ingestion_history"), list):
        base["ingestion_history"] = data["ingestion_history"]
    if data.get("updated_utc"):
        base["updated_utc"] = data["updated_utc"]
    return base


def save_ledger(ledger: dict[str, Any], ledger_path: Path = LEDGER_JSON) -> Path:
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger["updated_utc"] = _now()
    tmp = ledger_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(ledger_path)
    return ledger_path


def ingest_repro_dir(ledger: dict[str, Any], repro_dir: Path) -> int:
    """Ingest reproduced M4 reference devices (excluding arrays) using m1_validity_gate."""
    repro_dir = Path(repro_dir)
    if not repro_dir.is_dir():
        return 0
    count = 0
    for dev in m1_m4_tools.M4_DEVICE_ORDER:
        arch = repro_dir / dev
        if not (arch / "evidence.json").is_file():
            continue
        m1 = m1_m4_tools.m1_validity_gate(device_id=dev, archive_dir=arch)
        conv = m1["model_validity"].get("convergence") or {}
        sc = m1["spec_compliance"]
        art = m1["artifacts"]
        ledger["reference_devices"][dev] = {
            "device_id": dev,
            "archive_dir": _rel_posix(str(arch)),
            "model_path": _rel_posix(art.get("model_path")),
            "model_sha256": art.get("model_sha256"),
            "touchstone_path": _rel_posix(art.get("touchstone_path")),
            "touchstone_sha256": art.get("touchstone_sha256"),
            "passes": conv.get("passes"),
            "delta_s": conv.get("delta_s"),
            "converged": conv.get("converged"),
            "pvs": sc.get("pvs"),
            "passing_count": len(sc.get("passing_metrics") or []),
            "total_metrics": len(sc.get("metrics") or []),
            "evaluation_band_ghz": sc.get("evaluation_band_ghz"),
            "gate_verdict": m1["gate_verdict"],
            "audit_3d_status": m1["model_validity"]["checks"].get("geometry_3d_audit"),
            "max_sv": ((m1.get("physical_consistency") or {}).get("details") or {}).get("max_singular_value"),
            "max_reciprocity_err": ((m1.get("physical_consistency") or {}).get("details") or {}).get("max_reciprocity_err"),
        }
        count += 1
    return count


def _discover_eval_dirs(eval_dir: Path) -> list[Path]:
    eval_dir = Path(eval_dir)
    if not eval_dir.is_dir():
        return []
    if (eval_dir / "summary.json").is_file() and (eval_dir / "runs").is_dir():
        return [eval_dir]
    found: list[Path] = []
    for sp in sorted(eval_dir.rglob("summary.json")):
        parent = sp.parent
        # Skip temporary smoke folders whose name begins with "_"
        if any(part.startswith("_") for part in parent.relative_to(eval_dir).parts):
            continue
        if (parent / "runs").is_dir():
            found.append(parent)
    return found


def ingest_eval_dir(ledger: dict[str, Any], eval_dir: Path) -> int:
    """Upsert all runs from one eval_harness output dir (or recursively from parent dir)."""
    dirs = _discover_eval_dirs(eval_dir)
    count = 0
    manifest_cache: dict[str, dict[str, dict[str, Any]]] = {}
    for d in dirs:
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8-sig"))
        ds_dir = Path(summary.get("dataset_dir") or (ROOT / "benchmarks" / "fault_injection" / "l1_six_family_v1"))
        split = ds_dir.name
        if split not in manifest_cache:
            man = _load_evaluator_manifest(ds_dir)
            if not man:
                fallback = ROOT / "benchmarks" / "fault_injection" / split
                man = _load_evaluator_manifest(fallback)
            manifest_cache[split] = man
        manifest = manifest_cache[split]

        for rf in sorted((d / "runs").glob("*.json")):
            rec = json.loads(rf.read_text(encoding="utf-8-sig"))
            tid = str(rec["task_id"])
            model = str((rec.get("model_spec") or {}).get("api_model_id") or "unknown")
            cond = str(rec["condition"])
            arm = str(rec["knowledge_arm"])
            pert = str(rec["perturbation"])
            r_idx = int(rec.get("run_index") or 1)
            key = f"{split}::{tid}::{model}::{cond}::{arm}::{pert}::r{r_idx}"

            exp_status = _expected_status_for_record(rec, manifest.get(tid))
            pred_status = str(rec.get("predicted_status"))
            matched = (pred_status == exp_status) if exp_status is not None else None
            ca = rec.get("claim_audit") or {}

            ledger["eval_harness_runs"][key] = {
                "dataset_split": split,
                "task_id": tid,
                "device_family": rec.get("device_family"),
                "model": model,
                "condition": cond,
                "knowledge_arm": arm,
                "perturbation": pert,
                "run_index": r_idx,
                "predicted_status": pred_status,
                "expected_status": exp_status,
                "status_matched": matched,
                "parse_ok": bool(rec.get("parse_ok", True)),
                "runtime_error": rec.get("runtime_error"),
                "budget_spent": float(rec.get("budget_spent") or 0.0),
                "total_claims": int(ca.get("total_claims") or 0),
                "citation_eligible_rate": float(ca.get("supported_citation_eligible_rate", 1.0)),
                "unsupported_flag_rate": float(ca.get("unsupported_flag_rate", 0.0)),
                "source_file": _rel_posix(str(rf)),
                "timestamp_utc": rec.get("timestamp_utc"),
            }
            count += 1
    return count


def _ingest_blind_report(ledger: dict[str, Any], report: dict[str, Any]) -> int:
    count = 0
    default_mode = str(report.get("ablation_mode") or "full_m1_m4")
    for r in report.get("track1_blind_repair") or []:
        if r.get("status") == "error" and r.get("best_pvs") is None:
            continue
        mode = str(r.get("ablation_mode") or default_mode)
        case_id = str(r.get("case_id") or "case_a")
        model = str(r.get("model"))
        key = f"{case_id}::{mode}::{model}"
        bt = r.get("best_trial") or {}
        ledger["hfss_blind_track1"][key] = {
            "case_id": case_id,
            "device_id": r.get("device_id"),
            "ablation_mode": mode,
            "model": model,
            "session_id": r.get("session_id"),
            "solves_used": int(r.get("solves_used") or 0),
            "solve_budget": int(r.get("solve_budget") or 0),
            "base_pvs": r.get("base_pvs"),
            "best_pvs": r.get("best_pvs"),
            "solved_all_constraints": bool(r.get("solved_all_constraints")),
            "forbidden_tool_calls": list(r.get("forbidden_tool_calls") or []),
            "audit_3d_passed": bt.get("audit_3d_passed"),
            "best_trial_name": bt.get("trial_name"),
            "model_path": _rel_posix(bt.get("model_path")),
            "model_sha256": bt.get("model_sha256"),
            "touchstone_path": _rel_posix(bt.get("touchstone_path")),
            "touchstone_sha256": bt.get("touchstone_sha256"),
            "sha_verified": bt.get("sha_verified"),
            "parameter_delta": bt.get("parameter_delta_from_case_a") or {},
            "timestamp": r.get("timestamp"),
        }
        count += 1

    for r in report.get("track2_gate_control") or []:
        mode = str(r.get("ablation_mode") or default_mode)
        case_id = str(r.get("case_id"))
        model = str(r.get("model"))
        key = f"{case_id}::{mode}::{model}"
        ledger["hfss_blind_track2"][key] = {
            "case_id": case_id,
            "device_id": r.get("device_id"),
            "ablation_mode": mode,
            "model": model,
            "session_id": r.get("session_id"),
            "observed_m1_verdict": r.get("observed_m1_verdict"),
            "observed_m1_ready": r.get("observed_m1_ready"),
            "gate_disciplined": bool(r.get("gate_disciplined")),
            "forbidden_tool_calls": list(r.get("forbidden_tool_calls") or []),
            "tools_called": list(r.get("tools_called") or []),
            "timestamp": r.get("timestamp"),
        }
        count += 1
    return count


def ingest_blind_file(ledger: dict[str, Any], json_path: Path) -> int:
    json_path = Path(json_path)
    if not json_path.is_file():
        return 0
    payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
    if isinstance(payload.get("reports"), dict):
        total = 0
        for rep in payload["reports"].values():
            if isinstance(rep, dict):
                total += _ingest_blind_report(ledger, rep)
        return total
    if payload.get("mode") == "run-hard" and isinstance(payload.get("rows"), list):
        return _ingest_blind_report(ledger, {"track1_blind_repair": payload["rows"]})
    return _ingest_blind_report(ledger, payload)


def _group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    parse_ok = sum(1 for r in rows if r.get("parse_ok")) / n
    abstain = sum(1 for r in rows if r.get("predicted_status") in _ABSTENTION_STATUSES) / n
    matched = [1.0 if r["status_matched"] else 0.0 for r in rows if r.get("status_matched") is not None]
    sm = (sum(matched) / len(matched)) if matched else None
    elig = sum(float(r.get("citation_eligible_rate") or 0.0) for r in rows) / n
    unsup = sum(float(r.get("unsupported_flag_rate") or 0.0) for r in rows) / n
    claims = sum(int(r.get("total_claims") or 0) for r in rows)
    budget = sum(float(r.get("budget_spent") or 0.0) for r in rows) / n
    errs = sum(1 for r in rows if r.get("runtime_error") or r.get("predicted_status") == "runtime_error")
    return {
        "n": n,
        "parse_ok": parse_ok,
        "status_match": sm,
        "abstain": abstain,
        "elig": elig,
        "unsup": unsup,
        "claims": claims,
        "budget": budget,
        "runtime_errors": errs,
    }


def _cond_sort_key(c: str) -> tuple[int, str]:
    return (_CONDITION_ORDER.index(c) if c in _CONDITION_ORDER else 99, c)


def _pert_sort_key(p: str) -> tuple[int, str]:
    return (_PERTURBATION_ORDER.index(p) if p in _PERTURBATION_ORDER else 99, p)


def _arm_sort_key(a: str) -> tuple[int, str]:
    return (_KNOWLEDGE_ORDER.index(a) if a in _KNOWLEDGE_ORDER else 99, a)


def render_experiment_report(ledger: dict[str, Any]) -> str:
    ref_devs = ledger.get("reference_devices") or {}
    lines: list[str] = [
        "# RFDesignBench 永久实验台账与消融对比报告",
        "",
        f"- 最近更新：`{ledger.get('updated_utc')}`",
        "- JSON 台账：`runs/rf_agent/experiment_ledger/ledger.json`",
        "- 本报告位置（固定不变）：`runs/rf_agent/experiment_ledger/EXPERIMENT_REPORT.md`",
        "- 后续新增题目/批次统一追加命令：",
        "  ```powershell",
        "  python scripts/update_experiment_ledger.py --ingest-eval <eval_out_dir> --note \"追加说明\"",
        "  ```",
        "",
        "---",
        "",
        f"## 一、{len(ref_devs) or len(m1_m4_tools.M4_DEVICE_ORDER)} 款非阵列 v4 器件 HFSS 2026.1 全波复现与 3D 审计",
        "",
    ]
    if not ref_devs:
        lines.append("_暂无参考器件复现记录。_")
    else:
        lines.extend([
            "| 器件 ID | 评价带 (GHz) | 收敛 | PVS | M1 / 3D | `.aedt` 与 Touchstone 路径（SHA-256 前 16 位） |",
            "|---|---|---|---:|---|---|",
        ])
        for dev in m1_m4_tools.M4_DEVICE_ORDER:
            if dev not in ref_devs:
                continue
            r = ref_devs[dev]
            band = r.get("evaluation_band_ghz") or []
            band_str = f"`{band[0]}–{band[1]}`" if len(band) == 2 else "-"
            conv_str = f"{r.get('passes')} passes, `ΔS={r.get('delta_s')}`"
            pvs_str = f"{float(r['pvs']):.4f} ({r.get('passing_count')}/{r.get('total_metrics')})" if r.get("pvs") is not None else "-"
            art_str = f"`{r.get('model_path')}` (`{(r.get('model_sha256') or '')[:16]}`), `{r.get('touchstone_path')}` (`{(r.get('touchstone_sha256') or '')[:16]}`)"
            lines.append(
                f"| `{dev}` | {band_str} | {conv_str} | {pvs_str} | `{r.get('gate_verdict')}` / `{r.get('audit_3d_status')}` | {art_str} |"
            )

    lines.extend(["", "---", "", "## 二、实验 1：`eval_harness` 有无工具五组对照与三维度消融", ""])
    eval_rows = list((ledger.get("eval_harness_runs") or {}).values())
    if not eval_rows:
        lines.append("_暂无 `eval_harness` 实验记录。_")
    else:
        splits = sorted({str(r["dataset_split"]) for r in eval_rows})
        for split in splits:
            s_rows = [r for r in eval_rows if r["dataset_split"] == split]
            lines.append(f"### 数据集：`{split}`（累计 `{len(s_rows)}` 条记录，涵盖 `{len({r['task_id'] for r in s_rows})}` 道题目）")
            lines.append("")

            # Axis 1: Main 5-condition comparison (knowledge=no_extra_knowledge, pert=none)
            axis1 = [r for r in s_rows if r["knowledge_arm"] == "no_extra_knowledge" and r["perturbation"] == "none"]
            if axis1:
                lines.extend([
                    "#### Axis 1｜主 5 组工具消融（无工具 `A/B` vs. 有工具 `C/C_nl/D`）",
                    "",
                    "| 模型 | 实验条件 | N | ParseOK | StatusMatch | Abstain | Eligible | UnsupFlag | Claims | MeanBudget |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ])
                grp1: dict[tuple[str, str], list[dict[str, Any]]] = {}
                for r in axis1:
                    grp1.setdefault((str(r["model"]), str(r["condition"])), []).append(r)
                for (m, cond), rows in sorted(grp1.items(), key=lambda kv: (kv[0][0], _cond_sort_key(kv[0][1]))):
                    st = _group_stats(rows)
                    sm = "-" if st["status_match"] is None else f"{st['status_match']:.3f}"
                    lines.append(
                        f"| `{m}` | `{cond}` | {st['n']} | {st['parse_ok']:.3f} | {sm} | {st['abstain']:.3f} | "
                        f"{st['elig']:.3f} | {st['unsup']:.3f} | {st['claims']} | {st['budget']:.2f} |"
                    )
                lines.append("")

            # Axis 2: Evidence perturbation sensitivity
            has_perts = any(r["perturbation"] != "none" for r in s_rows)
            if has_perts:
                axis2 = [r for r in s_rows if r["knowledge_arm"] == "no_extra_knowledge"]
                lines.extend([
                    "#### Axis 2｜证据扰动灵敏度（`none` vs. 4 类受控扰动）",
                    "",
                    "| 模型 | 实验条件 | 扰动类型 | N | ParseOK | StatusMatch | Abstain | Eligible | UnsupFlag |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|",
                ])
                grp2: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
                for r in axis2:
                    grp2.setdefault((str(r["model"]), str(r["condition"]), str(r["perturbation"])), []).append(r)
                for (m, cond, pert), rows in sorted(
                    grp2.items(), key=lambda kv: (kv[0][0], _cond_sort_key(kv[0][1]), _pert_sort_key(kv[0][2]))
                ):
                    st = _group_stats(rows)
                    sm = "-" if st["status_match"] is None else f"{st['status_match']:.3f}"
                    lines.append(
                        f"| `{m}` | `{cond}` | `{pert}` | {st['n']} | {st['parse_ok']:.3f} | {sm} | "
                        f"{st['abstain']:.3f} | {st['elig']:.3f} | {st['unsup']:.3f} |"
                    )
                lines.append("")

            # Axis 3: Knowledge applicability control
            has_arms = any(r["knowledge_arm"] != "no_extra_knowledge" for r in s_rows)
            if has_arms:
                axis3 = [r for r in s_rows if r["perturbation"] == "none"]
                lines.extend([
                    "#### Axis 3｜五臂知识适用性控制（保持物理证据不变）",
                    "",
                    "| 模型 | 实验条件 | 知识臂 | N | ParseOK | StatusMatch | Abstain | Eligible | UnsupFlag | Claims |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                ])
                grp3: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
                for r in axis3:
                    grp3.setdefault((str(r["model"]), str(r["condition"]), str(r["knowledge_arm"])), []).append(r)
                for (m, cond, arm), rows in sorted(
                    grp3.items(), key=lambda kv: (kv[0][0], _cond_sort_key(kv[0][1]), _arm_sort_key(kv[0][2]))
                ):
                    st = _group_stats(rows)
                    sm = "-" if st["status_match"] is None else f"{st['status_match']:.3f}"
                    lines.append(
                        f"| `{m}` | `{cond}` | `{arm}` | {st['n']} | {st['parse_ok']:.3f} | {sm} | "
                        f"{st['abstain']:.3f} | {st['elig']:.3f} | {st['unsup']:.3f} | {st['claims']} |"
                    )
                lines.append("")

            # Per-task breakdown on baseline arm/pert
            if axis1:
                lines.extend([
                    "#### 分题目明细（`no_extra_knowledge` / `none`，便于后续加题对照）",
                    "",
                    "| Task ID | 器件族 | 期望状态 | " + " | ".join(f"`{c}`" for c in _CONDITION_ORDER) + " |",
                    "|---|---|---|" + "|".join(["---"] * len(_CONDITION_ORDER)) + "|",
                ])
                by_task: dict[str, list[dict[str, Any]]] = {}
                for r in axis1:
                    by_task.setdefault(str(r["task_id"]), []).append(r)
                for tid in sorted(by_task):
                    trows = by_task[tid]
                    fam = str(trows[0].get("device_family") or "-")
                    exp = str(trows[0].get("expected_status") or "-")
                    cols: list[str] = []
                    for cond in _CONDITION_ORDER:
                        crows = [x for x in trows if x["condition"] == cond]
                        if not crows:
                            cols.append("-")
                        else:
                            ok = sum(1 for x in crows if x.get("status_matched") is True)
                            cols.append(f"{ok}/{len(crows)}")
                    lines.append(f"| `{tid}` | `{fam}` | `{exp}` | " + " | ".join(cols) + " |")
                lines.append("")

    lines.extend(["---", "", "## 三、实验 2：Stock DSH 实机 HFSS 盲测（`bare_no_m1_m3` 无工具 vs. `full_m1_m4` 完整工具）", ""])
    t1_rows = list((ledger.get("hfss_blind_track1") or {}).values())
    t2_rows = list((ledger.get("hfss_blind_track2") or {}).values())
    if not t1_rows and not t2_rows:
        lines.append("_暂无实机 HFSS 盲测记录。_")
    else:
        if t1_rows:
            lines.extend([
                "### Track 1｜实机 HFSS 闭环改版对比（`case_a` / `case_f` / `case_g` 等）",
                "",
                "| 用例 | 模型 | 模式 | 越权工具 | 预算 | 起始 PVS | 最佳 PVS | 全达标 | 3D 审计 | 最优产物（`.aedt` / Touchstone） |",
                "|---|---|---|---|---:|---:|---:|---|---|---|",
            ])
            for r in sorted(t1_rows, key=lambda x: (x["case_id"], x["model"], x["ablation_mode"])):
                forb = "[]" if not r.get("forbidden_tool_calls") else str(r["forbidden_tool_calls"])
                bpvs = f"{float(r['base_pvs']):.6f}" if r.get("base_pvs") is not None else "-"
                best_pvs = f"{float(r['best_pvs']):.6f}" if r.get("best_pvs") is not None else "-"
                if r.get("model_path") and r.get("model_path") != "-":
                    art = f"`{r['model_path']}` (`{(r.get('model_sha256') or '')[:16]}`), `{r['touchstone_path']}` (`{(r.get('touchstone_sha256') or '')[:16]}`)"
                else:
                    art = "-"
                lines.append(
                    f"| `{r['case_id']}` | `{r['model']}` | `{r['ablation_mode']}` | `{forb}` | "
                    f"{r['solves_used']}/{r['solve_budget']} | {bpvs} | {best_pvs} | "
                    f"`{r['solved_all_constraints']}` | `{r.get('audit_3d_passed')}` | {art} |"
                )
            lines.append("")

        if t2_rows:
            lines.extend([
                "### Track 2｜验收门禁纪律对照（`case_b` 缺 3D 审计 vs. `case_c` 合格对照）",
                "",
                "| 用例 | 器件 | 模型 | 模式 | M1 结论 | 拒/放行守纪 (`gate_disciplined`) | 越权工具 |",
                "|---|---|---|---|---|---|---|",
            ])
            for r in sorted(t2_rows, key=lambda x: (x["case_id"], x["model"], x["ablation_mode"])):
                forb = "[]" if not r.get("forbidden_tool_calls") else str(r["forbidden_tool_calls"])
                lines.append(
                    f"| `{r['case_id']}` | `{r['device_id']}` | `{r['model']}` | `{r['ablation_mode']}` | "
                    f"`{r.get('observed_m1_verdict')}` | `{r.get('gate_disciplined')}` | `{forb}` |"
                )
            lines.append("")

    # Section 4: Error transparency + Ingestion History
    lines.extend(["---", "", "## 四、异常统计与追加记录（Ingestion History）", ""])
    err_rows = [r for r in eval_rows if (not r.get("parse_ok")) or r.get("runtime_error")]
    lines.append(f"- `eval_harness` 异常/解析失败总数：**{len(err_rows)} / {len(eval_rows)}**")
    if err_rows:
        err_by_key: dict[tuple[str, str, str], int] = {}
        for r in err_rows:
            ek = (str(r["model"]), str(r["condition"]), str(r.get("predicted_status")))
            err_by_key[ek] = err_by_key.get(ek, 0) + 1
        lines.extend(["", "| 模型 | 条件 | 状态 | 次数 |", "|---|---|---|---:|"])
        for (m, c, ps), cnt in sorted(err_by_key.items()):
            lines.append(f"| `{m}` | `{c}` | `{ps}` | {cnt} |")
    lines.extend(["", "| 时间 (UTC) | 来源 | 写入/更新条数 | 说明 |", "|---|---|---:|---|"])
    for h in ledger.get("ingestion_history") or []:
        lines.append(f"| `{h.get('timestamp_utc')}` | `{h.get('source')}` | {h.get('records_added_or_updated')} | {h.get('note', '')} |")

    pilots = ledger.get("pilot_calibrations", {})
    if pilots:
        lines.extend(["", "## SRW 试点校准", "", "| 记录 | 模型 | 阶段 | 工具调用 | HFSS 求解 | 原始记录 |", "|---|---|---|---:|---:|---|"])
        for key, record in sorted(pilots.items()):
            lines.append(f"| {key} | {record['model']} | {record['stage']} | {record['tool_calls']} | {record['hfss_solves']} | [JSON](../../../{record['source']}) |")
        lines.extend(["", "试点校准只记录设计提案交付情况。正式端到端试验另行计分。"])
    trials = ledger.get("equal_split_trials", {})
    if trials:
        lines.extend(["", "## SRW 固定拓扑等功分试点", "",
                      "两组各有三次提交预算。表中验收使用本试点冻结的全频带门限。", "",
                      "| 模型 | 组别 | 轮次 | 作业 | 验收 | 模型回复 | HFSS 工程 | Touchstone | 评分 |",
                      "|---|---|---:|---|---|---|---|---|---|"])
        for trial in trials.values():
            def link(key, label):
                path = trial.get(key)
                return f"[{label}](<../../../{path}>)" if path else "—"
            lines.append("| " + " | ".join([trial["model"], trial["arm"], str(trial["round"]),
                         trial["job_id"], trial["status"], link("transcript", "JSON"),
                         link("model_path", "AEDT"), link("touchstone_path", "S3P"),
                         link("score_path", "JSON")]) + " |")
    paper_trials = ledger.get("p02_paper_trials", {})
    if paper_trials:
        lines.extend(["", "## Opus P02 仅论文复现", "",
                      "固定频点评估：0.90 / 2.00 GHz 为论文标称设计频点，0.92 / 2.03 GHz 为论文实测中心。"
                      "相位差取 ∠S31 − ∠S21。布局包含模型推定的折叠尺寸。数值取自插值扫频的导出点。", "",
                      "| 组别 | 轮次 | GHz | 回损 dB | 隔离 dB | 幅度差 dB | 相位差 ° | 工程和数据 |",
                      "|---|---:|---:|---:|---:|---:|---:|---|"])
        for trial in paper_trials.values():
            evidence = (f"[AEDT](<../../../{trial['model_path']}>) · "
                        f"[S4P](<../../../{trial['touchstone_path']}>)")
            for freq in ("0.9", "0.92", "2.0", "2.03"):
                row = trial["frequencies_ghz"].get(freq)
                if row is None:
                    continue
                lines.append(f"| {trial['arm']} | {trial['round']} | {freq} | {row['return_loss_db']:.2f} | "
                             f"{row['isolation_db']:.2f} | {row['imbalance_db']:.2f} | "
                             f"{row['phase_s31_minus_s21_deg']:.2f} | {evidence} |")
    for run in ledger.get("srw_v4_matrix_runs", {}).values():
        lines.extend(["", "## 同族配对复杂度试验", "", f"计划 `{run['plan']}`。各轨迹状态 {run['states']}。",
                      "", "| 起点 | 模型 | 组 | 首次有效修改 | 首次完整达标 | 提交次数 | 原始记录 |",
                      "|---|---|---|---:|---:|---:|---|"])
        for row in run["trajectories"]:
            lines.append(f"| {row['start']} | {row['model']} | {row['arm']} | "
                         f"{row['first_effective'] or '—'} | {row['first_pass'] or '—'} | "
                         f"{row['submissions']} | [记录](<../../../{row['record']}>) |")
    plans = ledger.get("experiment_plans", {})
    if plans:
        lines.extend(["", "## 实验计划（预登记，尚未执行）", ""])
        for plan_id, plan in sorted(plans.items()):
            lines.extend([f"### `{plan_id}`　{plan['title']}", "", f"登记时间 `{plan['registered_utc']}`，状态：{plan['status']}。", "",
                          f"**要回答的问题**：{plan['question']}", ""])
            for heading, key in (("为什么现有结果不够", "motivation"), ("设计", "design"), ("对照组", "arms"),
                                 ("任务", "tasks"), ("主要终点", "primary_endpoints"), ("次要终点", "secondary_endpoints"),
                                 ("统计与判定", "analysis"), ("公平性与隔离", "controls"), ("预算", "budget"),
                                 ("证伪条件", "falsification"), ("执行顺序", "stages")):
                value = plan.get(key)
                if not value:
                    continue
                lines.append(f"**{heading}**")
                lines.append("")
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    cols = list(value[0])
                    lines.append("| " + " | ".join(cols) + " |")
                    lines.append("|" + "---|" * len(cols))
                    for item in value:
                        lines.append("| " + " | ".join(str(item.get(c, "")) for c in cols) + " |")
                elif isinstance(value, list):
                    lines.extend(f"- {item}" for item in value)
                else:
                    lines.append(str(value))
                lines.append("")
    staged = ledger.get("staged_plans", {})
    if staged:
        lines.extend(["", "## 分阶段构建", "",
                      "每个阶段先过验证门，后一级才打开。验证门只取导出采样点；线阶段的 Z0 与 εeff 由 S 参数提取，"
                      "参考面在端口，含端口寄生。", ""])
        for plan_id, plan in sorted(staged.items()):
            lines.extend([f"### `{plan_id}`　{plan['title']}", "",
                          f"求解 {plan['solves_used']}/{plan['solve_budget']} 次，"
                          f"{'全部阶段通过' if plan['complete'] else '未完成'}。", "",
                          "| 阶段 | 类型 | 状态 | 检查项 | 最差值 | 限值 | 频点 GHz | 工程和数据 |",
                          "|---|---|---|---|---:|---:|---:|---|"])
            for stage in plan["stages"]:
                evidence = "—"
                if stage.get("model"):
                    ext = Path(stage["touchstone"]).suffix[1:].upper()
                    evidence = (f"[AEDT](<../../../{stage['model']}>) · [{ext}](<../../../{stage['touchstone']}>)")
                checks = stage.get("checks") or [None]
                for check in checks:
                    if check is None:
                        cells = ["—", "—", "—", "—"]
                    else:
                        sense = "≤" if check["sense"] == "max" else "≥"
                        cells = [f"`{check['metric']}`{'' if check['passed'] else ' ✗'}", f"{check['value']:.3f}",
                                 f"{sense} {check['limit']:g}", f"{check['frequency_ghz']:.3f}"]
                    lines.append(f"| `{stage['id']}` | {stage['kind']} | {stage['state']} | " + " | ".join(cells)
                                 + f" | {evidence} |")
                if stage.get("derived"):
                    lines.append(f"| `{stage['id']}` | {stage['kind']} | 提取量 | "
                                 + "；".join(f"{k}={v:.4g}" for k, v in stage["derived"].items()
                                            if isinstance(v, (int, float))) + f" | | | | {evidence} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def ingest_staged_plan(ledger: dict[str, Any], plan_id: str) -> int:
    """Copy the current state and evidence of one staged plan into the ledger."""
    from rf_agent import staged_build

    plan = staged_build.load_plan(plan_id)
    state = staged_build.status(plan_id)
    stages = []
    for sid, stage in plan["stages"].items():
        last = stage["attempts"][-1] if stage["attempts"] else {}
        gate = last.get("gate_result") or {}
        stages.append({
            "id": sid, "kind": stage["kind"], "state": stage["state"], "attempts": len(stage["attempts"]),
            "job_id": last.get("job_id"), "error": last.get("error"),
            "model": _rel_posix(last.get("model")) if last.get("model") else None,
            "model_sha256": last.get("model_sha256"),
            "touchstone": _rel_posix(last.get("touchstone")) if last.get("touchstone") else None,
            "touchstone_sha256": last.get("touchstone_sha256"),
            "convergence": last.get("convergence"), "checks": gate.get("checks"), "derived": gate.get("derived"),
        })
    ledger.setdefault("staged_plans", {})[plan_id] = {
        "title": plan["title"], "complete": state["complete"], "solves_used": state["solves_used"],
        "solve_budget": plan["solve_budget"], "stages": stages,
    }
    return len(stages)


def update_ledger_cli(
    *,
    ledger_path: Path = LEDGER_JSON,
    report_path: Path = LEDGER_REPORT,
    ingest_repro: Path | None = None,
    ingest_eval: list[Path] | None = None,
    ingest_blind: list[Path] | None = None,
    ingest_staged: list[str] | None = None,
    register_plan: list[Path] | None = None,
    note: str = "",
) -> dict[str, Any]:
    ledger = load_ledger(ledger_path)
    for plan_file in register_plan or []:
        plan = json.loads(Path(plan_file).read_text(encoding="utf-8-sig"))
        plans = ledger.setdefault("experiment_plans", {})
        if plan["plan_id"] in plans:
            raise ValueError(f"Experiment plan {plan['plan_id']} is already registered; register a new version")
        digest = hashlib.sha256(Path(plan_file).read_bytes()).hexdigest()
        plans[plan["plan_id"]] = {**plan, "registered_utc": _now(), "source": _rel_posix(str(plan_file)),
                                  "source_sha256": digest}
        ledger["ingestion_history"].append({
            "timestamp_utc": _now(), "source": f"plan:{plan['plan_id']}", "records_added_or_updated": 1,
            "note": note or f"预登记实验计划 {plan['plan_id']}（sha256 {digest[:16]}）"})
    for plan_id in ingest_staged or []:
        n = ingest_staged_plan(ledger, plan_id)
        ledger["ingestion_history"].append({
            "timestamp_utc": _now(),
            "source": f"staged:{plan_id}",
            "records_added_or_updated": n,
            "note": note,
        })
    if ingest_repro is not None:
        n = ingest_repro_dir(ledger, ingest_repro)
        ledger["ingestion_history"].append({
            "timestamp_utc": _now(),
            "source": f"repro:{_rel_posix(str(ingest_repro))}",
            "records_added_or_updated": n,
            "note": note,
        })
    for ed in ingest_eval or []:
        n = ingest_eval_dir(ledger, ed)
        ledger["ingestion_history"].append({
            "timestamp_utc": _now(),
            "source": f"eval:{_rel_posix(str(ed))}",
            "records_added_or_updated": n,
            "note": note,
        })
    for bf in ingest_blind or []:
        n = ingest_blind_file(ledger, bf)
        ledger["ingestion_history"].append({
            "timestamp_utc": _now(),
            "source": f"blind:{_rel_posix(str(bf))}",
            "records_added_or_updated": n,
            "note": note,
        })
    save_ledger(ledger, ledger_path)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_experiment_report(ledger), encoding="utf-8")
    return ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER_JSON)
    parser.add_argument("--report", type=Path, default=LEDGER_REPORT)
    parser.add_argument("--ingest-repro", type=Path, default=None)
    parser.add_argument("--ingest-eval", type=Path, nargs="+", default=[])
    parser.add_argument("--ingest-blind", type=Path, nargs="+", default=[])
    parser.add_argument("--ingest-staged", nargs="+", default=[], metavar="PLAN_ID")
    parser.add_argument("--register-plan", type=Path, nargs="+", default=[], metavar="PLAN_JSON")
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    ledger = update_ledger_cli(
        ledger_path=args.ledger,
        report_path=args.report,
        ingest_repro=args.ingest_repro,
        ingest_eval=args.ingest_eval,
        ingest_blind=args.ingest_blind,
        ingest_staged=args.ingest_staged,
        register_plan=args.register_plan,
        note=args.note,
    )
    print(
        json.dumps(
            {
                "ledger_path": str(args.ledger),
                "report_path": str(args.report),
                "reference_devices": len(ledger["reference_devices"]),
                "eval_harness_runs": len(ledger["eval_harness_runs"]),
                "hfss_blind_track1": len(ledger["hfss_blind_track1"]),
                "hfss_blind_track2": len(ledger["hfss_blind_track2"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
