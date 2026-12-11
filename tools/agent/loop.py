"""ADS–HFSS 闭环状态机。

流程：
初始参数 → DFM/VCC → ADS → observation → 确定性/LLM 修改 → … → ADS PASS
→ DFM/VCC → HFSS → HFSS PASS → DFM/VCC → ADS 回验证 → verdict。

约束：
- 每轮仿真前必须过 DFM 与 VCC；DFM FAIL 或未确认的 NEEDS_CONFIRMATION 阻断；
- ADS 回验证不能替代 HFSS 结论；ADS-only 的结果标记为 ADS_ONLY_PASS；
- INVALID 与 FAIL 严格分开。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.ads import ads_env, ads_metrics
from tools.agent import design as design_mod
from tools.agent import design_spec as spec_mod
from tools.agent import feedback, policy, protocol, multi_agent
from tools.design_preview import preview as preview_mod
from tools.design_preview import vcc as vcc_mod
from tools.manufacturing import dfm as dfm_mod
from tools.runtime_paths import work_root

ROOT = Path(__file__).resolve().parents[2]
TASK_CARD = ROOT / "benchmarks" / "tasks" / "divider_3p5_wilkinson.json"
HFSS_BUILDER = ROOT / "tools" / "hfss" / "build_wilkinson.py"
HFSS_PYTHON = Path(os.environ.get("RFDESIGNBENCH_HFSS_PYTHON", sys.executable))
TOUCHSTONE_NAME = "divider_3p5_baseline.s3p"

ADS_SETTINGS = {
    "仿真器": "Keysight ADS 2026 / hpeesofsim",
    "分析类型": "S_Param",
    "频段": "2.5–4.5 GHz，401 点（5 MHz 步进）",
    "端口": "P1 输入；P2/P3 输出；lumped 50 Ω",
    "模型": "MSUB (RO4350B) + MLIN + MTEE_ADS + R",
    "参考阻抗": "50 Ω",
}
HFSS_SETTINGS = {
    "仿真器": "Ansys HFSS 2026.1 / Driven Modal",
    "自适应": "3.5 GHz，最多 10 passes，ΔS=0.02",
    "扫频": "Interpolating 2.5–4.5 GHz，401 点",
    "端口": "lumped port 50 Ω",
    "边界": "Radiation（空气盒）",
    "导体": "有限电导率铜 35 µm",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


def _load_task() -> dict[str, Any]:
    return json.loads(TASK_CARD.read_text(encoding="utf-8"))


def _frozen_result(points: list[dict[str, Any]], task: dict[str, Any]) -> dict[str, Any]:
    """用冻结评测器复算 HFSS 结果，作为最终判据。"""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from emdesignarena.metrics import Dataset, SPoint, evaluate_task

    ds = Dataset(
        points=[SPoint(p["freq_GHz"], tuple(tuple(row) for row in p["s"])) for p in points],
        ports=3,
        source="hfss",
    )
    return evaluate_task(task, ds).to_dict()


def _parse_hfss_touchstone(path: Path) -> list[dict[str, Any]]:
    from validation.independent_sparam_checker import parse_touchstone

    data = parse_touchstone(path, 3)
    return [
        {"freq_GHz": float(f), "s": [list(row) for row in matrix]}
        for f, matrix in zip(data.freqs, data.matrices)
    ]


def _run_hfss(
    params: dict[str, Any],
    out_dir: Path,
    *,
    design_spec: dict[str, Any] | None = None,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    """调用现有 HFSS builder；失败时返回 INVALID 并保留日志。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = design_mod.hfss_overrides(params)
    if design_spec:
        # builder 只读取已知几何键；额外元数据用于事后追溯求解输入。
        overrides.update({
            "design_id": design_spec.get("design_id"),
            "revision": design_spec.get("revision"),
            "design_hash": design_spec.get("design_hash"),
        })
    params_path = out_dir / "parameters.json"
    _write_json(params_path, overrides)
    design_artifacts = spec_mod.write_run_design(out_dir, design_spec) if design_spec else {}
    work_dir = Path(os.environ.get("RFDESIGNBENCH_HFSS_WORK_ROOT", str(work_root()/"hfss"))) / uuid.uuid4().hex
    artifacts = {
        "run_dir": str(out_dir),
        "parameters": str(params_path),
        "touchstone": str(out_dir / TOUCHSTONE_NAME),
        "summary": str(out_dir / "run_summary.json"),
        "solver_log": str(out_dir / "solver_log.txt"),
        "convergence": str(out_dir / "convergence.prop"),
        "ascii_work_dir": str(work_dir),
        "builder": str(HFSS_BUILDER),
        "build_validation": str(out_dir / "build_validation.json"),
        **design_artifacts,
    }
    started = time.time()
    try:
        proc = subprocess.run(
            [
                str(HFSS_PYTHON), str(HFSS_BUILDER),
                "--parameters-json", str(params_path.resolve()),
                "--run-dir", str(out_dir.resolve()),
                "--work-dir", str(work_dir),
            ],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"simulator": "hfss", "status": "INVALID",
                "reason": f"HFSS 求解超时 ({timeout_s}s)", "params": dict(params),
                "points": [], "artifacts": artifacts,
                "elapsed_s": round(time.time() - started, 3)}
    elapsed = round(time.time() - started, 3)
    (out_dir / "process.log").write_text(
        f"[returncode] {proc.returncode}\n[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n",
        encoding="utf-8",
    )
    artifacts["process_log"] = str(out_dir / "process.log")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "未知错误").strip().splitlines()
        return {"simulator": "hfss", "status": "INVALID",
                "reason": "HFSS builder 失败: " + (tail[-1] if tail else "未知"),
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed}

    summary_path = out_dir / "run_summary.json"
    if not summary_path.exists():
        return {"simulator": "hfss", "status": "INVALID", "reason": "缺少 run_summary.json",
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not all(summary.get(key) for key in ("solved", "setup_solved_flag", "sweep_solved")):
        return {"simulator": "hfss", "status": "INVALID", "reason": "HFSS 求解标志未全部置位",
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed, "summary": summary}

    if design_spec and (summary.get("design_payload") or {}).get("actual_design_hash") != design_spec["design_hash"]:
        return {"simulator":"hfss", "status":"INVALID", "reason":"actual HFSS design does not match submitted DesignSpec",
                "params":dict(params), "points":[], "artifacts":artifacts, "summary":summary}
    convergence_path = out_dir / "convergence.prop"
    try:
        from tools.hfss.hfss_evidence import require_convergence
        require_convergence(convergence_path)
    except (OSError, ValueError) as exc:
        return {"simulator":"hfss", "status":"INVALID", "reason":str(exc),
                "params":dict(params), "points":[], "artifacts":artifacts, "summary":summary}

    touchstone = out_dir / TOUCHSTONE_NAME
    if not touchstone.exists():
        return {"simulator": "hfss", "status": "INVALID", "reason": "缺少 Touchstone",
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed, "summary": summary}
    try:
        points = _parse_hfss_touchstone(touchstone)
    except Exception as exc:
        return {"simulator": "hfss", "status": "INVALID",
                "reason": f"Touchstone 解析失败: {type(exc).__name__}: {exc}",
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed, "summary": summary}

    if len(points) < 401 or abs(points[0]["freq_GHz"] - 2.5) > 0.01 \
            or abs(points[-1]["freq_GHz"] - 4.5) > 0.01:
        return {"simulator": "hfss", "status": "INVALID",
                "reason": f"Touchstone 频点/范围不符: {len(points)} 点，"
                          f"{points[0]['freq_GHz']:.3f}–{points[-1]['freq_GHz']:.3f} GHz",
                "params": dict(params), "points": [], "artifacts": artifacts,
                "elapsed_s": elapsed, "summary": summary}

    return {
        "simulator": "hfss", "status": "VALID", "reason": "",
        "params": dict(params), "points": points, "point_count": len(points),
        "summary": summary, "artifacts": artifacts,
        "elapsed_s": elapsed, "finished_at": _now(),
        "substrate": ads_env.SUBSTRATE,
    }


class Loop:
    def __init__(
        self,
        output_dir: Path,
        *,
        with_hfss: bool,
        max_ads_rounds: int,
        max_hfss_rounds: int,
        mode: str,
        auto_approve: bool,
        skip_vcc: bool,
        acknowledge_dfm: bool,
        seed: int,
        initial_params: dict[str, Any] | None,
        policy_name: str,
        feedback_level: str = "structured",
        llm_client: Any = None,
        baseline_id: str | None = None,
        initial_source: str = "cli",
        initial_llm_record: dict[str, Any] | None = None,
    ) -> None:
        if feedback_level not in feedback.FEEDBACK_LEVELS:
            raise ValueError(f"未知 feedback_level: {feedback_level}")
        self.out = Path(output_dir).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.with_hfss = with_hfss
        self.max_ads = max_ads_rounds
        self.max_hfss = max_hfss_rounds if with_hfss else 0
        self.mode = mode
        self.auto_approve = auto_approve
        self.skip_vcc = skip_vcc
        self.acknowledge_dfm = acknowledge_dfm
        self.seed = seed
        self.policy_name = policy_name
        self.feedback_level = feedback_level
        self.llm_client = llm_client
        self.baseline_id = baseline_id
        self.params = design_mod.merge_known(initial_params or design_mod.default_params())
        self.last_used_params: dict[str, Any] | None = None
        self.task = _load_task()
        self.revision = 1
        self.design_spec = spec_mod.build_spec(self.params, revision=self.revision,
                                              task=self.task)
        self.design_history: list[dict[str, Any]] = []
        self.design_snapshot = spec_mod.write_snapshot(
            self.out, self.design_spec, source=initial_source, reason="initial design"
        )
        self.design_history.append({
            "revision": self.revision,
            "design_hash": self.design_spec["design_hash"],
            "parent_revision": None,
            "source": initial_source,
            "reason": "initial design",
            "snapshot": self.design_snapshot["revision_snapshot"],
        })
        self.started = time.monotonic()
        self.counter = 0
        self.used = {"ads": 0, "hfss": 0}
        self.history: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.last_observation: dict[str, Any] | None = None
        self.last_ads_observation: dict[str, Any] | None = None
        self.last_hfss_observation: dict[str, Any] | None = None
        self.last_ads: dict[str, Any] | None = None
        self.last_hfss: dict[str, Any] | None = None
        self.last_ads_revalidation: dict[str, Any] | None = None
        self.last_revalidation_observation: dict[str, Any] | None = None
        # 记录每次仿真实际使用的 DesignSpec，用于事后证明同版本回验证。
        self.last_ads_design: dict[str, Any] | None = None
        self.last_hfss_design: dict[str, Any] | None = None
        self.last_revalidation_design: dict[str, Any] | None = None
        self.run_designs: list[dict[str, Any]] = []
        self.dfm_records: list[dict[str, Any]] = []
        self.vcc_records: list[dict[str, Any]] = []
        self.parameter_changes: list[dict[str, Any]] = []
        self.llm_records: list[dict[str, Any]] = []
        self.llm_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0}
        if initial_llm_record:
            self._save_llm_record(initial_llm_record, round_index=0, stage="initial_design")
        self.event("initialized", parameters=self.params, with_hfss=with_hfss, seed=seed,
                   design=spec_mod.summarize(self.design_spec),
                   feedback_level=feedback_level, baseline_id=baseline_id,
                   initial_source=initial_source)

    def event(self, kind: str, **data: Any) -> None:
        row = {"event": kind, "timestamp": _now(),
               "elapsed_s": round(time.monotonic() - self.started, 3), **data}
        self.events.append(row)
        _append_jsonl(self.out / "trajectory.jsonl", row)
        _write_json(self.out / "state.json", {
            "parameters": self.params,
            "design": spec_mod.summarize(self.design_spec),
            "design_history": self.design_history,
            "used_budget": self.used,
            "feedback_level": self.feedback_level,
            "baseline_id": self.baseline_id,
            "llm_usage": self.llm_usage,
            "phase": kind,
            "last_event": row,
        })

    def _save_llm_record(self, record: dict[str, Any], *, round_index: int,
                         stage: str) -> dict[str, Any]:
        """把原始 prompt/response 落盘；轨迹只保留路径与用量。"""
        call_dir = self.out / "llm_calls"
        call_dir.mkdir(parents=True, exist_ok=True)
        path = call_dir / f"round_{round_index:02d}_{stage}.json"
        payload = {
            "round": round_index,
            "stage": stage,
            "timestamp": _now(),
            **record,
        }
        _write_json(path, payload)
        usage = payload.get("usage") or {}
        self.llm_usage["calls"] += payload.get("call_count", 1)
        for key, target in (("prompt_tokens", "prompt_tokens"),
                            ("completion_tokens", "completion_tokens"),
                            ("total_tokens", "total_tokens")):
            value = usage.get(key)
            if isinstance(value, (int, float)):
                self.llm_usage[target] += int(value)
        entry = {
            "round": round_index,
            "stage": stage,
            "path": str(path),
            "provider": payload.get("provider"),
            "model": payload.get("model"),
            "usage": usage,
        }
        self.llm_records.append(entry)
        return entry

    def _update_params(self, new_params: dict[str, Any], *, source: str,
                       reason: str) -> list[dict[str, Any]]:
        """参数实际变化时递增 revision 并写快照；无变化不产生新版本。"""
        before = dict(self.params)
        changes = design_mod.changed_parameters(before, new_params)
        if not changes:
            self.event("revision_noop", source=source, reason=reason,
                       design=spec_mod.summarize(self.design_spec))
            return []
        parent = self.revision
        self.params = dict(new_params)
        self.revision += 1
        self.design_spec = spec_mod.build_spec(
            self.params, revision=self.revision, task=self.task
        )
        snapshot = spec_mod.write_snapshot(
            self.out, self.design_spec, source=source,
            parent_revision=parent, reason=reason,
        )
        self.design_history.append({
            "revision": self.revision,
            "design_hash": self.design_spec["design_hash"],
            "parent_revision": parent,
            "source": source,
            "reason": reason,
            "changes": changes,
            "snapshot": snapshot["revision_snapshot"],
        })
        self.event("design_revision", revision=self.revision, parent_revision=parent,
                   source=source, reason=reason, changes=changes,
                   design=spec_mod.summarize(self.design_spec))
        return changes

    def budget(self) -> dict[str, int]:
        return {"ads_rounds": self.max_ads - self.used["ads"],
                "hfss_rounds": self.max_hfss - self.used["hfss"]}

    def _dfm(self) -> dict[str, Any]:
        result = dfm_mod.check_design(design_mod.dfm_design(self.params))
        self.dfm_records.append({"round": self.counter, "status": result["status"],
                                 "gate": result["gate"], "counts": result["counts"],
                                 "revision": self.revision,
                                 "design_hash": self.design_spec["design_hash"]})
        self.event("dfm", status=result["status"], gate=result["gate"],
                   counts=result["counts"], revision=self.revision,
                   design_hash=self.design_spec["design_hash"])
        return result

    def _preview(self, simulator: str, stage: str, dfm: dict[str, Any]) -> dict[str, Any]:
        settings = ADS_SETTINGS if simulator == "ads" else HFSS_SETTINGS
        previous = self.last_used_params
        metrics = (self.last_observation or {}).get("raw_metrics")
        meta = preview_mod.generate_preview(
            self.params,
            run_dir=self.out,
            round_index=self.counter,
            stage=stage,
            mode=self.mode,
            limits=self.task["limits"],
            dfm=dfm,
            sim_settings=settings,
            previous_params=previous,
            last_metrics=metrics,
            design_spec=self.design_spec,
        )
        self.event("preview", simulator=simulator, stage=stage, preview=meta,
                   revision=self.revision, design_hash=self.design_spec["design_hash"])
        return meta

    def _vcc(self, meta: dict[str, Any], simulator: str, stage: str,
             dfm: dict[str, Any]) -> dict[str, Any]:
        record = vcc_mod.request_decision(
            meta,
            run_dir=self.out,
            round_index=self.counter,
            stage=stage,
            mode=self.mode,
            dfm=dfm,
            acknowledge_dfm=self.acknowledge_dfm,
            auto_decision="approve",
            skip_vcc=self.skip_vcc,
            design_spec=self.design_spec,
        )
        self.vcc_records.append({
            "round": self.counter,
            "stage": stage,
            "decision": record.get("decision"),
            "decision_source": record.get("decision_source"),
            "blocked_gate": record.get("blocked_gate"),
            "revision": record.get("revision"),
            "design_hash": record.get("design_hash"),
            "record_path": record.get("record_path"),
            "manifest": record.get("manifest"),
        })
        self.event("vcc", simulator=simulator, stage=stage, vcc=record)
        return record

    def submit(self, simulator: str, stage: str) -> dict[str, Any]:
        """一次仿真提交；返回 approval/revise/blocked 和 observation。"""
        while True:
            self.counter += 1
            try:
                dfm = self._dfm()
                meta = self._preview(simulator, stage, dfm)
            except Exception as exc:
                self.event("design_check_error", simulator=simulator, stage=stage,
                           error=f"{type(exc).__name__}: {exc}")
                return {"state": "blocked", "workflow_status": "BLOCKED_PREVIEW",
                        "blocked_gate": "PREVIEW",
                        "reason": f"DFM/预览生成失败: {type(exc).__name__}: {exc}"}
            decision = self._vcc(meta, simulator, stage, dfm)
            verdict = decision.get("decision")
            if verdict == "revise":
                patch = decision.get("patch") or vcc_mod.parse_patch(decision.get("notes", ""))
                if not patch:
                    return {"state": "blocked", "workflow_status": "BLOCKED_REVISE",
                            "blocked_gate": "VCC_REVISE",
                            "reason": "revise 未给出可解析参数"}
                try:
                    before = dict(self.params)
                    new_params = design_mod.apply_patch(self.params, patch)
                except Exception as exc:
                    self.event("revision_invalid", reason=str(exc), patch=patch)
                    return {"state": "blocked", "workflow_status": "BLOCKED_REVISE",
                            "blocked_gate": "VCC_REVISE",
                            "reason": f"revise 参数非法: {exc}"}
                changes = self._update_params(
                    new_params,
                    source=f"vcc_{decision.get('decision_source', 'human')}",
                    reason="VCC revise",
                )
                self.event("revision", params_before=before, params_after=self.params,
                           patch=patch, source=decision.get("decision_source"))
                if not changes:
                    return {"state": "blocked", "workflow_status": "BLOCKED_REVISE",
                            "blocked_gate": "VCC_REVISE",
                            "reason": "revise 未改变任何参数"}
                continue
            if verdict != "approve":
                gate = decision.get("blocked_gate")
                workflow = {
                    "DFM": "BLOCKED_DFM",
                    "DFM_CONFIRM": "BLOCKED_DFM",
                    "PREVIEW": "BLOCKED_PREVIEW",
                    "DESIGN_MISMATCH": "BLOCKED_DESIGN_MISMATCH",
                    "VCC_REVISE": "BLOCKED_REVISE",
                    "VCC": "BLOCKED_VCC",
                }.get(gate, "BLOCKED_VCC")
                return {"state": "blocked", "workflow_status": workflow,
                        "blocked_gate": gate,
                        "reason": decision.get("reason") or f"VCC {verdict}"}
            break

        if simulator == "ads":
            if self.used["ads"] >= self.max_ads:
                return {"state": "blocked", "workflow_status": "STOP_BUDGET",
                        "blocked_gate": "BUDGET_ADS",
                        "reason": "ADS 预算已用尽"}
            self.used["ads"] += 1
            self.last_used_params = dict(self.params)
            run_dir = self.out / f"{self.counter:03d}_ads_{stage}"
            design_artifacts = spec_mod.write_run_design(run_dir, self.design_spec)
            result = ads_env.run_ads(self.params, run_dir,
                                     tag=f"{self.counter:03d}_{stage}")
            result.setdefault("artifacts", {}).update(design_artifacts)
        else:
            if self.used["hfss"] >= self.max_hfss:
                return {"state": "blocked", "workflow_status": "STOP_BUDGET",
                        "blocked_gate": "BUDGET_HFSS",
                        "reason": "HFSS 预算已用尽"}
            self.used["hfss"] += 1
            self.last_used_params = dict(self.params)
            run_dir = self.out / f"{self.counter:03d}_hfss_{stage}"
            result = _run_hfss(
                self.params,
                run_dir,
                design_spec=self.design_spec,
            )
        result["design"] = self.design_spec
        used_design = dict(self.design_spec)
        if simulator == "ads":
            self.last_ads_design = used_design
            if stage == "ads_revalidation":
                self.last_revalidation_design = used_design
        else:
            self.last_hfss_design = used_design

        metrics = (ads_metrics.evaluate_wilkinson(result["points"], self.task)
                   if result.get("status") == "VALID" else None)
        frozen = None
        if simulator == "hfss" and result.get("status") == "VALID":
            frozen = _frozen_result(result["points"], self.task)

        physics = None
        if self.feedback_level == "physics":
            # Level 3 只比较同一 design_hash 的真实双环境数据；不同版本会明确标记 unavailable。
            other = self.last_hfss if simulator == "ads" else self.last_ads
            physics = feedback.build_physics_evidence(result, other, self.task)

        observation = feedback.build_observation(
            simulator=simulator,
            result=result,
            metrics=metrics,
            params=self.params,
            budget=self.budget(),
            dfm=dfm,
            vcc={"decision": decision.get("decision"),
                 "decision_source": decision.get("decision_source"),
                 "dfm_acknowledged": decision.get("dfm_acknowledged"),
                 "dfm_acknowledgement_source": decision.get("dfm_acknowledgement_source"),
                 "preview_path": meta.get("path")},
            round_index=self.counter,
            design_spec=self.design_spec,
            feedback_level=self.feedback_level,
            physics_evidence=physics,
            task=self.task,
            solver_version=HFSS_SETTINGS["仿真器"] if simulator == "hfss" else ADS_SETTINGS["仿真器"],
        )
        observation["params_used"] = dict(self.params)
        observation["stage"] = stage
        observation["frozen_task_result"] = frozen
        observation["simulation_result_status"] = result.get("status")
        observation["evaluator_agreement"] = None
        if frozen is not None and metrics is not None:
            agree = frozen.get("status") == metrics.get("status")
            observation["evaluator_agreement"] = agree
            if not agree:
                # 两套独立实现结论不一致，说明至少一套有 bug；该轮不能作为判据。
                observation["status"] = "INVALID"
                observation["reason"] = (
                    "独立指标实现与冻结评测器结论不一致: "
                    f"independent={metrics.get('status')}, frozen={frozen.get('status')}"
                )
                self.event("evaluator_mismatch", independent=metrics.get("status"),
                           frozen=frozen.get("status"))
        observation, _ = protocol.write_simulation_records(
            run_dir,
            observation,
            task=self.task,
            seed=self.seed,
            solver_version=observation.get("solver_version"),
        )
        self.run_designs.append({
            "round": self.counter,
            "simulator": simulator,
            "stage": stage,
            "revision": used_design.get("revision"),
            "design_hash": used_design.get("design_hash"),
            "simulation_status": result.get("status"),
            "evaluation_status": observation["status"],
            "point_count": observation.get("point_count"),
            "elapsed_s": result.get("elapsed_s"),
            "simulation_job": observation.get("simulation_job"),
        })
        _write_json(self.out / f"{self.counter:03d}_{simulator}_observation.json", observation)
        self.event("simulation", simulator=simulator, stage=stage,
                   observation=observation, vcc=decision)
        self.history.append(observation)
        self.last_observation = observation
        if simulator == "ads":
            self.last_ads = result
            self.last_ads_observation = observation
            if stage == "ads_revalidation":
                self.last_ads_revalidation = result
                self.last_revalidation_observation = observation
        else:
            self.last_hfss = result
            self.last_hfss_observation = observation
        return {"state": "done", "observation": observation, "result": result}

    def _apply_action(self, observation: dict[str, Any]) -> str | None:
        """执行策略；返回 None 表示继续，返回字符串表示终止原因。"""
        stage = observation.get("stage") or f"{observation.get('simulator')}_search"
        if self.policy_name in {"llm", "multi_agent"}:
            try:
                proposer = (multi_agent.multi_agent_propose
                            if self.policy_name == "multi_agent" else policy.llm_propose)
                action = proposer(
                    observation,
                    self.history,
                    params=self.params,
                    client=self.llm_client,
                    task=self.task,
                    design_spec=self.design_spec,
                    feedback_level=self.feedback_level,
                    round_index=self.counter,
                    stage=stage,
                )
            except Exception as exc:
                if isinstance(exc, multi_agent.TeamError):
                    self._save_llm_record(exc.record, round_index=self.counter, stage=stage)
                self.event("policy_error", reason=str(exc))
                return f"LLM policy 不可用: {exc}"
            llm_record = action.pop("llm_record", None)
            if llm_record:
                entry = self._save_llm_record(llm_record, round_index=self.counter,
                                              stage=stage)
                action["llm_call"] = entry
                action["source"] = action.get("source") or "llm"
        else:
            action = policy.propose(observation, self.history, params=self.params)

        self.event("action", action=action, params_before=self.params)
        if action.get("action") == "stop":
            return action.get("reason") or "策略停止"
        patch = action.get("patch") or {}
        if not patch:
            return "策略未给出任何参数修改"

        before = dict(self.params)
        try:
            new_params = design_mod.apply_patch(self.params, patch)
        except Exception as exc:
            self.event("action_invalid", reason=str(exc), action=action)
            return f"策略返回非法修改: {exc}"
        changes = self._update_params(
            new_params,
            source=str(action.get("source") or self.policy_name),
            reason=str(action.get("reason") or action.get("strategy") or "policy update"),
        )
        if not changes:
            return "策略修改未改变任何参数"
        self.parameter_changes.append({
            "round": self.counter,
            "source": action.get("source", self.policy_name),
            "strategy": action.get("strategy"),
            "reason": action.get("reason"),
            "llm_call": action.get("llm_call"),
            "changes": changes,
        })
        # 把动作写回产生该动作的 observation，供下一轮反震荡判断使用。
        if self.history:
            self.history[-1].update({
                "action": action,
                "patch": patch,
                "params_before": before,
                "params_after": dict(self.params),
            })
        return None

    def _design_matches(self, spec: dict[str, Any] | None) -> bool:
        return bool(spec) and spec.get("design_hash") == self.design_spec.get("design_hash")

    def _final_evaluation(self, scope: str) -> dict[str, Any]:
        """选出“最终设计”的最强有效评估：HFSS 优先，其次 ADS（明确标注代理来源）。"""
        hfss_final = (self.last_hfss_observation is not None
                      and self._design_matches(self.last_hfss_design))
        ads_final = (self.last_ads_observation is not None
                     and self._design_matches(self.last_ads_design))
        if scope != "ADS_ONLY" and hfss_final:
            return {
                "status": self.last_hfss_observation.get("status"),
                "source": "hfss_frozen_evaluator",
                "simulator": "hfss",
                "stage": self.last_hfss_observation.get("stage"),
                "revision": self.last_hfss_design.get("revision"),
                "design_hash": self.last_hfss_design.get("design_hash"),
            }
        if ads_final:
            return {
                "status": self.last_ads_observation.get("status"),
                "source": ("ads_independent_evaluator" if scope == "ADS_ONLY"
                           else "ads_proxy"),
                "simulator": "ads",
                "stage": self.last_ads_observation.get("stage"),
                "revision": self.last_ads_design.get("revision"),
                "design_hash": self.last_ads_design.get("design_hash"),
            }
        return {"status": None, "source": None, "simulator": None, "stage": None,
                "revision": self.design_spec.get("revision"),
                "design_hash": self.design_spec.get("design_hash")}

    def _ads_pass_matches_final(self) -> bool:
        return (self.last_ads_observation is not None
                and self.last_ads_observation.get("status") == "PASS"
                and self._design_matches(self.last_ads_design))

    def _scope_success(self, scope: str) -> bool:
        evaluation = self._final_evaluation(scope)
        if evaluation["status"] != "PASS":
            return False
        if scope == "ADS_ONLY":
            return evaluation["source"] == "ads_independent_evaluator"
        if scope == "HFSS_ONLY":
            return evaluation["source"] == "hfss_frozen_evaluator"
        if scope == "ADS+HFSS_EVAL":
            return (evaluation["source"] == "hfss_frozen_evaluator"
                    and self._ads_pass_matches_final())
        if scope == "ADS+HFSS+ADS":
            return (evaluation["source"] == "hfss_frozen_evaluator"
                    and self.last_revalidation_observation is not None
                    and self.last_revalidation_observation.get("status") == "PASS"
                    and self.last_revalidation_observation.get("simulation_result_status") == "VALID"
                    and self._design_matches(self.last_revalidation_design)
                    and self._design_matches(self.last_hfss_design))
        return False

    def _version_consistency(self, scope: str) -> dict[str, Any]:
        hfss_matches = self._design_matches(self.last_hfss_design)
        ads_matches = self._design_matches(self.last_ads_design)
        revalidation_matches_hfss = (
            self.last_revalidation_design is not None
            and self.last_hfss_design is not None
            and self.last_revalidation_design.get("design_hash")
            == self.last_hfss_design.get("design_hash")
        )
        if scope == "ADS+HFSS+ADS":
            same_version = hfss_matches and revalidation_matches_hfss
        elif scope == "ADS+HFSS_EVAL":
            same_version = hfss_matches and ads_matches
        elif scope == "HFSS_ONLY":
            same_version = hfss_matches
        else:
            same_version = ads_matches
        return {
            "final_revision": self.design_spec.get("revision"),
            "final_design_hash": self.design_spec.get("design_hash"),
            "hfss_revision": (self.last_hfss_design or {}).get("revision"),
            "hfss_design_hash": (self.last_hfss_design or {}).get("design_hash"),
            "ads_revision": (self.last_ads_design or {}).get("revision"),
            "ads_design_hash": (self.last_ads_design or {}).get("design_hash"),
            "ads_revalidation_revision": (self.last_revalidation_design or {}).get("revision"),
            "ads_revalidation_design_hash": (self.last_revalidation_design or {}).get("design_hash"),
            "hfss_matches_final": hfss_matches,
            "ads_matches_final": ads_matches,
            "ads_revalidation_matches_hfss": revalidation_matches_hfss,
            "same_version_confirmed": bool(same_version),
        }

    def _finish_outcome(self, outcome: dict[str, Any], scope: str) -> dict[str, Any]:
        workflow = outcome.get("workflow_status") or "BLOCKED_VCC"
        return self.finish(
            outcome.get("reason") or f"工作流被阻断: {workflow}",
            scope=scope,
            workflow_status=workflow,
            blocked_gate=outcome.get("blocked_gate"),
        )

    def _ads_search(self, scope: str, *, stage: str, budget_reason: str) -> dict[str, Any] | None:
        """ADS 搜索；达标返回 None，否则返回已经写好的 verdict。"""
        while self.used["ads"] < self.max_ads:
            outcome = self.submit("ads", stage)
            if outcome["state"] != "done":
                return self._finish_outcome(outcome, scope)
            observation = outcome["observation"]
            if observation["status"] == "PASS":
                return None
            if observation["status"] == "INVALID":
                return self.finish(observation.get("reason", ""), scope=scope)
            stop = self._apply_action(observation)
            if stop:
                return self.finish(stop, scope=scope, workflow_status="STOPPED_POLICY")
        return self.finish(budget_reason, scope=scope, workflow_status="STOP_BUDGET")

    def run(self) -> dict[str, Any]:
        """D/E：ADS 搜索 → HFSS 确认（带反馈）→ 同版本 ADS 回验证。"""
        scope = "ADS+HFSS+ADS" if self.with_hfss else "ADS_ONLY"
        verdict = self._ads_search(
            scope, stage="ads_search", budget_reason="ADS 预算用尽仍未达标"
        )
        if verdict:
            return verdict
        if not self.with_hfss:
            return self.finish("ADS 达标；未执行 HFSS，不能替代全波确认", scope=scope)

        hfss_pass = False
        while self.used["hfss"] < self.max_hfss:
            outcome = self.submit("hfss", "hfss_confirmation")
            if outcome["state"] != "done":
                return self._finish_outcome(outcome, scope)
            observation = outcome["observation"]
            if observation["status"] == "PASS":
                hfss_pass = True
                break
            if observation["status"] == "INVALID":
                return self.finish(observation.get("reason", ""), scope=scope)
            if self.used["hfss"] >= self.max_hfss:
                return self.finish("HFSS 未达标且预算用尽", scope=scope,
                                   workflow_status="STOP_BUDGET")
            stop = self._apply_action(observation)
            if stop:
                return self.finish(stop, scope=scope, workflow_status="STOPPED_POLICY")
            # 修改后必须先用 ADS 复算到达标，再进入下一轮 HFSS。
            verdict = self._ads_search(
                scope, stage="ads_recheck",
                budget_reason="HFSS 修改后无 ADS 预算做前置验证",
            )
            if verdict:
                return verdict

        if not hfss_pass:
            return self.finish("HFSS 未达标", scope=scope, workflow_status="STOP_BUDGET")

        # HFSS 达标后必须用同一参数做 ADS 回验证，否则不能宣称双仿真闭环成功。
        if self.used["ads"] >= self.max_ads:
            return self.finish("无 ADS 预算做最终回验证", scope=scope,
                               workflow_status="STOP_BUDGET")
        revalidation = self.submit("ads", "ads_revalidation")
        if revalidation["state"] != "done":
            return self._finish_outcome(revalidation, scope)
        observation = revalidation["observation"]
        if (observation["status"] == "PASS"
                and self._design_matches(self.last_hfss_design)
                and self._design_matches(self.last_revalidation_design)):
            return self.finish("HFSS 达标且 ADS 同参数回验证通过", scope=scope)
        if not self._design_matches(self.last_hfss_design):
            return self.finish(
                "回验证前设计版本已改变，HFSS 结论不能覆盖当前设计",
                scope=scope, status_hint="INCOMPLETE",
            )
        return self.finish("HFSS 达标但 ADS 同版本回验证未通过", scope=scope)

    def run_ads_then_hfss_eval(self) -> dict[str, Any]:
        """B：ADS 闭环搜索，最后只做一次 HFSS 独立评估，不用 HFSS 反馈。"""
        scope = "ADS+HFSS_EVAL"
        verdict = self._ads_search(
            scope, stage="ads_search", budget_reason="ADS 预算用尽仍未达标"
        )
        if verdict:
            return verdict
        if self.used["hfss"] >= self.max_hfss:
            return self.finish("无 HFSS 预算做最终评估", scope=scope,
                               workflow_status="STOP_BUDGET")
        outcome = self.submit("hfss", "hfss_evaluation")
        if outcome["state"] != "done":
            return self._finish_outcome(outcome, scope)
        observation = outcome["observation"]
        if observation["status"] == "INVALID":
            return self.finish(observation.get("reason", ""), scope=scope)
        if not self._ads_pass_matches_final():
            return self.finish(
                "HFSS 评估的设计与最后一次 ADS 达标版本不一致",
                scope=scope, status_hint="INCOMPLETE",
            )
        return self.finish("HFSS 独立评估完成；未使用 HFSS 反馈修改设计", scope=scope)

    def run_hfss_only(self) -> dict[str, Any]:
        """C：只用 HFSS 反馈闭环，不运行 ADS。"""
        scope = "HFSS_ONLY"
        while self.used["hfss"] < self.max_hfss:
            outcome = self.submit("hfss", "hfss_search")
            if outcome["state"] != "done":
                return self._finish_outcome(outcome, scope)
            observation = outcome["observation"]
            if observation["status"] == "PASS":
                return self.finish("HFSS 达标", scope=scope)
            if observation["status"] == "INVALID":
                return self.finish(observation.get("reason", ""), scope=scope)
            stop = self._apply_action(observation)
            if stop:
                return self.finish(stop, scope=scope, workflow_status="STOPPED_POLICY")
        return self.finish("HFSS 预算用尽仍未达标", scope=scope,
                           workflow_status="STOP_BUDGET")

    def run_one_shot_hfss(self) -> dict[str, Any]:
        """A：LLM 一次性给设计，HFSS 只评估一次，不产生修改反馈。"""
        scope = "HFSS_ONLY"
        if self.used["hfss"] >= self.max_hfss:
            return self.finish("无 HFSS 预算做一次性评估", scope=scope,
                               workflow_status="STOP_BUDGET")
        outcome = self.submit("hfss", "hfss_oneshot")
        if outcome["state"] != "done":
            return self._finish_outcome(outcome, scope)
        return self.finish("一次性 HFSS 评估完成；未使用仿真反馈修改设计", scope=scope)

    def finish(self, reason: str, *, scope: str, workflow_status: str = "COMPLETED",
               blocked_gate: str | None = None,
               status_hint: str | None = None) -> dict[str, Any]:
        evaluation = self._final_evaluation(scope)
        evaluation_status = evaluation["status"]
        consistency = self._version_consistency(scope)
        success = workflow_status == "COMPLETED" and self._scope_success(scope)
        full_success = success and scope == "ADS+HFSS+ADS"
        hfss_confirmed = (evaluation_status == "PASS"
                          and evaluation["source"] == "hfss_frozen_evaluator")

        if status_hint:
            status = status_hint
        elif evaluation_status == "INVALID":
            status = "INVALID"
        elif evaluation_status == "FAIL":
            status = "FAIL"
        elif evaluation_status == "PASS":
            if scope == "ADS_ONLY":
                status = ("ADS_ONLY_PASS" if success
                          else (workflow_status if workflow_status != "COMPLETED"
                                else "INCONSISTENT"))
            elif success:
                status = "PASS"
            else:
                status = (workflow_status if workflow_status != "COMPLETED"
                          else "INCONSISTENT")
        elif workflow_status.startswith("BLOCKED_"):
            status = "BLOCKED"
        elif workflow_status != "COMPLETED":
            status = workflow_status
        else:
            status = "INCOMPLETE"

        frozen = None
        if (self.last_hfss_observation
                and evaluation["source"] == "hfss_frozen_evaluator"):
            frozen = self.last_hfss_observation.get("frozen_task_result")
        verdict = {
            # status 是本轮运行的结论；evaluation_status 只反映最终设计的评测结果，
            # workflow_status 说明流程为何结束，三者不能互相替代。
            "status": status,
            "evaluation_status": evaluation_status,
            "workflow_status": workflow_status,
            "scope": scope,
            "blocked_gate": blocked_gate,
            "success": bool(success),
            "full_success": bool(full_success),
            "hfss_confirmed": bool(hfss_confirmed),
            "reason": reason,
            "design": self.design_spec,
            "design_history": self.design_history,
            "version_consistency": consistency,
            "evaluation": {
                **evaluation,
                "frozen_task_result": frozen,
            },
            "parameters": self.params,
            "used_budget": self.used,
            "ads_status": (self.last_ads_observation or {}).get("status"),
            "ads_stage": (self.last_ads_observation or {}).get("stage"),
            "ads_revision": (self.last_ads_design or {}).get("revision"),
            "ads_revalidation_status": (self.last_revalidation_observation or {}).get("status"),
            "ads_revalidation_revision": (self.last_revalidation_design or {}).get("revision"),
            "hfss_status": (self.last_hfss_observation or {}).get("status"),
            "hfss_revision": (self.last_hfss_design or {}).get("revision"),
            "hfss_task_result": frozen,
            "dfm": self.dfm_records,
            "vcc_records": self.vcc_records,
            "parameter_changes": self.parameter_changes,
            "feedback_level": self.feedback_level,
            "policy": self.policy_name,
            "baseline_id": self.baseline_id,
            "llm_usage": self.llm_usage,
            "llm_records": self.llm_records,
            "runs": self.run_designs,
            "trajectory": str(self.out / "trajectory.jsonl"),
            "elapsed_s": round(time.monotonic() - self.started, 3),
        }
        _write_json(self.out / "verdict.json", verdict)
        self.event("finished", verdict=verdict)
        try:
            from tools.agent import physics_workspace

            verdict["physics_workspace"] = physics_workspace.build_workspace(self.out)
        except Exception as exc:
            # 工作区是事后可视化产物，失败不能把有效物理结果改判为 INVALID。
            verdict["physics_workspace"] = {
                "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
            }
            self.event("workspace_error", error=f"{type(exc).__name__}: {exc}")
        _write_json(self.out / "verdict.json", verdict)
        return verdict


def run_ads_only(output_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
    return Loop(output_dir, with_hfss=False, **kwargs).run()


def run_ads_hfss_ads(output_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
    return Loop(output_dir, with_hfss=True, **kwargs).run()


def run_ads_then_hfss_eval(output_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
    return Loop(output_dir, with_hfss=True, **kwargs).run_ads_then_hfss_eval()


def run_hfss_only(output_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
    return Loop(output_dir, with_hfss=True, **kwargs).run_hfss_only()


def run_one_shot_hfss(output_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
    return Loop(output_dir, with_hfss=True, **kwargs).run_one_shot_hfss()
