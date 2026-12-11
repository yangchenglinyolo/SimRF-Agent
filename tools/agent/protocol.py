"""rf_feedback.v1 与 rf_simulation_job.v1 的统一记录协议。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEEDBACK_SCHEMA = "rf_feedback.v1"
JOB_SCHEMA = "rf_simulation_job.v1"
SOLVER_VERSIONS = {
    "ads": "Keysight ADS 2026 / hpeesofsim",
    "hfss": "Ansys HFSS 2026.1 / DrivenModal",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_evidence(artifacts: dict[str, Any] | None) -> dict[str, Any]:
    """文件证据记录真实大小和 SHA256；目录只保留索引，不伪装成文件。"""
    files: dict[str, Any] = {}
    references: dict[str, Any] = {}
    for name, raw in (artifacts or {}).items():
        if not isinstance(raw, str) or not raw:
            continue
        path = Path(raw)
        if path.is_dir():
            references[name] = {"path": raw, "kind": "directory"}
            continue
        item: dict[str, Any] = {"path": raw, "exists": path.is_file()}
        if path.is_file():
            item["bytes"] = path.stat().st_size
            item["sha256"] = sha256_file(path)
        files[name] = item
    primary = next(
        (files[key] for key in ("touchstone", "result_json", "summary") if key in files),
        None,
    )
    return {
        "files": files,
        "references": references,
        "primary_data_sha256": (primary or {}).get("sha256"),
    }


def port_map(task: dict[str, Any] | None, design: dict[str, Any] | None) -> dict[str, str]:
    roles = (task or {}).get("port_roles") or {}
    count = int((task or {}).get("ports") or 0)
    if not count:
        count = 1 + len((design or {}).get("port_map", {}).get("outputs") or [])
    result: dict[str, str] = {}
    input_port = roles.get("input_port", (design or {}).get("port_map", {}).get("input"))
    outputs = roles.get("output_ports")
    if outputs is None and roles.get("output_port") is not None:
        outputs = [roles["output_port"]]
    if outputs is None:
        outputs = (design or {}).get("port_map", {}).get("outputs", [])
    isolated = set(roles.get("isolation_ports") or [])
    for port in range(1, count + 1):
        if port == input_port:
            role = "input"
        elif port in outputs:
            role = f"output_{outputs.index(port) + 1}"
        elif port in isolated:
            role = "isolated"
        else:
            role = "port"
        result[f"P{port}"] = role
    return result


def enrich_feedback(
    observation: dict[str, Any],
    *,
    task: dict[str, Any] | None = None,
    solver_version: str | None = None,
    record_source: str = "runtime",
) -> dict[str, Any]:
    """增量补齐协议字段，原 observation 的指标和判定保持原样。"""
    obs = dict(observation)
    simulator = str(obs.get("simulator", "")).lower()
    design = obs.get("design") or {}
    raw = obs.get("raw_evidence") or {}
    validity = obs.get("simulation_result_status")
    if validity not in {"VALID", "INVALID"}:
        validity = "INVALID" if not raw.get("available") else "VALID"
    solver_status = "SOLVER_INVALID"
    if validity == "VALID":
        solver_status = "CONVERGED" if simulator == "hfss" else "COMPLETED"
    sweep = raw.get("sweep_GHz") or obs.get("frequency_GHz")
    evidence = artifact_evidence(obs.get("artifacts") or {})
    evidence["point_count"] = obs.get("point_count") or raw.get("point_count") or 0
    obs.update({
        "schema": FEEDBACK_SCHEMA,
        "protocol_record_source": record_source,
        "backend": simulator.upper(),
        "fidelity": "fullwave_3d" if simulator == "hfss" else "circuit",
        "solver_version": solver_version or SOLVER_VERSIONS.get(simulator),
        "solver_status": solver_status,
        "data_validity": validity,
        "evaluation_status": obs.get("status", "INVALID"),
        "frequency_GHz": sweep,
        "ports": port_map(task, design),
        "metrics": obs.get("raw_metrics") or {},
        "evidence": evidence,
        "allowed_queries": [],
    })
    return obs


def manufacturing_assessment(observation: dict[str, Any]) -> dict[str, Any]:
    """DFM 确认只表示继续求解，不等于厂家已确认可制造。"""
    dfm = observation.get("dfm") or {}
    status = dfm.get("status")
    return {
        "dfm_status": status,
        "dfm_gate": dfm.get("gate"),
        "status": "WITHIN_KNOWN_DFM_RULES" if status == "PASS" else "NOT_CONFIRMED",
        "is_manufacturable_pass": status == "PASS",
        "note": "仿真 PASS 与 DFM 确认均不能替代厂家制造审核。",
    }


def build_simulation_job(
    observation: dict[str, Any],
    *,
    feedback_path: Path,
    seed: int | None = None,
    record_source: str = "runtime",
) -> dict[str, Any]:
    design = observation.get("design") or {}
    simulator = str(observation.get("simulator", "")).lower()
    task_id = observation.get("task_id")
    revision = design.get("revision")
    round_index = observation.get("round")
    job_id = (
        f"{task_id}:rev{revision}:round{int(round_index or 0):03d}:{simulator}:"
        f"{str(design.get('design_hash') or 'no-hash')[:12]}"
    )
    return {
        "schema": JOB_SCHEMA,
        "job_id": job_id,
        "created_at": _now(),
        "record_source": record_source,
        "task_id": task_id,
        "design": {
            "design_id": design.get("design_id"),
            "revision": revision,
            "design_hash": design.get("design_hash"),
            "parameter_hash": design.get("parameter_hash"),
        },
        "backend": observation.get("backend"),
        "fidelity": observation.get("fidelity"),
        "solver_version": observation.get("solver_version"),
        "stage": observation.get("stage"),
        "parameters": observation.get("params_used") or design.get("parameters") or {},
        "port_configuration": observation.get("ports") or {},
        "random_seed": seed,
        "remaining_budget": observation.get("remaining_budget") or {},
        "solver_status": observation.get("solver_status"),
        "data_validity": observation.get("data_validity"),
        "evaluation_status": observation.get("evaluation_status"),
        "invalid_reason": observation.get("reason") if observation.get("status") == "INVALID" else None,
        "elapsed_s": observation.get("elapsed_s"),
        "point_count": observation.get("point_count"),
        "evidence": observation.get("evidence") or {},
        "manufacturing": manufacturing_assessment(observation),
        "feedback_packet": str(feedback_path),
    }


def write_simulation_records(
    run_dir: Path | str,
    observation: dict[str, Any],
    *,
    task: dict[str, Any] | None = None,
    seed: int | None = None,
    solver_version: str | None = None,
    record_source: str = "runtime",
) -> tuple[dict[str, Any], dict[str, str]]:
    """在同一仿真目录写 FeedbackPacket 和 SimulationJob，并返回补全后的观测。"""
    run_dir = Path(run_dir)
    obs = enrich_feedback(
        observation,
        task=task,
        solver_version=solver_version,
        record_source=record_source,
    )
    feedback_path = run_dir / "feedback_packet.json"
    job_path = run_dir / "simulation_job.json"
    obs["simulation_job"] = str(job_path)
    _write_json(feedback_path, obs)
    job = build_simulation_job(
        obs,
        feedback_path=feedback_path,
        seed=seed,
        record_source=record_source,
    )
    _write_json(job_path, job)
    return obs, {"feedback_packet": str(feedback_path), "simulation_job": str(job_path)}
