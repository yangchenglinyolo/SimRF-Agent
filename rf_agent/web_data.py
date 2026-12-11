"""Read-only views of registered HFSS runs for the RF-Agent workbench."""
from __future__ import annotations

from pathlib import Path

from phase0.scripts.compute_s4p_metrics import db, parse_s4p
from . import feedback_loop, records
from .builder import SAFE_NAME


FILES = {"model": "coupler.aedt", "touchstone": "coupler.s4p", "report": "records/FeedbackReport.json"}


def _run_directory(run_id: str) -> Path:
    if not isinstance(run_id, str) or not SAFE_NAME.fullmatch(run_id):
        raise FileNotFoundError("未知运行 ID")
    directory = records.ARCHIVE / run_id
    if directory.resolve() != directory or not _fixed(directory, FILES["report"]).is_file():
        raise FileNotFoundError("未找到已注册运行")
    return directory


def _fixed(base: Path, name: str) -> Path:
    """Fixed archive artifacts and journals cannot be reached through a redirected directory."""
    path = base / name
    if path.resolve() != path:
        raise ValueError("归档路径重定向，无法验证证据")
    return path


def _summary(simulation: dict, run_id: str) -> dict:
    if simulation["id"] != "rf:" + run_id or simulation["run_id"] != run_id:
        raise ValueError("归档中的仿真 ID 不匹配")
    if (simulation["solver"] != "HFSS" or simulation["data_origin"] != "fullwave_simulation"
            or simulation["status"] != "completed"):
        raise ValueError("仅支持已完成且已注册的 HFSS 求解")
    return dict(id=run_id, simulation_id=simulation["id"], design_id=simulation["design_id"],
                label=run_id, completed_at=simulation["provenance"]["created_at"])


def bootstrap(allowed_runs=None) -> dict:
    """The index reads only immediate registration headers, never native result trees."""
    runs = []
    for directory in records.ARCHIVE.iterdir() if records.ARCHIVE.is_dir() else ():
        if allowed_runs is not None and directory.name not in allowed_runs:
            continue
        if not directory.is_dir() or not SAFE_NAME.fullmatch(directory.name):
            continue
        try:
            directory = _run_directory(directory.name)
            simulation = records.read(_fixed(directory, "records/SimulationResult.json"))
            runs.append(_summary(simulation, directory.name))
        except (ValueError, OSError, KeyError, TypeError):
            continue
    runs.sort(key=lambda run: (run["completed_at"], run["id"]), reverse=True)
    # Prefer a registered design with a completed DSH repair workflow for the first visit.
    default_id = next((run["id"] for run in runs if allowed_runs is None and run["id"].startswith("ma_")
                       and (records.ARCHIVE / "controller" / run["id"].rpartition("_")[0] / "workflow.json").is_file()),
                      runs[0]["id"] if runs else None)
    return {"runs": runs, "default_run_id": default_id}


def _verified(directory: Path) -> dict:
    # The same reconstruction and stored-object checks as records.read_feedback, returning
    # all four objects from the checked snapshot rather than re-reading mutable JSON files.
    for name in (*FILES.values(), "records/SimulationResult.json", "records/DesignSpec.json",
                 "records/GeometrySpec.json", "evidence.json", "publication_manifest.json"):
        _fixed(directory, name)
    try:
        data = records._canonical(directory)
        records._check_stored(directory, data)
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("归档数据缺失或受损，无法验证 HFSS 证据") from exc
    return data


def archive_file(run_id: str, kind: str) -> Path:
    if kind not in FILES:
        raise FileNotFoundError("未知归档类型")
    directory = _run_directory(run_id)
    _verified(directory)
    return _fixed(directory, FILES[kind])


def _artifact(run_id: str, kind: str, digest: str) -> dict:
    return dict(path=(records.ARCHIVE / run_id / FILES[kind]).relative_to(records.ROOT).as_posix(),
                sha256=digest, download_url=f"/api/runs/{run_id}/files/{kind}")


def _evidence_pair(snapshot: dict) -> dict:
    return {kind: _artifact(snapshot["run_id"], kind, snapshot["evidence"][kind + "_sha256"])
            for kind in ("model", "touchstone")}


def _curves(path: Path) -> dict:
    frequencies, matrices, _ = parse_s4p(path)
    # HFSS S4P: [output, input]. All four traces excite port 1. Zero magnitude
    # has no finite dB value; return a gap rather than invent a measurement floor.
    traces = {f"S{port + 1}1": [db(m[port][0]) if m[port][0] else None for m in matrices]
              for port in range(4)}
    return dict(frequencies_ghz=frequencies, series=traces)


def _related_workflow(run_id: str) -> tuple[Path, dict] | None:
    folder = _fixed(records.ARCHIVE, "feedback")
    if not folder.is_dir():
        return None
    matches = []
    for directory in folder.iterdir():
        if not SAFE_NAME.fullmatch(directory.name):
            continue
        try:
            path = _fixed(directory, "trajectory.json")
            journal = records.read(path)
            if journal["workflow_id"] != directory.name or journal["status"] != "completed":
                continue
            trials = [event["run_id"] for event in journal["events"]]
            if run_id not in trials and journal["baseline"]["run_id"] != run_id:
                continue
            # One primary workflow per view. Prefer a run it generated over a run reused as its seed.
            rank = (run_id in trials, bool(trials), journal["current_run"] == run_id, len(trials), directory.name)
            matches.append((rank, path, journal))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    if matches:
        _, path, journal = max(matches, key=lambda match: match[0])
        return path, journal
    return None


def _workflow_history(run_id: str) -> tuple[list, list, list]:
    related = _related_workflow(run_id)
    if not related:
        return [], [], []
    path, journal = related
    workflow_id = journal["workflow_id"]
    timeline, roles, warnings = [], [], []
    try:
        # The replay checker consumes native paths from the journal. Restrict those
        # paths to the exact registered run before passing it to the existing checker.
        snapshots = {}
        for item in [journal["baseline"], *(event["result"] for event in journal["events"])]:
            if Path(item["run_dir"]).resolve() != _run_directory(item["run_id"]):
                raise ValueError("轨迹中的运行路径与注册路径不一致")
            snapshots[item["run_id"]] = item
        feedback_loop.verify_trajectory(path)
        for event in journal["events"]:
            parent, result = snapshots[event["parent_run"]], event["result"]
            proposal = event["proposal"]
            timeline.append(dict(workflow_id=workflow_id, type=event["type"], parent_run=parent["run_id"],
                                 run_id=result["run_id"], parameter=proposal["parameter"],
                                 old_mm=parent["geometry_ir"]["parameters"][proposal["parameter"]],
                                 new_mm=result["geometry_ir"]["parameters"][proposal["parameter"]],
                                 decision=event["comparison"]["decision"], pvs_before=parent["pvs"],
                                 pvs_after=result["pvs"], delta_pvs=event["comparison"]["delta_pvs"],
                                 parent_artifacts=_evidence_pair(parent), artifacts=_evidence_pair(result)))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return [], [], ["物理反馈轨迹校验失败：" + str(exc)]

    directory = records.ARCHIVE / "controller" / workflow_id
    try:
        workflow = _fixed(directory, "workflow.json")
        if workflow.is_file():
            from .verify_controller import replay
            flow = records.read(workflow)
            if flow["workflow_id"] != workflow_id or Path(flow["trajectory_path"]).resolve() != path:
                raise ValueError("控制器与轨迹不匹配")
            for handoff in flow["roles"]:
                for name in ("input_path", "native_session", "stream_path", "handoff_path"):
                    if not Path(handoff[name]).resolve().is_relative_to(directory):
                        raise ValueError("角色记录位于工作流之外")
            replay(workflow)
            roles = [dict(workflow_id=workflow_id, **{key: row[key] for key in
                          ("role", "operation", "choice", "session_id", "model", "call_id")})
                     for row in flow["roles"]]
    except (ValueError, KeyError, TypeError, OSError) as exc:
        warnings.append("角色轨迹校验失败：" + str(exc))
    return timeline, roles, warnings


def run_detail(run_id: str, *, include_history=True) -> dict:
    directory = _run_directory(run_id)
    data = _verified(directory)
    design, geometry = data["DesignSpec"], data["GeometrySpec"]
    simulation, feedback = data["SimulationResult"], data["FeedbackReport"]
    protocol = records.read(records.ROOT / "phase0/evaluation_protocol.json")
    constraints = {row["metric"]: row["operator"] for row in design["constraints"]}
    metrics = [dict(row, operator=constraints[row["metric"]]) for row in feedback["metrics"]]
    artifacts = dict(model=_artifact(run_id, "model", simulation["model_artifact"]["sha256"]),
                     touchstone=_artifact(run_id, "touchstone", simulation["touchstone"]["sha256"]),
                     report=_artifact(run_id, "report", records.sha256(directory / FILES["report"])))
    traces = _curves(directory / FILES["touchstone"])
    if records.sha256(directory / FILES["touchstone"]) != artifacts["touchstone"]["sha256"]:
        raise ValueError("读取频响期间 S4P 发生变化")
    timeline, roles, warnings = _workflow_history(run_id) if include_history else ([], [], [])
    return dict(**_summary(simulation, run_id), solver=simulation["solver_version"],
                protocol=feedback["metric_protocol"], source_kind=feedback["data_origin"],
                passed=feedback["all_constraints_passed"], pvs=feedback["pvs"], metrics=metrics,
                band_ghz=design["frequency_bands_ghz"][0], f0_ghz=protocol["frequency"]["reference_frequency"],
                geometry=dict(parameters={k: v["value"] for k, v in geometry["parameters"].items()},
                              grid_mm=geometry["grid_mm"], revision=geometry["revision"],
                              topology=geometry["topology"], ports=geometry["ports"], substrate=design["substrate"]),
                curves=traces, artifacts=artifacts, roles=roles, feedback_trajectory=timeline, warnings=warnings)
