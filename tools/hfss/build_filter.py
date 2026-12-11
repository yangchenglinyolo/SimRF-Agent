"""构建并评价 3.5 GHz 三阶端耦合微带带通滤波器 HFSS 基准。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hfss_common import (  # noqa: E402
    SUBSTRATE,
    assign_conductor,
    configure_setup,
    create_airbox,
    create_ground,
    create_lumped_port,
    create_substrate,
    ensure_substrate,
    launch_hfss,
    publish_artifacts,
    sha256_file,
    solve_and_export,
    write_json,
)
from tools.agent import design_spec as spec_mod  # noqa: E402
from tools.agent import feedback, physics_workspace, protocol  # noqa: E402
from tools.design_preview import preview as preview_mod  # noqa: E402
from tools.design_preview import vcc as vcc_mod  # noqa: E402
from tools.manufacturing import dfm as dfm_mod  # noqa: E402

TASK_CARD = ROOT / "benchmarks" / "tasks" / "filter_3p5_3rd_order_bpf.json"
DEFAULT_RUN_DIR = ROOT / "runs" / "hfss_baselines_v011" / "bpf_3p5_protocol_v1"
DEFAULT_WORK_DIR = Path("C:/hfss_work/RFDesignBench/bpf_3p5_protocol_v1")
PROJECT_STEM = "filter_3p5_baseline"
TOUCHSTONE_NAME = "filter_3p5_baseline.s2p"

HFSS_SETTINGS = {
    "仿真器": protocol.SOLVER_VERSIONS["hfss"],
    "拓扑": "三阶端耦合半波长微带谐振器",
    "自适应": "3.5 GHz，最多 10 passes，ΔS=0.02",
    "扫频": "Interpolating 2–6 GHz，401 点",
    "端口": "P1 input；P2 output；lumped 50 Ω",
    "边界": "Radiation（空气盒）",
    "导体": "有限电导率铜 35 µm；若 AEDT 不支持则显式记录 PEC 回退",
}


def _load_task() -> dict[str, Any]:
    return json.loads(TASK_CARD.read_text(encoding="utf-8"))


def _parameters() -> dict[str, Any]:
    return {
        "resonator_length_mm": 23.5,
        "resonator_width_mm": 1.668,
        "external_gap_mm": 0.15,
        "internal_gap_mm": 0.8,
        "feed_width_mm": 1.668,
        "feed_length_mm": 5.0,
        "board_x_margin_mm": 12.0,
        "board_y_margin_mm": 8.0,
    }


def _derived_geometry() -> dict[str, Any]:
    p = _parameters()
    length = float(p["resonator_length_mm"])
    internal_gap = float(p["internal_gap_mm"])
    external_gap = float(p["external_gap_mm"])
    feed_length = float(p["feed_length_mm"])
    resonator_half_width = float(p["resonator_width_mm"]) / 2.0
    feed_half_width = float(p["feed_width_mm"]) / 2.0
    resonator_starts = [0.0, length + internal_gap, 2.0 * (length + internal_gap)]
    resonator_ends = [x + length for x in resonator_starts]
    input_x = -external_gap - feed_length
    output_x = resonator_ends[-1] + external_gap + feed_length
    traces = [
        {
            "name": "FeedIn", "x0": input_x, "x1": -external_gap,
            "y0": -feed_half_width, "y1": feed_half_width,
        }
    ]
    for index, (x0, x1) in enumerate(zip(resonator_starts, resonator_ends), 1):
        traces.append({
            "name": f"Resonator{index}", "x0": x0, "x1": x1,
            "y0": -resonator_half_width, "y1": resonator_half_width,
        })
    traces.append({
        "name": "FeedOut", "x0": resonator_ends[-1] + external_gap, "x1": output_x,
        "y0": -feed_half_width, "y1": feed_half_width,
    })
    board_x = [input_x - p["board_x_margin_mm"], output_x + p["board_x_margin_mm"]]
    board_y = [-p["board_y_margin_mm"], p["board_y_margin_mm"]]
    ports = [
        {"name": "P1", "x": input_x, "y": 0.0, "width": p["feed_width_mm"], "role": "input"},
        {"name": "P2", "x": output_x, "y": 0.0, "width": p["feed_width_mm"], "role": "output"},
    ]
    return {
        "resonator_x_ranges_mm": [[x0, x1] for x0, x1 in zip(resonator_starts, resonator_ends)],
        "board_x_mm": board_x,
        "board_y_mm": board_y,
        "board_width_mm": board_x[1] - board_x[0],
        "board_height_mm": board_y[1] - board_y[0],
        "airbox_mm": [board_x[0] - 7.0, board_y[0] - 7.0, -10.0,
                      board_x[1] + 7.0, board_y[1] + 7.0, 12.0],
        "min_trace_width_mm": min(p["resonator_width_mm"], p["feed_width_mm"]),
        "min_trace_spacing_mm": min(external_gap, internal_gap),
        "min_edge_clearance_mm": p["board_y_margin_mm"] - max(
            p["resonator_width_mm"], p["feed_width_mm"]
        ) / 2.0,
        "port_coordinates_mm": {port["name"]: [port["x"], port["y"]] for port in ports},
        "preview_layout": {
            "board": {"x0": board_x[0], "y0": board_y[0], "x1": board_x[1], "y1": board_y[1]},
            "traces": traces,
            "ports": ports,
        },
    }


def _substrate() -> dict[str, Any]:
    return {
        **SUBSTRATE,
        "layers": 2,
        "copper_oz": 1,
        "design_dk": SUBSTRATE["permittivity"],
        "datasheet_dk_10ghz": 3.48,
        "permittivity_design": SUBSTRATE["permittivity"],
        "permittivity_datasheet": 3.48,
        "surface_finish": "ENIG",
        "solder_mask": "none_in_hfss_model",
        "finished_board_thickness_mm": None,
        "stackup_confirmed": False,
    }


def _dfm_input() -> dict[str, Any]:
    geometry = _derived_geometry()
    return {
        "substrate": _substrate(),
        "geometry": {
            "min_trace_width_mm": geometry["min_trace_width_mm"],
            "min_trace_spacing_mm": geometry["min_trace_spacing_mm"],
            "min_edge_clearance_mm": geometry["min_edge_clearance_mm"],
            "board_width_mm": geometry["board_width_mm"],
            "board_height_mm": geometry["board_height_mm"],
            "vias": [],
        },
        "process": {"impedance_control_requested": True},
    }


def make_design_spec(task: dict[str, Any]) -> dict[str, Any]:
    spec = spec_mod.build_device_spec(
        design_id="FILTER_3P5_THIRD_ORDER_BPF",
        device=task["device"],
        revision=1,
        task=task,
        parameters=_parameters(),
        derived_geometry=_derived_geometry(),
        substrate=_substrate(),
        model_mapping={
            "topology": "third_order_end_coupled_half_wave_microstrip",
            "hfss_builder": "tools/hfss/build_filter.py",
            "layout_source": "tools/hfss/build_filter.py",
            "preview_source": "tools/design_preview/preview.py",
            "geometry_provenance": "SVG_CONCEPT / UNVERIFIED_GEOMETRY",
        },
    )
    spec_mod.validate_spec(spec)
    return spec


def _design_payload(spec: dict[str, Any]) -> dict[str, Any]:
    geometry = spec["derived_geometry"]
    return {
        "task_id": spec["task_id"],
        "design_id": spec["design_id"],
        "revision": spec["revision"],
        "design_hash": spec["design_hash"],
        "topology": "third_order_end_coupled_half_wave_microstrip",
        "substrate": spec["substrate"],
        "dimensions_mm": {
            **spec["parameters"],
            "board_x": geometry["board_x_mm"],
            "board_y": geometry["board_y_mm"],
            "airbox": geometry["airbox_mm"],
            "resonator_x_ranges": geometry["resonator_x_ranges_mm"],
        },
        "ports": {
            **{
                port["name"]: {"x": port["x"], "y": port["y"], "width": port["width"], "role": port["role"]}
                for port in geometry["preview_layout"]["ports"]
            },
            "type": "lumped_port_50ohm",
        },
        "solver": {
            "solution_type": "DrivenModal",
            "adaptive_frequency_GHz": 3.5,
            "maximum_passes": 10,
            "max_delta_s": 0.02,
            "sweep": "Interpolating 2.0-6.0 GHz, 401 points, tol 0.5%",
        },
        "conductor": {},
        "built_at": datetime.now(timezone.utc).isoformat(),
    }


def prepare_run(
    final_dir: Path,
    *,
    auto_approve: bool,
    acknowledge_dfm: bool,
) -> dict[str, Any]:
    task = _load_task()
    spec = make_design_spec(task)
    final_dir.mkdir(parents=True, exist_ok=True)
    spec_mod.write_snapshot(final_dir, spec, source="filter_hfss_baseline")
    spec_mod.write_run_design(final_dir, spec)
    dfm = dfm_mod.check_design(_dfm_input())
    write_json(final_dir / "dfm.json", dfm)
    preview = preview_mod.generate_filter_preview(
        run_dir=final_dir,
        design_spec=spec,
        task=task,
        dfm=dfm,
        sim_settings=HFSS_SETTINGS,
        mode="auto" if auto_approve else "interactive",
    )
    decision = vcc_mod.request_decision(
        preview,
        run_dir=final_dir,
        round_index=1,
        stage="hfss_baseline",
        mode="auto" if auto_approve else "interactive",
        dfm=dfm,
        acknowledge_dfm=acknowledge_dfm,
        auto_decision="approve",
        notes="单次受控 HFSS 基准；未经过人审" if auto_approve else "",
        design_spec=spec,
    )
    write_json(final_dir / "vcc_decision.json", decision)
    return {"task": task, "spec": spec, "dfm": dfm, "preview": preview, "vcc": decision}


def build(work_dir: Path, final_dir: Path, *, prepared: dict[str, Any]) -> dict[str, Any]:
    started = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    design = _design_payload(prepared["spec"])
    geometry = prepared["spec"]["derived_geometry"]
    board_x = geometry["board_x_mm"]
    board_y = geometry["board_y_mm"]
    app = launch_hfss("Filter_3p5_ThirdOrder")
    try:
        ensure_substrate(app)
        create_substrate(app, board_x[0], board_y[0], board_x[1], board_y[1])
        create_ground(app, board_x[0], board_y[0], board_x[1], board_y[1])
        trace_names = []
        for trace in geometry["preview_layout"]["traces"]:
            sheet = app.modeler.create_rectangle(
                "XY", [trace["x0"], trace["y0"], 0.0],
                [trace["x1"] - trace["x0"], trace["y1"] - trace["y0"]],
                name=trace["name"],
            )
            trace_names.append(sheet.name)
        for port in geometry["preview_layout"]["ports"]:
            create_lumped_port(app, port["name"], port["x"], port["y"], port["width"])
        assign_conductor(app, [*trace_names, "Ground"], design["conductor"])
        create_airbox(
            app,
            tuple(geometry["airbox_mm"]),
            (board_x[0], board_y[0], board_x[1], board_y[1]),
        )
        configure_setup(app, center_ghz=3.5, start_ghz=2.0, stop_ghz=6.0, points=401)
        app.save_project(str(work_dir / f"{PROJECT_STEM}.aedt"))
        write_json(work_dir / "design_variables.json", design)
        result = solve_and_export(
            app,
            run_dir=work_dir,
            touchstone_name=TOUCHSTONE_NAME,
            design_payload=design,
            project_stem=PROJECT_STEM,
        )
        result["published_to"] = publish_artifacts(
            work_dir, final_dir, PROJECT_STEM, TOUCHSTONE_NAME
        )
        result["elapsed_s"] = round(time.time() - started, 3)
        return result
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)


def _read_hfss_result(
    final_dir: Path,
    prepared: dict[str, Any],
    elapsed_s: float,
    result_error: str = "",
) -> dict[str, Any]:
    artifacts = {
        "run_dir": str(final_dir),
        "touchstone": str(final_dir / TOUCHSTONE_NAME),
        "summary": str(final_dir / "run_summary.json"),
        "solver_log": str(final_dir / "solver_log.txt"),
        "convergence": str(final_dir / "convergence.prop"),
        "mesh_stats": str(final_dir / "mesh_stats.txt"),
        "project": str(final_dir / f"{PROJECT_STEM}.aedt"),
        "design": str(final_dir / "design.json"),
        "design_variables": str(final_dir / "design_variables.json"),
        "vcc_decision": str(final_dir / "vcc_decision.json"),
        "dfm": str(final_dir / "dfm.json"),
    }
    base = {
        "simulator": "hfss", "params": prepared["spec"]["parameters"], "points": [],
        "artifacts": artifacts, "elapsed_s": elapsed_s,
    }
    if result_error:
        return {**base, "status": "INVALID", "reason": result_error}
    summary_path = final_dir / "run_summary.json"
    if not summary_path.exists():
        return {**base, "status": "INVALID", "reason": "缺少 run_summary.json"}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    base["summary"] = summary
    if not all(summary.get(key) for key in ("solved", "setup_solved_flag", "sweep_solved")):
        return {**base, "status": "INVALID", "reason": "HFSS 求解标志未全部置位"}
    solved_hash = (summary.get("design_payload") or {}).get("design_hash")
    if solved_hash != prepared["spec"]["design_hash"]:
        return {
            **base, "status": "INVALID",
            "reason": f"求解产物与审批 DesignSpec 不一致: solved={solved_hash}, approved={prepared['spec']['design_hash']}",
        }
    touchstone = final_dir / TOUCHSTONE_NAME
    if not touchstone.is_file():
        return {**base, "status": "INVALID", "reason": "缺少 Touchstone 文件"}
    actual_sha256 = sha256_file(touchstone)
    if summary.get("touchstone_sha256") != actual_sha256:
        return {**base, "status": "INVALID", "reason": "Touchstone 与 run_summary 的 SHA256 不一致"}
    sidecar = final_dir / "touchstone_sha256.txt"
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").split()[0] != actual_sha256:
        return {**base, "status": "INVALID", "reason": "Touchstone 独立 SHA256 文件缺失或不一致"}
    convergence_path = final_dir / "convergence.prop"
    if not convergence_path.exists() or not re.search(
        r"Converged\s*:\s*Yes",
        convergence_path.read_text(encoding="utf-8", errors="replace"),
        re.I,
    ):
        return {**base, "status": "INVALID", "reason": "HFSS 未收敛或缺少收敛证据"}
    try:
        from validation.independent_sparam_checker import parse_touchstone

        data = parse_touchstone(final_dir / TOUCHSTONE_NAME, 2)
    except Exception as exc:
        return {**base, "status": "INVALID", "reason": f"Touchstone 解析失败: {type(exc).__name__}: {exc}"}
    points = [
        {"freq_GHz": float(freq), "s": [list(row) for row in matrix]}
        for freq, matrix in zip(data.freqs, data.matrices)
    ]
    if len(points) != 401 or abs(points[0]["freq_GHz"] - 2.0) > 0.01 \
            or abs(points[-1]["freq_GHz"] - 6.0) > 0.01:
        return {
            **base, "status": "INVALID", "points": points,
            "reason": f"Touchstone 频点/范围不符: {len(points)} 点",
        }
    return {
        **base, "status": "VALID", "reason": "", "points": points,
        "point_count": len(points), "sweep_GHz": [2.0, 6.0],
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _frozen_evaluation(task: dict[str, Any], points: list[dict[str, Any]]) -> dict[str, Any]:
    from emdesignarena.metrics import Dataset, SPoint, evaluate_task

    dataset = Dataset(
        points=[SPoint(p["freq_GHz"], tuple(tuple(row) for row in p["s"])) for p in points],
        ports=2,
        source="hfss",
    )
    raw = evaluate_task(task, dataset).to_dict()
    raw["metrics"] = {
        item["metric"]: {**item, "passed": item["status"] == "PASS"}
        for item in raw["metrics"]
    }
    raw["violations"] = list(raw.get("hard_failures") or [])
    return raw


def finalize_run(
    final_dir: Path,
    prepared: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    task = prepared["task"]
    sim_result = _read_hfss_result(
        final_dir,
        prepared,
        float(result.get("elapsed_s") or 0.0),
        str(result.get("error") or ""),
    )
    frozen = None
    independent = None
    if sim_result["status"] == "VALID":
        frozen = _frozen_evaluation(task, sim_result["points"])
        write_json(final_dir / "frozen_evaluation.json", frozen)
        from validation.independent_sparam_checker import evaluate_filter

        try:
            independent = evaluate_filter(task, final_dir)
        except Exception as exc:
            independent = {
                "status": "INVALID",
                "invalid_reasons": [f"{type(exc).__name__}: {exc}"],
            }
        write_json(final_dir / "independent_evaluation.json", independent)
    observation = feedback.build_observation(
        simulator="hfss",
        result=sim_result,
        metrics=frozen,
        params=prepared["spec"]["parameters"],
        budget={"ads": 0, "hfss": 0},
        dfm=prepared["dfm"],
        vcc=prepared["vcc"],
        round_index=1,
        design_spec=prepared["spec"],
        task=task,
        editable_parameters={},
        solver_version=protocol.SOLVER_VERSIONS["hfss"],
    )
    observation["stage"] = "hfss_baseline"
    observation["params_used"] = prepared["spec"]["parameters"]
    observation["frozen_task_result"] = frozen
    observation["independent_evaluation"] = independent
    observation["evaluator_agreement"] = None
    if frozen is not None and independent is not None:
        agree = frozen.get("status") == independent.get("status")
        observation["evaluator_agreement"] = agree
        if not agree:
            observation["status"] = "INVALID"
            observation["evaluation_status"] = "INVALID"
            observation["reason"] = (
                "独立指标实现与冻结评测器结论不一致: "
                f"independent={independent.get('status')}, frozen={frozen.get('status')}"
            )
    observation, files = protocol.write_simulation_records(
        final_dir,
        observation,
        task=task,
        solver_version=protocol.SOLVER_VERSIONS["hfss"],
    )
    verdict = {
        "task_id": task["task_id"],
        "status": observation["status"],
        "evaluation_status": observation["status"],
        "workflow_status": "COMPLETED",
        "success": observation["status"] == "PASS",
        "scope": "HFSS_ONLY",
        "design": spec_mod.summarize(prepared["spec"]),
        "design_history": [spec_mod.summarize(prepared["spec"])],
        "parameter_changes": [],
        "manufacturing": protocol.manufacturing_assessment(observation),
        "feedback_packet": files["feedback_packet"],
        "simulation_job": files["simulation_job"],
    }
    write_json(final_dir / "verdict.json", verdict)
    verdict["physics_workspace"] = physics_workspace.build_workspace(final_dir)
    write_json(final_dir / "verdict.json", verdict)
    return {"simulation": sim_result, "observation": observation, "verdict": verdict}


def _ensure_new_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有运行目录: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--prepare-only", action="store_true", help="只生成 DesignSpec/DFM/VCC，不启动 AEDT")
    parser.add_argument("--execute-prepared", action="store_true", help="复用已审批 DesignSpec，不重新生成 VCC")
    parser.add_argument("--auto-approve", action="store_true", help="记录 decision_source=auto，不伪装成人审")
    parser.add_argument("--acknowledge-dfm", action="store_true")
    args = parser.parse_args()
    if args.prepare_only and args.execute_prepared:
        parser.error("--prepare-only 与 --execute-prepared 不能同时使用")
    final_dir = args.run_dir.resolve()
    work_dir = args.work_dir
    _ensure_new_directory(work_dir)
    if args.execute_prepared:
        spec = json.loads((final_dir / "design.json").read_text(encoding="utf-8"))
        spec_mod.validate_spec(spec)
        decision = json.loads((final_dir / "vcc_decision.json").read_text(encoding="utf-8"))
        if decision.get("design_hash") != spec.get("design_hash"):
            raise ValueError("VCC 与当前 DesignSpec 的 design_hash 不一致")
        prepared = {
            "task": _load_task(),
            "spec": spec,
            "dfm": json.loads((final_dir / "dfm.json").read_text(encoding="utf-8")),
            "vcc": decision,
        }
    else:
        _ensure_new_directory(final_dir)
        prepared = prepare_run(
            final_dir,
            auto_approve=args.auto_approve,
            acknowledge_dfm=args.acknowledge_dfm,
        )
    if prepared["vcc"].get("decision") != "approve":
        print(json.dumps({"status": "BLOCKED", "vcc": prepared["vcc"]}, ensure_ascii=False, indent=2))
        return 2
    if args.prepare_only:
        print(json.dumps({
            "status": "PREPARED", "design_hash": prepared["spec"]["design_hash"],
            "dfm": prepared["dfm"]["status"], "vcc": prepared["vcc"]["decision"],
            "preview": prepared["preview"]["path"],
        }, ensure_ascii=False, indent=2))
        return 0
    try:
        result = build(work_dir, final_dir, prepared=prepared)
    except Exception as exc:
        publish_artifacts(work_dir, final_dir, PROJECT_STEM, TOUCHSTONE_NAME)
        result = {"error": f"HFSS 求解或导出异常: {type(exc).__name__}: {exc}"}
    finalized = finalize_run(final_dir, prepared, result)
    print(json.dumps(finalized["verdict"], ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
