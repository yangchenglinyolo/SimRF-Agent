"""构建并评价 3.5 GHz、90° 微带分支线电桥 HFSS 基准。"""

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
    solve_and_export,
    write_json,
)
from tools.agent import design_spec as spec_mod  # noqa: E402
from tools.agent import feedback, physics_workspace, protocol  # noqa: E402
from tools.design_preview import preview as preview_mod  # noqa: E402
from tools.design_preview import vcc as vcc_mod  # noqa: E402
from tools.manufacturing import dfm as dfm_mod  # noqa: E402

TASK_CARD = ROOT / "benchmarks" / "tasks" / "coupler_3p5_branchline.json"
DEFAULT_RUN_DIR = ROOT / "runs" / "hfss_baselines_v011" / "branchline_3p5_protocol_v1"
DEFAULT_WORK_DIR = Path("C:/hfss_work/RFDesignBench/branchline_3p5_protocol_v1")
PROJECT_STEM = "coupler_3p5_baseline"
TOUCHSTONE_NAME = "coupler_3p5_baseline.s4p"

W50 = 1.668
W35 = 2.803
RING = 12.5
HALF_SERIES = W35 / 2.0
HALF_SHUNT = W50 / 2.0
PORT_LEFT_X = -5.0
PORT_RIGHT_X = RING + 5.0

HFSS_SETTINGS = {
    "仿真器": protocol.SOLVER_VERSIONS["hfss"],
    "自适应": "3.5 GHz，最多 10 passes，ΔS=0.02",
    "扫频": "Interpolating 2.5–4.5 GHz，401 点",
    "端口": "P1 input；P2 through；P3 coupled；P4 isolated；lumped 50 Ω",
    "边界": "Radiation（空气盒）",
    "导体": "有限电导率铜 35 µm；若 AEDT 不支持则显式记录 PEC 回退",
}


def _load_task() -> dict[str, Any]:
    return json.loads(TASK_CARD.read_text(encoding="utf-8"))


def _parameters() -> dict[str, Any]:
    return {
        "series_arm_ohm": 35.355,
        "shunt_arm_ohm": 50.0,
        "series_arm_width_mm": W35,
        "shunt_arm_width_mm": W50,
        "quarter_wave_length_mm": RING,
        "port_feed_width_mm": W50,
        "port_left_x_mm": PORT_LEFT_X,
        "port_right_x_mm": PORT_RIGHT_X,
    }


def _derived_geometry() -> dict[str, Any]:
    return {
        "board_x_mm": [-12.0, RING + 12.0],
        "board_y_mm": [-12.0, RING + 12.0],
        "board_width_mm": RING + 24.0,
        "board_height_mm": RING + 24.0,
        "airbox_mm": [-19.0, -19.0, -10.0, RING + 19.0, RING + 19.0, 12.0],
        "min_trace_width_mm": min(W35, W50),
        "min_edge_clearance_mm": 12.0 - max(W35, W50) / 2.0,
        "port_coordinates_mm": {
            "P1": [PORT_LEFT_X, 0.0],
            "P2": [PORT_RIGHT_X, 0.0],
            "P3": [PORT_RIGHT_X, RING],
            "P4": [PORT_LEFT_X, RING],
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
            "min_edge_clearance_mm": geometry["min_edge_clearance_mm"],
            "board_width_mm": geometry["board_width_mm"],
            "board_height_mm": geometry["board_height_mm"],
            "vias": [],
        },
        "process": {"impedance_control_requested": True},
    }


def make_design_spec(task: dict[str, Any]) -> dict[str, Any]:
    spec = spec_mod.build_device_spec(
        design_id="COUPLER_3P5_BRANCHLINE",
        device=task["device"],
        revision=1,
        task=task,
        parameters=_parameters(),
        derived_geometry=_derived_geometry(),
        substrate=_substrate(),
        model_mapping={
            "topology": "single_section_microstrip_branchline",
            "hfss_builder": "tools/hfss/build_branchline.py",
            "layout_source": "tools/hfss/build_branchline.py",
            "task_card_impedance_note": "冻结备注为 50/70.7 Ω；实际标准 3 dB 拓扑为 35.355/50 Ω，差异仅记录不改任务卡。",
        },
    )
    spec_mod.validate_spec(spec)
    return spec


def _design_payload(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": spec["task_id"],
        "design_id": spec["design_id"],
        "revision": spec["revision"],
        "design_hash": spec["design_hash"],
        "topology": "single_section_microstrip_branchline",
        "substrate": spec["substrate"],
        "dimensions_mm": {
            **spec["parameters"],
            "board_x": spec["derived_geometry"]["board_x_mm"],
            "board_y": spec["derived_geometry"]["board_y_mm"],
            "airbox": spec["derived_geometry"]["airbox_mm"],
        },
        "ports": {
            "P1": {"x": PORT_LEFT_X, "y": 0.0, "width": W50, "role": "input"},
            "P2": {"x": PORT_RIGHT_X, "y": 0.0, "width": W50, "role": "through"},
            "P3": {"x": PORT_RIGHT_X, "y": RING, "width": W50, "role": "coupled"},
            "P4": {"x": PORT_LEFT_X, "y": RING, "width": W50, "role": "isolated"},
            "type": "lumped_port_50ohm",
        },
        "solver": {
            "solution_type": "DrivenModal",
            "adaptive_frequency_GHz": 3.5,
            "maximum_passes": 10,
            "max_delta_s": 0.02,
            "sweep": "Interpolating 2.5-4.5 GHz, 401 points, tol 0.5%",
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
    spec_mod.write_snapshot(final_dir, spec, source="branchline_hfss_baseline")
    spec_mod.write_run_design(final_dir, spec)
    dfm = dfm_mod.check_design(_dfm_input())
    write_json(final_dir / "dfm.json", dfm)
    preview = preview_mod.generate_branchline_preview(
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


def build(
    work_dir: Path,
    final_dir: Path,
    solve: bool,
    quick: bool = False,
    *,
    prepared: dict[str, Any],
) -> dict[str, Any]:
    started = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    design = _design_payload(prepared["spec"])
    app = launch_hfss("Branchline_3p5")
    try:
        ensure_substrate(app)
        create_substrate(app, -12.0, -12.0, RING + 12.0, RING + 12.0)
        create_ground(app, -12.0, -12.0, RING + 12.0, RING + 12.0)
        bottom = app.modeler.create_rectangle(
            "XY", [0.0, -HALF_SERIES, 0.0], [RING, W35], name="ThroughBottom"
        )
        top = app.modeler.create_rectangle(
            "XY", [0.0, RING - HALF_SERIES, 0.0], [RING, W35], name="ThroughTop"
        )
        left = app.modeler.create_rectangle(
            "XY", [-HALF_SHUNT, 0.0, 0.0], [W50, RING], name="BranchLeft"
        )
        right = app.modeler.create_rectangle(
            "XY", [RING - HALF_SHUNT, 0.0, 0.0], [W50, RING], name="BranchRight"
        )
        p1 = app.modeler.create_rectangle(
            "XY", [PORT_LEFT_X, -HALF_SHUNT, 0.0],
            [-HALF_SHUNT - PORT_LEFT_X, W50], name="PortLineP1",
        )
        p2 = app.modeler.create_rectangle(
            "XY", [RING + HALF_SHUNT, -HALF_SHUNT, 0.0],
            [PORT_RIGHT_X - (RING + HALF_SHUNT), W50], name="PortLineP2",
        )
        p3 = app.modeler.create_rectangle(
            "XY", [RING + HALF_SHUNT, RING - HALF_SHUNT, 0.0],
            [PORT_RIGHT_X - (RING + HALF_SHUNT), W50], name="PortLineP3",
        )
        p4 = app.modeler.create_rectangle(
            "XY", [PORT_LEFT_X, RING - HALF_SHUNT, 0.0],
            [-HALF_SHUNT - PORT_LEFT_X, W50], name="PortLineP4",
        )
        trace = app.modeler.unite(
            [bottom.name, top.name, left.name, right.name, p1.name, p2.name, p3.name, p4.name]
        )
        trace_name = trace if isinstance(trace, str) else bottom.name
        create_lumped_port(app, "P1", PORT_LEFT_X, 0.0, W50)
        create_lumped_port(app, "P2", PORT_RIGHT_X, 0.0, W50)
        create_lumped_port(app, "P3", PORT_RIGHT_X, RING, W50)
        create_lumped_port(app, "P4", PORT_LEFT_X, RING, W50)
        assign_conductor(app, [trace_name, "Ground"], design["conductor"])
        create_airbox(
            app,
            (-19.0, -19.0, -10.0, RING + 19.0, RING + 19.0, 12.0),
            (-12.0, -12.0, RING + 12.0, RING + 12.0),
        )
        if quick:
            configure_setup(
                app, start_ghz=3.3, stop_ghz=3.7, points=5,
                max_passes=2, sweep_type="Discrete",
            )
        else:
            configure_setup(app)
        app.save_project(str(work_dir / f"{PROJECT_STEM}.aedt"))
        write_json(work_dir / "design_variables.json", design)
        if not solve:
            from hfss_common import collect_messages

            (work_dir / "solver_log.txt").write_text(
                "\n".join(collect_messages(app)) + "\n", encoding="utf-8"
            )
            publish_artifacts(work_dir, final_dir, PROJECT_STEM, TOUCHSTONE_NAME)
            return {"built": True, "solved": False, "published_to": str(final_dir)}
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


def _read_hfss_result(final_dir: Path, prepared: dict[str, Any], elapsed_s: float) -> dict[str, Any]:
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
        "simulator": "hfss", "params": _parameters(), "points": [],
        "artifacts": artifacts, "elapsed_s": elapsed_s,
    }
    summary_path = final_dir / "run_summary.json"
    if not summary_path.exists():
        return {**base, "status": "INVALID", "reason": "缺少 run_summary.json"}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    base["summary"] = summary
    if not all(summary.get(key) for key in ("solved", "setup_solved_flag", "sweep_solved")):
        return {**base, "status": "INVALID", "reason": "HFSS 求解标志未全部置位"}
    convergence_path = final_dir / "convergence.prop"
    if not convergence_path.exists() or not re.search(
        r"Converged\s*:\s*Yes",
        convergence_path.read_text(encoding="utf-8", errors="replace"),
        re.I,
    ):
        return {**base, "status": "INVALID", "reason": "HFSS 未收敛或缺少收敛证据"}
    touchstone = final_dir / TOUCHSTONE_NAME
    try:
        from validation.independent_sparam_checker import parse_touchstone

        data = parse_touchstone(touchstone, 4)
    except Exception as exc:
        return {**base, "status": "INVALID", "reason": f"Touchstone 解析失败: {type(exc).__name__}: {exc}"}
    points = [
        {"freq_GHz": float(freq), "s": [list(row) for row in matrix]}
        for freq, matrix in zip(data.freqs, data.matrices)
    ]
    if len(points) != 401 or abs(points[0]["freq_GHz"] - 2.5) > 0.01 \
            or abs(points[-1]["freq_GHz"] - 4.5) > 0.01:
        return {
            **base, "status": "INVALID", "points": points,
            "reason": f"Touchstone 频点/范围不符: {len(points)} 点",
        }
    return {
        **base, "status": "VALID", "reason": "", "points": points,
        "point_count": len(points), "sweep_GHz": [2.5, 4.5],
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _frozen_evaluation(task: dict[str, Any], points: list[dict[str, Any]]) -> dict[str, Any]:
    from emdesignarena.metrics import Dataset, SPoint, evaluate_task

    dataset = Dataset(
        points=[SPoint(p["freq_GHz"], tuple(tuple(row) for row in p["s"])) for p in points],
        ports=4,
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
    sim_result = _read_hfss_result(final_dir, prepared, float(result.get("elapsed_s") or 0.0))
    frozen = None
    independent = None
    if sim_result["status"] == "VALID":
        frozen = _frozen_evaluation(task, sim_result["points"])
        write_json(final_dir / "frozen_evaluation.json", frozen)
        from validation.independent_sparam_checker import evaluate_coupler

        try:
            independent = evaluate_coupler(task, final_dir)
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
        params=_parameters(),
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
    observation["params_used"] = _parameters()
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
    parser.add_argument("--no-solve", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="只生成 DesignSpec/DFM/VCC，不启动 AEDT")
    parser.add_argument("--auto-approve", action="store_true", help="记录 decision_source=auto，不伪装成人审")
    parser.add_argument("--acknowledge-dfm", action="store_true")
    args = parser.parse_args()
    final_dir = args.run_dir.resolve()
    work_dir = args.work_dir
    if args.quick and final_dir == DEFAULT_RUN_DIR:
        final_dir = final_dir.parent / "branchline_3p5_protocol_quickcheck"
        work_dir = work_dir.parent / "branchline_3p5_protocol_quick"
    _ensure_new_directory(final_dir)
    _ensure_new_directory(work_dir)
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
    result = build(
        work_dir,
        final_dir,
        solve=not args.no_solve,
        quick=args.quick,
        prepared=prepared,
    )
    if args.no_solve:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    finalized = finalize_run(final_dir, prepared, result)
    print(json.dumps(finalized["verdict"], ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
