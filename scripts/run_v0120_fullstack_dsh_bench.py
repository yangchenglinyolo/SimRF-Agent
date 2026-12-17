"""Stock DSH Full-Stack 2.5D SIW & 3D Waveguide Benchmark (v0.12.0 Arm C).

Evaluates v0.12.0 physics synthesis (`prescreen(synthesize=...)`) + HFSS Touchstone diagnostics
(`diagnose(...)`) + `compile_topology` across 2 models x 2 tasks (`M1_siw_bpf_10g`, `M2_wr34_tee_25g`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.fault_injection import assert_no_ground_truth_leakage
from rf_agent.modeling import (
    compile_legacy_planar_layout,
    export_compiled_to_edb,
    import_step_and_solve_hfss,
)
from scripts.direct_dsh_m4 import _run_dsh_turn
from scripts.run_v0101_dsh_e2e_bench import BLIND_PATCH, SUB_DICT, SUB_SPEC, _model_tag, _parse_json_reply
from scripts.run_v0110_fullstack_dsh_bench import (
    TASKS,
    _extract_fullstack_from_round,
    _sha256,
    _validate_m1_siw,
    _validate_m2_wr34,
    evaluate_m1_siw_bpf,
    evaluate_m2_wr34_tee,
)

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")

BENCH_ROOT = ROOT / "runs" / "rf_agent" / "bench_v0120_fullstack_dsh"
HFSS_WORK_ROOT = Path(r"C:\hfss_v4_work\v0120_dsh")


def build_v0120_arm_c_prompt(task_id: str, output_dir: Path) -> str:
    t = TASKS[task_id]
    out_posix = output_dir.as_posix()
    if task_id == "M1_siw_bpf_10g":
        syn_hint = (
            'Call `rf_design_assist(action="prescreen", payload={"synthesize": "siw_bpf", '
            '"f0_ghz": 10.0, "bw_ghz": 0.40, "n_cavities": 3, '
            f'"substrate": {json.dumps(SUB_DICT)}}})` to synthesize first-principles Chebyshev SIW cavity/iris/taper parameters.'
        )
        diag_hint = (
            'Call `rf_design_assist(action="diagnose", payload={"touchstone_path": "<S2P_PATH>", '
            '"topology_kind": "siw_bpf", "passband_ghz": [9.8, 10.2], '
            '"stopband_lo_ghz": [7.0, 8.8], "stopband_hi_ghz": [11.2, 13.0], '
            '"current_params": <LAST_PARAMS>, "substrate": '
            f'{json.dumps(SUB_DICT)}, "prev_params": <PREV_PARAMS_OR_NULL>, "prev_touchstone_path": <PREV_S2P_OR_NULL>}})`.'
        )
    else:
        syn_hint = (
            'Call `rf_design_assist(action="prescreen", payload={"synthesize": "wr34_hplane_tee", "f0_ghz": 25.0})` '
            'to synthesize first-principles WR-34 septum + H-plane matching iris parameters.'
        )
        diag_hint = (
            'Call `rf_design_assist(action="diagnose", payload={"touchstone_path": "<S6P_PATH>", '
            '"topology_kind": "wr34_hplane_tee", "band_ghz": [24.5, 25.5], '
            '"current_params": <LAST_PARAMS>, "prev_params": <PREV_PARAMS_OR_NULL>, "prev_touchstone_path": <PREV_S6P_OR_NULL>})`. '
        )

    p = (
        f"You are operating in v0.12.0 Full-Stack RF-Agent Toolchain mode with `rf_design_assist`.\n"
        f"Task: {t['title']}\n{t['spec_text']}\n\n"
        "Closed-loop EM design workflow (using `rf_design_assist` ONLY; shell/file tools are disabled):\n"
        f"1. Round 1 initialization: {syn_hint}\n"
        f"2. Compile `compile_topology_payload` via `rf_design_assist(action=\"compile_topology\", payload={{...payload..., \"output_dir\": \"{out_posix}\"}})` "
        "and confirm `passed == true`.\n"
        f"3. Subsequent rounds after HFSS returns a Touchstone path: {diag_hint} Then compile "
        '`extrapolated_candidate.next_compile_topology_payload` via `compile_topology` with `output_dir: "<ROUND_DIR>"` and confirm `passed == true`.\n'
        '4. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}\n'
        "Note: treat analytical/circuit/de-embedded recommendations as unverified candidates; HFSS 2026.1 Touchstone results are the sole electrical authority."
    )
    assert_no_ground_truth_leakage({"prompt": p})
    return p


def _extract_last_compiled_params(events_path: Path, start_line: int) -> dict[str, Any] | None:
    if not events_path.is_file():
        return None
    last_args: dict[str, Any] | None = None
    for line in events_path.read_text(encoding="utf-8").splitlines()[start_line:]:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") in ("tool_call", "tool_use") and "rf_design_assist" in str(ev.get("tool") or ev.get("name") or ""):
            args = ev.get("arguments") or ev.get("input") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if isinstance(args, dict) and args.get("action") == "compile_topology" and isinstance(args.get("payload"), dict):
                last_args = dict(args["payload"])
                last_args.pop("output_dir", None)
    return last_args


def run_v0120_trial(*, model: str, task_id: str, max_rounds: int = 4) -> dict[str, Any]:
    task = TASKS[task_id]
    m_tag = _model_tag(model)
    trial_id = f"{task_id}__C__{m_tag}"
    trial_dir = BENCH_ROOT / "trials" / trial_id
    if trial_dir.exists():
        shutil.rmtree(trial_dir, ignore_errors=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    events_path = trial_dir / "events.jsonl"
    meta: dict[str, Any] = {"trial_id": trial_id, "model": model, "arm": "C", "task_id": task_id}

    extra_env = {
        "RF_BLIND_ALLOWED_TOOLS": "rf_design_assist",
        "RF_DIAGNOSE_ALLOWED_DIR": str(trial_dir),
    }

    dsh_sid: str | None = None
    geom_defect_blocks = 0
    hfss_solves = 0
    first_try_valid_geom: bool | None = None
    passed = False
    rounds_log: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_round_dir: Path | None = None
    total_tool_calls = 0
    last_params: dict[str, Any] | None = None
    prev_params: dict[str, Any] | None = None
    last_ts: str | None = None
    prev_ts: str | None = None

    next_prompt = build_v0120_arm_c_prompt(task_id, trial_dir / "dsh_render_r1")

    for rnd in range(1, max_rounds + 1):
        lines_before = len(events_path.read_text(encoding="utf-8").splitlines()) if events_path.is_file() else 0
        rnd_dir = trial_dir / f"dsh_render_r{rnd}"
        if rnd > 1:
            if dsh_sid is None:
                parts = [build_v0120_arm_c_prompt(task_id, rnd_dir)]
                if best_eval is not None:
                    parts.append(
                        f"Prior best HFSS evaluation: worst_margin={best_eval['worst_margin']}, "
                        f"metrics={json.dumps(best_eval['metrics'])}"
                    )
                parts.append(f"Current Round {rnd} update:\n{next_prompt}")
                next_prompt = "\n\n".join(parts)
            next_prompt = next_prompt.replace("<ROUND_DIR>", rnd_dir.as_posix())

        res = _run_dsh_turn(
            session_dir=trial_dir,
            meta=meta,
            turn_num=rnd,
            model=model,
            prompt=next_prompt,
            permission_mode="workspace-write",
            work_dir=str(trial_dir),
            write_scope="fs_c",
            solve_budget=0,
            dsh_session_id=dsh_sid,
            timeout_s=600,
            idle_timeout_s=480,
            extra_patches=[BLIND_PATCH],
            extra_env=extra_env,
            add_dirs=[BENCH_ROOT],
            include_rf_patches=True,
        )
        reason_obj = res.get("reason")
        turn_failed = (res.get("returncode") != 0) or (
            isinstance(reason_obj, dict) and reason_obj.get("kind") in ("error", "idle_timeout")
        )
        dsh_sid = None if turn_failed else (res.get("dsh_session_id") or dsh_sid)
        tcalls = [tc.get("tool") for tc in (res.get("tool_calls") or [])]
        total_tool_calls += len(tcalls)
        parsed = _parse_json_reply(res.get("final_text", ""))
        cand = _extract_fullstack_from_round(parsed, events_path, lines_before, prefer_compiled=True)
        used_params = _extract_last_compiled_params(events_path, lines_before)

        r_rec: dict[str, Any] = {
            "round": rnd,
            "dsh_rc": res.get("returncode"),
            "dsh_reason": reason_obj,
            "dsh_session_reset": bool(turn_failed),
            "tool_calls": tcalls,
            "layout_extracted": cand is not None,
            "compiled_params": used_params,
        }
        if cand is None:
            geom_defect_blocks += 1
            if first_try_valid_geom is None:
                first_try_valid_geom = False
            r_rec["status"] = "NO_LAYOUT_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                next_prompt = (
                    f"Round {rnd} did not return a valid compiled layout/Solid3DIR JSON. "
                    "Call `rf_design_assist(action='compile_topology')` (`output_dir: '<ROUND_DIR>'`) "
                    "and verify `passed == true`, then reply STRICT JSON."
                )
            continue

        if task["kind"] == "siw_25d":
            valid_geom, issues, norm_layout = _validate_m1_siw(cand)
            compiled_3d = None
        else:
            step_path = rnd_dir / f"{trial_id}_r{rnd}.step"
            valid_geom, issues, compiled_3d = _validate_m2_wr34(cand, step_path)
            norm_layout = cand

        r_rec["preflight_passed"] = valid_geom
        r_rec["preflight_issues"] = issues
        if first_try_valid_geom is None:
            first_try_valid_geom = valid_geom

        if not valid_geom:
            geom_defect_blocks += 1
            r_rec["status"] = "GEOM_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                iss_txt = "\n".join(f"- {x}" for x in issues[:8])
                next_prompt = (
                    f"Round {rnd} failed independent geometry verification (HFSS skipped):\n{iss_txt}\n\n"
                    "Fix parameters and re-run `compile_topology` (`output_dir: '<ROUND_DIR>'`) until `passed == true`, then reply strict JSON."
                )
            continue

        case_id = f"{trial_id}_r{rnd}"
        try:
            if task["kind"] == "siw_25d":
                work_root = HFSS_WORK_ROOT / f"{task['work_tag']}_{m_tag}_r{rnd}"
                work_root.mkdir(parents=True, exist_ok=True)
                case_dir = build_and_solve_parametric_v4(
                    layout_fn=None,
                    params={},
                    var_meta={},
                    meta={
                        "case_id": case_id,
                        "family_id": "v0120_siw_bpf",
                        "topology": "siw_bpf",
                        "n_ports": 2,
                        "center_ghz": 10.0,
                        "start_ghz": 7.0,
                        "stop_ghz": 13.0,
                        "points": 61,
                        "airbox_margin_xy_mm": 18.0,
                        "airbox_margin_z_mm": 18.0,
                    },
                    substrate=SUB_SPEC,
                    grid_mm=None,
                    max_delta_s=0.02,
                    max_passes=16,
                    sweep_type="Interpolating",
                    custom_3d_builder=make_unified_builder(norm_layout),
                    archive_root=trial_dir,
                    work_root=work_root,
                    force_resolve=True,
                )
                hfss_solves += 1
                aedt_path = case_dir / f"{case_id}.aedt"
                ts_path = case_dir / "native.s2p"
                ev = evaluate_m1_siw_bpf(ts_path)
                r_rec["status"] = "SOLVED"
                r_rec["aedt"] = str(aedt_path)
                r_rec["aedt_sha256"] = _sha256(aedt_path)
                r_rec["touchstone"] = str(ts_path)
                r_rec["touchstone_sha256"] = _sha256(ts_path)
                r_rec["eval"] = ev
                if best_eval is None or float(ev["worst_margin"]) > float(best_eval["worst_margin"]):
                    best_eval = ev
                    best_round_dir = case_dir
                if ev["passed"]:
                    edb_res = export_compiled_to_edb(
                        compile_legacy_planar_layout(norm_layout),
                        case_dir / f"{case_id}.aedb",
                        edb_version="2026.1",
                    )
                    a3 = audit_and_render_aedt_3d(
                        aedt_path,
                        case_dir / "audit3d",
                        device_id=case_id,
                        work_root=work_root,
                        layout_args={**norm_layout, "substrate": SUB_DICT},
                    )
                    r_rec["edb_vias_created"] = edb_res.get("vias_created")
                    r_rec["audit3d_checks_passed"] = a3.get("checks_passed")
                    r_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
                    passed = True
                    rounds_log.append(r_rec)
                    break
                rounds_log.append(r_rec)
            else:
                assert compiled_3d is not None
                arch_dir = trial_dir / case_id
                solve_res = import_step_and_solve_hfss(
                    compiled_3d,
                    arch_dir,
                    freq_ghz=25.0,
                    sweep_ghz=(22.0, 28.0, 61),
                    aedt_version="2026.1",
                    max_delta_s=0.015,
                    max_passes=14,
                    mesh_max_length_mm=0.85,
                    audit_3d=False,
                )
                hfss_solves += 1
                aedt_path = Path(solve_res["aedt"])
                ts_path = Path(solve_res["touchstone"])
                ev = evaluate_m2_wr34_tee(ts_path)
                wp_ok = bool((solve_res.get("waveport_mode_audit") or {}).get("passed"))
                vol_ok = float(solve_res.get("volume_rel_err", 1.0)) < 1e-3
                r_rec["status"] = "SOLVED"
                r_rec["aedt"] = str(aedt_path)
                r_rec["aedt_sha256"] = solve_res["aedt_sha256"]
                r_rec["touchstone"] = str(ts_path)
                r_rec["touchstone_sha256"] = solve_res["touchstone_sha256"]
                r_rec["step"] = solve_res["step"]
                r_rec["volume_rel_err"] = solve_res["volume_rel_err"]
                r_rec["waveport_mode_audit_passed"] = wp_ok
                r_rec["eval"] = ev
                if best_eval is None or float(ev["worst_margin"]) > float(best_eval["worst_margin"]):
                    best_eval = ev
                    best_round_dir = arch_dir
                if ev["passed"] and wp_ok and vol_ok:
                    tmp_a3 = HFSS_WORK_ROOT / f"a3_{m_tag}_r{rnd}"
                    tmp_a3.mkdir(parents=True, exist_ok=True)
                    a3 = audit_and_render_aedt_3d(
                        aedt_path,
                        arch_dir / "audit3d",
                        device_id=case_id,
                        is_waveguide=True,
                        work_root=tmp_a3,
                    )
                    r_rec["audit3d_checks_passed"] = a3.get("checks_passed")
                    r_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
                    passed = True
                    rounds_log.append(r_rec)
                    break
                rounds_log.append(r_rec)

            prev_params = last_params
            prev_ts = last_ts
            last_params = used_params
            last_ts = ts_path.as_posix()

            if rnd < max_rounds:
                gates_txt = json.dumps({"metrics": ev["metrics"], "margins": ev["margins"], "passed": ev["passed"]}, indent=2)
                samples_txt = json.dumps(ev["trace_samples"])
                topo_kind = "siw_bpf" if task["kind"] == "siw_25d" else "wr34_hplane_tee"
                prev_info = ""
                if prev_params and prev_ts:
                    prev_info = f"\nPrevious round Touchstone: `{prev_ts}`\nPrevious round params: `{json.dumps(prev_params)}`"
                cur_info = f"\nCurrent round params: `{json.dumps(last_params)}`" if last_params else ""
                next_prompt = (
                    f"HFSS 2026.1 Round {rnd} solved (`{last_ts}`), NOT all target gates passed (worst_margin={ev['worst_margin']}):\n"
                    f"{gates_txt}\nTrace samples (GHz, dB): {samples_txt}{cur_info}{prev_info}\n\n"
                    f"Call `rf_design_assist(action='diagnose', payload={{'touchstone_path': '{last_ts}', 'topology_kind': '{topo_kind}', ...}})` "
                    "using the exact parameters above, then compile `extrapolated_candidate.next_compile_topology_payload` via "
                    "`compile_topology` (`output_dir: '<ROUND_DIR>'`, ensuring `passed == true`) and reply STRICT JSON."
                )
        except Exception as exc:
            r_rec["status"] = "HFSS_ERROR"
            r_rec["hfss_error"] = repr(exc)
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                next_prompt = f"Round {rnd} HFSS build/solve failed: {exc}. Fix geometry cleanly and reply strict JSON."

    return {
        "trial_id": trial_id,
        "model": model,
        "arm": "C",
        "task_id": task_id,
        "passed": passed,
        "first_try_valid_geom": bool(first_try_valid_geom),
        "geom_defect_blocks": geom_defect_blocks,
        "hfss_solves": hfss_solves,
        "rounds_used": len(rounds_log),
        "total_tool_calls": total_tool_calls,
        "best_worst_margin": best_eval["worst_margin"] if best_eval else None,
        "best_metrics": best_eval["metrics"] if best_eval else None,
        "best_archive_dir": str(best_round_dir) if best_round_dir else None,
        "rounds": rounds_log,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    trials = list(summary.get("trials") or [])
    lines = [
        "# v0.12.0 Stock DSH Full-Stack 2.5D SIW & 3D Waveguide Benchmark (Arm C)",
        "",
        f"- Models: `{', '.join(summary.get('models') or [])}`",
        f"- Updated: `{summary.get('updated_at')}`",
        "",
        "| Trial ID | Model | Arm | Task | PASS | 1st-Try Valid Geom | Geom Blocks | HFSS Solves | Worst Margin | Key Metrics |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for t in trials:
        m = json.dumps(t.get("best_metrics") or {}, ensure_ascii=False)
        if len(m) > 95:
            m = m[:92] + "..."
        lines.append(
            f"| `{t['trial_id']}` | `{t['model']}` | **{t['arm']}** | `{t['task_id']}` | "
            f"{'PASS' if t['passed'] else 'FAIL'} | {'Yes' if t['first_try_valid_geom'] else 'No'} | "
            f"{t['geom_defect_blocks']} | {t['hfss_solves']} | {t['best_worst_margin']} | `{m}` |"
        )
    n = len(trials)
    if n:
        np_ = sum(1 for t in trials if t["passed"])
        nf_ = sum(1 for t in trials if t["first_try_valid_geom"])
        lines.extend(
            [
                "",
                f"**Arm C Aggregate**: `{np_}/{n}` ({np_/n*100:.1f}%) Pass@4, "
                f"`{nf_}/{n}` 1st-try valid geom, `{sum(int(t['geom_defect_blocks']) for t in trials)}` geom blocks, "
                f"`{sum(int(t['hfss_solves']) for t in trials)}` HFSS solves.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-rounds", type=int, default=4)
    args = ap.parse_args()

    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    HFSS_WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        dry_dir = BENCH_ROOT / "_dry_run"
        dry_dir.mkdir(parents=True, exist_ok=True)
        out = {tid: build_v0120_arm_c_prompt(tid, dry_dir / tid) for tid in TASKS}
        print("V0120_DRY_RUN_OK:", json.dumps({k: len(v) for k, v in out.items()}))
        return 0

    models = ["auto/deepseek-v4.1-flash", "auto/glm-5.3-flash"]
    summary_path = BENCH_ROOT / "summary.json"
    table_path = BENCH_ROOT / "summary_table.md"
    existing: dict[str, Any] = {}
    if summary_path.is_file() and not args.force:
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    done_by_id: dict[str, dict[str, Any]] = {
        t["trial_id"]: t for t in (existing.get("trials") or []) if not args.force
    }

    for model in models:
        m_tag = _model_tag(model)
        for task_id in TASKS:
            tid = f"{task_id}__C__{m_tag}"
            if tid in done_by_id:
                rec = done_by_id[tid]
            else:
                rec = run_v0120_trial(model=model, task_id=task_id, max_rounds=args.max_rounds)
                done_by_id[tid] = rec
            summary = {
                "version": "v0.12.0",
                "models": models,
                "max_rounds": args.max_rounds,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "trials": list(done_by_id.values()),
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            table_path.write_text(_render_markdown(summary), encoding="utf-8")
            print(
                f"V0120_TRIAL {tid}: passed={rec['passed']} 1st_geom={rec['first_try_valid_geom']} "
                f"blocks={rec['geom_defect_blocks']} solves={rec['hfss_solves']} margin={rec['best_worst_margin']}"
            )

    print("V0120_BENCHMARK_COMPLETE:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
