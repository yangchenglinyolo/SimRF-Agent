"""Milestone A (v0.12.0) HFSS 2026.1 Closed-Loop Closure for M1_siw_bpf_10g & M2_wr34_tee_25g."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.modeling import Solid3DIR, compile_solid_3d, import_step_and_solve_hfss
from scripts.run_v0110_fullstack_dsh_bench import evaluate_m1_siw_bpf, evaluate_m2_wr34_tee

VERIFY_ROOT = ROOT / "runs" / "rf_agent" / "verify_v0120_phase_a"
WORK_ROOT = Path(r"C:\hfss_v4_work\v0120_a")
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(**SUB_DICT)


def _load_compiled_layout(res: dict[str, Any]) -> dict[str, Any]:
    if isinstance(res.get("legacy_layout"), dict):
        return res["legacy_layout"]
    lp = res.get("compiled_layout_path")
    if lp and Path(lp).is_file():
        return json.loads(Path(lp).read_text(encoding="utf-8"))
    raise RuntimeError(f"Could not extract compiled layout: {res}")


def run_m1_closed_loop(max_rounds: int = 4) -> dict[str, Any]:
    m1_root = VERIFY_ROOT / "m1_siw_bpf_10g"
    if m1_root.exists():
        shutil.rmtree(m1_root, ignore_errors=True)
    m1_root.mkdir(parents=True, exist_ok=True)

    syn = capabilities.invoke(
        "rf_design_assist",
        {"action": "prescreen", "payload": {"synthesize": "siw_bpf", "f0_ghz": 10.0, "bw_ghz": 0.40, "n_cavities": 3, "substrate": SUB_DICT}},
    )
    cur_payload = dict(syn["compile_topology_payload"])
    prev_payload: dict[str, Any] | None = None
    prev_ts: str | None = None
    rounds_out: list[dict[str, Any]] = []
    passed = False

    os.environ["RF_DIAGNOSE_ALLOWED_DIR"] = str(m1_root)
    for rnd in range(1, max_rounds + 1):
        case_id = f"m1_r{rnd}"
        r_dir = m1_root / case_id
        r_dir.mkdir(parents=True, exist_ok=True)
        comp = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": {**cur_payload, "output_dir": str(r_dir)}})
        assert comp["passed"] is True, comp
        layout = _load_compiled_layout(comp)

        wk = WORK_ROOT / case_id
        if wk.exists():
            shutil.rmtree(wk, ignore_errors=True)
        wk.mkdir(parents=True, exist_ok=True)

        case_dir = build_and_solve_parametric_v4(
            layout_fn=None,
            params={},
            var_meta={},
            meta={
                "case_id": case_id,
                "family_id": "v0120_m1_siw",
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
            custom_3d_builder=make_unified_builder(layout),
            archive_root=m1_root,
            work_root=wk,
            force_resolve=True,
        )
        ts_path = case_dir / "native.s2p"
        aedt_path = case_dir / f"{case_id}.aedt"
        ev = evaluate_m1_siw_bpf(ts_path)
        diag = capabilities.invoke(
            "rf_design_assist",
            {
                "action": "diagnose",
                "payload": {
                    "touchstone_path": str(ts_path),
                    "topology_kind": "siw_bpf",
                    "passband_ghz": [9.8, 10.2],
                    "stopband_lo_ghz": [7.0, 8.8],
                    "stopband_hi_ghz": [11.2, 13.0],
                    "current_params": cur_payload,
                    "substrate": SUB_DICT,
                    **({"prev_params": prev_payload, "prev_touchstone_path": prev_ts} if prev_ts and prev_payload else {}),
                },
            },
        )
        rec = {
            "round": rnd,
            "params": {k: cur_payload[k] for k in ("L_cav_mm", "L_mid_mm", "y_io_mm", "y_mid_mm", "w_taper_end_mm", "siw_width_mm")},
            "aedt": str(aedt_path),
            "touchstone": str(ts_path),
            "eval": ev,
            "diag": diag,
        }
        if ev["passed"] or rnd == max_rounds:
            a3 = audit_and_render_aedt_3d(aedt_path, case_dir / "audit3d", device_id=case_id, work_root=wk, layout_args={**layout, "substrate": SUB_DICT})
            rec["audit3d_checks_passed"] = a3.get("checks_passed")
            rec["multiview_grid_png"] = a3.get("multiview_grid_png")
        rounds_out.append(rec)
        print(f"M1 Round {rnd}: passed={ev['passed']} margin={ev['worst_margin']} metrics={ev['metrics']}")
        if ev["passed"]:
            passed = True
            break
        prev_payload = dict(cur_payload)
        prev_ts = str(ts_path)
        cur_payload = dict(diag["extrapolated_candidate"]["next_compile_topology_payload"])
    return {"passed": passed, "rounds_used": len(rounds_out), "rounds": rounds_out}


def run_m2_closed_loop(max_rounds: int = 4) -> dict[str, Any]:
    m2_root = VERIFY_ROOT / "m2_wr34_tee_25g"
    if m2_root.exists():
        shutil.rmtree(m2_root, ignore_errors=True)
    m2_root.mkdir(parents=True, exist_ok=True)

    syn = capabilities.invoke(
        "rf_design_assist",
        {"action": "prescreen", "payload": {"synthesize": "wr34_hplane_tee", "f0_ghz": 25.0}},
    )
    cur_payload = dict(syn["compile_topology_payload"])
    prev_payload: dict[str, Any] | None = None
    prev_ts: str | None = None
    rounds_out: list[dict[str, Any]] = []
    passed = False

    os.environ["RF_DIAGNOSE_ALLOWED_DIR"] = str(m2_root)
    for rnd in range(1, max_rounds + 1):
        case_id = f"m2_r{rnd}"
        r_dir = m2_root / case_id
        r_dir.mkdir(parents=True, exist_ok=True)
        comp = capabilities.invoke("rf_design_assist", {"action": "compile_topology", "payload": {**cur_payload, "output_dir": str(r_dir)}})
        assert comp["passed"] is True, comp
        step_json = json.loads(Path(comp["compiled_layout_path"]).read_text(encoding="utf-8"))
        ir3d = Solid3DIR.model_validate({**step_json["solid_3d_ir"], "name": case_id})
        compiled_3d = compile_solid_3d(ir3d, WORK_ROOT / f"{case_id}.step")

        solve_res = import_step_and_solve_hfss(
            compiled_3d,
            r_dir,
            freq_ghz=25.0,
            sweep_ghz=(22.0, 28.0, 61),
            aedt_version="2026.1",
            max_delta_s=0.015,
            max_passes=14,
            mesh_max_length_mm=0.85,
            audit_3d=False,
        )
        ts_path = Path(solve_res["touchstone"])
        aedt_path = Path(solve_res["aedt"])
        ev = evaluate_m2_wr34_tee(ts_path)
        wp_ok = bool((solve_res.get("waveport_mode_audit") or {}).get("passed"))
        vol_ok = float(solve_res.get("volume_rel_err", 1.0)) < 1e-3
        diag = capabilities.invoke(
            "rf_design_assist",
            {
                "action": "diagnose",
                "payload": {
                    "touchstone_path": str(ts_path),
                    "topology_kind": "wr34_hplane_tee",
                    "band_ghz": [24.5, 25.5],
                    "current_params": cur_payload,
                    **({"prev_params": prev_payload, "prev_touchstone_path": prev_ts} if prev_ts and prev_payload else {}),
                },
            },
        )
        rec = {
            "round": rnd,
            "params": {k: cur_payload[k] for k in ("d_sep_mm", "x_iris_mm", "p_iris_mm", "w_sep_mm", "t_iris_mm", "fillet_mm")},
            "aedt": str(aedt_path),
            "touchstone": str(ts_path),
            "waveport_mode_audit_passed": wp_ok,
            "volume_rel_err": solve_res.get("volume_rel_err"),
            "eval": ev,
            "diag": diag,
        }
        round_pass = bool(ev["passed"] and wp_ok and vol_ok)
        if round_pass or rnd == max_rounds:
            wk_a3 = WORK_ROOT / f"a3_{case_id}"
            wk_a3.mkdir(parents=True, exist_ok=True)
            a3 = audit_and_render_aedt_3d(aedt_path, r_dir / "audit3d", device_id=case_id, is_waveguide=True, work_root=wk_a3)
            rec["audit3d_checks_passed"] = a3.get("checks_passed")
            rec["multiview_grid_png"] = a3.get("multiview_grid_png")
        rounds_out.append(rec)
        print(f"M2 Round {rnd}: passed={round_pass} margin={ev['worst_margin']} metrics={ev['metrics']}")
        if round_pass:
            passed = True
            break
        prev_payload = dict(cur_payload)
        prev_ts = str(ts_path)
        cur_payload = dict(diag["extrapolated_candidate"]["next_compile_topology_payload"])
    return {"passed": passed, "rounds_used": len(rounds_out), "rounds": rounds_out}


def main() -> None:
    VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    m2 = run_m2_closed_loop(max_rounds=4)
    m1 = run_m1_closed_loop(max_rounds=4)
    summary = {"m1_siw_bpf_10g": m1, "m2_wr34_tee_25g": m2}
    out_p = VERIFY_ROOT / "verify_v0120_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VERIFY_V0120_DONE:", json.dumps({"m1_passed": m1["passed"], "m1_rounds": m1["rounds_used"], "m2_passed": m2["passed"], "m2_rounds": m2["rounds_used"]}))


if __name__ == "__main__":
    main()
