"""Phase B (v0.11.1) HFSS 2026.1 Verification: 3D SMA Launch, 1-to-4 Wilkinson, Hairpin BPF & SIW Visual Audit."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.modeling import (
    ComponentInstanceIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    SubstrateSpecIR,
    compile_planar_graph,
)

VERIFY_ROOT = ROOT / "runs" / "rf_agent" / "modeling_v0111_phase_b_verify"
WORK_ROOT = Path(r"C:\hfss_v4_work\v0111_b")
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(**SUB_DICT)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db(x: complex) -> float:
    return round(20.0 * math.log10(max(abs(x), 1e-12)), 3)


def _load_compiled_layout(res: dict[str, Any]) -> dict[str, Any]:
    if isinstance(res.get("legacy_layout"), dict):
        return res["legacy_layout"]
    lp = res.get("compiled_layout_path")
    if lp and Path(lp).is_file():
        return json.loads(Path(lp).read_text(encoding="utf-8"))
    raise RuntimeError(f"Could not resolve compiled legacy_layout from compile_topology result: {res}")


def _solve_and_audit(
    case_id: str,
    layout: dict[str, Any],
    *,
    n_ports: int,
    start_ghz: float,
    stop_ghz: float,
    center_ghz: float,
    points: int = 101,
    max_delta_s: float = 0.02,
    max_passes: int = 10,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    case_dir = VERIFY_ROOT / case_id
    aedt_path = case_dir / f"{case_id}.aedt"
    ts_path = case_dir / f"native.s{n_ports}p"
    ev_path = case_dir / "evidence.json"
    a3_path = case_dir / "audit3d" / "audit_3d.json"

    if reuse_existing and ev_path.is_file() and a3_path.is_file() and aedt_path.is_file() and ts_path.is_file():
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        audit3d = json.loads(a3_path.read_text(encoding="utf-8"))
    else:
        if case_dir.exists():
            shutil.rmtree(case_dir, ignore_errors=True)
        work_case_existing = WORK_ROOT / case_id
        if work_case_existing.exists():
            shutil.rmtree(work_case_existing, ignore_errors=True)

        meta = {
            "case_id": case_id,
            "family_id": f"v0111_{case_id}",
            "topology": f"v0111_{case_id}",
            "n_ports": n_ports,
            "center_ghz": center_ghz,
            "start_ghz": start_ghz,
            "stop_ghz": stop_ghz,
            "points": points,
            "airbox_margin_xy_mm": 6.0,
            "airbox_margin_z_mm": 6.0,
        }
        case_dir = build_and_solve_parametric_v4(
            layout_fn=None,
            params={},
            var_meta={},
            meta=meta,
            substrate=SUB_SPEC,
            grid_mm=None,
            max_delta_s=max_delta_s,
            max_passes=max_passes,
            sweep_type="Interpolating",
            custom_3d_builder=make_unified_builder(layout),
            archive_root=VERIFY_ROOT,
            work_root=WORK_ROOT,
            force_resolve=True,
        )
        aedt_path = case_dir / f"{case_id}.aedt"
        ts_path = case_dir / f"native.s{n_ports}p"
        ev = json.loads((case_dir / "evidence.json").read_text(encoding="utf-8"))
        audit3d = audit_and_render_aedt_3d(
            aedt_path,
            case_dir / "audit3d",
            device_id=case_id,
            work_root=WORK_ROOT,
            layout_args={**layout, "substrate": SUB_DICT},
        )

    ts = parse_touchstone(ts_path, n_ports=n_ports)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    i0 = int(np.argmin(np.abs(freqs - center_ghz)))

    s11_db = 20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12))
    metrics: dict[str, Any] = {
        "f_eval_ghz": round(float(freqs[i0]), 4),
        "s11_at_eval_db": round(float(s11_db[i0]), 3),
        "s11_min_db": round(float(np.min(s11_db)), 3),
        "s11_min_ghz": round(float(freqs[int(np.argmin(s11_db))]), 4),
        "s11_max_db": round(float(np.max(s11_db)), 3),
    }
    if n_ports >= 2:
        s21_db = 20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12))
        metrics["s21_at_eval_db"] = round(float(s21_db[i0]), 3)
        metrics["s21_max_db"] = round(float(np.max(s21_db)), 3)
        metrics["s21_max_ghz"] = round(float(freqs[int(np.argmax(s21_db))]), 4)
        metrics["s21_min_db"] = round(float(np.min(s21_db)), 3)
        metrics["s21_edge_lo_db"] = round(float(s21_db[0]), 3)
        metrics["s21_edge_hi_db"] = round(float(s21_db[-1]), 3)
    if n_ports == 5:
        outs = [_db(S[i0, p, 0]) for p in range(1, 5)]
        metrics["s31_at_eval_db"] = outs[1]
        metrics["s41_at_eval_db"] = outs[2]
        metrics["s51_at_eval_db"] = outs[3]
        metrics["out_spread_db"] = round(max(outs) - min(outs), 3)
        metrics["s32_at_eval_db"] = _db(S[i0, 2, 1])
        metrics["s54_at_eval_db"] = _db(S[i0, 4, 3])
        metrics["s42_at_eval_db"] = _db(S[i0, 3, 1])

    return {
        "case_id": case_id,
        "solved": True,
        "aedt": str(aedt_path),
        "aedt_sha256": _sha256(aedt_path),
        "touchstone": str(ts_path),
        "touchstone_sha256": _sha256(ts_path),
        "convergence": ev.get("convergence"),
        "physical_validity": ev.get("physical_validity"),
        "waveport_mode_audit": ev.get("waveport_mode_audit"),
        "audit3d_checks_passed": audit3d.get("checks_passed"),
        "audit3d_integrity": audit3d.get("integrity_checks"),
        "multiview_grid_png": str(case_dir / "audit3d" / "multiview_grid.png"),
        "roi_zoom_png": str(case_dir / "audit3d" / "roi_zoom_sheet.png"),
        "metrics": metrics,
    }


def main() -> None:
    VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # 1. SIW preflight visual render (with expanded via fences)
    siw_dir = VERIFY_ROOT / "siw_preflight"
    siw_dir.mkdir(parents=True, exist_ok=True)
    siw_res = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.7,
                "L_mid_mm": 10.4,
                "y_io_mm": 3.1,
                "y_mid_mm": 2.4,
                "w_taper_end_mm": 4.4,
                "render_3d": True,
                "output_dir": str(siw_dir),
            },
        },
    )
    results["siw_preflight"] = {
        "status": siw_res.get("status"),
        "passed": siw_res.get("passed"),
        "vias_total": siw_res.get("vias_total"),
        "visual_self_check": siw_res.get("visual_self_check"),
    }
    print("SIW_PREFLIGHT_OK:", json.dumps(results["siw_preflight"], indent=2))

    # 2. B1: 50-ohm thru-line with 3D edge-launch SMA connectors (1-10 GHz)
    thru_ir = PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=0.1,
        auto_fill_corners=True,
        attach_sma_connectors=True,
        substrate=SubstrateSpecIR(**SUB_DICT),
        components=[
            ComponentInstanceIR(
                id="thru",
                pcell="straight",
                params={"length_mm": 24.0, "width_mm": 1.6},
                anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0},
            )
        ],
        connections=[],
        ports=[
            ExternalPortBindIR(name="P1", target="thru.o1", port_type="sma", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="thru.o2", port_type="sma", extend_to_board_edge=True),
        ],
    )
    c_thru = compile_planar_graph(thru_ir)
    assert c_thru.drc_summary["passed"] is True, c_thru.drc_summary
    results["b1_thru_sma"] = _solve_and_audit(
        "b1_thru_sma",
        c_thru.legacy_layout,
        n_ports=2,
        start_ghz=1.0,
        stop_ghz=10.0,
        center_ghz=5.5,
    )
    print("B1_THRU_SMA_OK:", json.dumps(results["b1_thru_sma"], indent=2))

    # 3. B2a: 1-to-4 Wilkinson template (2-5 GHz, f0=3.5 GHz)
    w14_res = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {"template": "wilkinson_1to4", "substrate": SUB_DICT},
        },
    )
    assert w14_res["passed"] is True, w14_res
    w14_layout = _load_compiled_layout(w14_res)
    results["b2a_wilkinson_1to4"] = _solve_and_audit(
        "b2a_wilkinson_1to4",
        w14_layout,
        n_ports=5,
        start_ghz=2.0,
        stop_ghz=5.0,
        center_ghz=3.5,
    )
    print("B2A_W1TO4_OK:", json.dumps(results["b2a_wilkinson_1to4"], indent=2))

    # 4. B2b: Hairpin BPF template (2-5 GHz, f0=3.5 GHz)
    hp_res = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {"template": "hairpin_bpf", "n_resonators": 3, "substrate": SUB_DICT},
        },
    )
    assert hp_res["passed"] is True, hp_res
    hp_layout = _load_compiled_layout(hp_res)
    results["b2b_hairpin_bpf"] = _solve_and_audit(
        "b2b_hairpin_bpf",
        hp_layout,
        n_ports=2,
        start_ghz=2.0,
        stop_ghz=5.0,
        center_ghz=3.5,
        max_passes=24,
    )
    print("B2B_HAIRPIN_OK:", json.dumps(results["b2b_hairpin_bpf"], indent=2))

    summary_path = VERIFY_ROOT / "phase_b_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("PHASE_B_VERIFY_DONE:", summary_path)


if __name__ == "__main__":
    main()
