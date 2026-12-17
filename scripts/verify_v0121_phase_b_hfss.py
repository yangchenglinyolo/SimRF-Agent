"""Milestone B (v0.12.1) HFSS 2026.1 SMA Co-Simulation, Tool #21 De-Embedding & DXF/STEP/BOM Verification."""
from __future__ import annotations

import json
import os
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

VERIFY_ROOT = ROOT / "runs" / "rf_agent" / "verify_v0121_phase_b"
WORK_ROOT = Path(r"C:\hfss_v4_work\v0121_b")
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(**SUB_DICT)
REF_M1_S2P = ROOT / "runs" / "rf_agent" / "verify_v0120_phase_a" / "m1_siw_bpf_10g" / "m1_r2" / "native.s2p"


def _load_compiled_layout(res: dict[str, Any]) -> dict[str, Any]:
    if isinstance(res.get("legacy_layout"), dict):
        return res["legacy_layout"]
    lp = res.get("compiled_layout_path")
    if lp and Path(lp).is_file():
        return json.loads(Path(lp).read_text(encoding="utf-8"))
    raise RuntimeError(f"Could not extract compiled layout: {res}")


def _solve_planar(
    *,
    case_id: str,
    family_id: str,
    topology: str,
    layout: dict[str, Any],
    n_ports: int,
    center_ghz: float,
    start_ghz: float,
    stop_ghz: float,
    max_delta_s: float = 0.02,
    max_passes: int = 16,
    render_3d: bool = False,
) -> dict[str, Any]:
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
            "family_id": family_id,
            "topology": topology,
            "n_ports": n_ports,
            "center_ghz": center_ghz,
            "start_ghz": start_ghz,
            "stop_ghz": stop_ghz,
            "points": 61,
            "airbox_margin_xy_mm": 18.0,
            "airbox_margin_z_mm": 18.0,
        },
        substrate=SUB_SPEC,
        grid_mm=None,
        max_delta_s=max_delta_s,
        max_passes=max_passes,
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(layout),
        archive_root=VERIFY_ROOT,
        work_root=wk,
        force_resolve=True,
    )
    aedt_path = case_dir / f"{case_id}.aedt"
    ts_path = case_dir / f"native.s{n_ports}p"
    out: dict[str, Any] = {"case_dir": str(case_dir), "aedt": str(aedt_path), "touchstone": str(ts_path)}
    if render_3d:
        a3 = audit_and_render_aedt_3d(
            aedt_path,
            case_dir / "audit3d",
            device_id=case_id,
            work_root=wk,
            layout_args={**layout, "substrate": SUB_DICT},
        )
        out["audit3d_checks_passed"] = a3.get("checks_passed")
        out["multiview_grid_png"] = a3.get("multiview_grid_png")
    return out


def _eval_5way_wilkinson(ts_path: Path, band: tuple[float, float] = (2.8, 3.2)) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=5)
    f = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    m = (f >= band[0] - 1e-6) & (f <= band[1] + 1e-6)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(S[m, 0, 0]), 1e-12))
    out_ports_db = [20.0 * np.log10(np.maximum(np.abs(S[m, p, 0]), 1e-12)) for p in (1, 2, 3, 4)]
    stack_db = np.vstack(out_ports_db)
    imb_db = float(np.max(np.max(stack_db, axis=0) - np.min(stack_db, axis=0)))
    i0 = int(np.argmin(np.abs(f - 3.0)))
    return {
        "band_ghz": list(band),
        "max_s11_db": round(float(np.max(s11_db)), 3),
        "min_out_s_k1_db": round(float(np.min(stack_db)), 3),
        "max_out_s_k1_db": round(float(np.max(stack_db)), 3),
        "max_split_imbalance_db": round(imb_db, 4),
        "s11_3ghz_db": round(float(20.0 * np.log10(max(abs(S[i0, 0, 0]), 1e-12))), 3),
        "split_3ghz_db": [round(float(20.0 * np.log10(max(abs(S[i0, p, 0]), 1e-12))), 3) for p in (1, 2, 3, 4)],
    }


def main() -> int:
    VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Solve 1x SMA edge-launch fixture (3.0 mm 50-ohm stub, P1=SMA coax, P2=lumped)
    fix_layout = {
        "board_mm": [0.0, 0.0, 3.0, 14.0],
        "substrate": SUB_DICT,
        "traces": [{"name": "ms50_stub", "width_mm": 1.6, "points": [[0.0, 7.0], [3.0, 7.0]]}],
        "ports": [
            {"name": "P1", "type": "sma", "axis": "X", "x": 0.0, "y": 7.0, "width": 1.6, "impedance": 50.0},
            {"name": "P2", "type": "lumped", "axis": "X", "x": 3.0, "y": 7.0, "width": 1.6, "impedance": 50.0},
        ],
    }
    res_fix = _solve_planar(
        case_id="sma_1x_fixture",
        family_id="v0121_sma",
        topology="sma_fixture",
        layout=fix_layout,
        n_ports=2,
        center_ghz=10.0,
        start_ghz=7.0,
        stop_ghz=13.0,
        render_3d=True,
    )
    print("SOLVE 1 (sma_1x_fixture) DONE:", res_fix["touchstone"])

    # 2. Solve 2x SMA Thru (6.0 mm 50-ohm line with SMA at both ends)
    thru_layout = {
        "board_mm": [0.0, 0.0, 6.0, 14.0],
        "substrate": SUB_DICT,
        "attach_sma_connectors": True,
        "traces": [{"name": "ms50_thru", "width_mm": 1.6, "points": [[0.0, 7.0], [6.0, 7.0]]}],
        "ports": [
            {"name": "P1", "type": "sma", "axis": "X", "x": 0.0, "y": 7.0, "width": 1.6, "impedance": 50.0},
            {"name": "P2", "type": "sma", "axis": "X", "x": 6.0, "y": 7.0, "width": 1.6, "impedance": 50.0},
        ],
    }
    res_thru = _solve_planar(
        case_id="sma_2x_thru",
        family_id="v0121_sma",
        topology="sma_thru",
        layout=thru_layout,
        n_ports=2,
        center_ghz=10.0,
        start_ghz=7.0,
        stop_ghz=13.0,
    )
    print("SOLVE 2 (sma_2x_thru) DONE:", res_thru["touchstone"])

    # 3. Solve SIW BPF (exact v0.12.0 M1 R2 geometry) + 3.0 mm SMA launch feeds + export_fab
    siw_comp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.3,
                "L_mid_mm": 9.9,
                "y_io_mm": 3.2,
                "y_mid_mm": 1.9,
                "w_taper_end_mm": 4.6,
                "n_cavities": 3,
                "siw_width_mm": 13.2,
                "w50_mm": 1.6,
                "feed_l_mm": 7.0,  # 4.0 mm original DUT feed + 3.0 mm SMA launch stub
                "taper_l_mm": 4.0,
                "wall_pitch_mm": 0.95,
                "wall_drill_mm": 0.5,
                "iris_drill_mm": 0.6,
                "siw_max_freq_ghz": 12.0,
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "siw_bpf_10g_sma",
                "substrate": SUB_DICT,
                "output_dir": str(VERIFY_ROOT / "siw_bpf_10g_sma_compile"),
            },
        },
    )
    assert siw_comp["passed"] is True, siw_comp
    siw_layout = _load_compiled_layout(siw_comp)
    res_siw = _solve_planar(
        case_id="siw_bpf_10g_sma",
        family_id="v0121_sma",
        topology="siw_bpf",
        layout=siw_layout,
        n_ports=2,
        center_ghz=10.0,
        start_ghz=7.0,
        stop_ghz=13.0,
        render_3d=True,
    )
    res_siw["fab_package"] = siw_comp.get("fab_package")
    print("SOLVE 3 (siw_bpf_10g_sma) DONE:", res_siw["touchstone"])

    # Tool #21 Fixture De-embedding checks via rf_design_assist(action='diagnose')
    os.environ["RF_DIAGNOSE_ALLOWED_DIR"] = str(ROOT / "runs" / "rf_agent")
    de_thru = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "diagnose",
            "payload": {
                "touchstone_path": res_thru["touchstone"],
                "fixture_left_touchstone_path": res_fix["touchstone"],
                "passband_ghz": [9.8, 10.2],
                "output_s2p_path": str(VERIFY_ROOT / "sma_2x_thru" / "deembedded.s2p"),
            },
        },
    )
    de_siw = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "diagnose",
            "payload": {
                "touchstone_path": res_siw["touchstone"],
                "fixture_left_touchstone_path": res_fix["touchstone"],
                "passband_ghz": [9.8, 10.2],
                "output_s2p_path": str(VERIFY_ROOT / "siw_bpf_10g_sma" / "deembedded.s2p"),
                **({"reference_dut_touchstone_path": str(REF_M1_S2P)} if REF_M1_S2P.is_file() else {}),
            },
        },
    )

    # 4. Solve 5-port 1-to-4 Wilkinson with 5x 3D coaxial SMA waveports + equal-length fanout
    w4_comp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wilkinson_1to4",
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "wilkinson_1to4_sma",
                "substrate": SUB_DICT,
                "output_dir": str(VERIFY_ROOT / "wilkinson_1to4_sma_compile"),
            },
        },
    )
    assert w4_comp["passed"] is True, w4_comp
    w4_layout = _load_compiled_layout(w4_comp)
    res_w4 = _solve_planar(
        case_id="wilkinson_1to4_sma",
        family_id="v0121_sma",
        topology="wilkinson_1to4",
        layout=w4_layout,
        n_ports=5,
        center_ghz=3.0,
        start_ghz=1.5,
        stop_ghz=4.5,
        render_3d=True,
    )
    res_w4["fab_package"] = w4_comp.get("fab_package")
    res_w4["eval"] = _eval_5way_wilkinson(Path(res_w4["touchstone"]))
    print("SOLVE 4 (wilkinson_1to4_sma) DONE:", res_w4["touchstone"], res_w4["eval"])

    summary = {
        "sma_1x_fixture": res_fix,
        "sma_2x_thru": res_thru,
        "deembedded_2x_thru": de_thru,
        "siw_bpf_10g_sma": res_siw,
        "deembedded_siw_bpf_10g": de_siw,
        "wilkinson_1to4_sma": res_w4,
    }
    out_p = VERIFY_ROOT / "verify_v0121_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VERIFY_V0121_DONE:", json.dumps({
        "de_thru": de_thru["deembedded_dut"],
        "de_siw": de_siw["deembedded_dut"],
        "de_siw_vs_ref": de_siw.get("reference_dut"),
        "w4_eval": res_w4["eval"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
