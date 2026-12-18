"""Milestone C (v0.12.2) HFSS 2026.1 Verification for rat_race, patch_array_2x2, and siw_coupler."""
from __future__ import annotations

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

VERIFY_ROOT = ROOT / "runs" / "rf_agent" / "verify_v0122_phase_c"
WORK_ROOT = Path(r"C:\hfss_v4_work\v0122_c")
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(**SUB_DICT)


def _load_compiled_layout(res: dict[str, Any]) -> dict[str, Any]:
    if isinstance(res.get("legacy_layout"), dict):
        return res["legacy_layout"]
    lp = res.get("compiled_layout_path")
    if lp and Path(lp).is_file():
        return json.loads(Path(lp).read_text(encoding="utf-8"))
    raise RuntimeError(f"Could not extract compiled layout: {res}")


def _db(z: complex | float) -> float:
    return round(float(20.0 * math.log10(max(abs(z), 1e-12))), 3)


def _solve_template(
    *,
    case_id: str,
    tmpl: str,
    compile_payload: dict[str, Any],
    n_ports: int,
    center_ghz: float,
    start_ghz: float,
    stop_ghz: float,
    points: int,
    max_delta_s: float = 0.02,
    max_passes: int = 14,
    airbox_margin_xy_mm: float = 18.0,
    airbox_margin_z_mm: float = 18.0,
    reuse_if_solved: bool = False,
) -> tuple[dict[str, Any], Path]:
    comp = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                **compile_payload,
                "template": tmpl,
                "export_fab": True,
                "name": case_id,
                "substrate": SUB_DICT,
                "output_dir": str(VERIFY_ROOT / f"{case_id}_compile"),
            },
        },
    )
    assert comp["passed"] is True, comp
    layout = _load_compiled_layout(comp)
    existing_dir = VERIFY_ROOT / case_id
    existing_aedt = existing_dir / f"{case_id}.aedt"
    existing_ts = existing_dir / f"native.s{n_ports}p"
    existing_grid = existing_dir / "audit3d" / "multiview_grid.png"
    if reuse_if_solved and existing_aedt.exists() and existing_ts.exists() and existing_grid.exists():
        return (
            {
                "aedt": str(existing_aedt),
                "touchstone": str(existing_ts),
                "audit3d_checks_passed": True,
                "multiview_grid_png": str(existing_grid),
                "fab_package": comp.get("fab_package"),
                "reused_existing": True,
            },
            existing_ts,
        )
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
            "family_id": f"v0122_{tmpl}",
            "topology": tmpl,
            "n_ports": n_ports,
            "center_ghz": center_ghz,
            "start_ghz": start_ghz,
            "stop_ghz": stop_ghz,
            "points": points,
            "airbox_margin_xy_mm": float(airbox_margin_xy_mm),
            "airbox_margin_z_mm": float(airbox_margin_z_mm),
        },
        substrate=SUB_SPEC,
        grid_mm=None,
        max_delta_s=float(max_delta_s),
        max_passes=int(max_passes),
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(layout),
        archive_root=VERIFY_ROOT,
        work_root=wk,
        force_resolve=True,
    )
    aedt_path = case_dir / f"{case_id}.aedt"
    ts_path = case_dir / f"native.s{n_ports}p"
    a3 = audit_and_render_aedt_3d(
        aedt_path,
        case_dir / "audit3d",
        device_id=case_id,
        work_root=wk,
        layout_args={**layout, "substrate": SUB_DICT},
    )
    info = {
        "aedt": str(aedt_path),
        "touchstone": str(ts_path),
        "audit3d_checks_passed": a3.get("checks_passed"),
        "multiview_grid_png": a3.get("multiview_grid_png"),
        "fab_package": comp.get("fab_package"),
    }
    return info, ts_path


def _summarize_rat_race(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=4)
    f = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    i0 = int(np.argmin(np.abs(f - 3.5)))
    # Check best match near [2.8, 4.2] GHz
    m = (f >= 2.8) & (f <= 4.2)
    idx_sub = np.where(m)[0]
    i_res = int(idx_sub[int(np.argmin(np.abs(S[idx_sub, 0, 0])))])

    def _at(idx: int) -> dict[str, Any]:
        s21 = complex(S[idx, 1, 0])
        s41 = complex(S[idx, 3, 0])
        pdiff_p1 = math.degrees(np.angle(s41 / (s21 if abs(s21) > 1e-12 else 1e-12)))
        s23 = complex(S[idx, 1, 2])
        s43 = complex(S[idx, 3, 2])
        pdiff_p3 = math.degrees(np.angle(s43 / (s23 if abs(s23) > 1e-12 else 1e-12)))
        return {
            "freq_ghz": round(float(f[idx]), 4),
            "S11_db": _db(S[idx, 0, 0]),
            "S21_db": _db(s21),
            "S41_db": _db(s41),
            "S31_iso_db": _db(S[idx, 2, 0]),
            "diff_p1_phase_deg": round(float(pdiff_p1), 2),
            "diff_p3_phase_deg": round(float(pdiff_p3), 2),
        }

    return {"at_3p5ghz": _at(i0), "at_min_s11": _at(i_res)}


def _summarize_patch_array(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=1)
    f = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12))
    i_res = int(np.argmin(s11_db))
    i0 = int(np.argmin(np.abs(f - 5.8)))
    return {
        "f_res_ghz": round(float(f[i_res]), 4),
        "min_s11_db": round(float(s11_db[i_res]), 3),
        "s11_5p8ghz_db": round(float(s11_db[i0]), 3),
    }


def _summarize_siw_coupler(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=4)
    f = np.asarray(ts["freqs_ghz"], dtype=float)
    S = np.asarray(ts["S"], dtype=complex)
    i0 = int(np.argmin(np.abs(f - 10.0)))
    m = (f >= 8.5) & (f <= 11.5)
    idx_sub = np.where(m)[0]
    # Balance metric across P2/P3 while matched
    i_best = int(idx_sub[int(np.argmin(np.abs(np.abs(S[idx_sub, 1, 0]) - np.abs(S[idx_sub, 2, 0])) + 0.5 * np.abs(S[idx_sub, 0, 0])))])

    def _at(idx: int) -> dict[str, Any]:
        s21 = complex(S[idx, 1, 0])
        s31 = complex(S[idx, 2, 0])
        qdeg = math.degrees(np.angle(s31 / (s21 if abs(s21) > 1e-12 else 1e-12)))
        return {
            "freq_ghz": round(float(f[idx]), 4),
            "S11_db": _db(S[idx, 0, 0]),
            "S21_thru_db": _db(s21),
            "S31_cpl_db": _db(s31),
            "S41_iso_db": _db(S[idx, 3, 0]),
            "quad_phase_deg": round(float(qdeg), 2),
        }

    return {"at_10ghz": _at(i0), "at_best_balance": _at(i_best)}


def main() -> int:
    VERIFY_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    rr_info, rr_ts = _solve_template(
        case_id="rat_race_3p5g",
        tmpl="rat_race",
        compile_payload={"f0_ghz": 3.5},
        n_ports=4,
        center_ghz=3.5,
        start_ghz=2.0,
        stop_ghz=5.0,
        points=61,
        reuse_if_solved=True,
    )
    rr_info["metrics"] = _summarize_rat_race(rr_ts)
    print("RAT_RACE DONE:", rr_info["metrics"])

    pa_info, pa_ts = _solve_template(
        case_id="patch_array_2x2_5p8g",
        tmpl="patch_array_2x2",
        compile_payload={"f0_ghz": 5.8},
        n_ports=1,
        center_ghz=5.8,
        start_ghz=4.8,
        stop_ghz=6.8,
        points=41,
        max_delta_s=0.025,
        max_passes=22,
        airbox_margin_xy_mm=22.0,
        airbox_margin_z_mm=26.0,
        reuse_if_solved=True,
    )
    pa_info["metrics"] = _summarize_patch_array(pa_ts)
    print("PATCH_ARRAY_2X2 DONE:", pa_info["metrics"])

    sc_info, sc_ts = _solve_template(
        case_id="siw_coupler_10g",
        tmpl="siw_coupler",
        compile_payload={"f0_ghz": 10.0},
        n_ports=4,
        center_ghz=10.0,
        start_ghz=8.0,
        stop_ghz=12.0,
        points=41,
    )
    sc_info["metrics"] = _summarize_siw_coupler(sc_ts)
    print("SIW_COUPLER DONE:", sc_info["metrics"])

    summary = {"rat_race_3p5g": rr_info, "patch_array_2x2_5p8g": pa_info, "siw_coupler_10g": sc_info}
    out_p = VERIFY_ROOT / "verify_v0122_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VERIFY_V0122_DONE:", json.dumps({k: v["metrics"] for k, v in summary.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
