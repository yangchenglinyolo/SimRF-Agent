from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.general_rf_tools import parse_touchstone
from rf_agent.rf_metrics import evaluate_s_bands

T5_BANDS = [
    {
        "name": "low",
        "band_ghz": [2.40, 2.50],
        "gates": {
            "rl_all_ports_max_db": -15.0,
            "s32_max_db": -18.0,
            "excess_loss_max_db": 0.8,
            "ratio_target_db": -3.0103,
            "ratio_tol_db": 0.5,
        },
    },
    {
        "name": "high",
        "band_ghz": [5.15, 5.35],
        "gates": {
            "rl_all_ports_max_db": -15.0,
            "s32_max_db": -18.0,
            "excess_loss_max_db": 0.8,
            "ratio_target_db": -3.0103,
            "ratio_tol_db": 0.5,
        },
    },
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    cand = json.loads(
        (ROOT / "runs" / "rf_agent" / "p1_3_t5_solve" / "r1_candidate.json").read_text(encoding="utf-8")
    )
    geom = json.loads(json.dumps(cand["geometry"]))
    geom["auto_fill_corners"] = True
    pkeys = ["r_iso_00", "r_iso_01"]
    for idx, res in enumerate(geom.get("resistors") or []):
        if "param_key" not in res and idx < len(pkeys):
            res["param_key"] = pkeys[idx]
    params = {"r_iso_00": 130.0, "r_iso_01": 185.0}
    var_meta = {
        "r_iso_00": {
            "var": "R_iso_00",
            "unit": "ohm",
            "role": "lumped",
            "desc": "Lumped resistor R_mid",
            "controls": "R_mid sheet resistance",
        },
        "r_iso_01": {
            "var": "R_iso_01",
            "unit": "ohm",
            "role": "lumped",
            "desc": "Lumped resistor R_end",
            "controls": "R_end sheet resistance",
        },
    }
    meta = {
        "case_id": "t5_synth_r1_cornerfix",
        "family_id": "dual_band_1to2_divider_h05",
        "topology": "dual_band_1to2_divider_h05",
        "n_ports": 3,
        "center_ghz": 3.8,
        "start_ghz": 1.5,
        "stop_ghz": 7.5,
        "points": 601,
        "airbox_margin_xy_mm": 40,
        "airbox_margin_z_mm": 40,
    }
    sub = SubstrateSpec(
        name="RO4350B",
        er=3.66,
        tand=0.0037,
        height_mm=0.762,
        copper_thickness_mm=0.035,
        via_diameter_mm=0.6,
    )

    archive_root = ROOT / "runs" / "rf_agent" / "p1_3_t5_solve"
    work_root = Path(r"C:\hfss_v4_work\t5fix")
    work_root.mkdir(parents=True, exist_ok=True)

    case_dir = build_and_solve_parametric_v4(
        layout_fn=None,
        params=params,
        var_meta=var_meta,
        meta=meta,
        substrate=sub,
        grid_mm=None,
        max_delta_s=0.02,
        max_passes=14,
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(geom),
        archive_root=archive_root,
        work_root=work_root,
        force_resolve=True,
    )

    aedt_path = case_dir / "t5_synth_r1_cornerfix.aedt"
    s3p_path = case_dir / "native.s3p"
    audit3d = audit_and_render_aedt_3d(
        aedt_path,
        case_dir / "audit3d",
        device_id="t5_synth_r1_cornerfix",
        work_root=work_root,
        layout_args={**geom, "substrate": sub.__dict__},
    )

    ts = parse_touchstone(s3p_path, n_ports=3)
    ev = evaluate_s_bands(ts["freqs_ghz"], ts["S"], T5_BANDS)
    out_eval = {
        "case_id": "t5_synth_r1_cornerfix",
        "archive_dir": str(case_dir),
        "aedt": str(aedt_path),
        "aedt_sha256": _sha256(aedt_path),
        "touchstone": str(s3p_path),
        "touchstone_sha256": _sha256(s3p_path),
        "all_passed": ev["all_passed"],
        "gates_passed": ev["gates_passed"],
        "total_gates": ev["total_gates"],
        "worst_norm_margin": ev["worst_norm_margin"],
        "worst_gate_name": ev["worst_gate_name"],
        "bands": ev["bands"],
        "audit3d_checks_passed": audit3d["checks_passed"],
        "multiview_grid_png": audit3d["multiview_grid_png"],
        "roi_zoom_png": audit3d["roi_zoom_png"],
    }
    (case_dir / "t5_eval.json").write_text(json.dumps(out_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"DONE cornerfix: all_passed={ev['all_passed']} ({ev['gates_passed']}/{ev['total_gates']}) "
        f"worst_norm_margin={ev['worst_norm_margin']} audit3d={audit3d['checks_passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
