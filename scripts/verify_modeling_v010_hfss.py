"""End-to-end HFSS 2026.1 verification of the v0.10.0 modeling refactor (Phase 1 PCell, Phase 2 PyEDB, Phase 3 OCCT/STEP)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.modeling import (
    build_branchline_graph,
    compile_legacy_planar_layout,
    compile_planar_graph,
    compile_solid_3d,
    export_compiled_to_edb,
    import_step_and_solve_hfss,
    solve_edb_via_hfss,
    waveguide_spec_to_solid3d_ir,
)
from tests.test_p2_multilayer_siw_builder import _stripline_layout


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_phase1_branchline(out_root: Path) -> dict[str, Any]:
    sub_dict = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
    graph = build_branchline_graph(
        w_series_mm=2.8,
        w_shunt_mm=1.6,
        l_series_mm=12.3,
        l_shunt_mm=12.6,
        feed_w_mm=1.6,
        feed_l_mm=5.0,
        substrate=sub_dict,
        grid_mm=0.1,
    )
    compiled = compile_planar_graph(graph)
    assert compiled.drc_summary["passed"] is True, f"Phase 1 DRC failed: {compiled.drc_summary}"

    case_id = "p1_branchline_graph"
    meta = {
        "case_id": case_id,
        "family_id": "branchline_90",
        "topology": "branchline_90",
        "n_ports": 4,
        "center_ghz": 3.5,
        "start_ghz": 2.5,
        "stop_ghz": 4.5,
        "points": 201,
        "airbox_margin_xy_mm": 35,
        "airbox_margin_z_mm": 35,
    }
    sub = SubstrateSpec(name="RO4350B", er=3.66, tand=0.0037, height_mm=0.762, copper_thickness_mm=0.035)
    work_root = Path(r"C:\hfss_v4_work\v010_p1")
    work_root.mkdir(parents=True, exist_ok=True)

    case_dir = build_and_solve_parametric_v4(
        layout_fn=None,
        params={},
        var_meta={},
        meta=meta,
        substrate=sub,
        grid_mm=None,
        max_delta_s=0.015,
        max_passes=14,
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(compiled.legacy_layout),
        archive_root=out_root,
        work_root=work_root,
        force_resolve=True,
    )
    aedt_path = case_dir / f"{case_id}.aedt"
    s4p_path = case_dir / "native.s4p"
    audit3d = audit_and_render_aedt_3d(
        aedt_path,
        case_dir / "audit3d",
        device_id=case_id,
        work_root=work_root,
        layout_args=compiled.legacy_layout,
    )

    ts = parse_touchstone(s4p_path, n_ports=4)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    i0 = int(np.argmin(np.abs(freqs - 3.5)))
    s11_35 = 20.0 * math.log10(max(abs(S[i0, 0, 0]), 1e-12))
    s21_35 = 20.0 * math.log10(max(abs(S[i0, 1, 0]), 1e-12))
    s31_35 = 20.0 * math.log10(max(abs(S[i0, 2, 0]), 1e-12))
    s41_35 = 20.0 * math.log10(max(abs(S[i0, 3, 0]), 1e-12))
    phase_diff = float(np.degrees(np.angle(S[i0, 1, 0] / S[i0, 2, 0])))
    pb = (freqs >= 3.35) & (freqs <= 3.65)
    rl_pb = float(np.max(20.0 * np.log10(np.maximum(np.abs(S[pb, 0, 0]), 1e-12))))
    iso_pb = float(np.max(20.0 * np.log10(np.maximum(np.abs(S[pb, 3, 0]), 1e-12))))

    return {
        "case_id": case_id,
        "aedt": str(aedt_path),
        "aedt_sha256": _sha256(aedt_path),
        "touchstone": str(s4p_path),
        "touchstone_sha256": _sha256(s4p_path),
        "board_mm": compiled.board_mm,
        "at_3p5ghz": {
            "f_ghz": round(float(freqs[i0]), 4),
            "s11_db": round(s11_35, 3),
            "s21_db": round(s21_35, 3),
            "s31_db": round(s31_35, 3),
            "s41_db": round(s41_35, 3),
            "amp_imbalance_db": round(abs(s21_35 - s31_35), 3),
            "phase_s21_over_s31_deg": round(phase_diff, 2),
        },
        "band_3p35_3p65ghz": {"s11_max_db": round(rl_pb, 3), "s41_max_db": round(iso_pb, 3)},
        "audit3d_checks_passed": audit3d.get("checks_passed"),
        "multiview_grid_png": audit3d.get("multiview_grid_png"),
    }


def verify_phase2_pyedb(out_root: Path) -> dict[str, Any]:
    import shutil

    lay = _stripline_layout()
    compiled = compile_legacy_planar_layout(lay)
    arch_dir = out_root / "p2_stripline_edb"
    if arch_dir.exists():
        shutil.rmtree(arch_dir, ignore_errors=True)
    arch_dir.mkdir(parents=True, exist_ok=True)
    edb_dir = arch_dir / "p2_stripline_edb.aedb"
    exp = export_compiled_to_edb(compiled, edb_dir, edb_version="2026.1")
    solved = solve_edb_via_hfss(
        edb_dir,
        arch_dir,
        freq_ghz=7.0,
        sweep_ghz=(2.0, 12.0, 101),
        aedt_version="2026.1",
        max_delta_s=0.02,
    )
    n_ports = int(solved["n_ports"])
    ts = parse_touchstone(solved["touchstone"], n_ports=n_ports)
    S = np.array(ts["S"], dtype=complex)
    s11_max = float(np.max(20.0 * np.log10(np.maximum(np.abs(S[:, 0, 0]), 1e-12))))
    s21_vals = 20.0 * np.log10(np.maximum(np.abs(S[:, 1, 0]), 1e-12))
    return {
        "case_id": "p2_stripline_edb",
        "export": exp,
        "solve": solved,
        "s11_max_db": round(s11_max, 3),
        "s21_min_db": round(float(np.min(s21_vals)), 3),
        "s21_max_db": round(float(np.max(s21_vals)), 3),
    }


def verify_phase3_step_wr34(out_root: Path) -> dict[str, Any]:
    wg_spec = {
        "name": "p3_wr34_step",
        "material": "vacuum",
        "er": 1.0,
        "cavities": [
            {"name": "MainA", "shape": "box", "origin_mm": [0.0, -4.318, 0.0], "size_mm": [20.0, 8.636, 4.318]},
            {"name": "MainB", "shape": "box", "origin_mm": [18.0, -4.318, 0.0], "size_mm": [20.0, 8.636, 4.318]},
        ],
        "obstacles": [
            {"name": "Iris_1L", "kind": "iris", "shape": "box", "origin_mm": [10.0, -4.318, 0.0], "size_mm": [1.0, 2.1, 4.318]},
            {"name": "Iris_1R", "kind": "iris", "shape": "box", "origin_mm": [10.0, 2.218, 0.0], "size_mm": [1.0, 2.1, 4.318]},
            {"name": "Iris_2L", "kind": "iris", "shape": "box", "origin_mm": [27.0, -4.318, 0.0], "size_mm": [1.0, 2.1, 4.318]},
            {"name": "Iris_2R", "kind": "iris", "shape": "box", "origin_mm": [27.0, 2.218, 0.0], "size_mm": [1.0, 2.1, 4.318]},
            {"name": "Screw_1", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [18.5, 2.5, 0.0], "radius_mm": 0.55, "height_mm": 2.0},
            {"name": "Screw_2", "kind": "screw", "shape": "cylinder", "axis": "Z", "origin_mm": [24.0, -2.5, 0.0], "radius_mm": 0.55, "height_mm": 2.0},
        ],
        "ports": [
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [0.0, 0.0, 2.159], "modes": 3},
            {"name": "P2", "axis": "X", "coord_mm": 38.0, "a_mm": 8.636, "b_mm": 4.318, "center_mm": [38.0, 0.0, 2.159], "modes": 3},
        ],
    }
    import shutil

    arch_dir = out_root / "p3_wr34_step"
    if arch_dir.exists():
        shutil.rmtree(arch_dir, ignore_errors=True)
    arch_dir.mkdir(parents=True, exist_ok=True)
    s3d = waveguide_spec_to_solid3d_ir(wg_spec, fillet_edges_mm=0.2)
    compiled = compile_solid_3d(s3d, arch_dir / "p3_wr34_step.step")
    solved = import_step_and_solve_hfss(
        compiled,
        arch_dir,
        freq_ghz=25.0,
        sweep_ghz=(22.0, 28.0, 121),
        aedt_version="2026.1",
        max_delta_s=0.015,
        mesh_max_length_mm=0.75,
        audit_3d=True,
    )
    return {
        "case_id": "p3_wr34_step",
        "brep_audit": compiled.brep_audit,
        "solve": solved,
    }


def main() -> int:
    out_root = ROOT / "runs" / "rf_agent" / "modeling_v010_verify"
    out_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    results["phase1"] = verify_phase1_branchline(out_root)
    print("PHASE1 OK:", json.dumps(results["phase1"], ensure_ascii=False))
    results["phase2"] = verify_phase2_pyedb(out_root)
    print("PHASE2 OK:", json.dumps(results["phase2"], ensure_ascii=False))
    results["phase3"] = verify_phase3_step_wr34(out_root)
    print("PHASE3 OK:", json.dumps(results["phase3"], ensure_ascii=False))
    (out_root / "verify_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ALL 3 HFSS VERIFICATIONS COMPLETE:", out_root / "verify_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
