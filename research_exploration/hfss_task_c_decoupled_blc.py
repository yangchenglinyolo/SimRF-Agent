"""Task C: 3.0-4.0 GHz Amplitude-Phase Decoupled Single-Ring 90-deg BLC — HFSS 2026.1 R7-R9.

Implements:
1. Standard single-section 90-deg BLC baseline (c0_std_blc)
2. R4-R6 winner C4 (single ring + external port transformers + series/shunt center open stubs, c1_decoupled_v1)
3. Two controlled single-variable HFSS perturbations (c2_sv_wser, c3_sv_lser) to extract the
   EMPIRICAL HFSS JACOBIAN J_HFSS and verify amplitude/phase gradient decoupling directly from .s4p!
4. Directed 0.1 mm-grid HFSS revision (c4_directed_v2) + independent headless HFSS 3D audit.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.common_v4 import _db_arr, _run_candidates_v4, _score_rows, dry_check_layout
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.evidence_reliability import parse_touchstone, sha256_file

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]
ARCHIVE_C = ROOT / "runs" / "rf_agent" / "research_exp" / "task_c_blc"
WORK_C = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tc")

C0_VAR_META = {
    "w50_mm": {"var": "y_C0_w_Feed50", "unit": "mm", "desc": "50 ohm port launch width", "role": "locked", "controls": "Port Z0"},
    "w_ser_mm": {"var": "y_C0_w_Ser", "unit": "mm", "desc": "Series arm width (~35.4 ohm)", "role": "independent", "controls": "Series branch Z"},
    "w_sh_mm": {"var": "x_C0_w_Sh", "unit": "mm", "desc": "Shunt arm width (~50 ohm)", "role": "independent", "controls": "Shunt branch Z"},
    "l_ser_mm": {"var": "x_C0_l_Ser", "unit": "mm", "desc": "Series arm length", "role": "independent", "controls": "Horizontal ring electrical length"},
    "l_sh_mm": {"var": "y_C0_l_Sh", "unit": "mm", "desc": "Shunt arm length", "role": "independent", "controls": "Vertical ring electrical length"},
}


def c0_std_blc_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w_ser = p["w_ser_mm"]
    w_sh = p["w_sh_mm"]
    l_ser = p["l_ser_mm"]
    l_sh = p["l_sh_mm"]
    hx = round(0.5 * l_ser, 6)
    hy = round(0.5 * l_sh, 6)
    launch = 5.0
    x_min = round(-hx - launch, 6)
    x_max = round(hx + launch, 6)
    rects = [
        # Top & bottom series arms (extending by 0.5*w_sh for square corners)
        [round(-hx - 0.5 * w_sh, 6), round(hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        # Left & right shunt arms (extending by 0.5*w_ser vertically)
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        [round(hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        # 4 horizontal 50-ohm launches
        [x_min, round(hy - 0.5 * w50, 6), launch, w50],
        [hx, round(hy - 0.5 * w50, 6), launch, w50],
        [hx, round(-hy - 0.5 * w50, 6), launch, w50],
        [x_min, round(-hy - 0.5 * w50, 6), launch, w50],
    ]
    return {
        "board_mm": [x_min, round(-hy - 0.5 * w_ser - 6.0, 6), x_max, round(hy + 0.5 * w_ser + 6.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


C4_VAR_META = {
    "w50_mm": {"var": "y_C4_w_Feed50", "unit": "mm", "desc": "50 ohm port launch width", "role": "locked", "controls": "Port Z0"},
    "w_ser_mm": {"var": "y_C4_w_Ser", "unit": "mm", "desc": "Series arm width", "role": "independent", "controls": "Phase/impedance ratio"},
    "w_sh_mm": {"var": "x_C4_w_Sh", "unit": "mm", "desc": "Shunt arm width", "role": "independent", "controls": "Amplitude coupling ratio"},
    "l_ser_mm": {"var": "x_C4_l_Ser", "unit": "mm", "desc": "Series arm length", "role": "independent", "controls": "Series phase delay"},
    "l_sh_mm": {"var": "y_C4_l_Sh", "unit": "mm", "desc": "Shunt arm length", "role": "independent", "controls": "Shunt phase delay"},
    "w_xf_mm": {"var": "y_C4_w_Xf", "unit": "mm", "desc": "External port transformer width", "role": "independent", "controls": "Wideband return/isolation match"},
    "l_xf_mm": {"var": "x_C4_l_Xf", "unit": "mm", "desc": "External port transformer length", "role": "independent", "controls": "Wideband matching center"},
    "w_st_ser_mm": {"var": "x_C4_w_StSer", "unit": "mm", "desc": "Series-arm center open stub width", "role": "independent", "controls": "Series arm capacitive loading"},
    "l_st_ser_mm": {"var": "y_C4_l_StSer", "unit": "mm", "desc": "Series-arm center open stub length", "role": "independent", "controls": "Series electrical slope"},
    "w_st_sh_mm": {"var": "y_C4_w_StSh", "unit": "mm", "desc": "Shunt-arm center open stub width", "role": "independent", "controls": "Shunt arm capacitive loading"},
    "l_st_sh_mm": {"var": "x_C4_l_StSh", "unit": "mm", "desc": "Shunt-arm center open stub length", "role": "independent", "controls": "Even/odd amplitude slope"},
}


def c4_decoupled_blc_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    w_ser = p["w_ser_mm"]
    w_sh = p["w_sh_mm"]
    l_ser = p["l_ser_mm"]
    l_sh = p["l_sh_mm"]
    w_xf = p["w_xf_mm"]
    l_xf = p["l_xf_mm"]
    w_sts = p["w_st_ser_mm"]
    l_sts = p["l_st_ser_mm"]
    w_sth = p["w_st_sh_mm"]
    l_sth = p["l_st_sh_mm"]

    hx = round(0.5 * l_ser, 6)
    hy = round(0.5 * l_sh, 6)
    launch = 3.0
    x_xf_l = round(-hx - 0.5 * w_sh - l_xf, 6)
    x_xf_r = round(hx + 0.5 * w_sh + l_xf, 6)
    x_min = round(x_xf_l - launch, 6)
    x_max = round(x_xf_r + launch, 6)

    rects = [
        # Core ring arms
        [round(-hx - 0.5 * w_sh, 6), round(hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), round(l_ser + w_sh, 6), w_ser],
        [round(-hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        [round(hx - 0.5 * w_sh, 6), round(-hy - 0.5 * w_ser, 6), w_sh, round(l_sh + w_ser, 6)],
        # Series-arm center open stubs (outward +Y/-Y at x=0, 0.2 mm overlap into ring arm)
        [round(-0.5 * w_sts, 6), round(hy + 0.5 * w_ser - 0.2, 6), w_sts, round(l_sts + 0.2, 6)],
        [round(-0.5 * w_sts, 6), round(-hy - 0.5 * w_ser - l_sts, 6), w_sts, round(l_sts + 0.2, 6)],
        # Shunt-arm center open stubs (inward +X from left, -X from right at y=0, 0.2 mm overlap into ring arm)
        [round(-hx + 0.5 * w_sh - 0.2, 6), round(-0.5 * w_sth, 6), round(l_sth + 0.2, 6), w_sth],
        [round(hx - 0.5 * w_sh - l_sth, 6), round(-0.5 * w_sth, 6), round(l_sth + 0.2, 6), w_sth],
        # 4 external quarter-wave port impedance transformers
        [x_xf_l, round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [round(hx + 0.5 * w_sh - 0.2, 6), round(hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [round(hx + 0.5 * w_sh - 0.2, 6), round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        [x_xf_l, round(-hy - 0.5 * w_xf, 6), round(l_xf + 0.2, 6), w_xf],
        # 4 outer 50-ohm launches
        [x_min, round(hy - 0.5 * w50, 6), round(launch + 0.1, 6), w50],
        [round(x_xf_r - 0.1, 6), round(hy - 0.5 * w50, 6), round(launch + 0.1, 6), w50],
        [round(x_xf_r - 0.1, 6), round(-hy - 0.5 * w50, 6), round(launch + 0.1, 6), w50],
        [x_min, round(-hy - 0.5 * w50, 6), round(launch + 0.1, 6), w50],
    ]
    y_ext = round(hy + 0.5 * w_ser + l_sts + 4.0, 6)
    return {
        "board_mm": [x_min, -y_ext, x_max, y_ext],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": x_min, "y": hy, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_max, "y": hy, "width": w50, "role": "thru"},
            {"name": "P3", "axis": "X", "x": x_max, "y": -hy, "width": w50, "role": "coupled"},
            {"name": "P4", "axis": "X", "x": x_min, "y": -hy, "width": w50, "role": "isolated"},
        ],
    }


def _eval_band_c(f, s, lo: float, hi: float) -> dict[str, Any]:
    sel = [i for i, fv in enumerate(f) if lo - 1e-7 <= float(fv) <= hi + 1e-7]
    s11_db = _db_arr(s[:, 0, 0])
    s41_db = _db_arr(s[:, 3, 0])
    s21_db = _db_arr(s[:, 1, 0])
    s31_db = _db_arr(s[:, 2, 0])
    imb = [abs(s21_db[i] - s31_db[i]) for i in sel]
    ph_pos = [abs(((math.degrees(cmath.phase(s[i, 1, 0] / s[i, 2, 0])) - 90.0 + 180.0) % 360.0) - 180.0) for i in sel]
    ph_neg = [abs(((math.degrees(cmath.phase(s[i, 1, 0] / s[i, 2, 0])) + 90.0 + 180.0) % 360.0) - 180.0) for i in sel]
    ph_list = ph_pos if max(ph_pos) <= max(ph_neg) else ph_neg

    i_s11 = max(sel, key=lambda i: s11_db[i])
    i_s41 = max(sel, key=lambda i: s41_db[i])
    k_imb = max(range(len(sel)), key=lambda k: imb[k])
    k_ph = max(range(len(sel)), key=lambda k: ph_list[k])
    return {
        "max_amp_imbalance_db": float(imb[k_imb]),
        "amp_freq_ghz": float(f[sel[k_imb]]),
        "max_phase_err_deg": float(ph_list[k_ph]),
        "phase_freq_ghz": float(f[sel[k_ph]]),
        "worst_s11_db": float(s11_db[i_s11]),
        "s11_freq_ghz": float(f[i_s11]),
        "worst_s41_db": float(s41_db[i_s41]),
        "s41_freq_ghz": float(f[i_s41]),
    }


def evaluate_task_c_blc(ts: dict[str, Any]) -> dict[str, Any]:
    f, s = ts["freqs_ghz"], ts["S"]
    b_full = _eval_band_c(f, s, 3.0, 4.0)
    b_mid = _eval_band_c(f, s, 3.1, 3.9)
    b_core = _eval_band_c(f, s, 3.2, 3.8)
    out = _score_rows(
        [
            ("max_amp_imbalance_db", b_full["max_amp_imbalance_db"], b_full["amp_freq_ghz"], 0.3, "dB", "lte"),
            ("max_phase_err_deg", b_full["max_phase_err_deg"], b_full["phase_freq_ghz"], 3.0, "deg", "lte"),
            ("worst_s11_db", b_full["worst_s11_db"], b_full["s11_freq_ghz"], -20.0, "dB", "lte"),
            ("worst_s41_db", b_full["worst_s41_db"], b_full["s41_freq_ghz"], -20.0, "dB", "lte"),
        ],
        (3.0, 4.0),
    )
    out["extra"] = {"band_3p1_3p9": b_mid, "band_3p2_3p8": b_core}
    return out


def _solve_c(case_id: str, params: dict[str, float], is_base: bool = False) -> dict[str, Any]:
    lfn = c0_std_blc_layout if is_base else c4_decoupled_blc_layout
    vmeta = C0_VAR_META if is_base else C4_VAR_META
    topo = "std_single_section_blc" if is_base else "single_ring_xfmr_decoupled_stubs_blc"
    dry_check_layout(lfn(params), expect_connected=True, case_id=case_id)
    res = _run_candidates_v4(
        case_id, "decoupled_blc", topo, f"TC_{case_id}",
        lfn, vmeta, (3.5, 2.5, 4.5, 201), [params], evaluate_task_c_blc, 4,
        substrate=SUB, grid_mm=0.1, max_delta_s=0.015, max_passes=22, adaptive_freqs_ghz=[3.1, 3.5, 3.9],
        archive_root=ARCHIVE_C, work_root=WORK_C, force_resolve=(not is_base),
    )
    arch = Path(res["archive"]).resolve()
    ts_path = arch / "native.s4p"
    aedt_path = arch / f"{arch.name}.aedt"
    conv = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))["convergence"]
    m_rows = {r["metric"]: round(float(r["worst_value"]), 3) for r in res["metrics"]}
    print(f"[HFSS {arch.name}] pvs={res['pvs']:.4f} conv=({conv['passes']}p, dS={conv['delta_s']}) 3.0-4.0={m_rows}", flush=True)
    return {
        **res,
        "aedt_path": str(aedt_path),
        "aedt_sha256": sha256_file(aedt_path),
        "touchstone_path": str(ts_path),
        "touchstone_sha256": sha256_file(ts_path),
        "convergence": conv,
        "summary_3p0_4p0": m_rows,
    }


def _hfss_3d_audit_direct(arch_dir: Path) -> dict[str, Any]:
    from ansys.aedt.core import Desktop, Hfss
    aedt_src = arch_dir / f"{arch_dir.name}.aedt"
    tmp_dir = WORK_C / f"_3d_{arch_dir.name}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged = tmp_dir / aedt_src.name
    shutil.copy2(aedt_src, staged)
    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        app = Hfss(project=str(staged), version="2026.1", non_graphical=True, new_desktop=False, close_on_exit=False)
        try:
            m = app.modeler
            solids = sorted(str(n) for n in m.solid_names)
            cu = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "copper"]
            cu_si_ok = bool(cu) and all(not bool(m[n].solve_inside) for n in cu)
            pec = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "pec"]
            dv = json.loads((arch_dir / "design_variables.json").read_text(encoding="utf-8-sig"))
            live_v = set(app.variable_manager.independent_variable_names) | set(app.variable_manager.dependent_variable_names)
            missing_v = [v["name"] for v in dv["variables"] if v["name"] not in live_v]
            out_dir = arch_dir / "audit_3d"
            out_dir.mkdir(parents=True, exist_ok=True)
            views = []
            for vtag, vname in (("iso", "isometric"), ("top", "xy")):
                tmp_png = tmp_dir / f"{vtag}.png"
                dst_png = out_dir / f"{vtag}.png"
                app.plot(show=False, output_file=str(tmp_png), plot_air_objects=False, view=vname, show_grid=True, clean_files=True)
                if tmp_png.is_file() and tmp_png.stat().st_size > 512:
                    shutil.copy2(tmp_png, dst_png)
                    views.append({"view": vtag, "path": str(dst_png)})
            passed = bool(str(m.model_units) == "mm" and cu_si_ok and not pec and not missing_v and len(views) >= 1)
            payload = {
                "status": "PASS" if passed else "FAIL",
                "checks_passed": passed,
                "aedt_path": str(aedt_src),
                "aedt_sha256": sha256_file(aedt_src),
                "copper_solids_count": len(cu),
                "copper_solve_inside_false": cu_si_ok,
                "pec_solids": pec,
                "missing_vars": missing_v,
                "views": views,
            }
            (out_dir / "audit_3d.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return payload
        finally:
            try:
                app.close_project(save=False)
            except Exception:
                pass
    finally:
        try:
            desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ARCHIVE_C.mkdir(parents=True, exist_ok=True)
    WORK_C.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 1. Baseline standard single-section 90-deg BLC
    p0 = {"w50_mm": 1.7, "w_ser_mm": 3.0, "w_sh_mm": 1.7, "l_ser_mm": 11.6, "l_sh_mm": 12.8}
    r0 = _solve_c("c0_std_blc", p0, is_base=True)
    results.append(r0)

    # 2. Candidate C4 from R4-R6 winner (single ring + external port xfmr + center arm stubs)
    p1 = {
        "w50_mm": 1.7, "w_ser_mm": 3.6, "w_sh_mm": 2.0, "l_ser_mm": 10.4, "l_sh_mm": 11.6,
        "w_xf_mm": 2.1, "l_xf_mm": 12.2, "w_st_ser_mm": 1.2, "l_st_ser_mm": 2.6, "w_st_sh_mm": 1.2, "l_st_sh_mm": 2.5,
    }
    r1 = _solve_c("c1_decoupled_v1", p1, is_base=False)
    results.append(r1)

    # 3. Empirical HFSS Jacobian J_HFSS via two controlled single-variable perturbations
    # Perturb 1: w_sh_mm +0.4 mm (dominant amplitude coupling lever from R4-R6)
    p2 = dict(p1); p2["w_sh_mm"] = round(p1["w_sh_mm"] + 0.4, 4)
    r2 = _solve_c("c2_sv_wsh", p2, is_base=False)
    results.append(r2)

    # Perturb 2: l_st_ser_mm +0.6 mm (series arm stub length: phase/slope lever)
    p3 = dict(p1); p3["l_st_ser_mm"] = round(p1["l_st_ser_mm"] + 0.6, 4)
    r3 = _solve_c("c3_sv_lstser", p3, is_base=False)
    results.append(r3)

    # Compute Empirical HFSS Jacobian J_HFSS = [d(amp)/dx; d(phase)/dx; d(|S11|)/dx]
    m1, m2, m3 = r1["summary_3p0_4p0"], r2["summary_3p0_4p0"], r3["summary_3p0_4p0"]
    col_wsh = np.array([
        (m2["max_amp_imbalance_db"] - m1["max_amp_imbalance_db"]) / 0.4,
        (m2["max_phase_err_deg"] - m1["max_phase_err_deg"]) / 0.4,
        (m2["worst_s11_db"] - m1["worst_s11_db"]) / 0.4,
    ], dtype=float)
    col_lst = np.array([
        (m3["max_amp_imbalance_db"] - m1["max_amp_imbalance_db"]) / 0.6,
        (m3["max_phase_err_deg"] - m1["max_phase_err_deg"]) / 0.6,
        (m3["worst_s11_db"] - m1["worst_s11_db"]) / 0.6,
    ], dtype=float)
    J_hfss = np.column_stack([col_wsh, col_lst])
    # Decoupling angle between the two single-variable response vectors in (dAmp, dPhase) subspace
    v1_ap = col_wsh[:2] / max(float(np.linalg.norm(col_wsh[:2])), 1e-12)
    v2_ap = col_lst[:2] / max(float(np.linalg.norm(col_lst[:2])), 1e-12)
    cos_hfss = float(np.dot(v1_ap, v2_ap))
    angle_hfss = math.degrees(math.acos(min(1.0, max(-1.0, abs(cos_hfss)))))
    _, svals, _ = np.linalg.svd(J_hfss, full_matrices=False)
    jac_summary = {
        "source": "EMPIRICAL HFSS 2026.1 (.s4p single-variable finite differences)",
        "variables": ["w_sh_mm (+0.4)", "l_st_ser_mm (+0.6)"],
        "J_rows_amp_phase_s11": np.round(J_hfss, 4).tolist(),
        "singular_values": [round(float(sv), 4) for sv in svals],
        "amp_phase_vector_cosine": round(cos_hfss, 4),
        "amp_phase_decoupling_angle_deg": round(angle_hfss, 2),
    }
    print(f"[HFSS Empirical Jacobian] sv={jac_summary['singular_values']} decoupling_angle={angle_hfss:.2f} deg", flush=True)

    # 4. Directed 0.1 mm-grid revision using empirical HFSS step directions
    # Pick optimal combination step along (-sign ofamp/phase degradation) bounded cleanly
    p4 = dict(p1)
    # Apply sign from empirical slopes on w_sh and l_st_ser + widen w_xf slightly if S11 > -14
    if m2["max_amp_imbalance_db"] < m1["max_amp_imbalance_db"]:
        p4["w_sh_mm"] = round(p1["w_sh_mm"] + 0.3, 4)
    elif m2["max_amp_imbalance_db"] > m1["max_amp_imbalance_db"]:
        p4["w_sh_mm"] = round(max(1.2, p1["w_sh_mm"] - 0.3), 4)
    if m3["max_phase_err_deg"] < m1["max_phase_err_deg"]:
        p4["l_st_ser_mm"] = round(p1["l_st_ser_mm"] + 0.5, 4)
    elif m3["max_phase_err_deg"] > m1["max_phase_err_deg"]:
        p4["l_st_ser_mm"] = round(max(0.5, p1["l_st_ser_mm"] - 0.5), 4)
    r4 = _solve_c("c4_directed_v2", p4, is_base=False)
    results.append(r4)

    best_r = max(results, key=lambda r: float(r["pvs"]))
    audit_res = _hfss_3d_audit_direct(Path(best_r["archive"]))
    print(f"[Task C 3D Audit] {audit_res['status']} checks={audit_res['checks_passed']}", flush=True)

    summary_path = ARCHIVE_C / "task_c_hfss_summary.json"
    summary_path.write_text(
        json.dumps({"best_case": best_r["archive"], "empirical_hfss_jacobian": jac_summary, "audit_3d": audit_res, "runs": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
