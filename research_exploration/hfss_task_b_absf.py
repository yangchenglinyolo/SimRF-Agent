"""Task B: 3.5 GHz Absorptive Bandstop Filter (ABSF) — HFSS 2026.1 R7-R9 Closed Loop.

Implements:
1. Reflective baseline (b0_reflective_baseline: 2-pole open-stub BSF, 0 resistors)
2. 2-resistor complementary shorted-stub diplexer ABSF (b1..b4, RO4350B h=0.762 mm, grid_mm=0.1)
3. Anti-fake-absorption HFSS control (b_ctrl_open_resistor: identical geometry with ra_ohm=1e6 ohm)
4. Independent headless HFSS 2026.1 3D audit + physics symptom vector (dissipation_svd).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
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
from rf_agent.physics_reduction import compile_first_principle_symptom_vector

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]
ARCHIVE_B = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_absf"
WORK_B = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb")

B0_VAR_META = {
    "w50_mm": {"var": "y_B0_w_Feed50", "unit": "mm", "desc": "50 ohm main line width", "role": "locked", "controls": "Port reference Z0"},
    "ws_mm": {"var": "x_B0_w_Stub", "unit": "mm", "desc": "Quarter-wave open stub width", "role": "independent", "controls": "Stopband coupling / BW"},
    "ls_mm": {"var": "y_B0_l_Stub", "unit": "mm", "desc": "Quarter-wave open stub length", "role": "independent", "controls": "Stopband notch f0"},
    "wm_mm": {"var": "y_B0_w_Mid", "unit": "mm", "desc": "Inter-stub line width", "role": "independent", "controls": "Stopband ripple / match"},
    "l_mid_mm": {"var": "x_B0_l_Mid", "unit": "mm", "desc": "Inter-stub separation", "role": "independent", "controls": "2-pole stopband flatness"},
}


def b0_reflective_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    ws = p["ws_mm"]
    ls = p["ls_mm"]
    wm = p["wm_mm"]
    l_mid = p["l_mid_mm"]
    feed = 8.0
    x_s1 = feed
    x_s2 = round(x_s1 + l_mid, 6)
    x_tot = round(x_s2 + feed, 6)
    rects = [
        [0.0, round(-0.5 * w50, 6), round(feed + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-0.5 * wm, 6), round(l_mid + ws, 6), wm],
        [round(x_s2 - 0.5 * ws, 6), round(-0.5 * w50, 6), round(feed + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
        [round(x_s2 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
    ]
    return {
        "board_mm": [0.0, round(-ls - 3.0, 6), x_tot, 6.0],
        "rects": rects,
        "polygons": [],
        "vias": [],
        "resistors": [],
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_tot, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


B_ABSF_VAR_META = {
    "w50_mm": {"var": "y_BA_w_Feed50", "unit": "mm", "desc": "50 ohm main feed & offset line width", "role": "locked", "controls": "Port Z0"},
    "ws_mm": {"var": "x_BA_w_Stub", "unit": "mm", "desc": "Main open-stub width", "role": "independent", "controls": "Main stopband Q / BW"},
    "ls_mm": {"var": "y_BA_l_Stub", "unit": "mm", "desc": "Main open-stub length", "role": "independent", "controls": "Main notch center f0"},
    "wm_mm": {"var": "y_BA_w_Mid", "unit": "mm", "desc": "Main inter-stub width", "role": "independent", "controls": "Passband / stopband impedance"},
    "l_mid_mm": {"var": "x_BA_l_Mid", "unit": "mm", "desc": "Main inter-stub spacing", "role": "independent", "controls": "2-pole stopband spacing"},
    "l_off_mm": {"var": "x_BA_l_Off", "unit": "mm", "desc": "Node-to-stub offset line length", "role": "independent", "controls": "Transforms S=0 to open at absorptive port node"},
    "wa1_mm": {"var": "x_BA_w_Abs1", "unit": "mm", "desc": "Absorptive branch stage-1 series width", "role": "independent", "controls": "Absorber input coupling / stopband S11"},
    "la1_mm": {"var": "y_BA_l_Abs1", "unit": "mm", "desc": "Absorptive branch stage-1 length", "role": "independent", "controls": "Absorber phase rotation"},
    "wsh1_mm": {"var": "y_BA_w_Sh1", "unit": "mm", "desc": "Absorptive shorted-stub 1 width", "role": "independent", "controls": "Absorber bandpass BW"},
    "lsh1_mm": {"var": "x_BA_l_Sh1", "unit": "mm", "desc": "Absorptive shorted-stub 1 length", "role": "independent", "controls": "Absorber BPF resonance 1"},
    "wa2_mm": {"var": "x_BA_w_Abs2", "unit": "mm", "desc": "Absorptive branch stage-2 series width", "role": "independent", "controls": "Absorber impedance inverter"},
    "la2_mm": {"var": "y_BA_l_Abs2", "unit": "mm", "desc": "Absorptive branch stage-2 length", "role": "independent", "controls": "Absorber stage-2 spacing"},
    "wsh2_mm": {"var": "y_BA_w_Sh2", "unit": "mm", "desc": "Absorptive shorted-stub 2 width", "role": "independent", "controls": "Absorber BPF upper selectivity"},
    "lsh2_mm": {"var": "x_BA_l_Sh2", "unit": "mm", "desc": "Absorptive shorted-stub 2 length", "role": "independent", "controls": "Absorber BPF resonance 2"},
    "ra_ohm": {"var": "g_BA_R_Abs", "unit": "ohm", "desc": "0805 absorptive termination resistor", "role": "independent", "controls": "Stopband dissipation match"},
}


def b_absorptive_layout(p: dict[str, float]) -> dict[str, Any]:
    w50 = p["w50_mm"]
    ws = p["ws_mm"]
    ls = p["ls_mm"]
    wm = p["wm_mm"]
    l_mid = p["l_mid_mm"]
    l_off = p["l_off_mm"]
    wa1 = p["wa1_mm"]
    la1 = p["la1_mm"]
    wsh1 = p["wsh1_mm"]
    lsh1 = p["lsh1_mm"]
    wa2 = p["wa2_mm"]
    la2 = p["la2_mm"]
    wsh2 = p["wsh2_mm"]
    lsh2 = p["lsh2_mm"]

    feed = 5.0
    x_p1 = feed
    x_s1 = round(x_p1 + l_off, 6)
    x_s2 = round(x_s1 + l_mid, 6)
    x_p2 = round(x_s2 + l_off, 6)
    x_tot = round(x_p2 + feed, 6)

    y_a1 = round(la1, 6)
    y_a2 = round(la1 + la2, 6)
    y_gap_c = round(y_a2 + 0.5 * wsh2 + 2.5, 6)

    rects: list[list[float]] = [
        # Main 50-ohm line from P1 through l_off to S1, then wm mid section, then l_off through P2 out to x_tot
        [0.0, round(-0.5 * w50, 6), round(feed + l_off + 0.5 * ws, 6), w50],
        [round(x_s1 - 0.5 * ws, 6), round(-0.5 * wm, 6), round(l_mid + ws, 6), wm],
        [round(x_s2 - 0.5 * ws, 6), round(-0.5 * w50, 6), round(l_off + feed + 0.5 * ws, 6), w50],
        # Two main open stubs (-Y)
        [round(x_s1 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
        [round(x_s2 - 0.5 * ws, 6), round(-ls, 6), ws, ls],
    ]
    vias: list[dict[str, Any]] = []
    resistors: list[dict[str, Any]] = []

    for xp, tag, sgn in [(x_p1, "L", 1.0), (x_p2, "R", -1.0)]:
        # Stage 1 series line rising +Y from main node
        rects.append([round(xp - 0.5 * wa1, 6), 0.0, wa1, round(la1 + 0.5 * wsh1, 6)])
        # Shorted stub 1 pointing inward (+X on Left, -X on Right)
        sx1_x0 = xp if sgn > 0 else round(xp - lsh1, 6)
        rects.append([round(sx1_x0, 6), round(y_a1 - 0.5 * wsh1, 6), lsh1, wsh1])
        v1_x = round(xp + sgn * (lsh1 - 0.6), 6)
        vias.append({"name": f"Via_{tag}1_A", "x": v1_x, "y": round(y_a1 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}1_B", "x": v1_x, "y": round(y_a1 + 1.2, 6), "radius": 0.3})

        # Stage 2 series line rising +Y from y_a1 to y_a2 + connect up to resistor bottom pad
        rects.append([round(xp - 0.5 * wa2, 6), y_a1, wa2, round(y_gap_c - 0.5 - y_a1 + 0.2, 6)])
        # Shorted stub 2 pointing inward
        sx2_x0 = xp if sgn > 0 else round(xp - lsh2, 6)
        rects.append([round(sx2_x0, 6), round(y_a2 - 0.5 * wsh2, 6), lsh2, wsh2])
        v2_x = round(xp + sgn * (lsh2 - 0.6), 6)
        vias.append({"name": f"Via_{tag}2_A", "x": v2_x, "y": round(y_a2 - 1.2, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}2_B", "x": v2_x, "y": round(y_a2 + 1.2, 6), "radius": 0.3})

        # 0805 Resistor landing pads (exact 1.0 mm gap along Y around y_gap_c) + grounded island vias
        rects.append([round(xp - 1.3, 6), round(y_gap_c - 2.1, 6), 2.6, 1.6])
        rects.append([round(xp - 1.3, 6), round(y_gap_c + 0.5, 6), 2.6, 2.2])
        vias.append({"name": f"Via_{tag}G_A", "x": round(xp - 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})
        vias.append({"name": f"Via_{tag}G_B", "x": round(xp + 0.6, 6), "y": round(y_gap_c + 1.6, 6), "radius": 0.3})

        resistors.append(
            {
                "name": f"Ra_{tag}_0805",
                "package": "0805",
                "param_key": "ra_ohm",
                "x0": round(xp - 0.6, 6),
                "y0": round(y_gap_c - 0.6, 6),
                "x1": round(xp + 0.6, 6),
                "y1": round(y_gap_c + 0.6, 6),
                "axis": "Y",
            }
        )

    return {
        "board_mm": [0.0, round(-ls - 3.0, 6), x_tot, round(y_gap_c + 5.0, 6)],
        "rects": rects,
        "polygons": [],
        "vias": vias,
        "resistors": resistors,
        "ports": [
            {"name": "P1", "axis": "X", "x": 0.0, "y": 0.0, "width": w50, "role": "input"},
            {"name": "P2", "axis": "X", "x": x_tot, "y": 0.0, "width": w50, "role": "output"},
        ],
    }


def evaluate_task_b_absf(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s = ts["S"]
    s11_db = _db_arr(s[:, 0, 0])
    s21_db = _db_arr(s[:, 1, 0])
    abs_pct = [100.0 * max(0.0, 1.0 - abs(s[i, 0, 0]) ** 2 - abs(s[i, 1, 0]) ** 2) for i in range(len(f))]

    sb_idx = [i for i, fv in enumerate(f) if 3.3 - 1e-7 <= float(fv) <= 3.7 + 1e-7]
    pb_idx = [i for i, fv in enumerate(f) if (2.0 - 1e-7 <= float(fv) <= 2.8 + 1e-7) or (4.2 - 1e-7 <= float(fv) <= 5.0 + 1e-7)]
    pb_rel_idx = [i for i, fv in enumerate(f) if (2.0 - 1e-7 <= float(fv) <= 2.6 + 1e-7) or (4.4 - 1e-7 <= float(fv) <= 5.0 + 1e-7)]

    i_s21 = max(sb_idx, key=lambda i: s21_db[i])
    i_s11 = max(sb_idx, key=lambda i: s11_db[i])
    i_abs = min(sb_idx, key=lambda i: abs_pct[i])
    i_pb = min(pb_idx, key=lambda i: s21_db[i])
    i_pb_rel = min(pb_rel_idx, key=lambda i: s21_db[i])

    out = _score_rows(
        [
            ("stopband_max_s21_db", s21_db[i_s21], float(f[i_s21]), -20.0, "dB", "lte"),
            ("stopband_max_s11_db", s11_db[i_s11], float(f[i_s11]), -15.0, "dB", "lte"),
            ("stopband_min_absorption_pct", abs_pct[i_abs], float(f[i_abs]), 95.0, "%", "gte"),
            ("passband_max_il_db", -s21_db[i_pb], float(f[i_pb]), 0.5, "dB", "lte"),
        ],
        (3.3, 3.7),
    )
    # Extra diagnostic figures
    i_min_s21 = min(range(len(f)), key=lambda i: s21_db[i])
    i_24 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.4))
    i_46 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 4.6))
    i_35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    out["extra"] = {
        "notch_min_s21_freq_ghz": round(float(f[i_min_s21]), 4),
        "notch_min_s21_db": round(float(s21_db[i_min_s21]), 3),
        "s11_at_3p5_db": round(float(s11_db[i_35]), 3),
        "s21_at_3p5_db": round(float(s21_db[i_35]), 3),
        "abs_at_3p5_pct": round(float(abs_pct[i_35]), 2),
        "il_at_2p4_db": round(float(-s21_db[i_24]), 3),
        "il_at_4p6_db": round(float(-s21_db[i_46]), 3),
        "pb_2p0_2p6_4p4_5p0_max_il_db": round(float(-s21_db[i_pb_rel]), 3),
    }
    return out


def _solve_b0(case_id: str, params: dict[str, float]) -> dict[str, Any]:
    dry_check_layout(b0_reflective_layout(params), expect_connected=True, case_id=case_id)
    res = _run_candidates_v4(
        case_id, "absf_baseline", "reflective_2pole_open_stub_bsf", f"TB_{case_id}",
        b0_reflective_layout, B0_VAR_META, (3.5, 2.0, 5.0, 301), [params], evaluate_task_b_absf, 2,
        substrate=SUB, grid_mm=0.1, max_delta_s=0.015, max_passes=22, adaptive_freqs_ghz=[2.4, 3.5, 4.6],
        archive_root=ARCHIVE_B, work_root=WORK_B, force_resolve=False,
    )
    return _post_inspect(res)


def _solve_ba(case_id: str, params: dict[str, float]) -> dict[str, Any]:
    dry_check_layout(b_absorptive_layout(params), expect_connected=False, expected_islands=3, case_id=case_id)
    res = _run_candidates_v4(
        case_id, "absf_diplexer_2r", "shorted_stub_diplexer_absf_2r", f"TB_{case_id}",
        b_absorptive_layout, B_ABSF_VAR_META, (3.5, 2.0, 5.0, 301), [params], evaluate_task_b_absf, 2,
        substrate=SUB, grid_mm=0.1, max_delta_s=0.015, max_passes=22, adaptive_freqs_ghz=[2.4, 3.5, 4.6],
        archive_root=ARCHIVE_B, work_root=WORK_B, force_resolve=False,
    )
    return _post_inspect(res)


def _post_inspect(res: dict[str, Any]) -> dict[str, Any]:
    arch = Path(res["archive"]).resolve()
    ts_path = arch / "native.s2p"
    aedt_path = arch / f"{arch.name}.aedt"
    ts = parse_touchstone(ts_path)
    phys = compile_first_principle_symptom_vector(ts, target_band_ghz=(3.3, 3.7), f0_ghz=3.5)
    conv = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))["convergence"]
    metrics_doc = json.loads((arch / "metrics.json").read_text(encoding="utf-8-sig"))
    extra = metrics_doc.get("extra") or {}
    res_full = {
        **res,
        "extra": extra,
        "aedt_path": str(aedt_path),
        "aedt_sha256": sha256_file(aedt_path),
        "touchstone_path": str(ts_path),
        "touchstone_sha256": sha256_file(ts_path),
        "convergence": conv,
        "dissipation_svd": phys["dissipation_svd"],
        "impedance_3p5": phys["impedance_and_notch"],
    }
    print(
        f"[HFSS {arch.name}] pvs={res['pvs']:.4f} notch={extra.get('notch_min_s21_freq_ghz')}GHz "
        f"conv=({conv['passes']}p, dS={conv['delta_s']}) extra={extra} "
        f"lmax={phys['dissipation_svd']['lambda_max']:.4f}",
        flush=True,
    )
    return res_full


def _hfss_3d_audit_direct(arch_dir: Path) -> dict[str, Any]:
    from ansys.aedt.core import Desktop, Hfss
    import shutil
    aedt_src = arch_dir / f"{arch_dir.name}.aedt"
    tmp_dir = WORK_B / f"_3d_{arch_dir.name}"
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
    ARCHIVE_B.mkdir(parents=True, exist_ok=True)
    WORK_B.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 1. Baseline: reflective 2-pole BSF
    r0 = _solve_b0("b0_reflective_baseline", {"w50_mm": 1.7, "ws_mm": 0.4, "ls_mm": 13.1, "wm_mm": 1.7, "l_mid_mm": 13.0})
    results.append(r0)

    # 2. Candidate 1 from R4-R6 winner (with safe >=0.3 mm trace width for clean mesh/fabrication)
    p1 = {
        "w50_mm": 1.7, "ws_mm": 0.3, "ls_mm": 13.3, "wm_mm": 1.8, "l_mid_mm": 13.1,
        "l_off_mm": 13.6, "wa1_mm": 0.5, "la1_mm": 12.4, "wsh1_mm": 5.0, "lsh1_mm": 12.1,
        "wa2_mm": 0.3, "la2_mm": 14.5, "wsh2_mm": 5.0, "lsh2_mm": 12.1, "ra_ohm": 110.0,
    }
    r1 = _solve_ba("b1_absf_v1", p1)
    results.append(r1)

    # 3. Physics-directed Revision 2: scale stub lengths by f_notch / 3.5 to align HFSS EM center (tee-junction loading!)
    f_obs1 = float(r1["extra"]["notch_min_s21_freq_ghz"])
    scale1 = f_obs1 / 3.5
    p2 = dict(p1)
    if abs(scale1 - 1.0) >= 0.01:
        for k in ("ls_mm", "l_mid_mm", "l_off_mm", "la1_mm", "lsh1_mm", "la2_mm", "lsh2_mm"):
            p2[k] = round(round((p2[k] * scale1) / 0.1) * 0.1, 4)
    # Also snap resistor slightly toward improved stopband matching based on Z11 real part
    r_real1 = float(r1["impedance_3p5"]["impedance_worst"].get("r_ohm", 50.0)) if isinstance(r1["impedance_3p5"], dict) else 50.0
    if r_real1 < 40.0:
        p2["ra_ohm"] = 85.0
    r2 = _solve_ba("b2_absf_v2", p2)
    results.append(r2)

    # 4. Physics-directed Revision 3: fine-tune center & absorber match / passband transition from r2 residual
    f_obs2 = float(r2["extra"]["notch_min_s21_freq_ghz"])
    scale2 = f_obs2 / 3.5
    p3 = dict(p2)
    if abs(scale2 - 1.0) >= 0.008:
        for k in ("ls_mm", "lsh1_mm", "lsh2_mm", "la1_mm"):
            p3[k] = round(round((p3[k] * scale2) / 0.1) * 0.1, 4)
    # Tune wa1 (absorber input coupling) + ra_ohm based on s11_at_3p5 vs il_at_4p6
    if r2["extra"]["s11_at_3p5_db"] > -16.0:
        p3["wa1_mm"] = round(min(1.2, p3["wa1_mm"] + 0.2), 4)
        p3["ra_ohm"] = 70.0 if p3["ra_ohm"] > 75.0 else 55.0
    else:
        p3["ra_ohm"] = 75.0
    r3 = _solve_ba("b3_absf_v3", p3)
    results.append(r3)

    best_r = max([r1, r2, r3], key=lambda r: float(r["pvs"]))
    best_p = json.loads((Path(best_r["archive"]) / "design_variables.json").read_text(encoding="utf-8-sig"))["geometry_ir"]["parameters"]

    # 5. Anti-Fake-Absorption Control: open-circuit the 0805 resistors (ra_ohm = 1e6 ohm) on identical geometry!
    p_ctrl = dict(best_p)
    p_ctrl["ra_ohm"] = 1e6
    r_ctrl = _solve_ba("b_ctrl_open_resistor", p_ctrl)
    results.append(r_ctrl)

    # 6. Independent 3D audit on best ABSF
    audit_res = _hfss_3d_audit_direct(Path(best_r["archive"]))
    print(f"[Task B 3D Audit] {audit_res['status']} checks={audit_res['checks_passed']}", flush=True)

    summary_path = ARCHIVE_B / "task_b_hfss_summary.json"
    summary_path.write_text(
        json.dumps({"best_case": best_r["archive"], "audit_3d": audit_res, "runs": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
