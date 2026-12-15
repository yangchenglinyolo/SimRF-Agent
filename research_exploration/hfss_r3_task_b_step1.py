"""Round 3 Step 1 for Task B (3.5 GHz ABSF) — Pre-solve Frozen Registration + 1 HFSS 2026.1 Solve + 3D Audit.

Strict compliance:
- AGENTS.md §1/§4/§6: HFSS 2026.1 + Touchstone (.s2p) is the sole electrical authority;
  all optimizable dimensions on 0.1 mm grid; circuit predictions tagged unverified.
- Strict budget cap: EXACTLY 1 new HFSS solve (`b9_r3_sv_wa1`), no second solve launched.
- No scipy dependency (runs under C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from rf_agent.devices_v4.common_v4 import _run_candidates_v4, dry_check_layout
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.evidence_reliability import parse_touchstone, sha256_file
from rf_agent.m3_coopt_and_routing import l4_realizability_gate
from research_exploration.hfss_r2_task_b import evaluate_task_b_r2_hfss
from research_exploration.hfss_task_b_absf import B_ABSF_VAR_META, b_absorptive_layout
from research_exploration.r4_r6_screen_all import microstrip_props

SUB = SUBSTRATE_PRESETS["RO4350B_0762"]
ARCHIVE_B3 = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r3"
WORK_B3 = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb3")
B4_ARCHIVE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_r2" / "b4_r2_sv_ls"

B4_PARAMS = {
    "w50_mm": 1.7,
    "ws_mm": 0.3,
    "ls_mm": 13.8,
    "wm_mm": 1.8,
    "l_mid_mm": 13.9,
    "l_off_mm": 14.4,
    "wa1_mm": 0.7,
    "la1_mm": 13.1,
    "wsh1_mm": 5.0,
    "lsh1_mm": 12.8,
    "wa2_mm": 0.3,
    "la2_mm": 15.4,
    "wsh2_mm": 5.0,
    "lsh2_mm": 12.8,
    "ra_ohm": 70.0,
}
B9_PARAMS = {**B4_PARAMS, "wa1_mm": 0.6}
KEY_FREQS_GHZ = (2.0, 2.4, 2.8, 3.3, 3.4, 3.5, 3.6, 3.7, 4.2, 4.6, 5.0)
FEED_LEN_M = 5.0e-3
C0_M_S = 2.99792458e8


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _db_mag(z: complex) -> float:
    return 20.0 * math.log10(max(abs(z), 1e-15))


def _band_passband_stats(
    f_ghz: np.ndarray,
    s: np.ndarray,
    indices: list[int],
) -> dict[str, Any]:
    s11_db = [_db_mag(s[i, 0, 0]) for i in indices]
    s22_db = [_db_mag(s[i, 1, 1]) for i in indices]
    il_db = [-_db_mag(s[i, 1, 0]) for i in indices]
    k_il = int(np.argmax(il_db))
    k_s11 = int(np.argmax(s11_db))
    k_s22 = int(np.argmax(s22_db))
    return {
        "max_il_db": round(float(il_db[k_il]), 3),
        "max_il_freq_ghz": round(float(f_ghz[indices[k_il]]), 3),
        "max_s11_db": round(float(s11_db[k_s11]), 3),
        "max_s11_freq_ghz": round(float(f_ghz[indices[k_s11]]), 3),
        "max_s22_db": round(float(s22_db[k_s22]), 3),
        "max_s22_freq_ghz": round(float(f_ghz[indices[k_s22]]), 3),
    }


def analyze_s2p_detailed(s2p_path: Path) -> dict[str, Any]:
    """Analyze bidirectional stopband, split passbands, ML/DL loss split, and de-embedded T-junction."""
    ts = parse_touchstone(s2p_path, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], dtype=float)
    s = np.asarray(ts["S"], dtype=np.complex128)
    z0 = float(ts.get("z0_ohm", 50.0))

    sb = [i for i, fv in enumerate(f) if 3.3 - 1e-7 <= float(fv) <= 3.7 + 1e-7]
    pb_low = [i for i, fv in enumerate(f) if 2.0 - 1e-7 <= float(fv) <= 2.8 + 1e-7]
    pb_high = [i for i, fv in enumerate(f) if 4.2 - 1e-7 <= float(fv) <= 5.0 + 1e-7]
    pb_all = pb_low + pb_high

    s11_db_all = [_db_mag(s[i, 0, 0]) for i in range(len(f))]
    s21_db_all = [_db_mag(s[i, 1, 0]) for i in range(len(f))]
    s22_db_all = [_db_mag(s[i, 1, 1]) for i in range(len(f))]
    a1_all = [100.0 * max(0.0, 1.0 - abs(s[i, 0, 0]) ** 2 - abs(s[i, 1, 0]) ** 2) for i in range(len(f))]
    a2_all = [100.0 * max(0.0, 1.0 - abs(s[i, 1, 1]) ** 2 - abs(s[i, 0, 1]) ** 2) for i in range(len(f))]

    i_s21 = max(sb, key=lambda i: s21_db_all[i])
    i_s11 = max(sb, key=lambda i: s11_db_all[i])
    i_s22 = max(sb, key=lambda i: s22_db_all[i])
    i_a1 = min(sb, key=lambda i: a1_all[i])
    i_a2 = min(sb, key=lambda i: a2_all[i])
    i_35 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 3.5))
    i_notch = min(range(len(f)), key=lambda i: s21_db_all[i])

    key_points: dict[str, Any] = {}
    for ft in KEY_FREQS_GHZ:
        i = int(np.argmin(np.abs(f - ft)))
        fi = float(f[i])
        s11, s12, s21, s22 = s[i, 0, 0], s[i, 0, 1], s[i, 1, 0], s[i, 1, 1]
        il_db = -_db_mag(s21)
        ml1_db = -10.0 * math.log10(max(1.0 - abs(s11) ** 2, 1e-12))
        ml2_db = -10.0 * math.log10(max(1.0 - abs(s22) ** 2, 1e-12))
        dl1_db = il_db - ml1_db
        dl2_db = il_db - ml2_db

        # De-embed 5.0 mm w50=1.7 mm feed line to the P1/P2 T-junction plane
        _, ee, _ = microstrip_props(1.7, fi)
        beta = 2.0 * math.pi * fi * 1e9 * math.sqrt(ee) / C0_M_S
        ph = np.exp(2j * beta * FEED_LEN_M)
        s11_j = s11 * ph
        s22_j = s22 * ph
        z1_j = z0 * (1.0 + s11_j) / (1.0 - s11_j)
        z2_j = z0 * (1.0 + s22_j) / (1.0 - s22_j)
        y1_j_norm = (1.0 - s11_j) / (1.0 + s11_j)
        y2_j_norm = (1.0 - s22_j) / (1.0 + s22_j)

        key_points[f"{ft:.1f}G"] = {
            "freq_ghz": round(fi, 4),
            "s11_db": round(_db_mag(s11), 3),
            "s22_db": round(_db_mag(s22), 3),
            "s21_db": round(_db_mag(s21), 3),
            "il_db": round(il_db, 3),
            "ml1_db": round(ml1_db, 3),
            "dl1_db": round(dl1_db, 3),
            "ml2_db": round(ml2_db, 3),
            "dl2_db": round(dl2_db, 3),
            "a1_pct": round(a1_all[i], 3),
            "a2_pct": round(a2_all[i], 3),
            "z1_j_ohm": [round(float(z1_j.real), 3), round(float(z1_j.imag), 3)],
            "z2_j_ohm": [round(float(z2_j.real), 3), round(float(z2_j.imag), 3)],
            "y1_j_norm": [round(float(y1_j_norm.real), 4), round(float(y1_j_norm.imag), 4)],
            "y2_j_norm": [round(float(y2_j_norm.real), 4), round(float(y2_j_norm.imag), 4)],
        }

    return {
        "touchstone_path": str(s2p_path),
        "touchstone_sha256": ts["sha256"],
        "stopband_3p3_3p7": {
            "max_s21_db": round(s21_db_all[i_s21], 3),
            "max_s21_freq_ghz": round(float(f[i_s21]), 3),
            "max_s11_db": round(s11_db_all[i_s11], 3),
            "max_s11_freq_ghz": round(float(f[i_s11]), 3),
            "max_s22_db": round(s22_db_all[i_s22], 3),
            "max_s22_freq_ghz": round(float(f[i_s22]), 3),
            "min_a1_pct": round(a1_all[i_a1], 3),
            "min_a1_freq_ghz": round(float(f[i_a1]), 3),
            "min_a2_pct": round(a2_all[i_a2], 3),
            "min_a2_freq_ghz": round(float(f[i_a2]), 3),
            "notch_freq_ghz": round(float(f[i_notch]), 3),
            "notch_min_s21_db": round(s21_db_all[i_notch], 3),
            "at_3p5_ghz": {
                "s11_db": round(s11_db_all[i_35], 3),
                "s22_db": round(s22_db_all[i_35], 3),
                "s21_db": round(s21_db_all[i_35], 3),
                "a1_pct": round(a1_all[i_35], 3),
                "a2_pct": round(a2_all[i_35], 3),
            },
        },
        "passband_lower_2p0_2p8": _band_passband_stats(f, s, pb_low),
        "passband_upper_4p2_5p0": _band_passband_stats(f, s, pb_high),
        "passband_combined": _band_passband_stats(f, s, pb_all),
        "key_points": key_points,
    }


def _hfss_3d_audit_r3(arch_dir: Path) -> dict[str, Any]:
    """Run 3D physical sanity & visual audit on archived .aedt with remove_lock=True."""
    from ansys.aedt.core import Desktop, Hfss

    aedt_src = arch_dir / f"{arch_dir.name}.aedt"
    tmp_dir = WORK_B3 / "_3d_b9"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged = tmp_dir / aedt_src.name
    shutil.copy2(aedt_src, staged)
    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        app = Hfss(
            project=str(staged),
            version="2026.1",
            non_graphical=True,
            new_desktop=False,
            close_on_exit=False,
            remove_lock=True,
        )
        try:
            m = app.modeler
            solids = sorted(str(n) for n in m.solid_names)
            cu = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "copper"]
            cu_si_ok = bool(cu) and all(not bool(m[n].solve_inside) for n in cu)
            pec = [n for n in solids if str(getattr(m[n], "material_name", "")).lower() == "pec"]
            dv = json.loads((arch_dir / "design_variables.json").read_text(encoding="utf-8-sig"))
            live_v = set(app.variable_manager.independent_variable_names) | set(
                app.variable_manager.dependent_variable_names
            )
            missing_v = [v["name"] for v in dv["variables"] if v["name"] not in live_v]
            out_dir = arch_dir / "audit_3d"
            out_dir.mkdir(parents=True, exist_ok=True)
            views = []
            for vtag, vname in (("iso", "isometric"), ("top", "xy")):
                tmp_png = tmp_dir / f"{vtag}.png"
                dst_png = out_dir / f"{vtag}.png"
                app.plot(
                    show=False,
                    output_file=str(tmp_png),
                    plot_air_objects=False,
                    view=vname,
                    show_grid=True,
                    clean_files=True,
                )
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


def freeze_pre_sim_card() -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """Freeze pre-solve registration card and lock its SHA-256 on disk strictly prior to HFSS."""
    ARCHIVE_B3.mkdir(parents=True, exist_ok=True)
    b4_aedt = B4_ARCHIVE / "b4_r2_sv_ls.aedt"
    b4_s2p = B4_ARCHIVE / "native.s2p"
    b4_diag = analyze_s2p_detailed(b4_s2p)

    # Pre-solve checks: 3-island copper connectivity + L4 0.1 mm grid / DFM gate
    layout_b9 = b_absorptive_layout(B9_PARAMS)
    dry_res = dry_check_layout(layout_b9, expect_connected=False, expected_islands=3, case_id="b9_r3_sv_wa1")
    l4_res = l4_realizability_gate(B9_PARAMS, var_meta=B_ABSF_VAR_META, grid_mm=0.1, f0_ghz=3.5)
    l4_ok = bool(l4_res.get("realizable", False) and l4_res.get("dfm_passed", False) and l4_res.get("grid_passed", False))
    if not l4_ok:
        raise RuntimeError(f"L4 realizability gate failed for b9_r3_sv_wa1: {l4_res}")

    card_path = ARCHIVE_B3 / "pre_sim_card_b9.json"
    sha_path = ARCHIVE_B3 / "pre_sim_card_b9.sha256"
    frozen_utc = _utc_now()
    card = {
        "schema_version": "r3_pre_sim_card_v1",
        "case_id": "b9_r3_sv_wa1",
        "frozen_utc": frozen_utc,
        "solve_budget_cap": 1,
        "baseline": {
            "case_id": "b4_r2_sv_ls",
            "aedt_path": str(b4_aedt.resolve()),
            "aedt_sha256": sha256_file(b4_aedt),
            "touchstone_path": str(b4_s2p.resolve()),
            "touchstone_sha256": sha256_file(b4_s2p),
            "power_balance_caveat": (
                "Frozen b4_r2_sv_ls HFSS power-balance extraction retains ~9.67% unallocated incident "
                "power residual; channel percentages should be interpreted with that residual bound."
            ),
            "diagnostics": b4_diag,
        },
        "single_variable_change": {
            "param": "wa1_mm",
            "old": 0.7,
            "new": 0.6,
            "delta_mm": -0.1,
            "grid_mm": 0.1,
            "all_params": B9_PARAMS,
        },
        "preflight_checks": {
            "dry_check_layout": {
                "passed": bool(dry_res.get("ok", dry_res.get("passed", True))),
                "islands": dry_res.get("islands"),
                "min_feature_mm": dry_res.get("min_feature_mm"),
            },
            "l4_realizability_gate": {
                "classification": l4_res.get("classification"),
                "realizable": bool(l4_res.get("realizable", False)),
                "dfm_passed": bool(l4_res.get("dfm_passed", False)),
                "grid_passed": bool(l4_res.get("grid_passed", False)),
                "grid_violations": l4_res.get("grid_violations", []),
                "dfm_violations": l4_res.get("dfm_violations", []),
            },
        },
        "physical_hypothesis": (
            "De-embedding the 5.0 mm 50-ohm feeds of b4_r2_sv_ls shows stopband T-junction over-coupling: "
            "at 3.5 GHz Y1_j/Y0 = 1.436 - 0.083j and Y2_j/Y0 = 1.449 - 0.085j (Z1_j = 34.7 + 2.0j ohm), "
            "matching the cascaded quarter-wave inverter prediction R_in ~ (Z_a1/Z_a2)^2 * R_a = (78.0/107.65)^2 * 70 = 36.7 ohm. "
            "Narrowing wa1_mm from 0.7 -> 0.6 mm raises Z_a1 from 78.00 -> 83.41 ohm, scaling stopband conductance by "
            "(78.00/83.41)^2 = 0.8745 (moving 3.5 GHz G_j/Y0 toward ~1.26 and 3.3 GHz toward ~0.97 without over-shooting 3.7 GHz). "
            "In passbands, inner edges (2.8 & 4.2 GHz) are dissipation-dominated (DL 1.00-1.26 dB vs ML 0.25-0.38 dB); "
            "narrowing wa1 is expected to slightly lower absorber-branch passband dissipation DL."
        ),
        "pre_sim_predictions": {
            "aligned_circuit_prediction": {
                "circuit_level_prediction_unverified_by_hfss": True,
                "stopband_max_s11_db": -15.61,
                "passband_max_il_db": 1.653,
                "baseline_aligned_circuit_s11_db": -15.11,
                "baseline_aligned_circuit_il_db": 1.660,
            },
            "empirical_hfss_b7_to_b8_extrapolation": {
                "source_models": ["b7_r2_best_rev1", "b8_r2_best_rev2"],
                "predicted_stopband_max_s11_db": -15.25,
                "predicted_stopband_max_s22_db": -14.86,
            },
        },
        "frozen_evaluation_criteria": {
            "stopband_ghz": [3.3, 3.7],
            "passband_lower_ghz": [2.0, 2.8],
            "passband_upper_ghz": [4.2, 5.0],
            "required_readouts": [
                "stopband worst S11 (dB), worst S22 (dB), worst S21 (dB)",
                "bidirectional minimum port power deficit A1_min (%), A2_min (%)",
                "lower & upper full passband max IL (dB) with ML vs DL decomposition",
                "de-embedded T-junction Y1_j/Y0 and Y2_j/Y0 across 3.3-3.7 GHz",
            ],
            "stop_rule": (
                "If stopband S11/S22 improves while passband IL still limits acceptance, use this solve's ML vs DL "
                "split to distinguish mismatch vs dissipation before deciding whether a second HFSS solve is justified."
            ),
        },
    }
    card_text = json.dumps(card, indent=2, ensure_ascii=False) + "\n"
    card_path.write_text(card_text, encoding="utf-8")
    card_sha = sha256_file(card_path)
    sha_path.write_text(f"{card_sha}  {card_path.name}\n", encoding="utf-8")
    return card_path, sha_path, card, b4_diag


def main() -> int:
    parser = argparse.ArgumentParser(description="Round 3 Step 1 Task B single-variable HFSS verification.")
    parser.add_argument("--freeze-only", action="store_true", help="Only freeze pre_sim_card_b9.json and exit.")
    args = parser.parse_args()

    ARCHIVE_B3.mkdir(parents=True, exist_ok=True)
    WORK_B3.mkdir(parents=True, exist_ok=True)

    card_path, sha_path, pre_card, b4_diag = freeze_pre_sim_card()
    card_sha = sha_path.read_text(encoding="utf-8").split()[0]
    print(f"[FREEZE] {card_path} locked at {pre_card['frozen_utc']} (sha256={card_sha[:16]}...)", flush=True)
    if args.freeze_only:
        return 0

    # Brief sleep guarantees strictly ordered UTC timestamps between pre-sim freeze and HFSS start
    time.sleep(0.05)
    hfss_start_utc = _utc_now()

    res = _run_candidates_v4(
        "b9_r3_sv_wa1",
        "absf_diplexer_2r",
        "b2_comp_diplexer",
        "TB3_b9_r3_sv_wa1",
        b_absorptive_layout,
        B_ABSF_VAR_META,
        (3.5, 2.0, 5.0, 301),
        [B9_PARAMS],
        evaluate_task_b_r2_hfss,
        2,
        substrate=SUB,
        grid_mm=0.1,
        max_delta_s=0.015,
        max_passes=22,
        adaptive_freqs_ghz=[2.4, 3.5, 4.6],
        archive_root=ARCHIVE_B3,
        work_root=WORK_B3,
        force_resolve=False,
    )
    hfss_end_utc = _utc_now()

    arch = Path(res["archive"]).resolve()
    aedt_path = arch / f"{arch.name}.aedt"
    ts_path = arch / "native.s2p"
    ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))
    conv = ev["convergence"]
    if not bool(conv.get("gate_passed", False)):
        raise RuntimeError(f"HFSS convergence gate did NOT pass for b9_r3_sv_wa1: {conv}")

    audit_3d = _hfss_3d_audit_r3(arch)
    if audit_3d.get("status") != "PASS":
        raise RuntimeError(f"HFSS 3D audit did NOT pass for b9_r3_sv_wa1: {audit_3d}")

    b9_diag = analyze_s2p_detailed(ts_path)
    summary = {
        "new_hfss_solves_count": 1,
        "solve_budget_cap": 1,
        "pre_sim_card": {
            "path": str(card_path.resolve()),
            "sha256_path": str(sha_path.resolve()),
            "sha256": card_sha,
            "frozen_utc": pre_card["frozen_utc"],
            "hfss_start_utc": hfss_start_utc,
            "hfss_end_utc": hfss_end_utc,
            "frozen_strictly_before_hfss": bool(pre_card["frozen_utc"] < hfss_start_utc),
        },
        "baseline_b4_r2_sv_ls": {
            "aedt_path": pre_card["baseline"]["aedt_path"],
            "aedt_sha256": pre_card["baseline"]["aedt_sha256"],
            "diagnostics": b4_diag,
        },
        "candidate_b9_r3_sv_wa1": {
            "case_id": "b9_r3_sv_wa1",
            "params": B9_PARAMS,
            "passed_all_constraints": bool(res["passed"]),
            "pvs": float(res["pvs"]),
            "metrics": res["metrics"],
            "extra": res["extra"],
            "aedt_path": str(aedt_path),
            "aedt_sha256": sha256_file(aedt_path),
            "touchstone_path": str(ts_path),
            "touchstone_sha256": sha256_file(ts_path),
            "convergence": conv,
            "audit_3d": audit_3d,
            "diagnostics": b9_diag,
        },
        "delta_b9_minus_b4": {
            "stopband_max_s11_db": round(
                b9_diag["stopband_3p3_3p7"]["max_s11_db"] - b4_diag["stopband_3p3_3p7"]["max_s11_db"], 3
            ),
            "stopband_max_s22_db": round(
                b9_diag["stopband_3p3_3p7"]["max_s22_db"] - b4_diag["stopband_3p3_3p7"]["max_s22_db"], 3
            ),
            "stopband_max_s21_db": round(
                b9_diag["stopband_3p3_3p7"]["max_s21_db"] - b4_diag["stopband_3p3_3p7"]["max_s21_db"], 3
            ),
            "stopband_min_a1_pct": round(
                b9_diag["stopband_3p3_3p7"]["min_a1_pct"] - b4_diag["stopband_3p3_3p7"]["min_a1_pct"], 3
            ),
            "stopband_min_a2_pct": round(
                b9_diag["stopband_3p3_3p7"]["min_a2_pct"] - b4_diag["stopband_3p3_3p7"]["min_a2_pct"], 3
            ),
            "passband_lower_max_il_db": round(
                b9_diag["passband_lower_2p0_2p8"]["max_il_db"] - b4_diag["passband_lower_2p0_2p8"]["max_il_db"], 3
            ),
            "passband_upper_max_il_db": round(
                b9_diag["passband_upper_4p2_5p0"]["max_il_db"] - b4_diag["passband_upper_4p2_5p0"]["max_il_db"], 3
            ),
        },
    }
    summary_path = ARCHIVE_B3 / "task_b_r3_step1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sb4, sb9 = b4_diag["stopband_3p3_3p7"], b9_diag["stopband_3p3_3p7"]
    print(
        f"[HFSS B-R3 b9_r3_sv_wa1] conv=({conv['passes']}p, dS={conv['delta_s']}) audit_3d={audit_3d['status']} "
        f"all_pass={res['passed']} pvs={res['pvs']:.5f}\n"
        f"  SB(3.3-3.7): S21 {sb4['max_s21_db']}->{sb9['max_s21_db']} dB | "
        f"S11 {sb4['max_s11_db']}->{sb9['max_s11_db']} dB | "
        f"S22 {sb4['max_s22_db']}->{sb9['max_s22_db']} dB | "
        f"A1 {sb4['min_a1_pct']}->{sb9['min_a1_pct']}% | A2 {sb4['min_a2_pct']}->{sb9['min_a2_pct']}%\n"
        f"  PB(2.0-2.8 max IL): {b4_diag['passband_lower_2p0_2p8']['max_il_db']} -> {b9_diag['passband_lower_2p0_2p8']['max_il_db']} dB\n"
        f"  PB(4.2-5.0 max IL): {b4_diag['passband_upper_4p2_5p0']['max_il_db']} -> {b9_diag['passband_upper_4p2_5p0']['max_il_db']} dB\n"
        f"  Summary: {summary_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
