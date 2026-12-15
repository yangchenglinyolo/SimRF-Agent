"""Run HFSS ΔS=0.005 calibration across Wilkinson + four 2.4 GHz passive families and build 6-family tolerance report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from tools.hfss import hfss_common as hf

from . import wilkinson
from .evidence_reliability import (
    ROOT,
    _parse_convergence,
    check_physical_validity,
    compare_sparam_reliability,
    parse_touchstone,
    sha256_file,
)
from .fault_injection import _wilkinson_baseline_summary
from .passive_families import ANSV_EXE, BUILD_SCRIPT_SRC, evaluate_passive_2port

WORK_ROOT = Path("C:/hfss_work/rel30")
ARCHIVE_ROOT = ROOT / "runs/rf_agent/reliability_20261130"


def _verify_tight_conv(path: Path, target_limit: float = 0.005) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")

    def _find(pattern: str, cast=str):
        m = re.search(pattern, raw, re.M)
        if not m:
            raise ValueError(f"Missing convergence field {pattern} in {path}")
        return cast(m.group(1))

    info = {
        "file": str(path),
        "converged": _find(r"^Converged\s*:\s*(\S+)").lower() == "yes",
        "passes": _find(r"^Completed\s*:\s*(\d+)", int),
        "delta_s": _find(r"^Current\s*:\s*([0-9.eE+-]+)", float),
        "target": _find(r"^Target\s*:\s*([0-9.eE+-]+)", float),
        "consecutive": _find(r"^Current Consecutive Passes\s*:\s*(\d+)", int),
        "required_consecutive": _find(r"^Target Consecutive Passes\s*:\s*(\d+)", int),
    }
    if not (
        info["converged"]
        and 0 <= info["delta_s"] <= info["target"] <= target_limit + 1e-9
        and info["passes"] >= info["consecutive"] >= info["required_consecutive"] >= 2
    ):
        raise RuntimeError(f"Tight convergence <= {target_limit} not satisfied: {info}")
    info["gate_passed"] = True
    return info


def solve_wilkinson_tight_ds005() -> Path:
    """Solve nominal 3.5 GHz Wilkinson at MaxDeltaS=0.005 on a short ASCII work path."""
    run_id = "wk_rel_tight_ds005"
    work = (WORK_ROOT / run_id).resolve()
    final = (ARCHIVE_ROOT / run_id).resolve()
    ev_file = final / "evidence.json"
    if ev_file.exists():
        ev = json.loads(ev_file.read_text(encoding="utf-8-sig"))
        if (
            ev.get("status") == "SOLVED"
            and (final / "divider.aedt").is_file()
            and (final / "divider_acceptance.s3p").is_file()
        ):
            return final

    ref_ir = json.loads(
        (ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_02/geometry_ir.json").read_text(encoding="utf-8-sig")
    )
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    hf.write_json(work / "geometry_ir.json", ref_ir)

    from ansys.aedt.core import __version__ as pyaedt_version

    app = hf.launch_hfss("Wilkinson")
    try:
        wilkinson._build(app, ref_ir)
        setup = next(s for s in app.setups if s.name == "Setup1")
        setup.props["MaxDeltaS"] = 0.005
        setup.props["MaximumPasses"] = 25
        setup.props["MinimumConvergedPasses"] = 2
        setup.update()

        project_path = work / "divider.aedt"
        app.save_project(str(project_path))
        if not app.analyze_setup("Setup1", blocking=True, use_auto_settings=False, cores=4, tasks=1):
            raise RuntimeError("Wilkinson tight Setup1 failed")
        if not app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4, tasks=1):
            raise RuntimeError("Wilkinson tight Sweep1 failed")
        if not app.analyze_setup("Acceptance", blocking=True, use_auto_settings=False, cores=4, tasks=4):
            raise RuntimeError("Wilkinson tight Acceptance sweep failed")

        hf._export_support_files(app, work)
        hf.export_solved_touchstone(app, work / "divider.s3p", "Sweep1")
        hf.export_solved_touchstone(app, work / "divider_acceptance.s3p", "Acceptance")
        app.save_project(str(project_path))
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)

    conv = _verify_tight_conv(work / "convergence.prop", 0.005)
    ts_wide = parse_touchstone(work / "divider.s3p", n_ports=3)
    ts_acc = parse_touchstone(work / "divider_acceptance.s3p", n_ports=3)
    phys_wide = check_physical_validity(ts_wide, reciprocal=True)
    phys_acc = check_physical_validity(ts_acc, reciprocal=True)
    if not (phys_wide["valid"] and phys_acc["valid"]):
        raise RuntimeError(f"Wilkinson tight physical validity failed: {phys_wide} / {phys_acc}")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    hf.publish_artifacts(
        work,
        final,
        "divider",
        "divider.s3p",
        ["divider_acceptance.s3p", "geometry_ir.json"],
    )
    ev = {
        "status": "SOLVED",
        "run_id": run_id,
        "family_id": "wilkinson",
        "geometry_ir": ref_ir,
        "model_path": str(final / "divider.aedt"),
        "model_sha256": sha256_file(final / "divider.aedt"),
        "touchstone_path": str(final / "divider_acceptance.s3p"),
        "touchstone_sha256": sha256_file(final / "divider_acceptance.s3p"),
        "wide_touchstone_path": str(final / "divider.s3p"),
        "wide_touchstone_sha256": sha256_file(final / "divider.s3p"),
        "convergence": conv,
        "physical_validity": phys_acc,
        "solver": "HFSS 2026.1 DrivenModal",
        "pyaedt_version": pyaedt_version,
        "python_version": sys.version,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(ev_file, ev)
    return final


PASSIVE_TIGHT_SPECS: list[tuple[str, str, str]] = [
    ("sm_rel_tight_ds005", "stub_matching", "open_match"),
    ("ts_rel_tight_ds005", "two_section_transformer", "two_section"),
    ("lpf_rel_tight_ds005", "stepped_impedance_lpf", "stepped_lpf"),
    ("cbpf_rel_tight_ds005", "parallel_coupled_bpf", "coupled_bpf_tuned"),
]


def solve_passive_2port_tight_ds005(run_id: str, family_id: str, nominal_name: str) -> Path:
    """Solve one nominal 2.4 GHz passive case at MaxDeltaS=0.005."""
    work = (WORK_ROOT / run_id).resolve()
    final = (ARCHIVE_ROOT / run_id).resolve()
    ev_file = final / "evidence.json"
    if ev_file.exists():
        ev = json.loads(ev_file.read_text(encoding="utf-8-sig"))
        if ev.get("status") == "SOLVED" and (final / f"{run_id}.aedt").is_file() and (final / "native.s2p").is_file():
            return final

    nom_dir = ROOT / "runs/rf_agent/passive-designs-20261126" / nominal_name
    layout = json.loads((nom_dir / "layout.json").read_text(encoding="utf-8-sig"))
    layout["id"] = run_id

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    script_ds005 = WORK_ROOT / "build_and_solve_ds005.py"
    src_text = BUILD_SCRIPT_SRC.read_text(encoding="ascii")
    if "'MaxDeltaS:=', 0.02," not in src_text:
        raise ValueError("Expected 'MaxDeltaS:=', 0.02, in build_and_solve.py")
    script_ds005.write_text(src_text.replace("'MaxDeltaS:=', 0.02,", "'MaxDeltaS:=', 0.005,", 1), encoding="ascii")

    (work / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["RF_PASSIVE_CASE"] = str(work)
    proc = subprocess.run(
        [str(ANSV_EXE), "-ng", "-RunScriptAndExit", str(script_ds005)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    session_path = work / "session.json"
    if not session_path.is_file():
        raise RuntimeError(f"Missing session.json for {run_id}: rc={proc.returncode}, err={proc.stderr}")
    session = json.loads(session_path.read_text(encoding="utf-8-sig"))
    if session.get("errors"):
        raise RuntimeError(f"HFSS errors in {run_id}: {session['errors']}")

    conv = _verify_tight_conv(work / "solve.conv", 0.005)
    ts = parse_touchstone(work / "native.s2p", n_ports=2)
    phys = check_physical_validity(ts, reciprocal=True)
    if not phys["valid"]:
        raise RuntimeError(f"Physical validity failed for {run_id}: {phys}")
    metrics = evaluate_passive_2port(family_id, ts)
    (work / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    final.mkdir(parents=True, exist_ok=True)
    for name in [
        f"{run_id}.aedt",
        "presolve.aedt",
        "native.s2p",
        "solve.conv",
        "solve.prof",
        "session.json",
        "validation.log",
        "layout.json",
        "metrics.json",
    ]:
        src = work / name
        if src.is_file():
            shutil.copy2(hf.long_path(src), hf.long_path(final / name))
    res_dir = work / f"{run_id}.aedtresults"
    if res_dir.is_dir():
        shutil.copytree(
            hf.long_path(res_dir),
            hf.long_path(final / res_dir.name),
            ignore=shutil.ignore_patterns("*.semaphore", "*.lock", "*.lck"),
        )
    ev = {
        "status": "SOLVED",
        "run_id": run_id,
        "family_id": family_id,
        "nominal_source": nominal_name,
        "model_path": str(final / f"{run_id}.aedt"),
        "model_sha256": sha256_file(final / f"{run_id}.aedt"),
        "touchstone_path": str(final / "native.s2p"),
        "touchstone_sha256": sha256_file(final / "native.s2p"),
        "convergence": conv,
        "physical_validity": phys,
        "metrics": metrics,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(ev_file, ev)
    return final


def _recommended_tol(delta: float, unit: str) -> float:
    floor = 0.015 if unit == "GHz" else (0.1 if unit == "deg" else 0.05)
    return max(round(1.5 * delta, 4), floor)


def build_six_family_tolerance_report() -> dict[str, Any]:
    """Assemble empirical ΔS=0.02 vs ΔS=0.005 tolerances across all 6 L1 device families."""
    bl_report = json.loads((ARCHIVE_ROOT / "branchline_tolerance_report.json").read_text(encoding="utf-8-sig"))
    families: dict[str, Any] = {}

    # 1. Branchline (already calibrated)
    bl_tols = {}
    for mname, row in bl_report["metric_tolerances"].items():
        bl_tols[mname] = {
            "unit": row["unit"],
            "baseline_ds02": row["ref_ds02_interp161"],
            "tight_ds005": row["tight_ds005_interp161"],
            "abs_delta_mesh": row["abs_delta_mesh_ds005"],
            "recommended_empirical_tolerance": row["recommended_empirical_tolerance"],
        }
    families["branchline"] = {
        "baseline_model": bl_report["runs"]["baseline_ds02_interp161"]["model_path"],
        "baseline_model_sha256": bl_report["runs"]["baseline_ds02_interp161"]["model_sha256"],
        "baseline_touchstone": bl_report["runs"]["baseline_ds02_interp161"]["touchstone_path"],
        "baseline_touchstone_sha256": bl_report["runs"]["baseline_ds02_interp161"]["touchstone_sha256"],
        "tight_model": bl_report["runs"]["tight_ds005_interp161"]["model_path"],
        "tight_model_sha256": bl_report["runs"]["tight_ds005_interp161"]["model_sha256"],
        "tight_touchstone": bl_report["runs"]["tight_ds005_interp161"]["touchstone_path"],
        "tight_touchstone_sha256": bl_report["runs"]["tight_ds005_interp161"]["touchstone_sha256"],
        "baseline_convergence": bl_report["runs"]["baseline_ds02_interp161"]["convergence"],
        "tight_convergence": bl_report["runs"]["tight_ds005_interp161"]["convergence"],
        "max_complex_diff": bl_report["mesh_sensitivity_ds02_vs_ds005"]["max_complex_diff"],
        "max_linear_mag_diff": bl_report["mesh_sensitivity_ds02_vs_ds005"]["max_linear_mag_diff"],
        "metric_tolerances": bl_tols,
        "extra_tolerances": {"feature_center_ghz": 0.03, "abs_fc_offset_ghz": 0.03, "overall_violation_sum": 0.05},
    }

    # 2. Wilkinson
    wk_base_dir = ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_02"
    wk_tight_dir = ARCHIVE_ROOT / "wk_rel_tight_ds005"
    wk_base_ev = json.loads((wk_base_dir / "evidence.json").read_text(encoding="utf-8-sig"))
    wk_tight_ev = json.loads((wk_tight_dir / "evidence.json").read_text(encoding="utf-8-sig"))
    wk_base_conv = _parse_convergence(wk_base_dir / "convergence.prop")
    wk_base_entry = {
        "model_path": str(wk_base_dir / "divider.aedt"),
        "touchstone_path": str(wk_base_dir / "divider_acceptance.s3p"),
        "convergence": wk_base_conv,
    }
    wk_tight_entry = {
        "model_path": str(wk_tight_dir / "divider.aedt"),
        "touchstone_path": str(wk_tight_dir / "divider_acceptance.s3p"),
        "convergence": wk_tight_ev["convergence"],
    }
    wk_m_base, _, _ = _wilkinson_baseline_summary(wk_base_entry)
    wk_m_tight, _, _ = _wilkinson_baseline_summary(wk_tight_entry)
    wk_cmp = compare_sparam_reliability(
        parse_touchstone(Path(wk_base_entry["touchstone_path"]), 3),
        parse_touchstone(Path(wk_tight_entry["touchstone_path"]), 3),
        band_ghz=(3.325, 3.675),
    )
    wk_tols = {}
    for b_row, t_row in zip(wk_m_base["metrics"], wk_m_tight["metrics"]):
        delta = abs(t_row["worst_value"] - b_row["worst_value"])
        wk_tols[b_row["metric"]] = {
            "unit": b_row["unit"],
            "baseline_ds02": b_row["worst_value"],
            "tight_ds005": t_row["worst_value"],
            "abs_delta_mesh": delta,
            "recommended_empirical_tolerance": _recommended_tol(delta, b_row["unit"]),
        }
    families["wilkinson"] = {
        "baseline_model": wk_base_entry["model_path"],
        "baseline_model_sha256": sha256_file(Path(wk_base_entry["model_path"])),
        "baseline_touchstone": wk_base_entry["touchstone_path"],
        "baseline_touchstone_sha256": sha256_file(Path(wk_base_entry["touchstone_path"])),
        "tight_model": wk_tight_entry["model_path"],
        "tight_model_sha256": wk_tight_ev["model_sha256"],
        "tight_touchstone": wk_tight_entry["touchstone_path"],
        "tight_touchstone_sha256": wk_tight_ev["touchstone_sha256"],
        "baseline_convergence": wk_base_conv,
        "tight_convergence": wk_tight_ev["convergence"],
        "max_complex_diff": wk_cmp["max_complex_diff"],
        "max_linear_mag_diff": wk_cmp["max_linear_mag_diff"],
        "metric_tolerances": wk_tols,
        "extra_tolerances": {"overall_violation_sum": 0.05},
    }

    # 3-6. Four 2.4 GHz passive families
    for run_id, family_id, nom_name in PASSIVE_TIGHT_SPECS:
        nom_dir = ROOT / "runs/rf_agent/passive-designs-20261126" / nom_name
        tight_dir = ARCHIVE_ROOT / run_id
        tight_ev = json.loads((tight_dir / "evidence.json").read_text(encoding="utf-8-sig"))
        nom_conv = _parse_convergence(nom_dir / "solve.conv")
        ts_nom = parse_touchstone(nom_dir / "native.s2p", 2)
        ts_tight = parse_touchstone(tight_dir / "native.s2p", 2)
        m_nom = evaluate_passive_2port(family_id, ts_nom)
        m_tight = evaluate_passive_2port(family_id, ts_tight)
        cmp = compare_sparam_reliability(ts_nom, ts_tight, band_ghz=(1.2, 4.8))
        tols = {}
        for b_row, t_row in zip(m_nom["metrics"], m_tight["metrics"]):
            delta = abs(t_row["worst_value"] - b_row["worst_value"])
            tols[b_row["metric"]] = {
                "unit": b_row["unit"],
                "baseline_ds02": b_row["worst_value"],
                "tight_ds005": t_row["worst_value"],
                "abs_delta_mesh": delta,
                "recommended_empirical_tolerance": _recommended_tol(delta, b_row["unit"]),
            }
        families[family_id] = {
            "baseline_model": str(nom_dir / f"{nom_name}.aedt"),
            "baseline_model_sha256": sha256_file(nom_dir / f"{nom_name}.aedt"),
            "baseline_touchstone": str(nom_dir / "native.s2p"),
            "baseline_touchstone_sha256": ts_nom["sha256"],
            "tight_model": tight_ev["model_path"],
            "tight_model_sha256": tight_ev["model_sha256"],
            "tight_touchstone": tight_ev["touchstone_path"],
            "tight_touchstone_sha256": tight_ev["touchstone_sha256"],
            "baseline_convergence": nom_conv,
            "tight_convergence": tight_ev["convergence"],
            "max_complex_diff": cmp["max_complex_diff"],
            "max_linear_mag_diff": cmp["max_linear_mag_diff"],
            "metric_tolerances": tols,
            "extra_tolerances": {"overall_violation_sum": 0.05},
        }

    report = {
        "schema_version": "rfdesignbench.six_family_tolerance_report.v1",
        "protocol_ref": "benchmarks/protocol/evidence_reliability_v1.json",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "families": families,
    }
    (ARCHIVE_ROOT / "six_family_tolerance_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 六类无源射频器件 HFSS ΔS=0.02 vs ΔS=0.005 实测容差标定总表 (2026-11-30)",
        "",
        r"| 器件族 | ΔS=0.02 轮数/ΔS | ΔS=0.005 轮数/ΔS | max\|ΔS\| | max\|Δ\|S\|\| | 指标实测容差 (1.5×\|Δ\|, 带安全下限) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for fid, info in families.items():
        bc = info["baseline_convergence"]
        tc = info["tight_convergence"]
        tol_str = ", ".join(f"{k}={v['recommended_empirical_tolerance']} {v['unit']}" for k, v in info["metric_tolerances"].items())
        lines.append(
            f"| `{fid}` | {bc['passes']} / {bc['delta_s']} | {tc['passes']} / {tc['delta_s']} | "
            f"{info['max_complex_diff']:.5f} | {info['max_linear_mag_diff']:.5f} | {tol_str} |"
        )
    lines.extend(["", "## 完整 `.aedt` 与 Touchstone 证据溯源", ""])
    for fid, info in families.items():
        lines.append(
            f"- `{fid}`: baseline=(`{info['baseline_model']}`, `{info['baseline_touchstone']}`), "
            f"tight_ds005=(`{info['tight_model']}`, `{info['tight_touchstone']}`)"
        )
    (ARCHIVE_ROOT / "six_family_tolerance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-family HFSS ΔS=0.005 calibration.")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        solve_wilkinson_tight_ds005()
        for run_id, family_id, nom_name in PASSIVE_TIGHT_SPECS:
            solve_passive_2port_tight_ds005(run_id, family_id, nom_name)
    report = build_six_family_tolerance_report()
    print(json.dumps({"families_calibrated": list(report["families"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
