"""Run controlled HFSS adaptive-convergence and sweep-type calibration for the branch-line coupler."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline
from tools.hfss import hfss_common as hf

from . import builder, model_audit
from .evidence_reliability import (
    ROOT,
    check_physical_validity,
    compare_sparam_reliability,
    parse_touchstone,
    sha256_file,
)

WORK_ROOT = Path("C:/hfss_work/rel30")
ARCHIVE_ROOT = ROOT / "runs/rf_agent/reliability_20261130"
REF_RUN_DIR = ROOT / "runs/rf_agent/j_e03ff90e88c047d89f_r1"
REPLAY_RUN_IDS = [
    "j_06ed91e6eb4a4673b9_r1",
    "j_7b3477bf718e424e82_seed",
    "j_f4fa8b02443844e19d_seed",
]


def _check_tight_convergence(path: Path, expected_target: float) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")

    def field(name: str, cast):
        match = re.search(rf"^{name}\s*:\s*(\S+)", raw, re.M)
        if not match:
            raise ValueError(f"Missing convergence field: {name}")
        return cast(match.group(1))

    info = {
        "converged": field("Converged", str).lower() == "yes",
        "passes": field("Completed", int),
        "delta_s": field("Current", float),
        "target": field("Target", float),
        "consecutive": field("Current Consecutive Passes", int),
        "required_consecutive": field("Target Consecutive Passes", int),
    }
    if not (
        info["converged"]
        and 0 <= info["delta_s"] <= info["target"] <= expected_target + 1e-9
        and info["passes"] >= info["consecutive"] >= info["required_consecutive"] >= 2
    ):
        raise RuntimeError(f"HFSS convergence criteria not satisfied (expected <= {expected_target}): {info}")
    return info


def _run_branchline_variant(
    run_id: str,
    ir: dict,
    *,
    max_delta_s: float,
    max_passes: int,
    sweep_type: str,
    points: int,
    hpc_tasks: int,
) -> Path:
    work = (WORK_ROOT / run_id).resolve()
    final = (ARCHIVE_ROOT / run_id).resolve()
    existing = final / "evidence.json"
    if existing.exists():
        ev = json.loads(existing.read_text(encoding="utf-8-sig"))
        if (
            ev.get("status") == "SOLVED"
            and ev.get("geometry_ir") == ir
            and (final / "coupler.s4p").is_file()
            and (final / "coupler.aedt").is_file()
        ):
            return final

    if work.exists() or final.exists():
        raise FileExistsError(f"Partial or conflicting directory exists for {run_id}: {work} / {final}")
    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError(f"Work path must be short ASCII (<90 chars): {work}")

    work.mkdir(parents=True, exist_ok=False)
    hf.write_json(work / "geometry_ir.json", ir)

    from ansys.aedt.core import __version__ as pyaedt_version

    design_spec = json.loads((ROOT / "phase0/records/COUPLER_3P5_BRANCHLINE/DesignSpec.json").read_bytes())
    app = hf.launch_hfss("Branchline")
    try:
        preflight = builder._build_geometry(app, ir, work)
        # Reconfigure Setup1 and Sweep1 according to calibration variant.
        setup = next(s for s in app.setups if s.name == "Setup1")
        setup.props["MaxDeltaS"] = max_delta_s
        setup.props["MaximumPasses"] = max_passes
        setup.props["MinimumConvergedPasses"] = 2
        setup.update()

        if sweep_type != "Interpolating" or points != 161:
            app.delete_setup("Setup1")
            app.create_setup(
                name="Setup1",
                Frequency="3.5GHz",
                MaximumPasses=max_passes,
                MinimumConvergedPasses=2,
                MaxDeltaS=max_delta_s,
            )
            created = app.create_linear_count_sweep(
                setup="Setup1",
                unit="GHz",
                start_frequency=3.1,
                stop_frequency=3.9,
                num_of_freq_points=points,
                name="Sweep1",
                save_fields=False,
                sweep_type=sweep_type,
            )
            if not created:
                raise RuntimeError(f"Failed to create {sweep_type} sweep ({points} pts)")

        preflight["adaptive"] = {
            "frequency_ghz": 3.5,
            "max_delta_s": max_delta_s,
            "maximum_passes": max_passes,
            "minimum_converged_passes": 2,
        }
        preflight["sweep"] = {
            "points": points,
            "start_ghz": 3.1,
            "stop_ghz": 3.9,
            "type": sweep_type,
        }

        native = model_audit._extract(app, run_id)
        checks = model_audit.inspect_native(native, ir, design_spec)
        # Allow only the intentional solver/sweep override checks when calibrating variants.
        allowed_override_checks = {"adaptive and sweep", "adaptive maximum passes", "sweep type"}
        unexpected_failed = [
            c["name"] for c in checks if not c["passed"] and c["name"] not in allowed_override_checks
        ]
        if unexpected_failed:
            raise ValueError(f"Geometry/port live preflight failed: {unexpected_failed}")
        preflight["native_model"] = {"status": "PASS", "checks": checks}
        hf.write_json(work / "preflight.json", preflight)

        summary = hf.solve_and_export(
            app,
            work,
            "coupler.s4p",
            ir,
            "coupler",
            hpc_cores=4,
            hpc_tasks=hpc_tasks,
        )
        if not all(summary.get(k) for k in ("solved", "setup_solved_flag", "sweep_solved")):
            raise RuntimeError(f"Adaptive setup or sweep did not solve for {run_id}")
        convergence = _check_tight_convergence(work / "convergence.prop", max_delta_s)
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)

    if any(len(str(p)) >= 260 for p in work.rglob("*")):
        raise RuntimeError("Native result path exceeds 259 characters")

    s4p_path = work / "coupler.s4p"
    metrics = evaluate_branchline(s4p_path, (3.1, 3.9))
    if metrics["frequency_points"] != points:
        raise ValueError(f"Expected {points} points, got {metrics['frequency_points']}")
    metrics["source_path"] = str(final / "coupler.s4p")
    metrics["model_path"] = str(final / "coupler.aedt")
    hf.write_json(work / "metrics.json", metrics)

    hf.publish_artifacts(
        work,
        final,
        "coupler",
        "coupler.s4p",
        ["validation.log", "preflight.json", "geometry_ir.json", "metrics.json"],
    )
    ev = {
        "status": "SOLVED",
        "run_id": run_id,
        "geometry_ir": ir,
        "work_dir": str(work),
        "archive_dir": str(final),
        "model_path": str(final / "coupler.aedt"),
        "touchstone_path": str(final / "coupler.s4p"),
        "model_sha256": sha256_file(final / "coupler.aedt"),
        "touchstone_sha256": sha256_file(final / "coupler.s4p"),
        "geometry_ir_sha256": sha256_file(final / "geometry_ir.json"),
        "preflight": preflight,
        "convergence": convergence,
        "metrics_path": str(final / "metrics.json"),
        "solver": "HFSS 2026.1 DrivenModal",
        "pyaedt_version": pyaedt_version,
        "python_version": sys.version,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    hf.write_json(existing, ev)
    return final


def _metric_map(metrics_json: dict) -> dict[str, dict]:
    return {m["metric"]: m for m in metrics_json["metrics"]}


def _build_tolerance_report(tight_dir: Path, discrete_dir: Path) -> dict:
    ref_ts = parse_touchstone(REF_RUN_DIR / "coupler.s4p", n_ports=4)
    tight_ts = parse_touchstone(tight_dir / "coupler.s4p", n_ports=4)
    disc_ts = parse_touchstone(discrete_dir / "coupler.s4p", n_ports=4)

    ref_met = json.loads((REF_RUN_DIR / "metrics.json").read_text(encoding="utf-8-sig"))
    tight_met = json.loads((tight_dir / "metrics.json").read_text(encoding="utf-8-sig"))
    disc_met = json.loads((discrete_dir / "metrics.json").read_text(encoding="utf-8-sig"))

    # Also evaluate reference S4P restricted to the exact 41 discrete grid points for apples-to-apples metric delta.
    ref_m_map = _metric_map(ref_met)
    tight_m_map = _metric_map(tight_met)
    disc_m_map = _metric_map(disc_met)

    tight_cmp = compare_sparam_reliability(ref_ts, tight_ts, band_ghz=(3.1, 3.9), null_threshold_db=-20.0)
    disc_cmp = compare_sparam_reliability(ref_ts, disc_ts, band_ghz=(3.1, 3.9), null_threshold_db=-20.0)

    replay_max_complex = 0.0
    for rid in REPLAY_RUN_IDS:
        r_ts = parse_touchstone(ROOT / "runs/rf_agent" / rid / "coupler.s4p", n_ports=4)
        c = compare_sparam_reliability(ref_ts, r_ts, band_ghz=(3.1, 3.9))
        replay_max_complex = max(replay_max_complex, c["max_complex_diff"])

    metric_comparison = {}
    for metric_name, ref_row in ref_m_map.items():
        t_row = tight_m_map[metric_name]
        d_row = disc_m_map[metric_name]
        delta_mesh = abs(t_row["worst_value"] - ref_row["worst_value"])
        delta_sweep = abs(d_row["worst_value"] - ref_row["worst_value"])
        metric_comparison[metric_name] = {
            "unit": ref_row["unit"],
            "ref_ds02_interp161": ref_row["worst_value"],
            "tight_ds005_interp161": t_row["worst_value"],
            "discrete_ds02_41pt": d_row["worst_value"],
            "abs_delta_mesh_ds005": delta_mesh,
            "abs_delta_sweep_discrete41": delta_sweep,
            "recommended_empirical_tolerance": round(max(delta_mesh, delta_sweep) * 1.5, 4),
        }

    runs_provenance = {}
    for label, rdir in [
        ("baseline_ds02_interp161", REF_RUN_DIR),
        ("tight_ds005_interp161", tight_dir),
        ("discrete_ds02_41pt", discrete_dir),
    ]:
        ev = json.loads((rdir / "evidence.json").read_text(encoding="utf-8-sig"))
        runs_provenance[label] = {
            "model_path": str(rdir / "coupler.aedt"),
            "model_sha256": sha256_file(rdir / "coupler.aedt"),
            "touchstone_path": str(rdir / "coupler.s4p"),
            "touchstone_sha256": sha256_file(rdir / "coupler.s4p"),
            "convergence": ev["convergence"],
            "physical_validity": check_physical_validity(parse_touchstone(rdir / "coupler.s4p", 4)),
            "all_constraints_passed": json.loads((rdir / "metrics.json").read_text(encoding="utf-8-sig"))[
                "all_constraints_passed"
            ],
        }

    report = {
        "schema_version": "rfdesignbench.branchline_tolerance_report.v1",
        "protocol_ref": "benchmarks/protocol/evidence_reliability_v1.json",
        "identical_replay_max_complex_diff": replay_max_complex,
        "runs": runs_provenance,
        "mesh_sensitivity_ds02_vs_ds005": tight_cmp,
        "sweep_sensitivity_interp_vs_discrete": disc_cmp,
        "metric_tolerances": metric_comparison,
    }
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    (ARCHIVE_ROOT / "branchline_tolerance_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 分支线耦合器 HFSS 物理证据可靠性与容差标定报告 (2026-11-30)",
        "",
        f"- 基准几何 IR 来源: `{REF_RUN_DIR / 'geometry_ir.json'}`",
        f"- 4 次相同参数历史复算最大复数差 (`max|ΔS|`): `{replay_max_complex:.6e}`",
        "",
        "## 1. 参比工程收敛与物理有效性",
        "",
        "| 组别 | 收敛轮数 / ΔS | 无源性 max(σ) | 互易性 max|S-Sᵀ| | 全带验收 | `.aedt` / `.s4p` |",
        "|---|---:|---:|---:|---|---|",
    ]
    for label, info in runs_provenance.items():
        c = info["convergence"]
        v = info["physical_validity"]
        lines.append(
            f"| `{label}` | {c['passes']} / {c['delta_s']} (target {c['target']}) | "
            f"{v['max_singular_value']:.5f} | {v['max_reciprocity_err']:.2e} | "
            f"{info['all_constraints_passed']} | `{Path(info['model_path']).parent.name}/coupler.{{aedt,s4p}}` |"
        )

    lines.extend(
        [
            "",
            "## 2. 指标级数值波动与建议容差",
            "",
            "| 指标 | 单位 | 基线 (ΔS≤0.02, Interp 161) | 加密网格 (ΔS≤0.005) | 离散扫频 (41点) | |Δ|_网格 | |Δ|_扫频 | 建议经验容差 (1.5×max) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mname, row in metric_comparison.items():
        lines.append(
            f"| `{mname}` | {row['unit']} | {row['ref_ds02_interp161']:.4f} | "
            f"{row['tight_ds005_interp161']:.4f} | {row['discrete_ds02_41pt']:.4f} | "
            f"{row['abs_delta_mesh_ds005']:.4f} | {row['abs_delta_sweep_discrete41']:.4f} | "
            f"**{row['recommended_empirical_tolerance']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 3. 深零点与线性幅度对比 (<-20 dB)",
            "",
            f"- 网格加密 (`ΔS=0.005` vs `0.02`, 161 点): `max|ΔS|_complex = {tight_cmp['max_complex_diff']:.5f}`, `max|Δ|S||_lin = {tight_cmp['max_linear_mag_diff']:.5f}`",
            f"- 扫频方式 (`Discrete 41pt` vs `Interpolating`, 41 公共点): `max|ΔS|_complex = {disc_cmp['max_complex_diff']:.5f}`, `max|Δ|S||_lin = {disc_cmp['max_linear_mag_diff']:.5f}`",
            "",
            "| 对比组 | 通道 | `max|Δ|S||` (线性) | 非零点区 `max|ΔdB|` | 全带 `max|ΔdB|` | 基线零点 (GHz / dB) | 对照零点 (GHz / dB) | 频移 `Δf_null` (GHz) |",
            "|---|---|---:|---:|---:|---|---|---:|",
        ]
    )
    for cname, cmp in [("Mesh ΔS=0.005", tight_cmp), ("Discrete 41pt", disc_cmp)]:
        for ch in ("S11", "S14", "S23"):
            cd = cmp["channels"].get(ch) or cmp["channels"].get(f"S{ch[2]}{ch[1]}")
            if not cd:
                continue
            dn = cd.get("deep_null")
            if dn:
                out_db = f"{cd['max_db_diff_outside_null']:.3f}" if cd["max_db_diff_outside_null"] is not None else "N/A"
                lines.append(
                    f"| {cname} | `{ch}` | {cd['max_linear_mag_diff']:.5f} | {out_db} | {cd['max_db_diff_all']:.3f} | "
                    f"{dn['ref_null_ghz']:.3f} / {dn['ref_null_db']:.2f} | {dn['cand_null_ghz']:.3f} / {dn['cand_null_db']:.2f} | "
                    f"{dn['delta_f_null_ghz']:+.4f} |"
                )

    lines.extend(["", "## 4. 文件路径与 SHA-256 摘要", ""])
    for label, info in runs_provenance.items():
        lines.append(
            f"- `{label}`: `.aedt`=`{info['model_path']}` (`{info['model_sha256']}`), "
            f"`.s4p`=`{info['touchstone_path']}` (`{info['touchstone_sha256']}`)"
        )
    (ARCHIVE_ROOT / "branchline_tolerance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run branchline HFSS reliability calibration.")
    parser.add_argument("--report-only", action="store_true", help="Rebuild report from archived calibration runs.")
    args = parser.parse_args()
    ir = json.loads((REF_RUN_DIR / "geometry_ir.json").read_text(encoding="utf-8-sig"))
    if not args.report_only:
        tight_dir = _run_branchline_variant(
            "bl_rel_tight_ds005",
            ir,
            max_delta_s=0.005,
            max_passes=25,
            sweep_type="Interpolating",
            points=161,
            hpc_tasks=1,
        )
        discrete_dir = _run_branchline_variant(
            "bl_rel_discrete_ds02",
            ir,
            max_delta_s=0.02,
            max_passes=20,
            sweep_type="Discrete",
            points=41,
            hpc_tasks=4,
        )
    else:
        tight_dir = ARCHIVE_ROOT / "bl_rel_tight_ds005"
        discrete_dir = ARCHIVE_ROOT / "bl_rel_discrete_ds02"
    report = _build_tolerance_report(tight_dir, discrete_dir)
    print(json.dumps({"status": "OK", "metric_tolerances": report["metric_tolerances"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
