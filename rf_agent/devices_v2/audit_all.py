"""Step 5: MaxDeltaS=0.005 calibration on redesigned core v2 baselines + unified 15-device audit report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline
from rf_agent.evidence_reliability import (
    ROOT,
    compare_sparam_reliability,
    parse_touchstone,
)
from rf_agent.passive_families import evaluate_passive_2port
from tools.hfss import hfss_common as hf

from .hfss_planar_v2 import ARCHIVE_V2, build_and_solve_planar
from .wave1_3p5 import evaluate_wilkinson_v2

ALL_15_IDS = [
    "open_match_v2",
    "short_match_v2",
    "two_section_v2",
    "stepped_lpf_v2",
    "coupled_bpf_v2",
    "branchline_single_v2",
    "branchline_two_section_v2",
    "wilkinson_0805_v2",
    "hairpin_bpf_v2",
    "wilkinson_unequal_2to1_0805",
    "marchand_balun_v2",
    "gysel_divider_0805_v2",
    "diplexer_2p4_3p5_v2",
    "ms_to_siw_v2",
    "patch_antenna_v2",
]

CORE_CALIBRATION_SPECS = [
    ("open_match_v2", 2, (1.2, 4.8)),
    ("two_section_v2", 2, (1.2, 4.8)),
    ("stepped_lpf_v2", 2, (1.2, 4.8)),
    ("coupled_bpf_v2", 2, (1.2, 4.8)),
    ("branchline_single_v2", 4, (3.325, 3.675)),
    ("branchline_two_section_v2", 4, (3.1, 3.9)),
    ("wilkinson_0805_v2", 3, (3.325, 3.675)),
]


def _evaluate_by_case(case_id: str, family_id: str, ts: dict[str, Any]) -> dict[str, Any]:
    ts_path = Path(ts["path"])
    if case_id == "branchline_single_v2":
        return evaluate_branchline(ts_path, (3.325, 3.675))
    if case_id == "branchline_two_section_v2":
        return evaluate_branchline(ts_path, (3.1, 3.9))
    if case_id == "wilkinson_0805_v2":
        return evaluate_wilkinson_v2(ts, band_ghz=(3.325, 3.675))
    return evaluate_passive_2port(family_id, ts)


def run_v2_tight_calibration() -> dict[str, Any]:
    """Run MaxDeltaS=0.005 calibration on the 7 core redesigned v2 baselines."""
    calib_rows: list[dict[str, Any]] = []
    for base_id, n_ports, band_ghz in CORE_CALIBRATION_SPECS:
        base_dir = ARCHIVE_V2 / base_id
        spec_payload = json.loads((base_dir / "spec.json").read_text(encoding="utf-8-sig"))
        base_ev = json.loads((base_dir / "evidence.json").read_text(encoding="utf-8-sig"))
        spec = dict(spec_payload["spec"])
        tight_id = f"{base_id}_ds005"
        spec["case_id"] = tight_id
        ir = dict(spec_payload["geometry_ir"])

        tight_dir = build_and_solve_planar(
            spec,
            ir,
            max_delta_s=0.005,
            max_passes=28,
            solve_farfield=False,
        )
        tight_ev = json.loads((tight_dir / "evidence.json").read_text(encoding="utf-8-sig"))
        ts_name = f"native.s{n_ports}p"
        ts_base = parse_touchstone(base_dir / ts_name, n_ports=n_ports)
        ts_tight = parse_touchstone(tight_dir / ts_name, n_ports=n_ports)
        comp = compare_sparam_reliability(ts_base, ts_tight, band_ghz=band_ghz)

        m_base = _evaluate_by_case(base_id, spec["family_id"], ts_base)
        m_tight = _evaluate_by_case(base_id, spec["family_id"], ts_tight)

        tol_metrics = {}
        for r_b, r_t in zip(m_base["metrics"], m_tight["metrics"]):
            diff = abs(r_t["worst_value"] - r_b["worst_value"])
            floor = 0.01 if r_b["unit"] == "GHz" else (0.1 if r_b["unit"] == "deg" else 0.05)
            tol_metrics[r_b["metric"]] = {
                "base": round(r_b["worst_value"], 4),
                "tight": round(r_t["worst_value"], 4),
                "abs_diff": round(diff, 4),
                "recommended_tol_1p5x": round(max(1.5 * diff, floor), 4),
                "unit": r_b["unit"],
            }

        calib_rows.append(
            {
                "case_id": base_id,
                "tight_case_id": tight_id,
                "family_id": spec["family_id"],
                "base_conv": base_ev["convergence"],
                "tight_conv": tight_ev["convergence"],
                "max_complex_diff": round(comp["max_complex_diff"], 6),
                "max_linear_mag_diff": round(comp["max_linear_mag_diff"], 6),
                "metric_tolerances": tol_metrics,
                "base_model": base_ev["model_path"],
                "base_touchstone": base_ev["touchstone_path"],
                "tight_model": tight_ev["model_path"],
                "tight_touchstone": tight_ev["touchstone_path"],
            }
        )

    out_json = ARCHIVE_V2 / "v2_tolerance_report.json"
    hf.write_json(out_json, {"calibrations": calib_rows})

    md = [
        "# v2 核心重构基准 HFSS ΔS=0.02 vs ΔS=0.005 实测容差报告 (2026-11-30)",
        "",
        "| 器件 ID | ΔS=0.02 (Passes/ΔS) | ΔS=0.005 (Passes/ΔS) | max\\|ΔS\\| | max\\|Δ\\|S\\|\\| | 关键指标实测容差 (1.5×\\|Δ\\|, 带安全下限) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in calib_rows:
        bc, tc = row["base_conv"], row["tight_conv"]
        tols = ", ".join(
            f"{k}={v['recommended_tol_1p5x']} {v['unit']}" for k, v in row["metric_tolerances"].items()
        )
        md.append(
            f"| `{row['case_id']}` | {bc['passes']} / {bc['delta_s']:.5f} | {tc['passes']} / {tc['delta_s']:.5f} | "
            f"{row['max_complex_diff']:.5f} | {row['max_linear_mag_diff']:.5f} | {tols} |"
        )
    out_md = ARCHIVE_V2 / "v2_tolerance_report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"calibrations": calib_rows, "report_md": str(out_md), "report_json": str(out_json)}


def build_full_15_audit_report() -> dict[str, Any]:
    """Assemble FULL_15_DEVICE_AUDIT_REPORT.md and catalog.json with Rule 5 superseding trail."""
    entries: list[dict[str, Any]] = []
    for cid in ALL_15_IDS:
        cdir = ARCHIVE_V2 / cid
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        met = json.loads((cdir / "metrics.json").read_text(encoding="utf-8-sig"))
        entries.append(
            {
                "case_id": cid,
                "family_id": ev["family_id"],
                "topology": ev["geometry_ir"]["topology"],
                "parameters": ev["geometry_ir"]["parameters"],
                "ports": len(ev["preflight"]["ports"]),
                "port_convention": ev["preflight"]["port_convention"],
                "resistors": ev["preflight"]["resistors"],
                "vias_count": len(ev["preflight"]["vias"]),
                "convergence": ev["convergence"],
                "physical_validity": ev["physical_validity"],
                "passed": bool(met["all_constraints_passed"]),
                "pvs": float(met["pvs"]),
                "metrics": met["metrics"],
                "far_field": ev.get("far_field"),
                "model_path": ev["model_path"],
                "model_sha256": ev["model_sha256"],
                "touchstone_path": ev["touchstone_path"],
                "touchstone_sha256": ev["touchstone_sha256"],
            }
        )

    superseding = [
        {
            "superseded_id": "wilkinson/wk_3p5_native_02",
            "reason": "6.3 mm gap (ysep=4.0 mm) produced unmanufacturable 1.0x6.9 mm Riso sheet (~0.12*lambda_g at 3.5 GHz).",
            "superseded_by": "devices_v2_20261130/wilkinson_0805_v2 (real 0805 SMD 1.0 mm gap, 1.2x2.0 mm sheet).",
        },
        {
            "superseded_id": "j_e03ff90e88c047d89f_r1 (and 3 matching replays)",
            "reason": "Optimizer hacked 50-ohm feeds to 0.8 mm (73.4 ohm) x 26.0 mm (~lambda_g/2) transformers to cheat 3.1-3.9 GHz bandwidth.",
            "superseded_by": "devices_v2_20261130/branchline_single_v2 (3.325-3.675 GHz, locked 1.6x5.0 mm 50-ohm feeds) & branchline_two_section_v2 (3.1-3.9 GHz, locked 1.6x5.0 mm feeds).",
        },
        {
            "superseded_id": "passive-designs-20261126/* & passive_faults_20261130/*",
            "reason": "Legacy 2.4 GHz script placed lumped ports internally behind 4 mm substrate overhang with Z-intline inside copper; two_section used 1.0 mm 100-ohm feed; coupled_bpf_tuned had 0.3 mm x-overlap; short_match used square via; hairpin_bpf failed at 4.8 GHz.",
            "superseded_by": "devices_v2_20261130/{open_match_v2,short_match_v2,two_section_v2,stepped_lpf_v2,coupled_bpf_v2,hairpin_bpf_v2} with unified flush board-edge ports, Ø 0.6 mm cylindrical vias, and zero overlap.",
        },
    ]

    catalog = {
        "total_devices": len(entries),
        "all_passed": all(e["passed"] for e in entries),
        "port_convention": "flush_board_edge_Z_-0.797_to_+0.035_intline_-0.762_to_0",
        "substrate": "RO4350B (er=3.66, tand=0.0037, h=0.762mm, Cu=0.035mm)",
        "grid_mm": 0.1,
        "devices": entries,
        "superseding_records": superseding,
    }
    hf.write_json(ARCHIVE_V2 / "catalog.json", catalog)

    lines = [
        "# 全量 15 类无源射频器件 HFSS 2026.1 重构与验收审计总报告 (2026-11-30)",
        "",
        "- **基板材料**: RO4350B ($\\varepsilon_r=3.66$, $\\tan\\delta=0.0037$, $h=0.762\\text{ mm}$, 实体铜 $t=0.035\\text{ mm}$, `SolveInside=False`)",
        "- **统一端口口径**: 所有器件 100% 统一为**板边齐平端口** (`Z ∈ [-0.797, +0.035] mm`) + **仅跨介质积分线** (`Z: -0.762 → 0.0 mm`) + `50 Ω` 归一化",
        "- **实际工艺规则**: 贴片电阻严格按 **0805** (`1.0 mm` 焊盘净距，`1.2×2.0 mm` 电阻片)；金属化过孔均为 **`Ø 0.6 mm` 实体铜圆柱** (`≥ 0.3 mm` 焊环)；全部尺寸在 **`0.1 mm` 栅格**",
        "",
        "## 1. 15 类器件全波仿真验收汇总表",
        "",
        "| # | 器件 ID | 器件族 | 端口 | Passes / ΔS | max(σ) | 验收 | PVS | 关键 HFSS 指标摘要 |",
        "|---:|---|---|---:|---:|---:|---|---:|---|",
    ]
    for idx, e in enumerate(entries, 1):
        c = e["convergence"]
        v = e["physical_validity"]
        m_str = "; ".join(f"{r['metric']}={r['worst_value']:.2f}{r['unit']}({'OK' if r['passed'] else 'FAIL'})" for r in e["metrics"][:4])
        if e["far_field"]:
            m_str += f"; Gain={e['far_field']['broadside_realized_gain_dbi']:.2f}dBi"
        lines.append(
            f"| {idx} | `{e['case_id']}` | `{e['family_id']}` | {e['ports']} | {c['passes']} / {c['delta_s']:.5f} | "
            f"{v['max_singular_value']:.5f} | {'PASS' if e['passed'] else 'FAIL'} | {e['pvs']:.4f} | {m_str} |"
        )

    lines.extend(["", "## 2. AGENTS.md 第 5 条结论变更留痕（作废历史工程）", ""])
    for s in superseding:
        lines.append(f"- **作废 `{s['superseded_id']}`**: {s['reason']} → **由 `{s['superseded_by']}` 替代**。")

    lines.extend(["", "## 3. 全量 `.aedt` 与 Touchstone 证据路径及 SHA-256", ""])
    for e in entries:
        lines.append(
            f"- `{e['case_id']}`: `.aedt`=`{e['model_path']}` (`{e['model_sha256']}`), "
            f"Touchstone=`{e['touchstone_path']}` (`{e['touchstone_sha256']}`)"
        )

    rep_path = ARCHIVE_V2 / "FULL_15_DEVICE_AUDIT_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"catalog": str(ARCHIVE_V2 / "catalog.json"), "report": str(rep_path), "all_passed": catalog["all_passed"]}
