"""Parameterized 2.4 GHz passive microstrip families, HFSS solver driver, and unified review pack."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

from tools.hfss import hfss_common as hf

from .evidence_reliability import (
    ROOT,
    _loaded_100ohm_gamma,
    _parse_convergence,
    check_physical_validity,
    parse_touchstone,
    sha256_file,
)

ANSV_EXE = Path(r"D:\Program Files\ANSYS Inc\v261\AnsysEM\ansysedt.exe")
BUILD_SCRIPT_SRC = ROOT / "runs/rf_agent/passive-designs-20261126/scripts/build_and_solve.py"
WORK_ROOT = Path("C:/hfss_work/p4f")
ARCHIVE_ROOT = ROOT / "runs/rf_agent/passive_faults_20261130"


def _check_grid(params: dict[str, Any]) -> None:
    for name, val in params.items():
        if isinstance(val, bool):
            continue
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"Invalid positive parameter {name}={val}")
        if Decimal(str(val)) % Decimal("0.1") != 0:
            raise ValueError(f"Parameter {name}={val} must lie on the 0.1 mm grid")


def _board_bounds(nets: list[list[list[float]]]) -> list[int]:
    xs = [v for net in nets for x, y, w, h in net for v in (x, x + w)]
    ys = [v for net in nets for x, y, w, h in net for v in (y, y + h)]
    return [math.floor(min(xs)) - 4, math.floor(min(ys)) - 5, math.ceil(max(xs)) + 4, math.ceil(max(ys)) + 5]


def _make_layout(
    case_id: str,
    title: str,
    nets: list[list[list[float]]],
    ports: list[list[Any]],
    kind: str,
    *,
    via: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "title": title,
        "nets": nets,
        "ports": ports,
        "via": via,
        "board": _board_bounds(nets),
        "kind": kind,
        "band_GHz": [1.2, 2.4, 4.8],
        "points": 301,
        "substrate_mm": 0.762,
        "copper_mm": 0.035,
        "er": 3.66,
        "tand": 0.0037,
    }


def _cascade_nets(parts: list[tuple[float, float]]) -> tuple[list[list[list[float]]], list[list[Any]]]:
    x = 0.0
    pieces: list[list[float]] = []
    for length, width in parts:
        pieces.append([x, -width / 2.0, length, width])
        x = round(x + length, 3)
    return [pieces], [["X", 0, 0, parts[0][1]], ["X", x, 0, parts[-1][1]]]


def stub_matching_layout(
    case_id: str,
    *,
    stub_length_mm: float = 6.9,
    line_d_mm: float = 25.8,
    stub_width_mm: float = 1.6,
    short_via: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile open/short shunt stub matching IR onto the 2.4 GHz RO4350B layout spec."""
    params = {
        "stub_length_mm": stub_length_mm,
        "line_d_mm": line_d_mm,
        "stub_width_mm": stub_width_mm,
    }
    _check_grid(params)
    nets, ports = _cascade_nets([(round(8.0 + line_d_mm, 1), 1.6)])
    stub_x = round(8.0 - stub_width_mm / 2.0, 2)
    nets[0].append([stub_x, 0, stub_width_mm, stub_length_mm])
    via = [8, round(stub_length_mm - 0.4, 1)] if short_via else None
    title = "短路并联支节匹配器" if short_via else "开路并联支节匹配器"
    layout = _make_layout(case_id, title, nets, ports, "match", via=via)
    ir = {
        "design_id": case_id,
        "revision": 1,
        "topology": "single_stub_matching_2p4",
        "units": "mm",
        "parameters": {**params, "short_via": bool(short_via)},
    }
    return layout, ir


def two_section_layout(
    case_id: str,
    *,
    sec1_length_mm: float = 18.7,
    sec1_width_mm: float = 1.3,
    sec2_length_mm: float = 19.1,
    sec2_width_mm: float = 0.7,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile two-section quarter-wave transformer IR onto the 2.4 GHz RO4350B layout spec."""
    params = {
        "sec1_length_mm": sec1_length_mm,
        "sec1_width_mm": sec1_width_mm,
        "sec2_length_mm": sec2_length_mm,
        "sec2_width_mm": sec2_width_mm,
    }
    _check_grid(params)
    nets, ports = _cascade_nets(
        [(4, 1.6), (sec1_length_mm, sec1_width_mm), (sec2_length_mm, sec2_width_mm), (1, 0.4)]
    )
    layout = _make_layout(case_id, "两节四分之一波阻抗变换器", nets, ports, "match")
    ir = {
        "design_id": case_id,
        "revision": 1,
        "topology": "two_section_qwt_2p4",
        "units": "mm",
        "parameters": params,
    }
    return layout, ir


def stepped_lpf_layout(
    case_id: str,
    *,
    cap_length_mm: float = 7.8,
    cap_width_mm: float = 4.7,
    ind_width_mm: float = 0.5,
    end_ind_length_mm: float = 3.4,
    mid_ind_length_mm: float = 10.9,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile 5-section stepped-impedance LPF IR onto the 2.4 GHz RO4350B layout spec."""
    params = {
        "cap_length_mm": cap_length_mm,
        "cap_width_mm": cap_width_mm,
        "ind_width_mm": ind_width_mm,
        "end_ind_length_mm": end_ind_length_mm,
        "mid_ind_length_mm": mid_ind_length_mm,
    }
    _check_grid(params)
    nets, ports = _cascade_nets(
        [
            (4, 1.6),
            (end_ind_length_mm, ind_width_mm),
            (cap_length_mm, cap_width_mm),
            (mid_ind_length_mm, ind_width_mm),
            (cap_length_mm, cap_width_mm),
            (end_ind_length_mm, ind_width_mm),
            (4, 1.6),
        ]
    )
    layout = _make_layout(case_id, "五节阶梯阻抗低通滤波器", nets, ports, "lowpass")
    ir = {
        "design_id": case_id,
        "revision": 1,
        "topology": "stepped_impedance_lpf_2p4",
        "units": "mm",
        "parameters": params,
    }
    return layout, ir


def coupled_bpf_layout(
    case_id: str,
    *,
    resonator_length_mm: float = 39.8,
    coupling_gap_mm: float = 0.3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile parallel-coupled 2-resonator BPF IR onto the 2.4 GHz RO4350B layout spec."""
    params = {"resonator_length_mm": resonator_length_mm, "coupling_gap_mm": coupling_gap_mm}
    _check_grid(params)
    if math.isclose(resonator_length_mm, 37.0, abs_tol=1e-6):
        feed1_x0, feed1_len, res2_x0, feed2_x0, feed2_len = -4.0, 22.8, 18.5, 36.9, 22.6
    elif math.isclose(resonator_length_mm, 39.8, abs_tol=1e-6):
        feed1_x0, feed1_len, res2_x0, feed2_x0, feed2_len = -4.3, 24.5, 19.9, 39.7, 24.3
    else:
        scale = resonator_length_mm / 39.8
        feed1_x0 = round(-4.3 * scale, 1)
        feed1_len = round(24.5 * scale, 1)
        res2_x0 = round(resonator_length_mm / 2.0, 1)
        feed2_x0 = round(resonator_length_mm - 0.1, 1)
        feed2_len = round(24.3 * scale, 1)

    y0 = -0.8
    y1 = round(0.8 + coupling_gap_mm, 1)
    y2 = round(y1 + 1.4 + coupling_gap_mm, 1)
    y3 = round(y2 + 1.4 + coupling_gap_mm, 1)
    port2_y = round(y3 + 0.8, 1)
    port2_x = round(feed2_x0 + feed2_len, 1)

    nets = [
        [[feed1_x0, y0, feed1_len, 1.6]],
        [[0.0 if math.isclose(resonator_length_mm, 39.8, abs_tol=1e-6) else 0, y1, resonator_length_mm, 1.4]],
        [[res2_x0, y2, resonator_length_mm, 1.4]],
        [[feed2_x0, y3, feed2_len, 1.6]],
    ]
    ports = [["X", feed1_x0, 0, 1.6], ["X", port2_x, port2_y, 1.6]]
    layout = _make_layout(case_id, "平行耦合线双谐振器带通滤波器", nets, ports, "bandpass")
    ir = {
        "design_id": case_id,
        "revision": 1,
        "topology": "parallel_coupled_bpf_2p4",
        "units": "mm",
        "parameters": params,
    }
    return layout, ir


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


def evaluate_passive_2port(family_id: str, ts: dict[str, Any]) -> dict[str, Any]:
    """Compute frozen family metrics directly from a converged 2-port Touchstone dataset."""
    freqs = ts["freqs_ghz"]
    s = ts["S"]
    s21_db = _db(s[:, 1, 0])
    s11_db = _db(s[:, 0, 0])
    c_idx = int(np.argmin(np.abs(freqs - 2.4)))

    if family_id in ("stub_matching", "two_section_transformer"):
        g100_db = _db(_loaded_100ohm_gamma(ts))
        sel = (freqs >= 1.92 - 1e-7) & (freqs <= 2.88 + 1e-7)
        f_sel = freqs[sel]
        g_sel = g100_db[sel]
        worst_i = int(np.argmax(g_sel))
        null_i = int(np.argmin(g_sel))
        t_2p4 = -20.0 if family_id == "stub_matching" else -22.0
        t_worst = -8.5 if family_id == "stub_matching" else -20.0
        defs = [
            ("G100_2p4_db", float(g100_db[c_idx]), float(freqs[c_idx]), t_2p4, "dB", "lte"),
            ("G100_worst_1p92_2p88_db", float(g_sel[worst_i]), float(f_sel[worst_i]), t_worst, "dB", "lte"),
        ]
        extra = {"G100_null_ghz": float(f_sel[null_i]), "G100_null_db": float(g_sel[null_i])}
    elif family_id == "stepped_impedance_lpf":
        below_3db = freqs[s21_db <= -3.0]
        fc_3db = float(below_3db[0]) if len(below_3db) else float(freqs[-1])
        fc_err = abs(fc_3db - 2.55)
        defs = [
            ("S21_1p2_db", float(s21_db[0]), float(freqs[0]), -0.5, "dB", "gte"),
            ("S21_4p8_db", float(s21_db[-1]), float(freqs[-1]), -12.0, "dB", "lte"),
            ("cutoff_offset_ghz", fc_err, fc_3db, 0.25, "GHz", "lte"),
        ]
        extra = {"cutoff_3db_ghz": fc_3db, "S21_2p4_db": float(s21_db[c_idx])}
    elif family_id == "parallel_coupled_bpf":
        peak_i = int(np.argmax(s21_db))
        peak_f = float(freqs[peak_i])
        defs = [
            ("S21_2p4_db", float(s21_db[c_idx]), float(freqs[c_idx]), -2.0, "dB", "gte"),
            ("S11_2p4_db", float(s11_db[c_idx]), float(freqs[c_idx]), -12.0, "dB", "lte"),
            ("peak_offset_ghz", abs(peak_f - 2.4), peak_f, 0.08, "GHz", "lte"),
            ("S21_1p2_db", float(s21_db[0]), float(freqs[0]), -25.0, "dB", "lte"),
            ("S21_4p8_db", float(s21_db[-1]), float(freqs[-1]), -25.0, "dB", "lte"),
        ]
        extra = {"peak_ghz": peak_f, "peak_s21_db": float(s21_db[peak_i])}
    else:
        raise ValueError(f"Unsupported 2-port passive family: {family_id}")

    metric_rows = []
    vsum = 0.0
    for name, val, f_w, thresh, unit, direction in defs:
        viol = max(0.0, thresh - val) if direction == "gte" else max(0.0, val - thresh)
        vsum += viol / max(abs(thresh), 1.0)
        metric_rows.append(
            {
                "metric": name,
                "worst_value": val,
                "worst_frequency_ghz": f_w,
                "threshold": thresh,
                "unit": unit,
                "passed": viol <= 1e-12,
                "violation": viol,
            }
        )
    return {
        "evaluation_band_ghz": [float(freqs[0]), float(freqs[-1])],
        "frequency_points": int(len(freqs)),
        "all_constraints_passed": all(r["passed"] for r in metric_rows),
        "pvs": float(math.exp(-vsum)),
        "metrics": metric_rows,
        "extra": extra,
    }


def solve_passive_case(case_id: str, family_id: str, layout: dict[str, Any], geometry_ir: dict[str, Any]) -> Path:
    """Solve one 2.4 GHz passive case in HFSS 2026.1 on a short ASCII work path and archive it."""
    work = (WORK_ROOT / case_id).resolve()
    final = (ARCHIVE_ROOT / case_id).resolve()
    ev_file = final / "evidence.json"
    if ev_file.exists():
        ev = json.loads(ev_file.read_text(encoding="utf-8-sig"))
        if (
            ev.get("status") == "SOLVED"
            and ev.get("geometry_ir") == geometry_ir
            and (final / f"{case_id}.aedt").is_file()
            and (final / "native.s2p").is_file()
        ):
            return final

    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError(f"Work path must be short ASCII (<90 chars): {work}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    script_ascii = WORK_ROOT / "build_and_solve.py"
    shutil.copy2(hf.long_path(BUILD_SCRIPT_SRC), hf.long_path(script_ascii))

    (work / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (work / "geometry_ir.json").write_text(json.dumps(geometry_ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    env = dict(os.environ)
    env["RF_PASSIVE_CASE"] = str(work)
    proc = subprocess.run(
        [str(ANSV_EXE), "-ng", "-RunScriptAndExit", str(script_ascii)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    session_path = work / "session.json"
    if not session_path.is_file():
        raise RuntimeError(f"HFSS did not write session.json for {case_id}: rc={proc.returncode}, err={proc.stderr}")
    session = json.loads(session_path.read_text(encoding="utf-8-sig"))
    if session.get("errors"):
        raise RuntimeError(f"HFSS errors in {case_id}: {session['errors']}")

    conv = _parse_convergence(work / "solve.conv")
    if not conv["gate_passed"]:
        raise RuntimeError(f"HFSS did not converge for {case_id}: {conv}")
    s2p_path = work / "native.s2p"
    ts = parse_touchstone(s2p_path, n_ports=2)
    phys = check_physical_validity(ts, reciprocal=True)
    if not phys["valid"]:
        raise RuntimeError(f"Physical validity failed for {case_id}: {phys}")
    metrics = evaluate_passive_2port(family_id, ts)
    (work / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if final.exists():
        shutil.rmtree(hf.long_path(final))
    final.mkdir(parents=True, exist_ok=True)
    copy_names = [
        f"{case_id}.aedt",
        "presolve.aedt",
        "native.s2p",
        "solve.conv",
        "solve.prof",
        "session.json",
        "validation.log",
        "layout.json",
        "geometry_ir.json",
        "metrics.json",
    ]
    for name in copy_names:
        src = work / name
        if src.is_file():
            shutil.copy2(hf.long_path(src), hf.long_path(final / name))
    res_dir = work / f"{case_id}.aedtresults"
    if res_dir.is_dir():
        shutil.copytree(
            hf.long_path(res_dir),
            hf.long_path(final / res_dir.name),
            ignore=shutil.ignore_patterns("*.semaphore", "*.lock", "*.lck"),
        )
    ev = {
        "status": "SOLVED",
        "case_id": case_id,
        "family_id": family_id,
        "geometry_ir": geometry_ir,
        "model_path": str(final / f"{case_id}.aedt"),
        "model_sha256": sha256_file(final / f"{case_id}.aedt"),
        "touchstone_path": str(final / "native.s2p"),
        "touchstone_sha256": sha256_file(final / "native.s2p"),
        "convergence": conv,
        "physical_validity": phys,
        "metrics": metrics,
    }
    (final / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return final


FAULT_CASES: list[tuple[str, str, tuple[dict[str, Any], dict[str, Any]]]] = [
    ("sm_f1_len_short", "stub_matching", stub_matching_layout("sm_f1_len_short", stub_length_mm=4.9, line_d_mm=25.8, stub_width_mm=1.6)),
    ("sm_f1_alt_pos", "stub_matching", stub_matching_layout("sm_f1_alt_pos", stub_length_mm=4.9, line_d_mm=22.8, stub_width_mm=1.6)),
    ("ts_f1_len_short", "two_section_transformer", two_section_layout("ts_f1_len_short", sec1_length_mm=14.7, sec1_width_mm=1.3, sec2_length_mm=19.1, sec2_width_mm=0.7)),
    ("ts_f1_alt_w2", "two_section_transformer", two_section_layout("ts_f1_alt_w2", sec1_length_mm=14.7, sec1_width_mm=1.3, sec2_length_mm=19.1, sec2_width_mm=1.0)),
    ("lpf_f1_cap_short", "stepped_impedance_lpf", stepped_lpf_layout("lpf_f1_cap_short", cap_length_mm=5.4, cap_width_mm=4.7, ind_width_mm=0.5)),
    ("lpf_f1_alt_indw", "stepped_impedance_lpf", stepped_lpf_layout("lpf_f1_alt_indw", cap_length_mm=5.4, cap_width_mm=4.7, ind_width_mm=0.8)),
    ("cbpf_f1_alt_gap", "parallel_coupled_bpf", coupled_bpf_layout("cbpf_f1_alt_gap", resonator_length_mm=37.0, coupling_gap_mm=0.6)),
    ("cbpf_f2_gap_wide", "parallel_coupled_bpf", coupled_bpf_layout("cbpf_f2_gap_wide", resonator_length_mm=39.8, coupling_gap_mm=0.7)),
]


def run_four_family_fault_solves() -> list[dict[str, Any]]:
    """Run all 8 fault/intervention HFSS solves for the four 2.4 GHz passive families."""
    results = []
    for case_id, family_id, (layout, ir) in FAULT_CASES:
        final = solve_passive_case(case_id, family_id, layout, ir)
        ev = json.loads((final / "evidence.json").read_text(encoding="utf-8-sig"))
        results.append(
            {
                "case_id": case_id,
                "family_id": family_id,
                "passes": ev["convergence"]["passes"],
                "delta_s": ev["convergence"]["delta_s"],
                "all_constraints_passed": ev["metrics"]["all_constraints_passed"],
                "pvs": round(ev["metrics"]["pvs"], 4),
            }
        )
    return results


def write_unified_human_review_pack(dataset_dir: Path, output_dir: Path = ARCHIVE_ROOT) -> Path:
    """Write unified human sign-off markdown and JSON summary across all 6 families."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset_dir / "evaluator_only/manifest.json").read_text(encoding="utf-8-sig"))

    lines = [
        "# 六类无源射频器件 HFSS 基准与故障注入统一人工审核包 (2026-11-30)",
        "",
        "本报告汇总全量 **6 类器件、18 项真实 HFSS 求解任务**（含分支线电桥、Wilkinson 功分器、开/短路支节匹配器、两节阻抗变换器、阶梯阻抗低通滤波器、平行耦合线带通滤波器），供人工统一复核端口、参考面、收敛性与故障注入有效性。",
        "",
        "## 1. 四类 2.4 GHz 器件新增 8 次 HFSS 求解汇总",
        "",
        "| 案例 ID | 器件族 | 几何 IR 参数 | 收敛 (Passes / ΔS) | 无源性 max(σ) | 全带验收 | PVS | `.aedt` / `native.s2p` |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    new_case_rows = []
    for case_id, family_id, _ in FAULT_CASES:
        cdir = ARCHIVE_ROOT / case_id
        ev = json.loads((cdir / "evidence.json").read_text(encoding="utf-8-sig"))
        # Recompute metrics directly from the archived native.s2p so frozen thresholds stay synchronized.
        ts = parse_touchstone(Path(ev["touchstone_path"]), n_ports=2)
        m = evaluate_passive_2port(family_id, ts)
        ev["metrics"] = m
        (cdir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (cdir / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        c = ev["convergence"]
        v = ev["physical_validity"]
        new_case_rows.append(ev)
        lines.append(
            f"| `{case_id}` | `{family_id}` | `{json.dumps(ev['geometry_ir']['parameters'], ensure_ascii=False)}` | "
            f"{c['passes']} / {c['delta_s']} | {v['max_singular_value']:.5f} | {m['all_constraints_passed']} | "
            f"{m['pvs']:.4f} | `{case_id}/{case_id}.aedt` · `native.s2p` |"
        )

    lines.extend(
        [
            "",
            "## 2. 六类器件统一基准任务清单（18 题，真实 HFSS 归档）",
            "",
            "| 任务 ID | 类别 | 注入参数 / 机制 | 基线 PVS | 允许回放干预 | 人工审核勾选 |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for tid, gt in manifest["tasks"].items():
        bundle = json.loads((dataset_dir / "agent_tasks" / f"{tid}.json").read_text(encoding="utf-8-sig"))
        intervs = ", ".join(f"{e['intervention_id']}:{e['parameter']}->{e['to_value']}" for e in bundle["permitted_interventions"]) or "无"
        lines.append(
            f"| `{tid}` | `{gt['ground_truth_fault_class']}` | `{gt.get('injected_parameter')}` / `{gt['expected_mechanism']}` | "
            f"{bundle['baseline_metrics']['pvs']:.4f} | {intervs} | [ ] 确认 |"
        )

    lines.extend(["", "## 3. 新增求解完整文件路径与 SHA-256 校验", ""])
    for ev in new_case_rows:
        lines.append(
            f"- `{ev['case_id']}`: `.aedt`=`{ev['model_path']}` (`{ev['model_sha256']}`), "
            f"`.s2p`=`{ev['touchstone_path']}` (`{ev['touchstone_sha256']}`)"
        )

    report_md = output_dir / "UNIFIED_HUMAN_REVIEW_REPORT.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps({"new_cases": len(new_case_rows), "total_tasks": len(manifest["tasks"])}, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameterize, solve, and summarize 4 passive RF families.")
    parser.add_argument("--solve-all", action="store_true")
    parser.add_argument("--write-review-pack", action="store_true")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "benchmarks/fault_injection/l1_six_family_v1")
    args = parser.parse_args()
    if args.solve_all:
        res = run_four_family_fault_solves()
        print(json.dumps({"solved_cases": res}, ensure_ascii=False))
    if args.write_review_pack:
        path = write_unified_human_review_pack(args.dataset_dir)
        print(json.dumps({"review_pack": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
