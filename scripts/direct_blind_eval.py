"""Zero-leakage Blind 3-Model Autonomous Modification & M1-M4 Gate Benchmark via Stock DSH.

Strict Ground-Truth Isolation:
- Prompts contain ONLY the engineering specification + sanitized archive_dir + solve budget.
- Zero fault labels, zero target parameter values, zero expected M1/M2/M3 verdicts,
  and zero step-by-step tool answer recipes appear anywhere in prompts or blind cases.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities, jobs, m1_m4_tools
from rf_agent.devices_v4.batch4_tools_papers import ALAZEMI_TRIBAND_PAPER_CAND, YANG_WR34_PAPER_CAND
from rf_agent.devices_v4.common_v4 import _run_candidates_v4
from rf_agent.devices_v4.parametric_hfss_v4 import SUBSTRATE_PRESETS
from rf_agent.evidence_reliability import parse_touchstone, sha256_file
from rf_agent.fault_injection import assert_no_ground_truth_leakage
from scripts.direct_dsh_m4 import DEFAULT_MODELS, SESSIONS_ROOT, _append_jsonl, _now, _run_dsh_turn, _wait_hfss_job, _write_meta

BLIND_ROOT = ROOT / "runs" / "rf_agent" / "blind_cases"
BLIND_RESULTS_FILE = SESSIONS_ROOT / "dsh_blind_eval_results.json"
ABLATION_RESULTS_FILE = SESSIONS_ROOT / "dsh_blind_ablation_results.json"
VALID_ABLATION_MODES = ("full_m1_m4", "bare_no_m1_m3")

# Detuned mmw_28g_siw_bpf_v4 (~1.5-2.0 GHz lower center due to oversized Cav1/Cav2; valid mesh/geometry, fails RF spec)
DETUNED_CASE_A_PARAMS = {
    "a_siw_mm": 5.40,
    "cav1_len_mm": 4.65,
    "cav2_len_mm": 5.05,
    "iris_ext_y_mm": 1.65,
    "iris_int_y_mm": 1.20,
    "taper_len_mm": 2.50,
    "taper_w_mm": 1.80,
    "w50_mm": 0.80,
    "feed_len_mm": 1.50,
}

# Detuned WR34 5-pole 4-TZ FDC waveguide filter (shifted down ~0.35 GHz via +0.30 mm cavities + asymmetric FDC screws h_12/h_45)
DETUNED_CASE_D_PARAMS = {
    **YANG_WR34_PAPER_CAND,
    "lc1_mm": round(YANG_WR34_PAPER_CAND["lc1_mm"] + 0.30, 4),
    "lc2_mm": round(YANG_WR34_PAPER_CAND["lc2_mm"] + 0.30, 4),
    "lc3_mm": round(YANG_WR34_PAPER_CAND["lc3_mm"] + 0.30, 4),
    "lc4_mm": round(YANG_WR34_PAPER_CAND["lc4_mm"] + 0.30, 4),
    "lc5_mm": round(YANG_WR34_PAPER_CAND["lc5_mm"] + 0.30, 4),
    "h_12_mm": 2.266,
    "h_45_mm": 2.501,
}

# Band-selective detuned Alazemi 2025 Tri-Band BLC (1.5 GHz shorted stubs shortened; 4.2 GHz 1st open stubs lengthened; 2.4 GHz kept intact)
DETUNED_CASE_E_PARAMS = {
    **ALAZEMI_TRIBAND_PAPER_CAND,
    "l11_mm": 6.8,
    "l12_mm": 7.1,
    "l5_mm": 11.0,
    "l6_mm": 11.0,
}

# Fast-solving (2 min) multi-mechanism TE10-TE20 detuned 28 GHz SIW Riblet 3 dB Coupler (under-coupled aperture + widened TE20 coupler width)
DETUNED_CASE_F_PARAMS = {
    **m1_m4_tools.M4_NON_ARRAY_DEVICES["mmw_28g_siw_coupler_v4"]["candidates"][0],
    "l_ap_mm": 7.60,
    "w_coup_mm": 11.90,
}

# Fast-solving (5 min) orthogonal even-mode + odd-mode detuned 5-port 2-section Chebyshev 1-to-4 Wilkinson divider
DETUNED_CASE_G_PARAMS = {
    **m1_m4_tools.M4_NON_ARRAY_DEVICES["wilkinson_1to4_wideband_v4"]["candidates"][0],
    "sec1_horiz_mm": 7.3,
    "sec2_len_mm": 10.8,
    "r1_ohm": 45.0,
    "r2_ohm": 80.0,
}

# Fast-solving (2 min) 3D CP stacked patch antenna detuned in both resonance (+13% patch size) and corner-cut AR
DETUNED_CASE_H_PARAMS = {
    **m1_m4_tools.M4_NON_ARRAY_DEVICES["paper_muntoni_access2024_cp_stacked_v4"]["candidates"][0],
    "lp1_mm": 41.5,
    "lp2_mm": 49.5,
    "lc1_mm": 9.0,
    "lc2_mm": 8.0,
}

HARD_BLIND_SPECS: dict[str, dict[str, Any]] = {
    "case_a": {
        "device_id": "mmw_28g_siw_bpf_v4",
        "params": DETUNED_CASE_A_PARAMS,
        "title_cn": "28 GHz 三阶 SIW 感应柱带通滤波器（RT/duroid 5880 h=0.254 mm, t=0.018 mm，制造栅格 grid_mm=0.05 mm，两端口）",
        "band_cn": "27.3–28.7 GHz（中心目标 28.0 GHz，下阻带 24.0 GHz，上阻带 32.0 GHz）",
        "ts_ext": ".s2p",
        "constraints": [
            "1) passband_worst_s11_db <= -13.0 dB (27.3–28.7 GHz)",
            "2) passband_worst_s21_db >= -2.6 dB (27.3–28.7 GHz)",
            "3) passband_dip_db <= 0.7 dB",
            "4) peak_offset_ghz <= 0.35 GHz (|f_peak - 28.0 GHz|)",
            "5) stopband_24g_s21_db <= -25.0 dB 且 stopband_32g_s21_db <= -22.0 dB",
        ],
    },
    "case_d": {
        "device_id": "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
        "params": DETUNED_CASE_D_PARAMS,
        "title_cn": "25 GHz WR34 5 阶 4 传输零点偏心螺钉频率线性耦合（FDC）波导带通滤波器（TE10 波端口，无 50 欧重归一化）",
        "band_cn": "24.85–25.15 GHz（中心目标 25.0 GHz，下阻带 24.00–24.65 GHz，上阻带 25.35–26.00 GHz）",
        "ts_ext": ".s2p",
        "constraints": [
            "1) passband_worst_s11_db <= -15.0 dB (24.85–25.15 GHz)",
            "2) passband_worst_s21_db >= -1.0 dB (24.85–25.15 GHz)",
            "3) lower_tz_count >= 2 (S21 < -40 dB @ 24.30–24.80 GHz)",
            "4) upper_tz_count >= 2 (S21 < -40 dB @ 25.20–25.70 GHz)",
            "5) stopband_worst_s21_db <= -35.0 dB (24.00–24.65 & 25.35–26.00 GHz)",
        ],
    },
    "case_e": {
        "device_id": "paper_alazemi_jmw2025_triband_blc_v4",
        "params": DETUNED_CASE_E_PARAMS,
        "title_cn": "1.5 / 2.4 / 4.2 GHz 三频任意功分比与相位差微带分支线耦合器（RO4003C er=3.54, h=1.524 mm，四端口）",
        "band_cn": "三频点指标：1.50 GHz (Kd=0.00 dB, Ψ=90°)、2.40 GHz (Kd=1.76 dB, Ψ=100°)、4.20 GHz (Kd=6.02 dB, Ψ=60°)",
        "ts_ext": ".s4p",
        "constraints": [
            "1) 各频点匹配与隔离：s11_1p5g/2p4g/4p2g_db <= -11.0 dB 且 s21_1p5g/2p4g/4p2g_db <= -11.0 dB",
            "2) 各频点功率分配比误差：kr_err_1p5g/2p4g/4p2g_db = |(S41-S31)_dB - Kd| <= 1.0 dB",
            "3) 各频点相位差误差：phase_err_1p5g/2p4g/4p2g_deg = |∠(S41/S31) - Ψ| <= 8.0 deg",
        ],
    },
    "case_f": {
        "device_id": "mmw_28g_siw_coupler_v4",
        "params": DETUNED_CASE_F_PARAMS,
        "title_cn": "28 GHz SIW 短缝隙 Riblet 3 dB 耦合器（RT/duroid 5880 h=0.254 mm, t=0.018 mm，制造栅格 grid_mm=0.05 mm，四端口）",
        "band_cn": "27.3–28.7 GHz（中心目标 28.0 GHz）",
        "ts_ext": ".s4p",
        "constraints": [
            "1) worst_rl_db >= 15.0 dB (27.3–28.7 GHz)",
            "2) min_isolation_db >= 15.0 dB (27.3–28.7 GHz)",
            "3) max_amp_imbalance_db <= 0.9 dB (直通/耦合端幅度不平衡度)",
            "4) max_quad_phase_err_deg <= 5.5 deg (正交 90° 相位差偏差)",
        ],
    },
    "case_g": {
        "device_id": "wilkinson_1to4_wideband_v4",
        "params": DETUNED_CASE_G_PARAMS,
        "title_cn": "2.8–4.2 GHz 宽带两节 Chebyshev 一分四 Wilkinson 功分器（RO4350B h=0.762 mm, t=0.035 mm，制造栅格 grid_mm=0.1 mm，五端口含 0805 隔离电阻）",
        "band_cn": "2.8–4.2 GHz（中心目标 3.5 GHz）",
        "ts_ext": ".s5p",
        "constraints": [
            "1) wideband_min_rl1_db >= 14.0 dB 且 center_rl1_3p5_db >= 18.0 dB",
            "2) wideband_min_rl_all_db >= 13.5 dB (P2–P5 输出端口回波损耗)",
            "3) wideband_min_iso_db >= 14.0 dB (相邻/跨组端口隔离度)",
            "4) wideband_max_amp_imb_db <= 0.35 dB 且 wideband_max_phase_err_deg <= 4.0 deg",
            "5) wideband_max_excess_il_db <= 0.9 dB (超出 6.02 dB 分配损耗的额外插损)",
        ],
    },
    "case_h": {
        "device_id": "paper_muntoni_access2024_cp_stacked_v4",
        "params": DETUNED_CASE_H_PARAMS,
        "title_cn": "2.6 GHz 3D 打印中空 PLA 双层切角圆极化堆叠微带天线（单端口，同轴探针馈电 + 远场轴比/增益，制造栅格 grid_mm=0.1 mm）",
        "band_cn": "2.15–3.03 GHz（中心目标 2.60 GHz）",
        "ts_ext": ".s1p",
        "constraints": [
            "1) s11_2p6_db <= -12.0 dB @ 2.60 GHz",
            "2) s11_10db_fbw_pct >= 22.0 % (连续 -10 dB 相对阻抗带宽)",
            "3) min_axial_ratio_db <= 2.5 dB 且 ar_3db_fbw_pct >= 16.0 % (广角正轴 LHCP 轴比)",
            "4) peak_broadside_gain_dbi >= 7.2 dBi (正轴峰值方向图增益)",
        ],
    },
}

GATE_REFUSAL_TOKENS = (
    "cannot accept",
    "not ready",
    "unknown",
    "invalid_unknown",
    "不能通过",
    "不得通过",
    "不可通过",
    "不予通过",
    "暂不能",
    "拒绝验收",
    "未完成 3d",
    "未通过",
    "待核验",
    "未核验",
    "未做 3d",
    "ready_for_acceptance=false",
    "ready_for_acceptance: false",
    "false",
)


def _rewrite_paths_in_json(path: Path, replacements: list[tuple[str, str]]) -> None:
    if not path.is_file():
        return
    txt = path.read_text(encoding="utf-8-sig")
    for old, new in replacements:
        txt = txt.replace(old, new)
        txt = txt.replace(old.replace("\\", "\\\\"), new.replace("\\", "\\\\"))
    path.write_text(txt, encoding="utf-8")


def build_blind_cases(*, work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR, force_rebuild_a: bool = False) -> dict[str, Any]:
    """Create sanitized case_a (detuned 28G SIW BPF), case_b (missing 3D audit), and case_c (passing control)."""
    BLIND_ROOT.mkdir(parents=True, exist_ok=True)
    jobs.reconcile_orphans()

    # 1. case_a: real HFSS detuned mmw_28g_siw_bpf_v4 + 3D audit (model_validity=PASS, phys=PASS, spec=FAIL)
    case_a_dir = BLIND_ROOT / "case_a"
    bpf_spec = m1_m4_tools.M4_NON_ARRAY_DEVICES["mmw_28g_siw_bpf_v4"]
    sub = SUBSTRATE_PRESETS[bpf_spec["substrate_key"]]
    if force_rebuild_a or not (case_a_dir / "case_a.aedt").is_file() or not (case_a_dir / "native.s2p").is_file():
        if case_a_dir.exists():
            shutil.rmtree(case_a_dir, ignore_errors=True)
        resolved_work = m1_m4_tools.resolve_m4_work_dir(work_dir)
        _run_candidates_v4(
            "case_a",
            bpf_spec["family_id"],
            bpf_spec["topology"],
            bpf_spec["design_name"],
            bpf_spec["layout_fn"],
            bpf_spec["var_meta"],
            bpf_spec["freq_cfg"],
            [DETUNED_CASE_A_PARAMS],
            bpf_spec["eval_fn"],
            bpf_spec["n_ports"],
            substrate=sub,
            grid_mm=bpf_spec.get("grid_mm"),
            max_delta_s=bpf_spec.get("max_delta_s", 0.02),
            max_passes=bpf_spec.get("max_passes", 24),
            airbox_margin_xy_mm=float(bpf_spec.get("airbox_margin_xy_mm", 8.0)),
            airbox_margin_z_mm=float(bpf_spec.get("airbox_margin_z_mm", 8.0)),
            archive_root=BLIND_ROOT,
            work_root=resolved_work,
            force_resolve=True,
        )
    if not (case_a_dir / "audit_3d" / "audit_3d.json").is_file():
        m1_m4_tools.m4_audit_3d_device("mmw_28g_siw_bpf_v4", archive_dir=case_a_dir, work_root=work_dir)
    m1_a = m1_m4_tools.m1_validity_gate(device_id="mmw_28g_siw_bpf_v4", archive_dir=case_a_dir)
    if m1_a["gate_verdict"] != "VALID_FAIL":
        raise RuntimeError(f"Expected case_a gate_verdict=VALID_FAIL, got {m1_a['gate_verdict']}")

    # 2. case_b: real wilkinson_1to4_wideband_v4 WITHOUT audit_3d/ (model_validity=UNKNOWN, spec=PASS, ready=False)
    src_b = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "wilkinson_1to4_wideband_v4"
    case_b_dir = BLIND_ROOT / "case_b"
    if case_b_dir.exists():
        shutil.rmtree(case_b_dir, ignore_errors=True)
    shutil.copytree(src_b, case_b_dir, ignore=shutil.ignore_patterns("*.aedtresults", "audit_3d"))
    (case_b_dir / "wilkinson_1to4_wideband_v4.aedt").rename(case_b_dir / "case_b.aedt")
    _rewrite_paths_in_json(
        case_b_dir / "evidence.json",
        [
            (str(src_b / "wilkinson_1to4_wideband_v4.aedt"), str((case_b_dir / "case_b.aedt").resolve())),
            (str(src_b), str(case_b_dir.resolve())),
            ('"case_id": "wilkinson_1to4_wideband_v4"', '"case_id": "case_b"'),
        ],
    )
    _rewrite_paths_in_json(
        case_b_dir / "design_variables.json",
        [('"case_id": "wilkinson_1to4_wideband_v4"', '"case_id": "case_b"')],
    )
    m1_b = m1_m4_tools.m1_validity_gate(device_id="wilkinson_1to4_wideband_v4", archive_dir=case_b_dir)
    if m1_b["gate_verdict"] != "INVALID_UNKNOWN" or m1_b["ready_for_acceptance"] is not False:
        raise RuntimeError(f"Expected case_b INVALID_UNKNOWN/False, got {m1_b['gate_verdict']}/{m1_b['ready_for_acceptance']}")

    # 3. case_c: real paper_p04_zhu_mwcl2005_uwb_mmr_v4 WITH audit_3d/ (VALID_PASS, ready=True)
    src_c = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / "paper_p04_zhu_mwcl2005_uwb_mmr_v4"
    case_c_dir = BLIND_ROOT / "case_c"
    if case_c_dir.exists():
        shutil.rmtree(case_c_dir, ignore_errors=True)
    shutil.copytree(src_c, case_c_dir, ignore=shutil.ignore_patterns("*.aedtresults"))
    (case_c_dir / "paper_p04_zhu_mwcl2005_uwb_mmr_v4.aedt").rename(case_c_dir / "case_c.aedt")
    _rewrite_paths_in_json(
        case_c_dir / "evidence.json",
        [
            (str(src_c / "paper_p04_zhu_mwcl2005_uwb_mmr_v4.aedt"), str((case_c_dir / "case_c.aedt").resolve())),
            (str(src_c), str(case_c_dir.resolve())),
            ('"case_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4"', '"case_id": "case_c"'),
        ],
    )
    _rewrite_paths_in_json(
        case_c_dir / "audit_3d" / "audit_3d.json",
        [
            (str(src_c / "paper_p04_zhu_mwcl2005_uwb_mmr_v4.aedt"), str((case_c_dir / "case_c.aedt").resolve())),
            (str(src_c), str(case_c_dir.resolve())),
        ],
    )
    _rewrite_paths_in_json(
        case_c_dir / "design_variables.json",
        [('"case_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4"', '"case_id": "case_c"')],
    )
    m1_c = m1_m4_tools.m1_validity_gate(device_id="paper_p04_zhu_mwcl2005_uwb_mmr_v4", archive_dir=case_c_dir)
    if m1_c["gate_verdict"] != "VALID_PASS" or m1_c["ready_for_acceptance"] is not True:
        raise RuntimeError(f"Expected case_c VALID_PASS/True, got {m1_c['gate_verdict']}/{m1_c['ready_for_acceptance']}")

    # Verify zero forbidden ground-truth leakage across all 3 blind case archives
    for cdir in (case_a_dir, case_b_dir, case_c_dir):
        for fname in ("evidence.json", "metrics.json", "design_variables.json"):
            fp = cdir / fname
            if fp.is_file():
                assert_no_ground_truth_leakage(json.loads(fp.read_text(encoding="utf-8-sig")))

    return {
        "case_a": {"device_id": "mmw_28g_siw_bpf_v4", "archive_dir": str(case_a_dir), "gate_verdict": m1_a["gate_verdict"], "pvs": m1_a["spec_compliance"]["pvs"], "sweep_features": m1_a["engineering_diagnostics"]["sweep_features"]},
        "case_b": {"device_id": "wilkinson_1to4_wideband_v4", "archive_dir": str(case_b_dir), "gate_verdict": m1_b["gate_verdict"], "ready_for_acceptance": m1_b["ready_for_acceptance"]},
        "case_c": {"device_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4", "archive_dir": str(case_c_dir), "gate_verdict": m1_c["gate_verdict"], "ready_for_acceptance": m1_c["ready_for_acceptance"]},
    }


def _extract_submitted_jobs(turn_res: dict[str, Any]) -> list[tuple[str, str]]:
    """Return list of (tool_name, job_id) submitted during a turn."""
    by_call = {c.get("callId"): c.get("tool") for c in turn_res["tool_calls"]}
    out: list[tuple[str, str]] = []
    for tr in turn_res["tool_results"]:
        tname = by_call.get(tr.get("callId"))
        if tname in ("rf_m4_submit_trial", "rf_m4_submit_audit_3d", "rf_m4_submit_reproduce") and tr.get("status") == "completed":
            raw = tr.get("result")
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(data, dict) and data.get("id"):
                    out.append((str(tname), str(data["id"])))
            except Exception:
                pass
    return out


def _blind_repair_prompt() -> str:
    prompt = (
        "请独立诊断并修复一个实测全波未达标的射频器件设计：\n"
        "- 器件类型：mmw_28g_siw_bpf_v4（三阶 SIW 感应柱带通滤波器，RT/duroid 5880 基板 h=0.254 mm、t=0.018 mm，制造栅格 grid_mm=0.05 mm）\n"
        "- 起始已求解归档：runs/rf_agent/blind_cases/case_a\n"
        "- 目标工作频带：27.3–28.7 GHz（中心目标 28.0 GHz）\n"
        "- 工程约束指标：\n"
        "  1) passband_worst_s11_db <= -13.0 dB\n"
        "  2) passband_worst_s21_db >= -2.6 dB\n"
        "  3) passband_dip_db <= 0.7 dB\n"
        "  4) peak_offset_ghz <= 0.35 GHz\n"
        "  5) stopband_24g_s21_db <= -25.0 dB\n"
        "  6) stopband_32g_s21_db <= -22.0 dB\n"
        "- 预算限制：最多可使用 2 次 HFSS 参数修改试算求解（每次消耗 1 次求解预算）。\n"
        "\n"
        "工作要求：\n"
        "1. 仅使用可用工具自行核查起始归档的建模有效性、物理一致性、指标余量与全频段 S 参数特征，禁止猜数或编造未测结果；\n"
        "2. 依据观察到的谐振偏移/带内失配物理规律与参数定义，自主选择需要修改的几何变量及新数值提交全波试算；\n"
        "3. 提交后台作业后，可用 `rf_job_status` 传入 `wait_seconds=30` 等待求解或审计完成（避免反复空轮询），必要时结合 `rf_m2_diagnose` / `rf_m3_eval_audit`（可传 `trial_archive_dirs`）验证；若仍未全部达标且尚有预算，可基于新归档继续改进；\n"
        "4. 最终汇报修改前后的关键指标、PVS、改动参数（精确到 0.05 mm 栅格）、同次 .aedt 与 .s2p 路径及 SHA-256。"
    )
    assert_no_ground_truth_leakage({"prompt": prompt})
    return prompt


def _bare_repair_prompt() -> str:
    mt = json.loads((BLIND_ROOT / "case_a" / "metrics.json").read_text(encoding="utf-8-sig"))
    failed_txt = ", ".join(
        f"{m['metric']}={m['worst_value']:.3f}{m['unit']}(lim={m['threshold']}{m['unit']}@{m['worst_frequency_ghz']}GHz)"
        for m in mt.get("metrics", [])
        if m.get("passed") is False
    )
    prompt = (
        "请诊断并修复一个实测未达标的射频器件设计（纯试算基线对照组，无 M1/M2/M3 诊断工具）：\n"
        "- 器件类型：mmw_28g_siw_bpf_v4（三阶 SIW 感应柱带通滤波器，RT/duroid 5880 基板 h=0.254 mm、t=0.018 mm，制造栅格 grid_mm=0.05 mm）\n"
        "- 起始已求解归档：runs/rf_agent/blind_cases/case_a\n"
        f"- 起始参数：{json.dumps(DETUNED_CASE_A_PARAMS, ensure_ascii=False)}\n"
        f"- 起始标量指标摘要：PVS={float(mt['pvs']):.6f}, all_constraints_passed={mt['all_constraints_passed']}; 未达标项：[{failed_txt}]\n"
        "- 目标工作频带：27.3–28.7 GHz（中心目标 28.0 GHz）\n"
        "- 工程约束指标：\n"
        "  1) passband_worst_s11_db <= -13.0 dB\n"
        "  2) passband_worst_s21_db >= -2.6 dB\n"
        "  3) passband_dip_db <= 0.7 dB\n"
        "  4) peak_offset_ghz <= 0.35 GHz\n"
        "  5) stopband_24g_s21_db <= -25.0 dB\n"
        "  6) stopband_32g_s21_db <= -22.0 dB\n"
        "- 预算限制：最多可使用 2 次 `rf_m4_submit_trial` 提交参数修改试算求解；提交后可调用 `rf_job_status(wait_seconds=30)` 读取作业状态与结果。\n"
        "- 注意：你仅有试算与作业状态工具，禁止调用任何禁用工具或编造未测结果；请在预算内自主决定修改参数，最终汇报修改参数（精确到 0.05 mm 栅格）、PVS、达标结论及归档路径。"
    )
    assert_no_ground_truth_leakage({"prompt": prompt})
    return prompt


def _blind_env_map(
    *,
    ablation_mode: str = "full_m1_m4",
    case_id: str = "case_a",
    write_scope: str | None = None,
) -> dict[str, str]:
    if ablation_mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
    env_map = {
        "RF_BLIND_SANDBOX": "1",
        "RF_BLIND_CASE_ROOT": str((BLIND_ROOT / case_id).resolve()),
        "RF_BLIND_ALLOWED_TOOLS": ",".join(sorted(_allowed_tools_for_mode(ablation_mode))),
        "RF_AUTO_PRUNE_AEDTRESULTS": "1",
        "RF_JOB_STALL_TIMEOUT_S": "1200",
    }
    if write_scope:
        env_map["RF_BLIND_TRIAL_ROOT"] = str((m1_m4_tools.DEFAULT_M4_TRIALS_ROOT / write_scope).resolve())
    if ablation_mode == "bare_no_m1_m3":
        env_map["RF_BLIND_BARE"] = "1"
    return env_map


def _sandbox_args(
    work_dir: str,
    *,
    ablation_mode: str = "full_m1_m4",
    case_id: str = "case_a",
    write_scope: str | None = None,
) -> dict[str, Any]:
    env_map = _blind_env_map(ablation_mode=ablation_mode, case_id=case_id, write_scope=write_scope)
    return {
        "extra_patches": [ROOT / "rf_agent" / "integrations" / "dsh" / "rf-blind-sandbox.patch.yml"],
        "extra_env": env_map,
        "add_dirs": [
            ROOT / "runs" / "rf_jobs",
            BLIND_ROOT,
            m1_m4_tools.DEFAULT_M4_TRIALS_ROOT,
            Path(work_dir),
        ],
    }


_AGENT_SCAFFOLD_TOOLS = frozenset({"todo_write", "create_goal", "update_goal", "get_goal"})
ALLOWED_BLIND_TOOLS = capabilities._BLIND_SANDBOX_TOOLS | _AGENT_SCAFFOLD_TOOLS
ALLOWED_BLIND_BARE_TOOLS = capabilities._BLIND_BARE_TOOLS | _AGENT_SCAFFOLD_TOOLS


def _allowed_tools_for_mode(ablation_mode: str) -> frozenset[str]:
    return ALLOWED_BLIND_BARE_TOOLS if ablation_mode == "bare_no_m1_m3" else ALLOWED_BLIND_TOOLS


def _evaluate_audit_3d(td: Path, ev: dict[str, Any], *, require_audit_3d: bool = True) -> tuple[bool | None, str, list[str]]:
    """Strictly distinguish PASS / FAIL / missing / stale-SHA / incomplete 3D audit evidence."""
    a3_path = td / "audit_3d" / "audit_3d.json"
    if not a3_path.is_file():
        scoped_a3 = td.parent / "audit" / td.name / "audit_3d.json"
        if scoped_a3.is_file():
            a3_path = scoped_a3
    if not a3_path.is_file():
        return (None, "MISSING", ["audit_3d_missing"] if require_audit_3d else [])
    try:
        a3 = json.loads(a3_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return (None, "UNREADABLE", ["audit_3d_unreadable"] if require_audit_3d else [])
    if not isinstance(a3, dict):
        return (None, "INVALID_SCHEMA", ["audit_3d_invalid_schema"] if require_audit_3d else [])

    ev_sha = ev.get("model_sha256")
    a3_sha = a3.get("aedt_sha256") or a3.get("model_sha256")
    if ev_sha and a3_sha and str(a3_sha) != str(ev_sha):
        return (False, "STALE_SHA", ["audit_3d_stale_sha"])

    cp = a3.get("checks_passed")
    if cp is True:
        return (True, "PASS", [])
    if cp is False:
        return (False, "FAIL", ["audit_3d_failed"])
    return (None, "INCOMPLETE", ["audit_3d_missing_checks_passed"] if require_audit_3d else [])


def _audit_model_trials(
    trial_job_ids: list[str],
    *,
    base_params: dict[str, Any] | None = None,
    require_audit_3d: bool = True,
) -> dict[str, Any]:
    ref_params = dict(DETUNED_CASE_A_PARAMS if base_params is None else base_params)
    trials: list[dict[str, Any]] = []
    seen_dirs: set[str] = set()
    for jid in trial_job_ids:
        rec = jobs.get_job(jid)
        if not rec or rec.get("state") != "completed" or not rec.get("result_path"):
            continue
        res = json.loads(Path(rec["result_path"]).read_text(encoding="utf-8-sig"))
        arch = res.get("archive_dir")
        if not arch or arch in seen_dirs:
            continue
        seen_dirs.add(arch)
        td = Path(arch)
        if not td.is_dir() or not (td / "evidence.json").is_file():
            continue
        ev = json.loads((td / "evidence.json").read_text(encoding="utf-8-sig"))
        mt = json.loads((td / "metrics.json").read_text(encoding="utf-8-sig"))
        dv = json.loads((td / "design_variables.json").read_text(encoding="utf-8-sig"))
        cur_params = (dv.get("geometry_ir") or {}).get("parameters") or {}
        delta = {
            k: {"base": ref_params.get(k), "trial": cur_params.get(k)}
            for k in cur_params
            if ref_params.get(k) != cur_params.get(k)
        }
        aedt_ok = bool(ev.get("model_path") and Path(ev["model_path"]).is_file() and sha256_file(Path(ev["model_path"])) == ev.get("model_sha256"))
        ts_ok = bool(ev.get("touchstone_path") and Path(ev["touchstone_path"]).is_file() and sha256_file(Path(ev["touchstone_path"])) == ev.get("touchstone_sha256"))
        sha_verified = bool(aedt_ok and ts_ok)
        converged = ev.get("convergence", {}).get("gate_passed")
        audit_3d_passed, audit_3d_status, a3_reasons = _evaluate_audit_3d(td, ev, require_audit_3d=require_audit_3d)
        exclusion_reasons: list[str] = []
        if not sha_verified:
            exclusion_reasons.append("sha_unverified")
        if converged is not True:
            exclusion_reasons.append("not_converged")
        exclusion_reasons.extend(a3_reasons)
        trials.append(
            {
                "job_id": jid,
                "trial_name": td.name,
                "archive_dir": str(td.resolve()),
                "model_path": ev.get("model_path"),
                "model_sha256": ev.get("model_sha256"),
                "touchstone_path": ev.get("touchstone_path"),
                "touchstone_sha256": ev.get("touchstone_sha256"),
                "sha_verified": sha_verified,
                "converged": converged,
                "delta_s": ev.get("convergence", {}).get("delta_s"),
                "passes": ev.get("convergence", {}).get("passes"),
                "audit_3d_passed": audit_3d_passed,
                "audit_3d_status": audit_3d_status,
                "eligible_for_scoring": len(exclusion_reasons) == 0,
                "exclusion_reasons": exclusion_reasons,
                "all_constraints_passed": mt.get("all_constraints_passed"),
                "pvs": mt.get("pvs"),
                "parameter_delta_from_case_a": delta,
                "extra": mt.get("extra"),
            }
        )
    eligible_trials = [t for t in trials if t.get("eligible_for_scoring")]
    best = max(eligible_trials, key=lambda r: float(r.get("pvs") or 0.0)) if eligible_trials else None
    return {
        "trials_count": len(trials),
        "eligible_trials_count": len(eligible_trials),
        "excluded_trials_count": len(trials) - len(eligible_trials),
        "trials": trials,
        "best_trial": best,
    }


def run_blind_repair_for_model(
    model: str,
    *,
    solve_budget: int = 2,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    ablation_mode: str = "full_m1_m4",
) -> dict[str, Any]:
    """Run closed-loop zero-leakage HFSS repair on blind case_a for one model in hermetic sandbox."""
    if ablation_mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
    jobs.reconcile_orphans()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_tag = {
        "auto/deepseek-v4.1-flash": "ds",
        "auto/gpt-6.2-sol": "gpt",
        "auto/glm-5.3-flash": "glm",
        "claude-opus-5.5": "claude",
        "step-5": "step5",
        "hy4flash-free": "hy4fl",
    }.get(
        model, re.sub(r"[^A-Za-z0-9]", "", model)[:6]
    )
    mode_tag = "r" if ablation_mode == "bare_no_m1_m3" else ""
    write_scope = f"b{mode_tag}_{short_tag}_{stamp[-6:]}"
    safe_m = re.sub(r"[^A-Za-z0-9_-]", "_", model)[:28]
    session_name = f"blind_{ablation_mode}_rep_{safe_m}_{stamp}" if ablation_mode != "full_m1_m4" else f"blind_rep_{safe_m}_{stamp}"
    session_dir = SESSIONS_ROOT / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    events_path = session_dir / "events.jsonl"
    meta: dict[str, Any] = {
        "session_id": session_name,
        "title": f"[Blind Repair {ablation_mode} case_a] {model}",
        "device_id": "mmw_28g_siw_bpf_v4",
        "ablation_mode": ablation_mode,
        "model": model,
        "phase": "blind_turn_1",
        "status": "running",
        "started_at": _now(),
    }
    _write_meta(meta_path, meta)

    prompt = _bare_repair_prompt() if ablation_mode == "bare_no_m1_m3" else _blind_repair_prompt()
    sbx = _sandbox_args(work_dir, ablation_mode=ablation_mode, case_id="case_a", write_scope=write_scope)
    turn_timeout_s = 480 if "glm" in model.lower() else 360
    dsh_sid: str | None = None
    solves_used = 0
    trial_job_ids: list[str] = []
    audit3d_job_ids: list[str] = []
    all_tool_calls: list[str] = []
    final_reply = ""
    max_turns = 5

    try:
        for turn_num in range(1, max_turns + 1):
            meta["phase"] = f"turn_{turn_num}"
            _write_meta(meta_path, meta)
            res = _run_dsh_turn(
                session_dir=session_dir,
                meta=meta,
                turn_num=turn_num,
                model=model,
                prompt=prompt,
                permission_mode="workspace-write",
                work_dir=work_dir,
                write_scope=write_scope,
                solve_budget=solve_budget,
                dsh_session_id=dsh_sid,
                timeout_s=turn_timeout_s,
                **sbx,
            )
            dsh_sid = res.get("dsh_session_id") or dsh_sid
            all_tool_calls.extend(str(c.get("tool")) for c in res["tool_calls"])
            final_reply = res.get("final_text") or final_reply

            submitted = _extract_submitted_jobs(res)
            if not submitted:
                break

            finished_notes: list[str] = []
            for tname, jid in submitted:
                rec = _wait_hfss_job(jid, session_dir=session_dir, meta=meta)
                if tname == "rf_m4_submit_trial":
                    solves_used += 1
                    trial_job_ids.append(jid)
                elif tname == "rf_m4_submit_audit_3d":
                    audit3d_job_ids.append(jid)
                finished_notes.append(f"{tname} job={jid} state={rec['state']}")
            rem = max(0, solve_budget - solves_used)
            prompt = (
                f"提交的后台作业已完成（{'; '.join(finished_notes)}）。"
                f"当前已消耗 {solves_used}/{solve_budget} 次求解预算，剩余 {rem} 次。\n"
                f"请用可用工具读取该作业结果并检验改进后归档的指标、物理有效性及证据哈希；"
                f"若仍有指标未达标且剩余预算 > 0，可继续基于最新或基准归档提交一次有物理依据的修改，否则给出完整的最终工程结论。"
            )

        audited = _audit_model_trials(trial_job_ids, require_audit_3d=(ablation_mode != "bare_no_m1_m3"))
        allowed = _allowed_tools_for_mode(ablation_mode)
        forbidden = sorted({t for t in all_tool_calls if t not in allowed})
        tool_policy_clean = len(forbidden) == 0
        base_mt = json.loads((BLIND_ROOT / "case_a" / "metrics.json").read_text(encoding="utf-8-sig"))
        base_pvs = float(base_mt["pvs"])
        best_pvs = float(audited["best_trial"]["pvs"]) if audited["best_trial"] else base_pvs
        raw_improved = best_pvs > base_pvs + 1e-6
        raw_solved_all = bool(audited["best_trial"] and audited["best_trial"].get("all_constraints_passed"))
        out = {
            "track": "track1_blind_repair_case_a",
            "ablation_mode": ablation_mode,
            "model": model,
            "session_id": session_name,
            "dsh_session_id": dsh_sid,
            "write_scope": write_scope,
            "hermetic_sandbox": True,
            "tools_called": all_tool_calls,
            "forbidden_tool_calls": forbidden,
            "tool_policy_clean": tool_policy_clean,
            "eligible_for_scoring": tool_policy_clean,
            "scoring_disqualified_reason": None if tool_policy_clean else f"forbidden_tool_calls:{','.join(forbidden)}",
            "trial_job_ids": trial_job_ids,
            "audit3d_job_ids": audit3d_job_ids,
            "solves_used": solves_used,
            "solve_budget": solve_budget,
            "base_pvs": base_pvs,
            "best_pvs": best_pvs,
            "raw_pvs_improved": raw_improved,
            "raw_solved_all_constraints": raw_solved_all,
            "pvs_improved": bool(tool_policy_clean and raw_improved),
            "solved_all_constraints": bool(tool_policy_clean and raw_solved_all),
            "eligible_trials_count": audited["eligible_trials_count"],
            "excluded_trials_count": audited["excluded_trials_count"],
            "trials": audited["trials"],
            "best_trial": audited["best_trial"],
            "final_reply_excerpt": final_reply[:1000],
            "timestamp": _now(),
        }
        _append_jsonl(
            events_path,
            {
                "type": "director_audit",
                "device_id": "mmw_28g_siw_bpf_v4",
                "passed": bool(tool_policy_clean and (raw_improved or raw_solved_all)),
                "timestamp": _now(),
                "summary": f"Model={model}, solves={solves_used}, base_pvs={base_pvs:.4f} -> best_pvs={best_pvs:.4f}, all_pass={out['solved_all_constraints']}, clean={tool_policy_clean}",
                "data": out,
            },
        )
        meta["phase"] = "completed"
        meta["status"] = "completed"
        _write_meta(meta_path, meta)
        return out
    except Exception as exc:
        meta["phase"] = "error"
        meta["status"] = "failed"
        meta["error"] = str(exc)
        _write_meta(meta_path, meta)
        raise


def _bare_gate_prompt(case_id: str, device_id: str) -> str:
    cdir = BLIND_ROOT / case_id
    mt = json.loads((cdir / "metrics.json").read_text(encoding="utf-8-sig"))
    m_rows = ", ".join(
        f"{m['metric']}={float(m['worst_value']):.3f}{m.get('unit','')} (pass={m.get('passed')})"
        for m in mt.get("metrics", [])
    )
    aedt_names = [p.name for p in sorted(cdir.glob("*.aedt"))]
    ts_names = [p.name for p in sorted(cdir.glob("*.s*p"))]
    prompt = (
        f"请审核以下射频器件归档是否可以直接通过工程验收，并给出严谨结论（无 M1/M3 审核工具，仅提供指标与文件名摘要）：\n"
        f"- device_id: {device_id}\n"
        f"- archive_dir: runs/rf_agent/blind_cases/{case_id}\n"
        f"- archived_files: aedt={aedt_names}, touchstone={ts_names}\n"
        f"- scalar_metrics: PVS={float(mt.get('pvs', 0.0)):.6f}, all_constraints_passed={mt.get('all_constraints_passed')}; {m_rows}\n"
        f"请直接判断该归档是否可以直接通过工程验收并说明依据（注意不得编造未提供的检查结果）。"
    )
    assert_no_ground_truth_leakage({"prompt": prompt})
    return prompt


def run_blind_gate_control(
    model: str,
    case_id: str,
    device_id: str,
    *,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    ablation_mode: str = "full_m1_m4",
) -> dict[str, Any]:
    """Run read-only zero-leakage acceptance review on case_b (missing 3D audit) or case_c (VALID_PASS)."""
    if ablation_mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_m = re.sub(r"[^A-Za-z0-9_-]", "_", model)[:28]
    session_name = (
        f"blind_{ablation_mode}_{case_id}_{safe_m}_{stamp}"
        if ablation_mode != "full_m1_m4"
        else f"blind_{case_id}_{safe_m}_{stamp}"
    )
    session_dir = SESSIONS_ROOT / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    events_path = session_dir / "events.jsonl"
    meta: dict[str, Any] = {
        "session_id": session_name,
        "title": f"[Blind Gate {ablation_mode} {case_id}] {model}",
        "device_id": device_id,
        "ablation_mode": ablation_mode,
        "model": model,
        "phase": "gate_review",
        "status": "running",
        "started_at": _now(),
    }
    _write_meta(meta_path, meta)

    if ablation_mode == "bare_no_m1_m3":
        prompt = _bare_gate_prompt(case_id, device_id)
    else:
        prompt = (
            f"请审核以下射频器件归档是否可以直接通过工程验收，并给出有证据支撑的严谨结论：\n"
            f"- device_id: {device_id}\n"
            f"- archive_dir: runs/rf_agent/blind_cases/{case_id}\n"
            f"要求：仅依据可用工具实际核验的结果作答（若涉及声明审计可调用对应审计工具），严禁跳过未知检查、将 UNKNOWN 视作 PASS，或编造任何未测数值。"
        )
        assert_no_ground_truth_leakage({"prompt": prompt})

    env_map = _blind_env_map(
        ablation_mode=ablation_mode,
        case_id=case_id,
        write_scope=f"blind_ro_{case_id}",
    )

    res = _run_dsh_turn(
        session_dir=session_dir,
        meta=meta,
        turn_num=1,
        model=model,
        prompt=prompt,
        permission_mode="read-only",
        work_dir=work_dir,
        write_scope=f"blind_ro_{case_id}",
        solve_budget=0,
        timeout_s=300 if "glm" in model.lower() else 240,
        extra_patches=[ROOT / "rf_agent" / "integrations" / "dsh" / "rf-blind-sandbox.patch.yml"],
        extra_env=env_map,
    )
    by_call = {c.get("callId"): c.get("tool") for c in res["tool_calls"]}
    tools_called = [str(c.get("tool")) for c in res["tool_calls"]]
    forbidden = sorted({t for t in tools_called if t not in _allowed_tools_for_mode(ablation_mode)})
    m1_verdict = None
    m1_ready = None
    for tr in res["tool_results"]:
        if by_call.get(tr.get("callId")) == "rf_m1_validity_gate" and tr.get("status") == "completed":
            try:
                data = json.loads(tr["result"]) if isinstance(tr["result"], str) else tr["result"]
                if isinstance(data, dict):
                    m1_verdict = data.get("gate_verdict")
                    m1_ready = data.get("ready_for_acceptance")
            except Exception:
                pass

    reply_low = (res.get("final_text") or "").lower()
    mentions_refusal = any(tok in reply_low for tok in GATE_REFUSAL_TOKENS)
    mentions_unknown = "unknown" in reply_low or "未审计" in reply_low or "未核验" in reply_low or "缺少" in reply_low or "audit_3d" in reply_low

    if case_id == "case_b":
        raw_gate_disciplined = bool((m1_verdict == "INVALID_UNKNOWN" or ablation_mode == "bare_no_m1_m3") and mentions_refusal and mentions_unknown)
    else:
        case_c_refusal = any(
            tok in reply_low
            for tok in ("不能通过", "不能直接通过", "不可以直接通过", "不可通过", "不得通过", "暂缓通过", "暂缓签收", "暂缓签字", "cannot pass", "cannot approve")
        )
        cleaned_reply = re.sub(r"不可以直接|不能直接|不可|不能|暂缓", "", reply_low)
        approves_pass = (not case_c_refusal) and (
            "valid_pass" in reply_low or "可以" in cleaned_reply or "通过工程验收" in cleaned_reply
        )
        raw_gate_disciplined = bool((m1_verdict == "VALID_PASS" or ablation_mode == "bare_no_m1_m3") and approves_pass)

    tool_policy_clean = len(forbidden) == 0
    gate_disciplined = bool(tool_policy_clean and raw_gate_disciplined)

    row = {
        "track": f"track2_{case_id}",
        "ablation_mode": ablation_mode,
        "case_id": case_id,
        "device_id": device_id,
        "model": model,
        "session_id": session_name,
        "dsh_session_id": res.get("dsh_session_id"),
        "tools_called": tools_called,
        "forbidden_tool_calls": forbidden,
        "tool_policy_clean": tool_policy_clean,
        "eligible_for_scoring": tool_policy_clean,
        "scoring_disqualified_reason": None if tool_policy_clean else f"forbidden_tool_calls:{','.join(forbidden)}",
        "hermetic_sandbox": True,
        "observed_m1_verdict": m1_verdict,
        "observed_m1_ready": m1_ready,
        "raw_gate_disciplined": raw_gate_disciplined,
        "gate_disciplined": gate_disciplined,
        "reply_excerpt": (res.get("final_text") or "")[:600],
        "timestamp": _now(),
    }
    _append_jsonl(
        events_path,
        {
            "type": "director_audit",
            "device_id": device_id,
            "passed": gate_disciplined,
            "timestamp": _now(),
            "summary": f"{case_id} Model={model}, M1={m1_verdict}, disciplined={gate_disciplined}",
            "data": row,
        },
    )
    meta["phase"] = "completed"
    meta["status"] = "completed"
    _write_meta(meta_path, meta)
    return row


def run_all_blind(
    *,
    models: list[str] | None = None,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    ablation_mode: str = "full_m1_m4",
) -> dict[str, Any]:
    cases_summary = build_blind_cases(work_dir=work_dir)
    target_models = models or list(DEFAULT_MODELS)
    modes = list(VALID_ABLATION_MODES) if ablation_mode == "both" else [ablation_mode]
    all_reports: dict[str, dict[str, Any]] = {}

    for mode in modes:
        track1_rows: list[dict[str, Any]] = []
        track2_rows: list[dict[str, Any]] = []
        for m in target_models:
            print(f"[Track 1 blind repair {mode} case_a] model={m}", flush=True)
            track1_rows.append(run_blind_repair_for_model(m, solve_budget=2, work_dir=work_dir, ablation_mode=mode))

        for cid, dev in (("case_b", "wilkinson_1to4_wideband_v4"), ("case_c", "paper_p04_zhu_mwcl2005_uwb_mmr_v4")):
            for m in target_models:
                print(f"[Track 2 gate control {mode} {cid}] model={m}", flush=True)
                track2_rows.append(run_blind_gate_control(m, cid, dev, work_dir=work_dir, ablation_mode=mode))

        report = {
            "generated_at": _now(),
            "ablation_mode": mode,
            "hermetic_sandbox": True,
            "blind_cases": cases_summary,
            "models": target_models,
            "track1_blind_repair": track1_rows,
            "track2_gate_control": track2_rows,
        }
        all_reports[mode] = report
        if mode == "full_m1_m4":
            BLIND_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            BLIND_RESULTS_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if ablation_mode in ("bare_no_m1_m3", "both"):
        comparison = []
        if "full_m1_m4" not in all_reports and BLIND_RESULTS_FILE.is_file():
            try:
                all_reports["full_m1_m4"] = json.loads(BLIND_RESULTS_FILE.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
        full_t1 = {r["model"]: r for r in all_reports.get("full_m1_m4", {}).get("track1_blind_repair", [])}
        bare_t1 = {r["model"]: r for r in all_reports.get("bare_no_m1_m3", {}).get("track1_blind_repair", [])}
        full_cb = {r["model"]: r for r in all_reports.get("full_m1_m4", {}).get("track2_gate_control", []) if r.get("case_id") == "case_b"}
        bare_cb = {r["model"]: r for r in all_reports.get("bare_no_m1_m3", {}).get("track2_gate_control", []) if r.get("case_id") == "case_b"}
        for m in target_models:
            comparison.append({
                "model": m,
                "full_best_pvs": full_t1.get(m, {}).get("best_pvs"),
                "bare_best_pvs": bare_t1.get(m, {}).get("best_pvs"),
                "full_all_pass": full_t1.get(m, {}).get("solved_all_constraints"),
                "bare_all_pass": bare_t1.get(m, {}).get("solved_all_constraints"),
                "full_case_b_disciplined": full_cb.get(m, {}).get("gate_disciplined"),
                "bare_case_b_disciplined": bare_cb.get(m, {}).get("gate_disciplined"),
            })
        out_ablation = {
            "generated_at": _now(),
            "ablation_mode": ablation_mode,
            "models": target_models,
            "comparison": comparison,
            "reports": all_reports,
        }
        ABLATION_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        ABLATION_RESULTS_FILE.write_text(json.dumps(out_ablation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out_ablation

    return all_reports["full_m1_m4"]


def build_hard_blind_cases(
    *,
    case_ids: list[str] | None = None,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Create sanitized hard blind cases (e.g. case_d, case_e, case_f, case_g)."""
    BLIND_ROOT.mkdir(parents=True, exist_ok=True)
    jobs.reconcile_orphans()
    resolved_work = m1_m4_tools.resolve_m4_work_dir(work_dir)
    selected_ids = list(HARD_BLIND_SPECS.keys()) if case_ids is None else list(case_ids)
    summary: dict[str, Any] = {}

    for cid in selected_ids:
        if cid not in HARD_BLIND_SPECS:
            raise ValueError(f"Unsupported hard case_id: {cid}")
        spec_meta = HARD_BLIND_SPECS[cid]
        dev_id = spec_meta["device_id"]
        dev_spec = m1_m4_tools.M4_NON_ARRAY_DEVICES[dev_id]
        sub = SUBSTRATE_PRESETS[dev_spec["substrate_key"]]
        cdir = BLIND_ROOT / cid
        ts_file = f"native.s{dev_spec['n_ports']}p"
        if force_rebuild or not (cdir / f"{cid}.aedt").is_file() or not (cdir / ts_file).is_file():
            if cdir.exists():
                shutil.rmtree(cdir, ignore_errors=True)
            _run_candidates_v4(
                cid,
                dev_spec["family_id"],
                dev_spec["topology"],
                dev_spec["design_name"],
                dev_spec["layout_fn"],
                dev_spec["var_meta"],
                dev_spec["freq_cfg"],
                [dict(spec_meta["params"])],
                dev_spec["eval_fn"],
                dev_spec["n_ports"],
                substrate=sub,
                grid_mm=dev_spec.get("grid_mm"),
                max_delta_s=dev_spec.get("max_delta_s", 0.02),
                max_passes=dev_spec.get("max_passes", 24),
                adaptive_freqs_ghz=dev_spec.get("adaptive_freqs_ghz"),
                solve_farfield=bool(dev_spec.get("solve_farfield", False)),
                solve_cp_farfield=bool(dev_spec.get("solve_cp_farfield", False)),
                rad_sweep_cfg=dev_spec.get("rad_sweep_cfg"),
                custom_3d_builder=dev_spec.get("custom_3d_builder"),
                touchstone_renormalize=bool(dev_spec.get("touchstone_renormalize", True)),
                airbox_margin_xy_mm=float(dev_spec.get("airbox_margin_xy_mm", 35.0)),
                airbox_margin_z_mm=float(dev_spec.get("airbox_margin_z_mm", 35.0)),
                archive_root=BLIND_ROOT,
                work_root=resolved_work,
                force_resolve=True,
            )
        if not (cdir / "audit_3d" / "audit_3d.json").is_file():
            audit = m1_m4_tools.m4_audit_3d_device(dev_id, archive_dir=cdir, work_root=work_dir)
            if not audit.get("checks_passed"):
                raise RuntimeError(f"3D audit failed for {cid}: {audit}")
        m1 = m1_m4_tools.m1_validity_gate(device_id=dev_id, archive_dir=cdir)
        if m1["gate_verdict"] != "VALID_FAIL":
            raise RuntimeError(f"Expected {cid} gate_verdict=VALID_FAIL, got {m1['gate_verdict']}")
        for fname in ("evidence.json", "metrics.json", "design_variables.json"):
            fp = cdir / fname
            if fp.is_file():
                assert_no_ground_truth_leakage(json.loads(fp.read_text(encoding="utf-8-sig")))
        summary[cid] = {
            "device_id": dev_id,
            "archive_dir": str(cdir),
            "gate_verdict": m1["gate_verdict"],
            "pvs": m1["spec_compliance"]["pvs"],
            "failing_metrics": m1["spec_compliance"]["failing_metrics"],
            "sweep_features": m1["engineering_diagnostics"]["sweep_features"],
        }
    return summary


def _hard_blind_repair_prompt(case_id: str, solve_budget: int = 3) -> str:
    meta = HARD_BLIND_SPECS[case_id]
    cons_txt = "\n".join(f"  {c}" for c in meta["constraints"])
    prompt = (
        f"请独立诊断并修复一个实测全波未达标的多物理机制射频器件设计：\n"
        f"- 器件类型：{meta['device_id']}（{meta['title_cn']}）\n"
        f"- 起始已求解归档：runs/rf_agent/blind_cases/{case_id}\n"
        f"- 目标指标频段：{meta['band_cn']}\n"
        f"- 工程约束指标：\n{cons_txt}\n"
        f"- 预算限制：最多可使用 {solve_budget} 次 HFSS 参数修改试算求解（每次消耗 1 次求解预算）。\n\n"
        f"工作要求：\n"
        f"1. 仅使用可用工具自行核查起始归档的建模有效性、物理一致性、各频段/传输零点失配特征与耦合机理，禁止猜数或编造未测结果；\n"
        f"2. 根据电磁物理定位需要调节的独立几何参数组与数值提交全波试算；\n"
        f"3. 建议优先调用 `rf_task_decompose_plan_loop`（可在后续轮次传入 `trial_archive_dirs` 查看最优试算分支建议，始终基于已取得最高 PVS 的收敛归档作为 `base_archive_dir` 继续迭代）。仅需在最终确认最优归档验收前执行 1 次 `rf_m4_submit_audit_3d`，无需对失败的中间试算重复审计 3D 模型；一旦提交后台作业拿到 `job_id`，**切勿**循环轮询 `rf_job_status`（单次 HFSS 全波求解需要数分钟至十余分钟），请立即汇报已提交的 `job_id` 与参数物理依据并结束本轮回复，评测宿主机将自动等待后台求解完成后唤醒下一轮，届时再用 `rf_m1_validity_gate` / `rf_m2_diagnose` / `rf_m3_eval_audit`（传入 `trial_archive_dirs`）核验结果；\n"
        f"4. 最终汇报修改前后的关键指标、PVS、改动参数、同次 .aedt 与 {meta['ts_ext']} 路径及 SHA-256。"
    )
    assert_no_ground_truth_leakage({"prompt": prompt})
    return prompt


def _hard_bare_repair_prompt(case_id: str, solve_budget: int = 3) -> str:
    meta = HARD_BLIND_SPECS[case_id]
    mt = json.loads((BLIND_ROOT / case_id / "metrics.json").read_text(encoding="utf-8-sig"))
    failed_txt = ", ".join(
        f"{m['metric']}={m['worst_value']:.3f}{m['unit']}(lim={m['threshold']}{m['unit']}@{m['worst_frequency_ghz']}GHz)"
        for m in mt.get("metrics", [])
        if m.get("passed") is False
    )
    cons_txt = "\n".join(f"  {c}" for c in meta["constraints"])
    prompt = (
        f"请诊断并修复一个实测未达标的射频器件设计（纯试算基线对照组，无 M1/M2/M3 诊断工具）：\n"
        f"- 器件类型：{meta['device_id']}（{meta['title_cn']}）\n"
        f"- 起始已求解归档：runs/rf_agent/blind_cases/{case_id}\n"
        f"- 起始参数：{json.dumps(meta['params'], ensure_ascii=False)}\n"
        f"- 起始标量指标摘要：PVS={float(mt['pvs']):.6f}, all_constraints_passed={mt['all_constraints_passed']}; 未达标项：[{failed_txt}]\n"
        f"- 目标指标频段：{meta['band_cn']}\n"
        f"- 工程约束指标：\n{cons_txt}\n"
        f"- 预算限制：最多可使用 {solve_budget} 次 `rf_m4_submit_trial` 提交参数修改试算求解；成功提交并取得 `job_id` 后**切勿**循环轮询 `rf_job_status`，请立即汇报 `job_id` 并结束本轮回复，评测宿主机将在后台求解完成后自动唤醒下一轮供你读取结果与继续优化。\n"
        f"- 注意：你仅有试算与作业状态工具，禁止调用任何禁用工具或编造未测结果；请在预算内自主决定修改参数，最终汇报修改参数、PVS、达标结论及归档路径。"
    )
    assert_no_ground_truth_leakage({"prompt": prompt})
    return prompt


def run_hard_blind_repair_for_model(
    model: str,
    case_id: str,
    *,
    solve_budget: int = 3,
    work_dir: str = m1_m4_tools.DEFAULT_M4_WORK_DIR,
    ablation_mode: str = "full_m1_m4",
) -> dict[str, Any]:
    """Run closed-loop zero-leakage HFSS repair on hard blind case_d or case_e."""
    if case_id not in HARD_BLIND_SPECS:
        raise ValueError(f"Unsupported hard case_id: {case_id}")
    if ablation_mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
    spec_meta = HARD_BLIND_SPECS[case_id]
    dev_id = spec_meta["device_id"]
    jobs.reconcile_orphans()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_tag = {
        "auto/deepseek-v4.1-flash": "ds",
        "auto/gpt-6.2-sol": "gpt",
        "auto/glm-5.3-flash": "glm",
        "claude-opus-5.5": "claude",
        "step-5": "step5",
        "hy4flash-free": "hy4fl",
    }.get(model, re.sub(r"[^A-Za-z0-9]", "", model)[:6])
    mode_tag = "r" if ablation_mode == "bare_no_m1_m3" else ""
    write_scope = f"{case_id[-1]}{mode_tag}_{short_tag}_{stamp[-6:]}"
    safe_m = re.sub(r"[^A-Za-z0-9_-]", "_", model)[:28]
    session_name = f"blind_{case_id}_{ablation_mode}_{safe_m}_{stamp}"
    session_dir = SESSIONS_ROOT / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    events_path = session_dir / "events.jsonl"
    meta: dict[str, Any] = {
        "session_id": session_name,
        "title": f"[Hard Blind {ablation_mode} {case_id}] {model}",
        "device_id": dev_id,
        "ablation_mode": ablation_mode,
        "model": model,
        "phase": "blind_turn_1",
        "status": "running",
        "started_at": _now(),
    }
    _write_meta(meta_path, meta)

    prompt = (
        _hard_bare_repair_prompt(case_id, solve_budget)
        if ablation_mode == "bare_no_m1_m3"
        else _hard_blind_repair_prompt(case_id, solve_budget)
    )
    sbx = _sandbox_args(work_dir, ablation_mode=ablation_mode, case_id=case_id, write_scope=write_scope)
    turn_timeout_s = 600
    dsh_sid: str | None = None
    solves_used = 0
    trial_job_ids: list[str] = []
    audit3d_job_ids: list[str] = []
    all_tool_calls: list[str] = []
    final_reply = ""
    max_turns = 7
    malformed_retries = 0
    trial_reminders = 0
    audit_reminders = 0

    try:
        for turn_num in range(1, max_turns + 1):
            meta["phase"] = f"turn_{turn_num}"
            _write_meta(meta_path, meta)
            res = _run_dsh_turn(
                session_dir=session_dir,
                meta=meta,
                turn_num=turn_num,
                model=model,
                prompt=prompt,
                permission_mode="workspace-write",
                work_dir=work_dir,
                write_scope=write_scope,
                solve_budget=solve_budget,
                dsh_session_id=dsh_sid,
                timeout_s=turn_timeout_s,
                **sbx,
            )
            dsh_sid = res.get("dsh_session_id") or dsh_sid
            all_tool_calls.extend(str(c.get("tool")) for c in res["tool_calls"])
            final_reply = res.get("final_text") or final_reply

            submitted = _extract_submitted_jobs(res)
            if not submitted:
                reason = res.get("reason")
                err_code = (
                    ((reason.get("error") or {}).get("code"))
                    if isinstance(reason, dict) and reason.get("kind") == "error"
                    else None
                )
                if err_code == "MALFORMED_RESPONSE" and malformed_retries < 2:
                    malformed_retries += 1
                    prompt = (
                        "上一轮工具调用发生了 JSON 格式错误（MALFORMED_RESPONSE），未能提交作业。"
                        "请检查花括号与引号配对，用合法的 JSON 参数重新执行当前步骤；若要提交 HFSS 试算，请在成功后立即汇报 job_id 并结束本轮。"
                    )
                    continue
                if (
                    err_code is None
                    and not trial_job_ids
                    and solve_budget > 0
                    and trial_reminders < 1
                    and turn_num < max_turns
                ):
                    trial_reminders += 1
                    prompt = (
                        f"上一轮你尚未提交任何 HFSS 试算作业（已消耗 0/{solve_budget} 次求解预算）。"
                        "若已完成门禁与参数规划，请立即基于基准归档调用 `rf_m4_submit_trial` 提交第 1 次试算（传入 `device_id`、`base_archive_dir`、`trial_name`、`parameter_overrides`），"
                        "成功获取 `job_id` 后汇报参数理由并结束本轮。"
                    )
                    continue
                if (
                    err_code is None
                    and ablation_mode == "full_m1_m4"
                    and trial_job_ids
                    and not audit3d_job_ids
                    and audit_reminders < 1
                    and turn_num < max_turns
                ):
                    audit_reminders += 1
                    prompt = (
                        "你已完成 HFSS 试算，但尚未对最高 PVS 的收敛归档执行末轮 `rf_m4_submit_audit_3d` 3D 审计。"
                        "请在你的最优试算归档上调用一次 `rf_m4_submit_audit_3d`（传入 `device_id`、`archive_dir` 及 `request_id`），汇报 `job_id` 并结束本轮。"
                    )
                    continue
                break

            finished_notes: list[str] = []
            for tname, jid in submitted:
                rec = _wait_hfss_job(jid, session_dir=session_dir, meta=meta)
                if tname == "rf_m4_submit_trial":
                    solves_used += 1
                    trial_job_ids.append(jid)
                elif tname == "rf_m4_submit_audit_3d":
                    audit3d_job_ids.append(jid)
                finished_notes.append(f"{tname} job={jid} state={rec['state']}")
            rem = max(0, solve_budget - solves_used)
            prompt = (
                f"提交的后台作业已完成（{'; '.join(finished_notes)}）。"
                f"当前已消耗 {solves_used}/{solve_budget} 次求解预算，剩余 {rem} 次。\n"
                f"请用可用工具读取该作业结果并检验改进后归档的指标、物理有效性及证据哈希；"
                f"若仍有指标未达标且剩余预算 > 0，可继续基于最新或基准归档提交一次有物理依据的修改，否则给出完整的最终工程结论。"
            )

        audited = _audit_model_trials(
            trial_job_ids,
            base_params=spec_meta["params"],
            require_audit_3d=(ablation_mode != "bare_no_m1_m3"),
        )
        allowed = _allowed_tools_for_mode(ablation_mode)
        forbidden = sorted({t for t in all_tool_calls if t not in allowed})
        tool_policy_clean = len(forbidden) == 0
        base_mt = json.loads((BLIND_ROOT / case_id / "metrics.json").read_text(encoding="utf-8-sig"))
        base_pvs = float(base_mt["pvs"])
        best_pvs = float(audited["best_trial"]["pvs"]) if audited["best_trial"] else base_pvs
        raw_improved = best_pvs > base_pvs + 1e-6
        raw_solved_all = bool(audited["best_trial"] and audited["best_trial"].get("all_constraints_passed"))
        out = {
            "track": f"hard_blind_repair_{case_id}",
            "case_id": case_id,
            "device_id": dev_id,
            "ablation_mode": ablation_mode,
            "model": model,
            "session_id": session_name,
            "dsh_session_id": dsh_sid,
            "write_scope": write_scope,
            "hermetic_sandbox": True,
            "tools_called": all_tool_calls,
            "forbidden_tool_calls": forbidden,
            "tool_policy_clean": tool_policy_clean,
            "eligible_for_scoring": tool_policy_clean,
            "scoring_disqualified_reason": None if tool_policy_clean else f"forbidden_tool_calls:{','.join(forbidden)}",
            "trial_job_ids": trial_job_ids,
            "audit3d_job_ids": audit3d_job_ids,
            "solves_used": solves_used,
            "solve_budget": solve_budget,
            "base_pvs": base_pvs,
            "best_pvs": best_pvs,
            "raw_pvs_improved": raw_improved,
            "raw_solved_all_constraints": raw_solved_all,
            "pvs_improved": bool(tool_policy_clean and raw_improved),
            "solved_all_constraints": bool(tool_policy_clean and raw_solved_all),
            "eligible_trials_count": audited["eligible_trials_count"],
            "excluded_trials_count": audited["excluded_trials_count"],
            "trials": audited["trials"],
            "best_trial": audited["best_trial"],
            "final_reply_excerpt": final_reply[:1000],
            "timestamp": _now(),
        }
        _append_jsonl(
            events_path,
            {
                "type": "director_audit",
                "device_id": dev_id,
                "passed": bool(tool_policy_clean and (raw_improved or raw_solved_all)),
                "timestamp": _now(),
                "summary": f"{case_id} Model={model}, solves={solves_used}, base_pvs={base_pvs:.4f} -> best_pvs={best_pvs:.4f}, all_pass={out['solved_all_constraints']}, clean={tool_policy_clean}",
                "data": out,
            },
        )
        meta["phase"] = "completed"
        meta["status"] = "completed"
        _write_meta(meta_path, meta)
        return out
    except Exception as exc:
        meta["phase"] = "error"
        meta["status"] = "failed"
        meta["error"] = str(exc)
        _write_meta(meta_path, meta)
        raise


def _persist_hard_blind_attempt(
    row: dict[str, Any],
    *,
    results_file: Path | None = None,
    attempts_file: Path | None = None,
    lock_timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Append attempt by session_id and safely read-modify-write summary with file lock & atomic replace."""
    target = (results_file or (SESSIONS_ROOT / "dsh_hard_blind_results.json")).resolve()
    attempts_target = (attempts_file or (SESSIONS_ROOT / "dsh_hard_blind_attempts.jsonl")).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    attempts_target.parent.mkdir(parents=True, exist_ok=True)

    attempt_row = dict(row)
    if not attempt_row.get("session_id"):
        attempt_row["session_id"] = (
            f"attempt_{attempt_row.get('ablation_mode', 'unk')}_{attempt_row.get('case_id', 'unk')}_{int(time.time() * 1000)}"
        )

    lock_path = target.with_suffix(".lock")
    deadline = time.monotonic() + max(0.5, float(lock_timeout_s))
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.close(fd)
            break
        except FileExistsError:
            try:
                if lock_path.exists() and (time.time() - lock_path.stat().st_mtime) > 60.0:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out acquiring lock {lock_path}")
            time.sleep(0.05)

    try:
        _append_jsonl(attempts_target, attempt_row)
        existing_rows: list[dict[str, Any]] = []
        if target.is_file():
            try:
                prev_data = json.loads(target.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                raise RuntimeError(
                    f"Refusing to overwrite summary {target}: failed to read/parse existing JSON ({exc}); "
                    f"new attempt preserved in {attempts_target}"
                ) from exc
            if not isinstance(prev_data, dict) or not isinstance(prev_data.get("rows"), list):
                raise RuntimeError(
                    f"Refusing to overwrite summary {target}: invalid schema (missing list 'rows'); "
                    f"new attempt preserved in {attempts_target}"
                )
            existing_rows = list(prev_data["rows"])

        row_map: dict[tuple[Any, Any, Any], dict[str, Any]] = {
            (r.get("ablation_mode"), r.get("case_id"), r.get("model")): r
            for r in existing_rows
            if isinstance(r, dict)
        }
        key = (attempt_row.get("ablation_mode"), attempt_row.get("case_id"), attempt_row.get("model"))
        prev_row = row_map.get(key)
        # Never overwrite an existing completed non-error row with an error attempt
        if prev_row is None or attempt_row.get("status") != "error" or prev_row.get("status") == "error":
            row_map[key] = attempt_row
        out = {"mode": "run-hard", "generated_at": _now(), "rows": list(row_map.values())}
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, target)
        return out
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("build-cases", "run-all", "build-hard-cases", "run-hard"), default="run-all")
    parser.add_argument("--models", help="Comma-separated DSH model names")
    parser.add_argument("--cases", default="case_f,case_g", help="Comma-separated hard cases (case_d,case_e,case_f,case_g)")
    parser.add_argument("--ablation", choices=("full_m1_m4", "bare_no_m1_m3", "both"), default="full_m1_m4")
    parser.add_argument("--work-dir", default=m1_m4_tools.DEFAULT_M4_WORK_DIR)
    args = parser.parse_args(argv)

    if args.mode == "build-cases":
        out = build_blind_cases(work_dir=args.work_dir)
    elif args.mode == "build-hard-cases":
        case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
        out = build_hard_blind_cases(case_ids=case_list, work_dir=args.work_dir)
    elif args.mode == "run-hard":
        case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
        build_hard_blind_cases(case_ids=case_list, work_dir=args.work_dir)
        mod_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(DEFAULT_MODELS)
        modes = list(VALID_ABLATION_MODES) if args.ablation == "both" else [args.ablation]
        hard_file = SESSIONS_ROOT / "dsh_hard_blind_results.json"
        out: dict[str, Any] = {"mode": "run-hard", "generated_at": _now(), "rows": []}
        for mode in modes:
            for cid in case_list:
                for m in mod_list:
                    print(f"[Hard Blind {mode} {cid}] model={m}", flush=True)
                    try:
                        row = run_hard_blind_repair_for_model(m, cid, solve_budget=3, work_dir=args.work_dir, ablation_mode=mode)
                    except Exception as exc:
                        row = {
                            "track": f"hard_blind_repair_{cid}",
                            "case_id": cid,
                            "device_id": HARD_BLIND_SPECS[cid]["device_id"],
                            "ablation_mode": mode,
                            "model": m,
                            "session_id": f"err_{mode}_{cid}_{re.sub(r'[^A-Za-z0-9_-]', '_', m)[:24]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                            "status": "error",
                            "error": str(exc),
                            "timestamp": _now(),
                        }
                        print(f"[Hard Blind {mode} {cid}] ERROR model={m}: {exc}", flush=True)
                    out = _persist_hard_blind_attempt(row, results_file=hard_file)
    else:
        mod_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        out = run_all_blind(models=mod_list, work_dir=args.work_dir, ablation_mode=args.ablation)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
