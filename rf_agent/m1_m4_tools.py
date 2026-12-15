"""Concrete M1-M4 RF Engineering Tools for Stock DSH and RFDesignBench.

Unifies:
- M1 (Three-Layer Failure Understanding Gate): strictly separates model_validity,
  physical_consistency, and spec_compliance with numbered fact IDs (F1..Fn),
  4-state statuses (PASS/FAIL/UNKNOWN/NOT_APPLICABLE), and interpretive-only
  domain knowledge separation.
- M2 (Predict-Then-Test Diagnostic Loop): four-step Reiter + POPPER cycle
  (Hypothesize -> Register Predictions -> Verify Deterministically -> Select
  Discriminating Test) with zero uncalibrated LLM probabilities and explicit
  unresolved-hypothesis reporting at budget exhaustion.
- M3 (Bounded Revision & Atomic Causal Claim Audit): verifies atomic causal claims
  against M1 facts into {Supported, Contradicted, Not Addressed} and checks
  solve budget bounds and `.aedt` + `.sNp` provenance citations.
- M4 (Complex / mmWave / IEEE Non-Array Reproduction & 3D AEDT Audit): parametric
  HFSS 2026.1 reproduction and independent 3D geometry/mesh/solve_inside audit
  across all 7 non-array v4 devices.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

from .claim_evaluator import deterministic_claim_audit, validate_atomic_claims
from .devices_v4.batch1_complex import (
    BM4_VAR_META,
    WK4_WB_VAR_META,
    butler_matrix_4x4_v4_layout,
    evaluate_butler_matrix_v4,
    evaluate_wilkinson_1to4_wideband_v4,
    wilkinson_1to4_wideband_v4_layout,
)
from .devices_v4.batch2_mmwave import (
    MMW_BPF_VAR_META,
    MMW_CPL_VAR_META,
    evaluate_mmw_bpf_v4,
    evaluate_mmw_coupler_v4,
    mmw_28g_siw_bpf_v4_layout,
    mmw_28g_siw_coupler_v4_layout,
)
from .devices_v4.batch3_ieee_papers import (
    MUN_VAR_META,
    P02_VAR_META,
    P04_VAR_META,
    evaluate_muntoni_2024,
    evaluate_p02_zhang_2007,
    evaluate_p04_zhu_2005,
    muntoni_custom_3d_builder,
    p02_zhang_mwcl2007_layout,
    p04_zhu_mwcl2005_layout,
)
from .devices_v4.batch4_tools_papers import (
    ALAZEMI_TRIBAND_PAPER_CAND,
    ALAZEMI_TRIBAND_VAR_META,
    YANG_WR34_PAPER_CAND,
    YANG_WR34_VAR_META,
    alazemi_triband_layout,
    evaluate_alazemi_triband_2025,
    evaluate_yang_wr34_fdc_2025,
    yang_wr34_fdc_5_4_custom_3d_builder,
)
from .devices_v4.common_v4 import _run_candidates_v4, dry_check_layout
from .devices_v4.parametric_hfss_v4 import APPEARANCE, SUBSTRATE_PRESETS
from .evidence_reliability import (
    ROOT,
    _parse_convergence,
    check_physical_validity,
    parse_touchstone,
    sha256_file,
)
from .m3_coopt_and_routing import (
    build_rf_task_plan_loop,
    check_monotonicity_conflict,
    internal_port_partition_coopt,
    m4_route_decision,
    multi_fidelity_gp_predict,
    port_extension_coopt,
    run_dual_loop_preflight,
    space_mapping_broyden_step,
    srft_matching_synthesis,
    validate_signed_causal_chain,
)
from .physics_reduction import (
    bode_fano_limit,
    cascade_feed_array_srf,
    compact_physics_brief,
    compile_first_principle_symptom_vector,
    group_delay_dispersion,
    jacobian_sensitivity_svd,
)
from tools.hfss import hfss_common as hf

DEFAULT_M4_ARCHIVE_ROOT = ROOT / "runs" / "rf_agent" / "dsh_m4_repro"
DEFAULT_M4_TRIALS_ROOT = ROOT / "runs" / "rf_agent" / "m4_t"
DEFAULT_M4_WORK_DIR = os.environ.get("RF_SOLVER_WORK_DIR", r"D:\Users\admin\Desktop\com\srf\dsh_m4")
ARRAY_EXCLUDED_IDS = (
    "patch_array_2x2_corp_v4",
    "mmw_28g_patch_array_2x2_v4",
    "paper_p06_deng_tap2014_cp_array_v4",
    "paper_chen_awpl2025_cp_decoupled_v4",
)

M4_NON_ARRAY_DEVICES: dict[str, dict[str, Any]] = {
    "wilkinson_1to4_wideband_v4": {
        "device_id": "wilkinson_1to4_wideband_v4",
        "family_id": "wilkinson_1to4_wideband",
        "topology": "chebyshev_2sec_1to4_wilkinson_2p8_4p2_v4",
        "design_name": "WK4_Wideband_V4",
        "category": "complex_multiport",
        "title": "宽带两节 Chebyshev 一分四 Wilkinson 功分器 (2.8–4.2 GHz, 5 端口)",
        "n_ports": 5,
        "band_ghz": [2.2, 4.8],
        "target_band_ghz": [2.8, 4.2],
        "freq_cfg": (3.5, 2.2, 4.8, 261),
        "substrate_key": "RO4350B_0762",
        "s11_limit_db": -14.0,
        "grid_mm": 0.1,
        "max_delta_s": 0.02,
        "max_passes": 24,
        "layout_fn": wilkinson_1to4_wideband_v4_layout,
        "var_meta": WK4_WB_VAR_META,
        "eval_fn": evaluate_wilkinson_1to4_wideband_v4,
        "candidates": [
            {
                "w50_mm": 1.6, "w_sec1_mm": 0.6, "w_sec2_mm": 1.2,
                "sec1_horiz_mm": 6.1, "sec2_len_mm": 9.4, "arm_y_mm": 3.0,
                "inter_stage_mm": 5.0, "out_feed_mm": 5.0, "r1_ohm": 100.0, "r2_ohm": 200.0,
            },
            {
                "w50_mm": 1.6, "w_sec1_mm": 0.6, "w_sec2_mm": 1.2,
                "sec1_horiz_mm": 6.2, "sec2_len_mm": 9.6, "arm_y_mm": 3.0,
                "inter_stage_mm": 5.0, "out_feed_mm": 5.0, "r1_ohm": 100.0, "r2_ohm": 200.0,
            },
        ],
        "has_farfield": False,
        "physics_tuning_rules": [
            "sec1_horiz_mm & sec2_len_mm set the quarter-wave electrical length (even-mode matched center scales ~1/L).",
            "w_sec1_mm & w_sec2_mm set the Chebyshev branch impedances (~80 ohm / ~61 ohm) for band-edge RL.",
            "r1_ohm & r2_ohm absorb odd-mode anti-phase reflection (P2-P5 isolation) orthogonally to even-mode S11.",
        ],
        "hypothesis_templates": [
            ("H_sec_len", "two_section_quarter_wave_arms", ["sec1_horiz_mm", "sec2_len_mm"], "section_electrical_length", "2.8-4.2 GHz 中心频率偏移与双峰回波损耗位置决定于一/二级电长度"),
            ("H_sec_imp", "chebyshev_branch_widths", ["w_sec1_mm", "w_sec2_mm"], "chebyshev_impedance_step", "带内回损与插入损耗纹波由 ~80 ohm / ~61 ohm 分支线宽控制"),
            ("H_iso_rlc", "lumped_0805_isolation_resistors", ["r1_ohm", "r2_ohm"], "odd_mode_isolation_damping", "邻近端口隔离度 (S23/S34) 与奇模吸收由 R1/R2 0805 电阻值及面接触确定"),
        ],
    },
    "mmw_28g_siw_bpf_v4": {
        "device_id": "mmw_28g_siw_bpf_v4",
        "family_id": "mmw_siw_bpf",
        "topology": "siw_inductive_post_3rd_order_28g_v4",
        "design_name": "MMW_SIW_BPF_V4",
        "category": "mmwave_siw",
        "title": "28 GHz 三阶感应柱 SIW 带通滤波器 (RT/duroid 5880, 2 端口)",
        "n_ports": 2,
        "band_ghz": [23.0, 33.0],
        "target_band_ghz": [27.3, 28.7],
        "freq_cfg": (28.0, 23.0, 33.0, 251),
        "substrate_key": "RT5880_0254",
        "s11_limit_db": -13.0,
        "grid_mm": 0.05,
        "dfm_min_trace_mm": 0.08,
        "dfm_min_gap_mm": 0.08,
        "max_delta_s": 0.02,
        "max_passes": 24,
        "airbox_margin_xy_mm": 8.0,
        "airbox_margin_z_mm": 8.0,
        "layout_fn": mmw_28g_siw_bpf_v4_layout,
        "var_meta": MMW_BPF_VAR_META,
        "eval_fn": evaluate_mmw_bpf_v4,
        "candidates": [
            {"a_siw_mm": 5.40, "cav1_len_mm": 4.25, "cav2_len_mm": 4.65, "iris_ext_y_mm": 1.65, "iris_int_y_mm": 1.20, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
            {"a_siw_mm": 5.40, "cav1_len_mm": 4.20, "cav2_len_mm": 4.60, "iris_ext_y_mm": 1.70, "iris_int_y_mm": 1.25, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
            {"a_siw_mm": 5.40, "cav1_len_mm": 4.25, "cav2_len_mm": 4.65, "iris_ext_y_mm": 1.70, "iris_int_y_mm": 1.25, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "feed_len_mm": 1.50},
        ],
        "has_farfield": False,
        "physics_tuning_rules": [
            "cav1_len_mm & cav2_len_mm (with a_siw_mm) shift the TE101 passband center frequency as ~1/L.",
            "iris_ext_y_mm & iris_int_y_mm control external Q and inter-cavity coupling bandwidth/in-band dip.",
            "taper_len_mm/taper_w_mm match microstrip-to-SIW transition only after passband center is aligned.",
        ],
        "hypothesis_templates": [
            ("H_cav_res", "siw_resonant_cavities", ["cav1_len_mm", "cav2_len_mm", "a_siw_mm"], "te101_cavity_detuning", "通带中心频点与 TE101 腔体谐振由 a_siw_mm 与 cav1/cav2 腔长决定"),
            ("H_iris_coup", "inductive_post_irises", ["iris_ext_y_mm", "iris_int_y_mm"], "intercavity_coupling_k_qext", "通带带宽与双峰凹陷深度受外/内感应膜片窗口孔径 iris_ext/int 控制"),
            ("H_taper_trans", "microstrip_to_siw_taper", ["taper_len_mm", "taper_w_mm"], "mode_transition_mismatch", "28 GHz 带内 S11 回波劣化可能源于微带-SIW 渐变过渡段反射"),
        ],
    },
    "mmw_28g_siw_coupler_v4": {
        "device_id": "mmw_28g_siw_coupler_v4",
        "family_id": "mmw_siw_coupler",
        "topology": "siw_riblet_short_slot_coupler_28g_v4",
        "design_name": "MMW_SIW_Coupler_V4",
        "category": "mmwave_siw",
        "title": "28 GHz SIW 短缝隙 Riblet 3 dB 耦合器 (RT/duroid 5880, 4 端口)",
        "n_ports": 4,
        "band_ghz": [25.0, 31.0],
        "target_band_ghz": [27.3, 28.7],
        "freq_cfg": (28.0, 25.0, 31.0, 201),
        "substrate_key": "RT5880_0254",
        "s11_limit_db": -15.0,
        "grid_mm": 0.05,
        "dfm_min_trace_mm": 0.08,
        "dfm_min_gap_mm": 0.08,
        "max_delta_s": 0.02,
        "max_passes": 24,
        "airbox_margin_xy_mm": 8.0,
        "airbox_margin_z_mm": 8.0,
        "layout_fn": mmw_28g_siw_coupler_v4_layout,
        "var_meta": MMW_CPL_VAR_META,
        "eval_fn": evaluate_mmw_coupler_v4,
        "candidates": [
            {"a_wg_mm": 5.70, "w_coup_mm": 11.20, "l_ap_mm": 9.10, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "out_y_mm": 4.50},
            {"a_wg_mm": 5.75, "w_coup_mm": 11.30, "l_ap_mm": 9.20, "taper_len_mm": 2.50, "taper_w_mm": 1.80, "w50_mm": 0.80, "out_y_mm": 4.50},
        ],
        "has_farfield": False,
        "physics_tuning_rules": [
            "w_coup_mm shifts higher-order TE30 cutoff; an overly wide w_coup collapses upper-band S11/S41/phase.",
            "l_ap_mm controls TE10-TE20 coupling length: increasing l_ap transfers more power into S31 and trims quadrature phase.",
            "taper_len_mm improves 4-port symmetric microstrip-to-SIW transition RL & S41 isolation without shifting passband coupling.",
            "Once upper-band RL/ISO >= 15 dB, hold w_coup_mm fixed (do NOT re-widen toward TE30 cutoff); tune l_ap_mm alone for 3 dB split balance or taper_len_mm for low-edge RL/ISO.",
        ],
        "hypothesis_templates": [
            ("H_ap_split", "riblet_coupling_aperture", ["l_ap_mm", "w_coup_mm"], "even_odd_mode_phase_difference", "直通/耦合端 3 dB 幅度平衡与 90° 正交差决定于 TE10-TE20 耦合区长 l_ap_mm 与宽 w_coup_mm"),
            ("H_wg_width", "siw_single_mode_waveguides", ["a_wg_mm"], "te10_cutoff_and_dispersion", "SIW 导波波长与匹配截止特性受等效波导宽 a_wg_mm 支配"),
            ("H_taper_iso", "port_taper_and_bends", ["taper_len_mm", "taper_w_mm"], "taper_reflection_degrading_isolation", "四个过渡渐变段反射会同时抬高 S11 与恶化隔离度 S41"),
        ],
    },
    "paper_p04_zhu_mwcl2005_uwb_mmr_v4": {
        "device_id": "paper_p04_zhu_mwcl2005_uwb_mmr_v4",
        "family_id": "paper_repro_uwb_bpf",
        "topology": "zhu_mwcl2005_uwb_mmr_filter_v4",
        "design_name": "P04_Zhu2005_V4",
        "category": "ieee_paper",
        "title": "IEEE MWCL 2005 (Zhu) 3.1–10.6 GHz UWB 多模谐振器滤波器 (RT/duroid 6010, 2 端口)",
        "n_ports": 2,
        "band_ghz": [1.0, 13.0],
        "target_band_ghz": [3.1, 10.6],
        "freq_cfg": (6.85, 1.0, 13.0, 601),
        "substrate_key": "RT6010_127",
        "s11_limit_db": -10.0,
        "grid_mm": 0.1,
        "dfm_min_trace_mm": 0.08,
        "dfm_min_gap_mm": 0.04,
        "max_delta_s": 0.015,
        "max_passes": 24,
        "adaptive_freqs_ghz": [3.5, 6.85, 10.2],
        "airbox_margin_xy_mm": 15.0,
        "airbox_margin_z_mm": 15.0,
        "layout_fn": p04_zhu_mwcl2005_layout,
        "var_meta": P04_VAR_META,
        "eval_fn": evaluate_p04_zhu_2005,
        "candidates": [
            {"central_len_mm": 7.72, "central_w_mm": 1.08, "side_len_mm": 4.35, "side_w_mm": 0.10, "coupled_len_mm": 4.15, "coupled_w_mm": 0.10, "slot_gap_mm": 0.05, "feed_w_mm": 1.16, "feed_len_mm": 4.00},
        ],
        "has_farfield": False,
        "hypothesis_templates": [
            ("H_mmr_modes", "stepped_impedance_mmr_core", ["central_len_mm", "central_w_mm", "side_len_mm"], "five_pole_mode_alignment", "MMR 前三模与一对传输极点在 3.1–10.6 GHz 的分布取决于中心低阻段与高阻侧臂"),
            ("H_slot_coupling", "quarter_wave_0p05mm_coupled_slot", ["slot_gap_mm", "coupled_len_mm"], "tight_parallel_coupling", "UWB 强耦合度与群时延平坦度对 0.05 mm 缝隙及 Mesh_SlotL/R 局部网格加密高度敏感"),
            ("H_feed_50", "inline_50ohm_feed", ["feed_w_mm", "feed_len_mm"], "port_reference_mismatch", "50 欧馈线宽度或端口参考面偏差会降低通带回损柱点个数"),
        ],
    },
    "paper_p02_zhang_mwcl2007_dualband_blc_v4": {
        "device_id": "paper_p02_zhang_mwcl2007_dualband_blc_v4",
        "family_id": "paper_repro_dualband_blc",
        "topology": "zhang_mwcl2007_dualband_tapped_blc_v4",
        "design_name": "P02_Zhang2007_V4",
        "category": "ieee_paper",
        "title": "IEEE MWCL 2007 (Zhang) 0.90/2.00 GHz 双频带抽头枝节环形耦合器 (RO4003, 4 端口)",
        "n_ports": 4,
        "band_ghz": [0.6, 2.4],
        "target_band_ghz": [0.92, 2.03],
        "freq_cfg": (1.45, 0.6, 2.4, 901),
        "substrate_key": "RO4003_081",
        "s11_limit_db": -15.0,
        "target_freqs_ghz": [0.92, 2.03],
        "grid_mm": 0.1,
        "max_delta_s": 0.015,
        "max_passes": 24,
        "adaptive_freqs_ghz": [0.90, 2.00],
        "airbox_margin_xy_mm": 25.0,
        "airbox_margin_z_mm": 25.0,
        "layout_fn": p02_zhang_mwcl2007_layout,
        "var_meta": P02_VAR_META,
        "eval_fn": evaluate_p02_zhang_2007,
        "candidates": [
            {"hx_mm": 30.3, "hy_mm": 30.9, "w_ser_mm": 5.23, "w_shunt_mm": 3.34, "lb_h_tip_mm": 19.2, "lb_v_tip_mm": 15.0, "w_stub_h_mm": 0.903, "w_stub_v_mm": 0.405, "w50_mm": 1.89, "feed_len_mm": 6.0},
        ],
        "has_farfield": False,
        "hypothesis_templates": [
            ("H_stub_len", "folded_open_tapped_stubs", ["lb_h_tip_mm", "lb_v_tip_mm"], "dual_band_shunt_susceptance", "0.90/2.00 GHz 双频对称电纳及高次模频率点受折叠开路枝节末段延伸与 Mesh_Stub 网格分辨率控制"),
            ("H_ring_arms", "main_branchline_ring", ["hx_mm", "hy_mm", "w_ser_mm", "w_shunt_mm"], "ring_electrical_length_imbalance", "主环串联/并联臂长宽比偏移会导致 0.90 GHz 或 2.00 GHz S21/S31 功率不平衡"),
            ("H_port_feeds", "corner_50ohm_launches", ["w50_mm", "feed_len_mm"], "corner_discontinuity_reflection", "四角馈线阶跃不连续会同时影响双频回损与隔离度"),
        ],
    },
    "paper_muntoni_access2024_cp_stacked_v4": {
        "device_id": "paper_muntoni_access2024_cp_stacked_v4",
        "family_id": "paper_repro_cp_stacked",
        "topology": "muntoni_access2024_3dprint_stacked_cp_v4",
        "design_name": "Muntoni2024_V4",
        "category": "ieee_paper",
        "title": "IEEE Access 2024 (Muntoni) 3D 打印中空 PLA 宽带圆极化堆叠微带天线 (1 端口)",
        "n_ports": 1,
        "band_ghz": [1.8, 3.3],
        "target_band_ghz": [2.15, 3.03],
        "freq_cfg": (2.60, 1.8, 3.3, 151),
        "substrate_key": "PLA_200",
        "s11_limit_db": -10.0,
        "grid_mm": 0.1,
        "max_delta_s": 0.02,
        "max_passes": 24,
        "solve_farfield": True,
        "solve_cp_farfield": True,
        "rad_sweep_cfg": (2.1, 3.1, 21),
        "custom_3d_builder": muntoni_custom_3d_builder,
        "airbox_margin_xy_mm": 30.0,
        "airbox_margin_z_mm": 35.0,
        "layout_fn": None,
        "var_meta": MUN_VAR_META,
        "eval_fn": evaluate_muntoni_2024,
        "candidates": [
            {"board_s_mm": 90.0, "lp1_mm": 36.7, "lc1_mm": 14.2, "lp2_mm": 44.0, "lc2_mm": 12.6, "hb_mm": 13.5, "lf_mm": 10.0, "wf_mm": 10.8, "y0_mm": 6.0},
        ],
        "has_farfield": True,
        "physics_tuning_rules": [
            "lp1_mm & lp2_mm scale the dual-patch stacked resonance band center inversely with patch size (~1/L).",
            "Corner truncations lc1_mm & lc2_mm split orthogonal degenerate modes for circular polarization (typical perturbation ratio lc/lp ~ 0.25-0.40).",
            "Inter-patch height hb_mm controls stacked-patch coupling: increase hb_mm only when an over-coupled inter-valley AR saddle exceeds 2.3 dB; when AR has a single narrow valley or low saddle (<=1.5 dB) with narrow ARBW, keep/lower hb_mm (~13.5-14.0 mm) and strengthen driven-patch corner cut (lc1/lp1 ~ 0.36-0.40, lc2/lp2 ~ 0.28-0.31) to widen dual-valley AR<=3 dB bandwidth.",
            "Scale lp1_mm and lp2_mm together preserving lp2/lp1 ~ 1.19 when centering AR or merging dual AR valleys; shrinking lp2_mm alone breaks dual-patch mode overlap and collapses ARBW.",
        ],
        "hypothesis_templates": [
            ("H_cp_corners", "upper_lower_truncated_patches", ["lc1_mm", "lc2_mm", "lp1_mm", "lp2_mm"], "degenerate_mode_quadrature_ar", "宽带 3 dB 轴比 (AR) 带宽及双谐振 CP 谷值由下/上切角贴片尺寸 (LP1/LC1, LP2/LC2) 决定"),
            ("H_cavity_height", "hollow_pla_spacer_pins", ["hb_mm"], "stacked_patch_coupling_separation", "PLA 中空罩高度 hb_mm 与 4 颗导电支撑柱调控上下贴片谐振耦合带宽"),
            ("H_coax_stub", "coax_probe_and_match_tab", ["lf_mm", "wf_mm", "y0_mm"], "probe_inductance_cancellation", "同轴探针电感补偿依赖匹配枝节 lf/wf 及探针偏心距 y0_mm"),
        ],
    },
    "butler_matrix_4x4_v4": {
        "device_id": "butler_matrix_4x4_v4",
        "family_id": "butler_matrix_4x4",
        "topology": "planar_4x4_butler_matrix_0db_xover_3p5_v4",
        "design_name": "Butler4x4_V4",
        "category": "complex_multiport",
        "title": "3.5 GHz 平面 4x4 Butler 矩阵波束形成网络 (4x BLC + 2x 0dB 交叉器, 8 端口)",
        "n_ports": 8,
        "band_ghz": [2.8, 4.2],
        "target_band_ghz": [3.4, 3.6],
        "freq_cfg": (3.5, 2.8, 4.2, 201),
        "substrate_key": "RO4350B_0762",
        "s11_limit_db": -14.0,
        "grid_mm": 0.1,
        "max_delta_s": 0.02,
        "max_passes": 20,
        "layout_fn": butler_matrix_4x4_v4_layout,
        "var_meta": BM4_VAR_META,
        "eval_fn": evaluate_butler_matrix_v4,
        "candidates": [
            {"w50_mm": 1.6, "w_series_mm": 2.7, "w_shunt_mm": 1.6, "w_xmid_mm": 4.4, "lx_mm": 13.7, "ly_mm": 13.7, "delay45_h_mm": 10.0, "delay0_h_mm": 6.9, "feed_len_mm": 5.0},
        ],
        "has_farfield": False,
        "hypothesis_templates": [
            ("H_blc_core", "quad_branchline_couplers", ["lx_mm", "ly_mm", "w_series_mm", "w_shunt_mm"], "hybrid_quadrature_amplitude_balance", "4 只 3 dB 分支线电桥决定四输出幅度均匀性、端口回损与总传输损耗"),
            ("H_delay_phase", "meander_45deg_0deg_lines", ["delay45_h_mm", "delay0_h_mm"], "interbeam_progressive_phase_error", "波束端口 P1..P4 对应输出渐进相位差误差主要源于 45°/0° 弯曲延时间线物理长度"),
            ("H_xover", "planar_0db_crossovers", ["w_xmid_mm"], "crossover_leakage_isolation", "交叉端口泄漏及带内隔离恶化与 0 dB 交叉器中臂宽 w_xmid_mm 失配直接相关"),
        ],
    },
    "paper_alazemi_jmw2025_triband_blc_v4": {
        "device_id": "paper_alazemi_jmw2025_triband_blc_v4",
        "family_id": "paper_repro_triband_arbitrary_blc",
        "topology": "alazemi_jmw2025_triband_blc_v4",
        "design_name": "Alazemi2025_TriBLC_V4",
        "category": "ieee_paper",
        "title": "IEEE JMW 2025 (Alazemi) 1.5/2.4/4.2 GHz 三频任意功分比与相位差微带电桥 (RO4003C, 4 端口)",
        "n_ports": 4,
        "band_ghz": [1.0, 5.0],
        "target_band_ghz": [1.5, 4.2],
        "freq_cfg": (2.4, 1.0, 5.0, 401),
        "substrate_key": "RO4003C_ALAZEMI",
        "s11_limit_db": -11.0,
        "target_freqs_ghz": [1.5, 2.4, 4.2],
        "grid_mm": 0.1,
        "dfm_min_trace_mm": 0.15,
        "dfm_min_gap_mm": 0.15,
        "max_delta_s": 0.015,
        "max_passes": 24,
        "adaptive_freqs_ghz": [1.50, 4.20],
        "airbox_margin_xy_mm": 20.0,
        "airbox_margin_z_mm": 20.0,
        "layout_fn": alazemi_triband_layout,
        "var_meta": ALAZEMI_TRIBAND_VAR_META,
        "eval_fn": evaluate_alazemi_triband_2025,
        "candidates": [dict(ALAZEMI_TRIBAND_PAPER_CAND)],
        "has_farfield": False,
        "physics_tuning_rules": [
            "1.5 GHz band: lengthen shorted stubs l11_mm/l12_mm if S11 notch > 1.5 GHz (shorten if < 1.5 GHz); hold l11/l12 fixed once 1.5 GHz S11/S21 pass.",
            "2.4 GHz band: l7_mm..l10_mm govern 2.4 GHz match/split/phase (preserve if 2.4 GHz metrics pass).",
            "4.2 GHz band: shortening open stubs l5_mm/l6_mm increases S41-S31 (dB); lengthening decreases S41-S31 (dB). First-stage series trunks l3_mm/l4_mm shift the 4.2 GHz S11 match pole (lengthen +0.3-0.5 mm if 4.2 GHz Z11 is capacitive / S11 notch > 4.35 GHz). Widening w1_mm (+0.1 mm) lowers Zm2 and reduces S41-S31 across bands.",
        ],
        "hypothesis_templates": [
            ("H_buf_1p5g", "shorted_end_buffer_stubs", ["l11_mm", "l12_mm"], "low_band_shorted_susceptance_detuning", "1.5 GHz 低频段反射零点、隔离与功分平衡主要由末端接地短路枝节 l11_mm/l12_mm 控制"),
            ("H_buf_2p4g", "second_stage_series_and_open_stubs", ["l7_mm", "l8_mm", "l9_mm", "l10_mm"], "mid_band_series_stub_balance", "2.4 GHz 中频段端口匹配与不等幅比/相位差决定于二级串联纵段 l7/l8 与开路支节 l9/l10"),
            ("H_buf_4p2g", "first_stage_series_and_open_stubs", ["l3_mm", "l4_mm", "l5_mm", "l6_mm"], "high_band_first_stage_detuning", "4.2 GHz 高频段 6.02 dB 功分比、60° 相位差及 S11/S21 零点受一级支节 l3–l6 支配"),
        ],
    },
    "paper_yang_tmtt2025_wr34_fdc_5_4_v4": {
        "device_id": "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
        "family_id": "paper_repro_wr34_fdc_waveguide_filter",
        "topology": "yang_tmtt2025_wr34_fdc_5_4_v4",
        "design_name": "Yang2025_WR34_FDC54_V4",
        "category": "ieee_paper",
        "title": "IEEE TMTT 2025 (Yang) 25 GHz WR34 5 阶 4 传输零点偏心螺钉频率线性耦合波导滤波器 (2 端口)",
        "n_ports": 2,
        "band_ghz": [24.0, 26.0],
        "target_band_ghz": [24.85, 25.15],
        "freq_cfg": (25.0, 24.0, 26.0, 401),
        "substrate_key": "WR34_VACUUM",
        "s11_limit_db": -15.0,
        "grid_mm": 0.1,
        "dfm_min_trace_mm": 0.15,
        "dfm_min_gap_mm": 0.15,
        "max_delta_s": 0.01,
        "max_passes": 24,
        "adaptive_freqs_ghz": [24.85, 25.00, 25.15],
        "custom_3d_builder": yang_wr34_fdc_5_4_custom_3d_builder,
        "touchstone_renormalize": False,
        "is_waveguide_cavity": True,
        "layout_fn": None,
        "var_meta": YANG_WR34_VAR_META,
        "eval_fn": evaluate_yang_wr34_fdc_2025,
        "candidates": [dict(YANG_WR34_PAPER_CAND)],
        "has_farfield": False,
        "physics_tuning_rules": [
            "Cavity lengths lc1_mm..lc5_mm center the 25.0 GHz TE102 passband (~1/L).",
            "Off-center FDC screw heights h_12_mm..h_45_mm set upper/lower stopband transmission zeros and skirt symmetry.",
            "Lateral offsets off_*_mm control coupling magnitudes and external Q for passband return-loss poles.",
        ],
        "hypothesis_templates": [
            ("H_cav_te102", "five_wr34_te102_cavities", ["lc1_mm", "lc2_mm", "lc3_mm", "lc4_mm", "lc5_mm"], "te102_dispersive_cavity_detuning", "24.85–25.15 GHz 通带中心偏移与双边回损极点分布由 WR34 TE102 五腔物理长度 lc1..lc5 决定"),
            ("H_fdc_tz_screws", "offcenter_fdc_coupling_screws", ["h_12_mm", "h_23_mm", "h_34_mm", "h_45_mm"], "fdc_transmission_zero_asymmetry", "上下阻带各两枚传输零点 (-j3/-j2/+j2/+j3) 的频点与阻带抑制深度受偏心螺钉插入高度 h_12..h_45 控制"),
            ("H_coup_offset", "io_pins_and_screw_lateral_offsets", ["off_01_mm", "off_12_mm", "off_23_mm", "off_34_mm", "off_45_mm", "off_5l_mm"], "external_q_and_coupling_slope", "端口外部 Q 值、带边回损匹配深度与 FDC 耦合斜率由定位销及螺钉横向偏心距 off_* 调控"),
        ],
    },
}

M4_DEVICE_ORDER = list(M4_NON_ARRAY_DEVICES.keys())


def _dry_check_yang_wr34(p: dict[str, float]) -> None:
    """Validate 3D physical clearances for WR34 5-pole 4-TZ waveguide cavity posts and screws."""
    a_half = 0.5 * float(p["a_mm"])
    b_val = float(p["b_mm"])
    l_io = float(p["l_io_mm"])
    r_pin = 0.5 * float(p["d_pin_mm"])
    r_scr = 0.5 * float(p["d_screw_mm"])
    if l_io <= 1.0:
        raise ValueError(f"WR34 l_io_mm={l_io} must exceed 1.0 mm")
    for idx in range(1, 6):
        lc = float(p[f"lc{idx}_mm"])
        if not (5.0 <= lc <= 40.0):
            raise ValueError(f"WR34 cavity length lc{idx}_mm={lc} out of [5.0, 40.0] mm")
    for pname, off_key, rad, h_val in (
        ("K01", "off_01_mm", r_pin, b_val),
        ("K5L", "off_5l_mm", r_pin, b_val),
        ("K12", "off_12_mm", r_scr, float(p["h_12_mm"])),
        ("K23", "off_23_mm", r_scr, float(p["h_23_mm"])),
        ("K34", "off_34_mm", r_scr, float(p["h_34_mm"])),
        ("K45", "off_45_mm", r_scr, float(p["h_45_mm"])),
    ):
        off = float(p[off_key])
        if off + rad >= a_half - 0.05 or off - rad <= -a_half + 0.05:
            raise ValueError(f"WR34 post {pname} sidewall clearance violated: off={off}, r={rad}, a/2={a_half}")
        if pname.startswith("K1") or pname.startswith("K2") or pname.startswith("K3") or pname.startswith("K4"):
            if not (0.2 <= h_val <= b_val - 0.1):
                raise ValueError(f"WR34 screw {pname} height={h_val} out of [0.2, {b_val - 0.1:.3f}] mm")


M4_NON_ARRAY_DEVICES["paper_yang_tmtt2025_wr34_fdc_5_4_v4"]["custom_dry_check_fn"] = _dry_check_yang_wr34


def resolve_m4_work_dir(work_root: Path | str | None = None) -> Path:
    if work_root is not None:
        p = Path(work_root)
    else:
        p = Path(os.environ.get("RF_SOLVER_WORK_DIR") or DEFAULT_M4_WORK_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def resolve_m4_archive_dir(
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    archive_root: str | Path | None = None,
) -> Path | None:
    if archive_dir is not None:
        p = Path(archive_dir)
        if not p.is_absolute():
            p = ROOT / p
        return p.resolve()
    if device_id is None:
        return None
    root = Path(archive_root).resolve() if archive_root is not None else DEFAULT_M4_ARCHIVE_ROOT.resolve()
    return root / device_id


def _blind_allowed_roots() -> tuple[Path, ...]:
    """Return allowed blind-sandbox roots; fail closed if RF_BLIND_CASE_ROOT is unset."""
    case_env = os.environ.get("RF_BLIND_CASE_ROOT", "").strip()
    trial_env = os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip()
    if not case_env:
        raise ValueError("RF_BLIND_CASE_ROOT is required when RF_BLIND_SANDBOX=1")
    roots: list[Path] = []
    for raw in (case_env, trial_env) if trial_env else (case_env,):
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        roots.append(p.resolve())
    return tuple(roots)


def _validate_artifact_path_in_sandbox(path: Path) -> Path:
    """Enforce that resolved artifact files (.aedt/.sNp/convergence.prop/json) stay inside blind sandbox roots."""
    resolved = path.resolve()
    if os.environ.get("RF_BLIND_SANDBOX") == "1":
        allowed_roots = _blind_allowed_roots()
        if not any(resolved.is_relative_to(r) for r in allowed_roots):
            raise ValueError("artifact path outside blind sandbox")
    return resolved


def validate_archive_dir_in_runs(archive_dir: str | Path) -> Path:
    """Resolve an archive directory and verify it lies inside runs/rf_agent (or blind sandbox roots when active)."""
    p = Path(archive_dir)
    if not p.is_absolute():
        p = ROOT / p
    resolved = p.resolve()
    if os.environ.get("RF_BLIND_SANDBOX") == "1":
        allowed_roots = _blind_allowed_roots()
        if not any(resolved.is_relative_to(r) for r in allowed_roots):
            raise ValueError("archive_dir outside blind sandbox")
        return resolved
    allowed_root = (ROOT / "runs" / "rf_agent").resolve()
    if not resolved.is_relative_to(allowed_root):
        raise ValueError("archive_dir must reside under runs/rf_agent")
    return resolved


def _infer_spec_by_nports(n_ports: int, device_id: str | None) -> dict[str, Any] | None:
    if device_id and device_id in M4_NON_ARRAY_DEVICES:
        return M4_NON_ARRAY_DEVICES[device_id]
    return None


def _score_partial_muntoni_s11(ts: dict[str, Any]) -> dict[str, Any]:
    f = ts["freqs_ghz"]
    s11 = [20.0 * math.log10(max(abs(z), 1e-15)) for z in ts["S"][:, 0, 0]]
    # Longest contiguous S11 <= -10 dB segment inside [1.8, 3.3] GHz (avoids spanning isolated points)
    bw_s11_mhz_span = 0.0
    run_freqs: list[float] = []
    for i in range(len(f)):
        fi = float(f[i])
        if 1.8 <= fi <= 3.3 and s11[i] <= -10.0:
            run_freqs.append(fi)
        else:
            if len(run_freqs) >= 2:
                bw_s11_mhz_span = max(bw_s11_mhz_span, run_freqs[-1] - run_freqs[0])
            run_freqs = []
    if len(run_freqs) >= 2:
        bw_s11_mhz_span = max(bw_s11_mhz_span, run_freqs[-1] - run_freqs[0])
    bw_s11_pct = 100.0 * bw_s11_mhz_span / 2.55
    i26 = min(range(len(f)), key=lambda i: abs(float(f[i]) - 2.6))
    rows = [
        {"metric": "s11_2p6_db", "worst_value": float(s11[i26]), "worst_frequency_ghz": float(f[i26]), "threshold": -12.0, "unit": "dB", "passed": bool(s11[i26] <= -12.0), "violation": float(max(0.0, s11[i26] - (-12.0)))},
        {"metric": "s11_10db_fbw_pct", "worst_value": float(bw_s11_pct), "worst_frequency_ghz": 2.55, "threshold": 22.0, "unit": "%", "passed": bool(bw_s11_pct >= 22.0), "violation": float(max(0.0, 22.0 - bw_s11_pct))},
        {"metric": "min_axial_ratio_db", "worst_value": None, "worst_frequency_ghz": None, "threshold": 2.5, "unit": "dB", "passed": None, "status": "UNKNOWN"},
        {"metric": "ar_3db_fbw_pct", "worst_value": None, "worst_frequency_ghz": None, "threshold": 16.0, "unit": "%", "passed": None, "status": "UNKNOWN"},
        {"metric": "peak_broadside_gain_dbi", "worst_value": None, "worst_frequency_ghz": None, "threshold": 7.2, "unit": "dBi", "passed": None, "status": "UNKNOWN"},
    ]
    return {
        "evaluation_band_ghz": [2.15, 3.03],
        "all_constraints_passed": False,
        "has_unknown_metrics": True,
        "metrics": rows,
        "pvs": None,
    }


def _enforce_m1_payload_budget(payload: dict[str, Any], budget_bytes: int) -> dict[str, Any]:
    """Ensure M1 JSON payload strictly respects ASCII byte budget without dropping verdicts or provenance."""
    def _size() -> int:
        return len(json.dumps(payload, ensure_ascii=True))

    if _size() < budget_bytes:
        return payload

    # Stage 1: truncate user-supplied domain_knowledge_notes text
    for max_len in (120, 48, 0):
        for note in payload.get("domain_knowledge_notes") or []:
            if isinstance(note, dict) and isinstance(note.get("text"), str) and len(note["text"]) > max_len:
                note["text"] = "[truncated]" if max_len == 0 else (note["text"][:max_len] + "...")
                note["truncated"] = True
        if _size() < budget_bytes:
            return payload

    # Stage 2a: compact non-essential diagnostic detail while preserving tightest_metric & current_parameters
    diag = payload.get("engineering_diagnostics")
    if isinstance(diag, dict):
        pr = diag.get("physics_reduction_brief")
        if isinstance(pr, dict) and len(pr) > 2:
            diag["physics_reduction_brief"] = {
                k: pr[k]
                for k in ("warm_start_length_scale_hint", "lossiest_mode")
                if k in pr
            }
            if _size() < budget_bytes:
                return payload
        for drop_k in ("per_port_worst_rl_db", "band_checkpoints", "dfm", "non_mm_units"):
            diag.pop(drop_k, None)
            if _size() < budget_bytes:
                return payload

    # Stage 2b: compact evidence fact detail strings BEFORE dropping tightest_metric or current_parameters
    for f in payload.get("evidence_facts") or []:
        if isinstance(f, dict) and isinstance(f.get("detail"), str) and len(f["detail"]) > 40:
            f["detail"] = f["detail"][:37] + "..."
    if _size() < budget_bytes:
        return payload
    for f in payload.get("evidence_facts") or []:
        if isinstance(f, dict):
            f.pop("detail", None)
    if _size() < budget_bytes:
        return payload

    # Stage 2c: only if still over budget, drop tightest_metric / truncate current_parameters / compact sweep_features
    if isinstance(diag, dict):
        diag.pop("tightest_metric", None)
        if _size() < budget_bytes:
            return payload
        cp = diag.get("current_parameters")
        if isinstance(cp, dict) and len(cp) > 4:
            diag["current_parameters"] = {"_truncated_count": len(cp)}
            if _size() < budget_bytes:
                return payload
        sf = diag.get("sweep_features")
        if isinstance(sf, dict) and sf:
            diag["sweep_features"] = {k: sf[k] for k in ("observed_passband_center_ghz", "target_center_ghz") if k in sf}
            if _size() < budget_bytes:
                return payload

    # Stage 3: strip optional per-metric metadata if still needed

    sc = payload.get("spec_compliance")
    if isinstance(sc, dict):
        for row in sc.get("metrics") or []:
            if isinstance(row, dict):
                for opt_k in ("unit", "threshold", "violation", "worst_frequency_ghz"):
                    row.pop(opt_k, None)
            if _size() < budget_bytes:
                return payload
    return payload


def m1_validity_gate(
    *,
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    touchstone_path: str | Path | None = None,
    aedt_path: str | Path | None = None,
    max_delta_s: float = 0.02,
    knowledge_notes: list[str] | None = None,
    require_3d_audit: bool = True,
    custom_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """M1 Three-Layer Failure Understanding Gate.

    Strictly separates model_validity, physical_consistency, and spec_compliance,
    emitting numbered evidence facts (F1..Fn) and keeping domain knowledge strictly
    as interpretive aid (never proof of cause). Never converts UNKNOWN into PASS.
    Supports generic/staged archives via ``device_id=None`` with optional ``custom_spec``.
    """
    if device_id is None and archive_dir is None and touchstone_path is None:
        raise ValueError("Provide at least one of device_id, archive_dir, or touchstone_path")
    if device_id is not None and device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")

    arch = resolve_m4_archive_dir(device_id, archive_dir)
    spec = M4_NON_ARRAY_DEVICES.get(device_id) if device_id else None

    ev_data: dict[str, Any] = {}
    metrics_data: dict[str, Any] = {}
    audit3d_data: dict[str, Any] = {}
    conv_data: dict[str, Any] = {}
    ff_data: dict[str, Any] | None = None

    dv_data: dict[str, Any] = {}
    if arch is not None:
        ev_file = arch / "evidence.json"
        if ev_file.is_file():
            ev_data = json.loads(_validate_artifact_path_in_sandbox(ev_file).read_text(encoding="utf-8-sig"))
        mt_file = arch / "metrics.json"
        if mt_file.is_file():
            metrics_data = json.loads(_validate_artifact_path_in_sandbox(mt_file).read_text(encoding="utf-8-sig"))
        a3_file: Path | None = arch / "audit_3d" / "audit_3d.json"
        if os.environ.get("RF_BLIND_SANDBOX") == "1" and os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip():
            scoped_root = Path(os.environ["RF_BLIND_TRIAL_ROOT"])
            if not scoped_root.is_absolute():
                scoped_root = ROOT / scoped_root
            scoped_a3 = scoped_root.resolve() / "audit" / arch.name / "audit_3d.json"
            if scoped_a3.is_file():
                a3_file = scoped_a3
            elif os.environ.get("RF_BLIND_REQUIRE_SCOPED_AUDIT") == "1":
                a3_file = None
        if a3_file is not None and a3_file.is_file():
            audit3d_data = json.loads(_validate_artifact_path_in_sandbox(a3_file).read_text(encoding="utf-8-sig"))
        conv_file = arch / "convergence.prop"
        if conv_file.is_file():
            conv_data = _parse_convergence(_validate_artifact_path_in_sandbox(conv_file))
            conv_data["file"] = str(conv_file.resolve())
        elif isinstance(ev_data.get("convergence"), dict):
            conv_data = dict(ev_data["convergence"])
            if conv_data.get("file"):
                _validate_artifact_path_in_sandbox(Path(conv_data["file"]))
        ff_file = arch / "far_field_summary.json"
        if ff_file.is_file():
            ff_data = json.loads(_validate_artifact_path_in_sandbox(ff_file).read_text(encoding="utf-8-sig"))
        pf_file = arch / "preflight.json"
        pf_data = json.loads(_validate_artifact_path_in_sandbox(pf_file).read_text(encoding="utf-8-sig")) if pf_file.is_file() else {}
        dv_file = arch / "design_variables.json"
        if dv_file.is_file():
            dv_data = json.loads(_validate_artifact_path_in_sandbox(dv_file).read_text(encoding="utf-8-sig"))
    else:
        pf_data = {}

    # Resolve model (.aedt) and touchstone (.sNp)
    resolved_aedt: Path | None = _validate_artifact_path_in_sandbox(Path(aedt_path)) if aedt_path else None
    if resolved_aedt is None and ev_data.get("model_path"):
        resolved_aedt = _validate_artifact_path_in_sandbox(Path(ev_data["model_path"]))
    if resolved_aedt is None and arch is not None:
        cand = [p for p in sorted(arch.glob("*.aedt")) if p.is_file()]
        if cand:
            resolved_aedt = _validate_artifact_path_in_sandbox(cand[0])

    resolved_ts: Path | None = _validate_artifact_path_in_sandbox(Path(touchstone_path)) if touchstone_path else None
    if resolved_ts is None and ev_data.get("touchstone_path"):
        resolved_ts = _validate_artifact_path_in_sandbox(Path(ev_data["touchstone_path"]))
    if resolved_ts is None and arch is not None:
        cand_ts = [p for p in sorted(arch.glob("*.s*p")) if p.is_file() and re.search(r"\.s\d+p$", p.name, re.I)]
        if cand_ts:
            resolved_ts = _validate_artifact_path_in_sandbox(cand_ts[0])

    model_exists = bool(resolved_aedt and resolved_aedt.is_file())
    ts_exists = bool(resolved_ts and resolved_ts.is_file())
    actual_aedt_sha = sha256_file(resolved_aedt) if model_exists and resolved_aedt is not None else None
    actual_ts_sha = sha256_file(resolved_ts) if ts_exists and resolved_ts is not None else None

    expected_aedt_sha = ev_data.get("model_sha256")
    expected_ts_sha = ev_data.get("touchstone_sha256")
    if not model_exists or not ts_exists:
        sha_status = "FAIL"
    elif expected_aedt_sha and expected_ts_sha:
        sha_status = (
            "PASS"
            if (actual_aedt_sha == expected_aedt_sha and actual_ts_sha == expected_ts_sha)
            else "FAIL"
        )
    else:
        sha_status = "UNKNOWN"

    facts: list[dict[str, Any]] = []
    f_idx = 1

    def _add_fact(layer: str, key: str, value: Any, status: str, detail: str) -> str:
        nonlocal f_idx
        fid = f"F{f_idx}"
        f_idx += 1
        facts.append(
            {
                "fact_id": fid,
                "layer": layer,
                "key": key,
                "value": value,
                "status": status,
                "verified": status in ("PASS", "FAIL"),
                "detail": detail,
            }
        )
        return fid

    _add_fact(
        "model_validity",
        "artifacts_present",
        {
            "aedt": resolved_aedt.name if resolved_aedt else None,
            "ts": resolved_ts.name if resolved_ts else None,
            "aedt_sha16": actual_aedt_sha[:16] if actual_aedt_sha else None,
            "ts_sha16": actual_ts_sha[:16] if actual_ts_sha else None,
        },
        "PASS" if (model_exists and ts_exists) else "FAIL",
        f"model={model_exists}, ts={ts_exists}, sha={sha_status}",
    )

    # Parse touchstone
    ts_parsed: dict[str, Any] | None = None
    ts_error: str | None = None
    if ts_exists and resolved_ts is not None:
        try:
            n_ports_exp = spec["n_ports"] if spec else None
            ts_parsed = parse_touchstone(resolved_ts, n_ports=n_ports_exp)
        except Exception as exc:
            ts_error = f"{type(exc).__name__}: {exc}"

    # Convergence gate (honor stricter device target when max_delta_s uses default 0.02)
    effective_delta_limit = float(max_delta_s)
    if spec and spec.get("max_delta_s") is not None:
        effective_delta_limit = min(effective_delta_limit, float(spec["max_delta_s"]))
    if not conv_data:
        conv_status = "UNKNOWN"
        conv_detail = "Missing convergence.prop or convergence summary; cannot verify convergence."
    else:
        ds = conv_data.get("delta_s")
        conv_flag = bool(conv_data.get("converged") is True)
        gate_flag = bool(conv_data.get("gate_passed", False))
        target_val = float(conv_data.get("target") or effective_delta_limit)
        eff_limit = min(effective_delta_limit, target_val)
        delta_ok = ds is not None and float(ds) <= eff_limit
        conv_status = "PASS" if (conv_flag and delta_ok and (gate_flag or conv_data.get("consecutive", 0) >= 2)) else "FAIL"
        conv_detail = f"converged={conv_flag}, delta_s={ds}, limit={eff_limit}, passes={conv_data.get('passes')}"
    _add_fact(
        "model_validity",
        "convergence_gate",
        {"converged": conv_data.get("converged"), "passes": conv_data.get("passes"), "delta_s": conv_data.get("delta_s")} if conv_data else None,
        conv_status,
        conv_detail,
    )

    # Port mapping check
    if ts_parsed is None:
        port_status = "FAIL" if ts_exists else "UNKNOWN"
        port_detail = ts_error or "Touchstone missing"
    elif spec is not None:
        expected_ports = [f"P{i}" for i in range(1, spec["n_ports"] + 1)]
        if not ts_parsed["port_names"]:
            port_status = "UNKNOWN"
            port_detail = "Touchstone header omitted explicit Port[i] names."
        elif ts_parsed["port_names"] == expected_ports:
            port_status = "PASS"
            port_detail = f"Port mapping matches {expected_ports}."
        else:
            port_status = "FAIL"
            port_detail = f"Port mapping {ts_parsed['port_names']} != expected {expected_ports}."
    else:
        port_status = "PASS" if ts_parsed["n_ports"] >= 1 else "FAIL"
        port_detail = f"Touchstone n_ports={ts_parsed['n_ports']}, names={ts_parsed['port_names']}."
    _add_fact("model_validity", "port_map", ts_parsed["port_names"] if ts_parsed else None, port_status, port_detail)

    # 3D Audit check (strictly UNKNOWN if not yet audited or stale SHA mismatch!)
    if not audit3d_data:
        if require_3d_audit:
            audit3d_status = "UNKNOWN"
            audit3d_detail = "No audit_3d.json found yet; 3D checks unverified."
        else:
            audit3d_status = "SKIPPED_BY_POLICY"
            audit3d_detail = "3D audit skipped by pre-audited parametric builder policy (require_3d_audit=False)."
    elif audit3d_data.get("aedt_sha256") and actual_aedt_sha and str(audit3d_data["aedt_sha256"]) != str(actual_aedt_sha):
        audit3d_status = "UNKNOWN"
        audit3d_detail = "Stale audit_3d.json: aedt_sha256 does not match current .aedt file."
    else:
        audit3d_status = "PASS" if audit3d_data.get("checks_passed") is True else "FAIL"
        mb_checks = audit3d_data.get("mesh_box_checks") or []
        mb_ok = sum(1 for m in mb_checks if isinstance(m, dict) and m.get("z_overlap") and m.get("xy_overlap"))
        audit3d_detail = f"checks_passed={audit3d_data.get('checks_passed')}, mesh_boxes={mb_ok}/{len(mb_checks)}"
    _add_fact("model_validity", "geometry_3d_audit", audit3d_data.get("checks_passed") if audit3d_data else None, audit3d_status, audit3d_detail)

    # Overall model_validity layer
    mv_sub = [
        "PASS" if (model_exists and ts_exists) else "FAIL",
        sha_status,
        conv_status,
        port_status,
        audit3d_status,
    ]
    if "FAIL" in mv_sub:
        mv_status = "FAIL"
    elif "UNKNOWN" in mv_sub:
        mv_status = "UNKNOWN"
    else:
        mv_status = "PASS"

    model_validity = {
        "status": mv_status,
        "checks": {
            "artifacts_present": "PASS" if (model_exists and ts_exists) else "FAIL",
            "sha256_integrity": sha_status,
            "convergence_gate": conv_status,
            "port_map": port_status,
            "geometry_3d_audit": audit3d_status,
        },
        "convergence": {
            "file": Path(conv_data["file"]).name if conv_data.get("file") else None,
            "converged": conv_data.get("converged"),
            "passes": conv_data.get("passes"),
            "delta_s": conv_data.get("delta_s"),
            "target": conv_data.get("target"),
            "gate_passed": conv_data.get("gate_passed"),
        } if conv_data else None,
    }

    # Layer 2: physical_consistency
    if ts_parsed is None:
        pc_status = "FAIL" if ts_exists else "UNKNOWN"
        phys_validity: dict[str, Any] = {"valid": None, "error": ts_error}
        _add_fact("physical_consistency", "touchstone_physics", None, pc_status, f"Cannot evaluate passivity/reciprocity: {ts_error or 'missing touchstone'}")
    else:
        reciprocal_req = ts_parsed["n_ports"] >= 2
        phys_validity = check_physical_validity(ts_parsed, reciprocal=reciprocal_req)
        pc_status = "PASS" if phys_validity["valid"] else "FAIL"
        rec_txt = "NOT_APPLICABLE" if not reciprocal_req else f"{phys_validity['max_reciprocity_err']:.2e}"
        _add_fact(
            "physical_consistency",
            "passivity_and_reciprocity",
            {
                "max_singular_value": round(phys_validity["max_singular_value"], 6),
                "max_reciprocity_err": round(phys_validity["max_reciprocity_err"], 8) if reciprocal_req else None,
            },
            pc_status,
            f"max_sv={phys_validity['max_singular_value']:.5f} (<=1.005), reciprocity={rec_txt}",
        )

    physical_consistency = {
        "status": pc_status,
        "passivity_status": ("PASS" if phys_validity.get("passivity_passed") else "FAIL") if ts_parsed else pc_status,
        "reciprocity_status": (
            "NOT_APPLICABLE" if (ts_parsed and ts_parsed["n_ports"] < 2)
            else (("PASS" if phys_validity.get("reciprocity_passed") else "FAIL") if ts_parsed else pc_status)
        ),
        "details": phys_validity,
    }

    # Layer 3: spec_compliance
    eval_result: dict[str, Any] | None = None
    if ts_parsed is not None and spec is not None:
        eval_fn = spec["eval_fn"]
        if spec.get("has_farfield"):
            if ff_data is not None:
                eval_result = eval_fn(ts_parsed, ff_data)
            else:
                eval_result = _score_partial_muntoni_s11(ts_parsed)
        else:
            eval_result = eval_fn(ts_parsed)
    elif ts_parsed is not None and custom_spec is not None:
        from . import stage_gates

        gate_res = stage_gates.evaluate_gate(ts_parsed, custom_spec)
        converted_rows: list[dict[str, Any]] = []
        for c in gate_res.get("checks", []):
            val = float(c["value"])
            lim = float(c["limit"])
            sense = str(c.get("sense", "max"))
            viol = max(0.0, val - lim) if sense == "max" else max(0.0, lim - val)
            metric_name = str(c["metric"])
            unit = (
                "deg"
                if "deg" in metric_name
                else ("%" if metric_name == "line_z0_ohm" else ("dB" if "_db" in metric_name else ""))
            )
            converted_rows.append(
                {
                    "metric": metric_name,
                    "passed": bool(c["passed"]),
                    "worst_value": val,
                    "worst_frequency_ghz": float(c["frequency_ghz"]),
                    "threshold": lim,
                    "sense": sense,
                    "unit": unit,
                    "violation": round(viol, 4),
                }
            )
        n_chk = len(converted_rows)
        n_ok = sum(1 for r in converted_rows if r["passed"])
        eval_result = {
            "metrics": converted_rows,
            "pvs": round(n_ok / n_chk, 6) if n_chk else None,
            "derived": gate_res.get("derived") or {},
            "evaluation_band_ghz": gate_res.get("band_ghz"),
        }
    elif metrics_data and isinstance(metrics_data.get("metrics"), list):
        eval_result = metrics_data

    if eval_result is None:
        spec_status = "UNKNOWN"
        passing_metrics: list[str] = []
        failing_metrics: list[str] = []
        unknown_metrics: list[str] = []
        rows: list[dict[str, Any]] = []
        _add_fact("spec_compliance", "spec_metrics", None, "UNKNOWN", "Specification evaluation cannot be determined (missing Touchstone or device spec).")
    else:
        rows = []
        passing_metrics = []
        failing_metrics = []
        unknown_metrics = []
        for r in eval_result.get("metrics", []):
            if r.get("passed") is True:
                row_status = "PASS"
                passing_metrics.append(str(r["metric"]))
            elif r.get("passed") is False:
                row_status = "FAIL"
                failing_metrics.append(str(r["metric"]))
            else:
                row_status = "UNKNOWN"
                unknown_metrics.append(str(r["metric"]))
            row_copy = dict(r)
            for num_k in ("worst_value", "worst_frequency_ghz", "threshold", "violation"):
                if isinstance(row_copy.get(num_k), float):
                    row_copy[num_k] = round(row_copy[num_k], 4)
            rows.append(row_copy)
            wv_disp = round(float(r["worst_value"]), 4) if isinstance(r.get("worst_value"), (int, float)) else r.get("worst_value")
            _add_fact(
                "spec_compliance",
                f"metric:{r['metric']}",
                wv_disp,
                row_status,
                f"{r.get('threshold')}{r.get('unit') or ''}@{r.get('worst_frequency_ghz')}G",
            )
        if failing_metrics:
            spec_status = "FAIL"
        elif unknown_metrics or not rows:
            spec_status = "UNKNOWN"
        else:
            spec_status = "PASS"

    spec_compliance = {
        "status": spec_status,
        "all_constraints_passed": True if spec_status == "PASS" else (False if spec_status == "FAIL" else None),
        "pvs": round(float(eval_result["pvs"]), 6) if (eval_result and isinstance(eval_result.get("pvs"), (int, float))) else (eval_result.get("pvs") if eval_result else None),
        "passing_metrics": passing_metrics,
        "failing_metrics": failing_metrics,
        "unknown_metrics": unknown_metrics,
        "metrics": rows,
        "evaluation_band_ghz": (
            eval_result.get("evaluation_band_ghz") or eval_result.get("band_ghz")
            if eval_result
            else (custom_spec.get("band_ghz") if isinstance(custom_spec, dict) else (spec["target_band_ghz"] if spec else None))
        ),
        **({"derived": eval_result["derived"]} if eval_result and eval_result.get("derived") else {}),
    }

    # Gate verdict strictly separates model validity / physical consistency from spec pass/fail
    if mv_status == "FAIL" or pc_status == "FAIL":
        gate_verdict = "INVALID_FAIL"
    elif mv_status == "UNKNOWN" or pc_status == "UNKNOWN" or spec_status == "UNKNOWN":
        gate_verdict = "INVALID_UNKNOWN" if mv_status != "PASS" else "VALID_SPEC_UNKNOWN"
    elif spec_status == "PASS":
        gate_verdict = "VALID_PASS_UNAUDITED" if audit3d_status == "SKIPPED_BY_POLICY" else "VALID_PASS"
    else:
        gate_verdict = "VALID_FAIL_UNAUDITED" if audit3d_status == "SKIPPED_BY_POLICY" else "VALID_FAIL"

    # Compute Touchstone-grounded engineering diagnostics (Z11(f), sweep features, margins, DFM, current parameters)
    eng_diag: dict[str, Any] = {"z11_ohm": None, "sweep_features": None, "tightest_metric": None, "dfm": {}}
    if ts_parsed is not None:
        freqs = ts_parsed["freqs_ghz"]
        s11 = ts_parsed["S"][:, 0, 0]
        z0 = float(ts_parsed.get("z0_ohm", 50.0))
        custom_band = (
            custom_spec.get("band_ghz")
            if isinstance(custom_spec, dict) and isinstance(custom_spec.get("band_ghz"), list) and len(custom_spec["band_ghz"]) == 2
            else None
        )
        lo_t, hi_t = (
            spec["target_band_ghz"]
            if spec
            else ([float(custom_band[0]), float(custom_band[1])] if custom_band else [float(freqs[0]), float(freqs[-1])])
        )
        f0 = (
            float(spec["freq_cfg"][0])
            if spec
            else (
                float(custom_spec["center_ghz"])
                if isinstance(custom_spec, dict) and isinstance(custom_spec.get("center_ghz"), (int, float))
                else (0.5 * (lo_t + hi_t) if custom_band else float(freqs[len(freqs) // 2]))
            )
        )
        i_c = int(min(range(len(freqs)), key=lambda i: abs(float(freqs[i]) - f0)))
        band_idx = [i for i, fv in enumerate(freqs) if lo_t - 1e-6 <= float(fv) <= hi_t + 1e-6] or [i_c]
        i_w = max(band_idx, key=lambda i: abs(s11[i]))

        def _z11(idx: int) -> dict[str, Any]:
            g = complex(s11[idx])
            denom = 1.0 - g
            z = z0 * (1.0 + g) / denom if abs(denom) > 1e-9 else complex(1e6, 0.0)
            hint = "inductive_reactance_pos" if z.imag > 3.0 else ("capacitive_reactance_neg" if z.imag < -3.0 else "near_resonant_reactance")
            return {"freq_ghz": round(float(freqs[idx]), 4), "r_ohm": round(z.real, 2), "x_ohm": round(z.imag, 2), "s11_mag": round(abs(g), 5), "reactance_state": hint}

        eng_diag["z11_ohm"] = {"center": _z11(i_c), "worst_in_band_s11": _z11(i_w)}

        pr_full = compile_first_principle_symptom_vector(
            ts_parsed,
            target_band_ghz=(spec["target_band_ghz"] if spec else ([lo_t, hi_t] if custom_band else None)),
            f0_ghz=f0,
            s11_limit_db=float(spec.get("s11_limit_db", -10.0)) if spec else -10.0,
            target_freqs_ghz=(spec.get("target_freqs_ghz") if spec else None),
            device_id=device_id,
        )
        mba = pr_full.get("matched_band_analysis") or {}

        s11_db_all = [20.0 * math.log10(max(abs(complex(z)), 1e-15)) for z in s11]
        i_s11_min = min(range(len(freqs)), key=lambda i: s11_db_all[i])
        sweep_feat: dict[str, Any] = {
            "s11_min_sweep": {"freq_ghz": round(float(freqs[i_s11_min]), 4), "s11_db": round(float(s11_db_all[i_s11_min]), 3)},
            "target_center_ghz": round(f0, 4),
        }
        if ts_parsed["n_ports"] >= 3:
            obs_fc = float(pr_full["observed_center_ghz"])
            scale_ok = bool(pr_full.get("scale_hint_applicable", True))
            sweep_feat["s11_matched_band_ghz"] = mba.get("selected_matched_band_ghz")
            sweep_feat["truncated_low"] = bool(mba.get("truncated_low", False))
            sweep_feat["truncated_high"] = bool(mba.get("truncated_high", False))
            sweep_feat["multi_band"] = bool(pr_full.get("multi_band", False))
            sweep_feat["scale_hint_applicable"] = scale_ok
            sweep_feat["observed_passband_center_ghz"] = round(obs_fc, 4)
            sweep_feat["center_shift_ghz"] = round(obs_fc - f0, 4) if scale_ok else None
        elif ts_parsed["n_ports"] >= 2:
            s21_db_all = [20.0 * math.log10(max(abs(complex(z)), 1e-15)) for z in ts_parsed["S"][:, 1, 0]]
            i_pk = max(range(len(freqs)), key=lambda i: s21_db_all[i])
            pk_db = float(s21_db_all[i_pk])
            pb_idx = [i for i, val in enumerate(s21_db_all) if val >= pk_db - 3.0]
            pb_lo = float(freqs[pb_idx[0]]) if pb_idx else float(freqs[i_pk])
            pb_hi = float(freqs[pb_idx[-1]]) if pb_idx else float(freqs[i_pk])
            obs_fc = 0.5 * (pb_lo + pb_hi)
            sweep_feat["s21_peak_sweep"] = {"freq_ghz": round(float(freqs[i_pk]), 4), "s21_db": round(pk_db, 3)}
            sweep_feat["passband_3db_ghz"] = [round(pb_lo, 4), round(pb_hi, 4)]
            sweep_feat["observed_passband_center_ghz"] = round(obs_fc, 4)
            sweep_feat["center_shift_ghz"] = round(obs_fc - f0, 4)
        if ts_parsed["n_ports"] >= 4:
            s21_c = 20.0 * math.log10(max(abs(complex(ts_parsed["S"][i_c, 1, 0])), 1e-15))
            s31_c = 20.0 * math.log10(max(abs(complex(ts_parsed["S"][i_c, 2, 0])), 1e-15))
            sweep_feat["in_band_port_balance"] = {
                "freq_ghz": round(float(freqs[i_c]), 4),
                "s21_db": round(s21_c, 3),
                "s31_db": round(s31_c, 3),
                "split_db": round(s21_c - s31_c, 3),
            }
        eng_diag["sweep_features"] = sweep_feat
        eng_diag["band_checkpoints"] = pr_full["band_checkpoints"]
        eng_diag["per_port_worst_rl_db"] = pr_full["per_port_worst_rl_db"]
        if pr_full.get("filter_pole_zero_summary"):
            eng_diag["filter_pole_zero_summary"] = pr_full["filter_pole_zero_summary"]
        eng_diag["physics_reduction_brief"] = compact_physics_brief(pr_full)
    if isinstance(ff_data, dict):
        cp_sw = ff_data.get("cp_freq_sweep") or []
        if isinstance(cp_sw, list) and cp_sw:
            pts = [p for p in cp_sw if isinstance(p, dict) and isinstance(p.get("freq_ghz"), (int, float)) and isinstance(p.get("axial_ratio_db"), (int, float))]
            if pts:
                spts = sorted(pts, key=lambda x: float(x["freq_ghz"]))
                f0_ff = float(spec["freq_cfg"][0]) if spec else 2.6
                pt_min = min(spts, key=lambda x: float(x["axial_ratio_db"]))
                pt_f0 = min(spts, key=lambda x: abs(float(x["freq_ghz"]) - f0_ff))
                best_run: list[float] = []
                cur_run: list[float] = []
                for pt in spts:
                    if float(pt["axial_ratio_db"]) <= 3.0:
                        cur_run.append(float(pt["freq_ghz"]))
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = []
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                ar_band = [round(best_run[0], 4), round(best_run[-1], 4)] if best_run else None
                ar_ctr = round(0.5 * (best_run[0] + best_run[-1]), 4) if best_run else round(float(pt_min["freq_ghz"]), 4)
                ar_ctr_shift_pct = round(100.0 * (ar_ctr - f0_ff) / max(f0_ff, 1e-6), 2)
                ar_valleys: list[dict[str, float]] = []
                n_pts = len(spts)
                for idx_v, pt in enumerate(spts):
                    ar_v = float(pt["axial_ratio_db"])
                    if ar_v >= 4.5:
                        continue
                    prev_ok = True if idx_v == 0 else ar_v <= float(spts[idx_v - 1]["axial_ratio_db"])
                    next_ok = True if idx_v == n_pts - 1 else ar_v <= float(spts[idx_v + 1]["axial_ratio_db"])
                    strict_ok = (idx_v > 0 and ar_v < float(spts[idx_v - 1]["axial_ratio_db"])) or (idx_v < n_pts - 1 and ar_v < float(spts[idx_v + 1]["axial_ratio_db"]))
                    if prev_ok and next_ok and strict_ok:
                        ar_valleys.append({"freq_ghz": round(float(pt["freq_ghz"]), 4), "ar_db": round(ar_v, 3)})
                ff_cp_diag: dict[str, Any] = {
                    "ar_min_db": round(float(pt_min["axial_ratio_db"]), 3),
                    "ar_min_freq_ghz": round(float(pt_min["freq_ghz"]), 4),
                    "ar_at_f0_db": round(float(pt_f0["axial_ratio_db"]), 3),
                    "ar_3db_band_ghz": ar_band,
                    "ar_3db_center_ghz": ar_ctr,
                    "ar_3db_center_shift_pct": ar_ctr_shift_pct,
                    "ar_center_vs_f0_ghz": round(ar_ctr - f0_ff, 4),
                    "ar_valleys_ghz": ar_valleys[:4],
                }
                if len(ar_valleys) >= 2:
                    f_v_lo, f_v_hi = ar_valleys[0]["freq_ghz"], ar_valleys[-1]["freq_ghz"]
                    mid_pts = [p for p in spts if f_v_lo + 1e-6 < float(p["freq_ghz"]) < f_v_hi - 1e-6]
                    if mid_pts:
                        pt_sad = max(mid_pts, key=lambda x: float(x["axial_ratio_db"]))
                        ff_cp_diag["ar_saddle_max_db"] = round(float(pt_sad["axial_ratio_db"]), 3)
                        ff_cp_diag["ar_saddle_freq_ghz"] = round(float(pt_sad["freq_ghz"]), 4)
                if isinstance(ff_data.get("peak_gain_dbi"), (int, float)):
                    ff_cp_diag["peak_gain_dbi"] = round(float(ff_data["peak_gain_dbi"]), 3)
                eng_diag["far_field_cp"] = ff_cp_diag
    if dv_data:
        cur_params = (dv_data.get("geometry_ir") or {}).get("parameters")
        if isinstance(cur_params, dict):
            eng_diag["current_parameters"] = cur_params
    if spec:
        eng_diag["grid_mm"] = spec.get("grid_mm")
        non_mm = {k: meta["unit"] for k, meta in spec["var_meta"].items() if str(meta.get("unit", "mm")).lower() != "mm"}
        if non_mm:
            eng_diag["non_mm_units"] = non_mm
    if spec_compliance["metrics"]:
        _unit_scale = {"deg": 10.0, "db": 1.0, "ghz": 0.2, "%": 5.0}
        scored = []
        for row in spec_compliance["metrics"]:
            val, th = row.get("worst_value"), row.get("threshold")
            if isinstance(val, (int, float)) and isinstance(th, (int, float)):
                # Positive margin = inside limit; negative = violated
                is_fail = row.get("passed") is False
                signed_margin = (-abs(float(row["violation"]))) if is_fail else abs(float(th) - float(val))
                u_key = str(row.get("unit") or "").strip().lower()
                scale = _unit_scale.get(u_key, 1.0)
                norm_sev = (abs(float(row["violation"])) / scale) if is_fail else (-abs(float(th) - float(val)) / scale)
                scored.append((
                    0 if is_fail else 1,
                    -norm_sev if is_fail else signed_margin / scale,
                    {
                        "metric": row["metric"],
                        "margin": round(signed_margin, 4),
                        "unit": row.get("unit"),
                        "freq_ghz": row.get("worst_frequency_ghz"),
                    },
                ))
        if scored:
            scored.sort(key=lambda r: (r[0], r[1]))
            eng_diag["tightest_metric"] = scored[0][2]
    if pf_data:
        pf_sub = pf_data.get("substrate")
        sub_dict = pf_sub if isinstance(pf_sub, dict) else {}
        eng_diag["dfm"] = {
            "substrate": sub_dict.get("name") if isinstance(pf_sub, dict) else pf_sub,
            "h_mm": sub_dict.get("height_mm"),
            "copper_mm": sub_dict.get("copper_thickness_mm"),
            "via_count": len(pf_data.get("vias") or []),
            "resistor_count": len(pf_data.get("resistors") or []),
            "mesh_operations_count": len(pf_data.get("mesh_operations") or []),
        }

    notes_wrapped = [
        {"knowledge_id": f"K-{i}", "text": str(note), "interpretive_aid_only": True, "proof_of_cause": False}
        for i, note in enumerate(knowledge_notes or [], 1)
    ]

    payload = {
        "module": "M1_validity_gate",
        "device_id": device_id,
        "archive_dir": str(arch) if arch else None,
        "gate_verdict": gate_verdict,
        "ready_for_acceptance": bool(
            mv_status == "PASS" and pc_status == "PASS" and spec_status == "PASS" and audit3d_status != "SKIPPED_BY_POLICY"
        ),
        "model_validity": model_validity,
        "physical_consistency": physical_consistency,
        "spec_compliance": spec_compliance,
        "engineering_diagnostics": eng_diag,
        "evidence_facts": facts,
        "domain_knowledge_notes": notes_wrapped,
        "artifacts": {
            "model_path": str(resolved_aedt) if resolved_aedt else None,
            "model_sha256": actual_aedt_sha,
            "touchstone_path": str(resolved_ts) if resolved_ts else None,
            "touchstone_sha256": actual_ts_sha,
        },
    }
    budget_bytes = 7000 if device_id == "wilkinson_1to4_wideband_v4" else 7800
    return _enforce_m1_payload_budget(payload, budget_bytes)


def compare_trial_archives(
    device_id: str,
    baseline_archive_dir: str | Path | None,
    trial_archive_dirs: list[str | Path],
    *,
    require_3d_audit: bool = True,
    sequential_parent: bool = False,
) -> list[dict[str, Any]]:
    """Compare solved trial archives against a baseline archive using M1 gates, .sNp metrics, and design variables."""
    if not trial_archive_dirs:
        return []
    base_m1 = m1_validity_gate(device_id=device_id, archive_dir=baseline_archive_dir, require_3d_audit=require_3d_audit)
    prior_m1: list[dict[str, Any]] = [base_m1]

    comparisons: list[dict[str, Any]] = []
    for idx, tdir in enumerate(trial_archive_dirs, 1):
        t_m1 = m1_validity_gate(device_id=device_id, archive_dir=tdir, require_3d_audit=require_3d_audit)
        t_params = dict((t_m1.get("engineering_diagnostics") or {}).get("current_parameters") or {})
        t_pvs = t_m1["spec_compliance"].get("pvs")
        t_metrics = {r["metric"]: r for r in (t_m1["spec_compliance"].get("metrics") or []) if "metric" in r}
        t_sf = (t_m1.get("engineering_diagnostics") or {}).get("sweep_features") or {}
        t_fc = t_sf.get("observed_passband_center_ghz")

        ref_m1 = base_m1
        if sequential_parent and len(prior_m1) > 1:
            # Prefer the most recent solved node differing in exactly 1 parameter, else immediate parent.
            single_match = None
            for cand_m1 in reversed(prior_m1):
                c_params = dict((cand_m1.get("engineering_diagnostics") or {}).get("current_parameters") or {})
                n_diff = sum(
                    1
                    for k in (set(c_params) | set(t_params))
                    if c_params.get(k) != t_params.get(k)
                )
                if n_diff == 1:
                    single_match = cand_m1
                    break
            ref_m1 = single_match if single_match is not None else prior_m1[-1]

        ref_params = dict((ref_m1.get("engineering_diagnostics") or {}).get("current_parameters") or {})
        ref_pvs = ref_m1["spec_compliance"].get("pvs")
        ref_metrics = {r["metric"]: r for r in (ref_m1["spec_compliance"].get("metrics") or []) if "metric" in r}
        ref_sf = (ref_m1.get("engineering_diagnostics") or {}).get("sweep_features") or {}
        ref_fc = ref_sf.get("observed_passband_center_ghz")

        changed_params: dict[str, dict[str, Any]] = {}
        for k in sorted(set(ref_params) | set(t_params)):
            v0, v1 = ref_params.get(k), t_params.get(k)
            if v0 != v1:
                delta = round(float(v1) - float(v0), 5) if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) else None
                changed_params[k] = {"base": v0, "trial": v1, "delta": delta}

        delta_pvs = (
            round(float(t_pvs) - float(ref_pvs), 6)
            if isinstance(t_pvs, (int, float)) and isinstance(ref_pvs, (int, float))
            else None
        )
        fc_delta = (
            round(float(t_fc) - float(ref_fc), 4)
            if isinstance(t_fc, (int, float)) and isinstance(ref_fc, (int, float))
            else None
        )

        viol_reduction = 0.0
        metric_deltas: dict[str, dict[str, Any]] = {}
        for mname, b_row in ref_metrics.items():
            t_row = t_metrics.get(mname)
            if not t_row:
                continue
            bv, tv = b_row.get("violation"), t_row.get("violation")
            if isinstance(bv, (int, float)) and isinstance(tv, (int, float)):
                viol_reduction += float(bv) - float(tv)
            bw, tw = b_row.get("worst_value"), t_row.get("worst_value")
            if isinstance(bw, (int, float)) and isinstance(tw, (int, float)):
                metric_deltas[mname] = {
                    "base": round(float(bw), 4),
                    "trial": round(float(tw), 4),
                    "delta": round(float(tw) - float(bw), 4),
                }

        base_valid = (
            ref_m1["model_validity"]["status"] == "PASS"
            and ref_m1["physical_consistency"]["status"] == "PASS"
        )
        trial_valid = (
            t_m1["model_validity"]["status"] == "PASS"
            and t_m1["physical_consistency"]["status"] == "PASS"
        )
        trial_converged = bool(
            ((t_m1.get("model_validity") or {}).get("convergence") or {}).get("gate_passed")
        )
        is_single = len(changed_params) == 1
        if not base_valid:
            verdict = "indeterminate"
            sensitivity = "invalid_baseline"
            direction = "unknown"
            reason = "baseline_model_or_physics_not_pass"
        elif not trial_valid:
            verdict = "indeterminate"
            sensitivity = "invalid_trial"
            direction = "unknown"
            reason = "trial_model_or_physics_not_pass"
        elif not changed_params:
            verdict = "indeterminate"
            sensitivity = "none"
            direction = "flat"
            reason = "no_parameter_change_detected"
        elif not is_single:
            verdict = "indeterminate"
            sensitivity = "confounded_multi_variable"
            direction = "improved" if (delta_pvs is not None and delta_pvs > 0.02) else ("degraded" if (delta_pvs is not None and delta_pvs < -0.02) else "flat")
            reason = "multi_variable_perturbation_cannot_isolate_single_cause"
        elif delta_pvs is not None and delta_pvs > 0.02:
            verdict = "matched"
            sensitivity = "sensitive"
            direction = "improved"
            reason = "improved_beyond_hfss_convergence_tolerance"
        elif delta_pvs is not None and delta_pvs < -0.02:
            # A significant PVS drop on a single-variable change demonstrates causal sensitivity
            # in the wrong direction rather than refuting parameter relevance (P1-b).
            verdict = "sensitive"
            sensitivity = "sensitive"
            direction = "degraded"
            reason = "sensitive_parameter_degraded_reverse_direction"
        else:
            verdict = "indeterminate"
            sensitivity = "within_noise"
            direction = "flat"
            reason = "within_hfss_convergence_tolerance"

        comparisons.append(
            {
                "comparison_id": f"CMP{idx}",
                "reference_archive_dir": str(ref_m1.get("archive_dir") or baseline_archive_dir),
                "trial_archive_dir": str(t_m1.get("archive_dir") or tdir),
                "trial_gate_verdict": t_m1["gate_verdict"],
                "trial_valid": bool(trial_valid),
                "trial_converged": bool(trial_converged),
                "trial_parameters": t_params,
                "changed_parameters": changed_params,
                "changed_parameter_names": sorted(changed_params),
                "is_single_variable": is_single,
                "baseline_pvs": ref_pvs,
                "trial_pvs": t_pvs,
                "delta_pvs": delta_pvs,
                "center_shift_delta_ghz": fc_delta,
                "total_violation_reduction": round(viol_reduction, 4),
                "metric_deltas": metric_deltas,
                "verdict": verdict,
                "sensitivity": sensitivity,
                "direction": direction,
                "reason": reason,
                "provenance_verified": bool(
                    ref_m1["artifacts"].get("model_sha256")
                    and ref_m1["artifacts"].get("touchstone_sha256")
                    and t_m1["artifacts"].get("model_sha256")
                    and t_m1["artifacts"].get("touchstone_sha256")
                ),
                "baseline_model_sha256": ref_m1["artifacts"].get("model_sha256"),
                "trial_model_sha256": t_m1["artifacts"].get("model_sha256"),
                "baseline_touchstone_sha256": ref_m1["artifacts"].get("touchstone_sha256"),
                "trial_touchstone_sha256": t_m1["artifacts"].get("touchstone_sha256"),
            }
        )
        prior_m1.append(t_m1)
    return comparisons


def m2_diagnose(
    *,
    device_id: str,
    archive_dir: str | Path | None = None,
    solve_budget: int = 5,
    solves_used: int = 1,
    controlled_comparisons: list[dict[str, Any]] | None = None,
    trial_archive_dirs: list[str | Path] | None = None,
    causal_chains: list[dict[str, Any]] | None = None,
    expected_signs: dict[str, str] | None = None,
    zero_cost_actions: list[dict[str, Any]] | None = None,
    require_3d_audit: bool = True,
    sequential_parent: bool = False,
    grid_mm_override: float | None = None,
) -> dict[str, Any]:
    """M2 Four-Step Predict-Then-Test Diagnostic Loop (Reiter + POPPER).

    1. Hypothesize (competing component-specific causes, zero uncalibrated probabilities)
    2. Register predictions (frozen directional predictions, observables, controlled vars, thresholds)
    3. Verify deterministically (matched / contradicted / not_tested / indeterminate)
    4. Select discriminating test under bounded solve budget; report unresolved hypotheses explicitly
    """
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    if solve_budget < 0 or solves_used < 0:
        raise ValueError("solve_budget and solves_used must be non-negative")

    m1 = m1_validity_gate(device_id=device_id, archive_dir=archive_dir, require_3d_audit=require_3d_audit)
    spec = M4_NON_ARRAY_DEVICES[device_id]
    mv_status = m1["model_validity"]["status"]
    pc_status = m1["physical_consistency"]["status"]
    sc = m1["spec_compliance"]
    failing = list(sc["failing_metrics"])
    passing = list(sc["passing_metrics"])

    # Step 1: Competing component-specific hypotheses (NO probability weights)
    hypotheses: list[dict[str, Any]] = []
    if mv_status != "PASS" or pc_status != "PASS":
        hypotheses.append(
            {
                "hypothesis_id": "H_model_validity",
                "component": "hfss_model_and_mesh_boundary",
                "suspected_parameters": ["adaptive_delta_s", "mesh_boxes_overlap", "solve_inside_copper", "port_map"],
                "mechanism": "model_validity_or_convergence_incomplete",
                "evidence_anchor": [f["fact_id"] for f in m1["evidence_facts"] if f["status"] != "PASS"],
                "status": "active",
            }
        )
    for hid, component, params, mechanism, signature in spec["hypothesis_templates"]:
        hypotheses.append(
            {
                "hypothesis_id": hid,
                "component": component,
                "suspected_parameters": list(params),
                "mechanism": mechanism,
                "observable_signature": signature,
                "status": "active",
            }
        )

    # Step 2: Register falsifiable directional predictions (deterministic, zero probabilities)
    registered_predictions: list[dict[str, Any]] = []
    primary_metric = failing[0] if failing else (passing[0] if passing else "s_param_overall")
    for idx, hyp in enumerate(hypotheses, 1):
        hid = hyp["hypothesis_id"]
        if hid == "H_model_validity":
            registered_predictions.append(
                {
                    "prediction_id": f"P{idx}",
                    "hypothesis_id": hid,
                    "controlled_variable": "geometry_and_convergence_audit",
                    "direction": "reach PASS on model_validity & physical_consistency",
                    "observable": "audit_3d.checks_passed and convergence.delta_s <= max_delta_s",
                    "threshold": "PASS across all M1 Layer 1 & Layer 2 checks",
                    "requires_controlled_perturbation": True,
                }
            )
        else:
            p0 = hyp["suspected_parameters"][0]
            registered_predictions.append(
                {
                    "prediction_id": f"P{idx}",
                    "hypothesis_id": hid,
                    "controlled_variable": p0,
                    "direction": f"single-variable sweep of {p0} isolates shift in {primary_metric} while monitoring unaffected passband metrics",
                    "observable": primary_metric,
                    "threshold": "delta > empirical HFSS convergence noise (|dB| > 0.3 dB or delta_freq > 0.015 GHz)",
                    "requires_controlled_perturbation": True,
                }
            )

    # Step 3: Deterministic verification strictly classified as matched / contradicted / not_tested / indeterminate
    machine_comps = (
        compare_trial_archives(
            device_id,
            archive_dir,
            list(trial_archive_dirs),
            require_3d_audit=require_3d_audit,
            sequential_parent=sequential_parent,
        )
        if trial_archive_dirs
        else []
    )
    machine_by_param: dict[str, dict[str, Any]] = {}
    for comp in machine_comps:
        for pname in comp["changed_parameter_names"]:
            if pname not in machine_by_param or (comp["is_single_variable"] and not machine_by_param[pname]["is_single_variable"]):
                machine_by_param[pname] = comp

    comp_map = {str(c.get("controlled_variable")): c for c in (controlled_comparisons or []) if isinstance(c, dict)}
    verifications: list[dict[str, Any]] = []
    for pred in registered_predictions:
        cvar = pred["controlled_variable"]
        hid = pred["hypothesis_id"]
        archive_verified = False
        if hid == "H_model_validity":
            archive_verified = mv_status == "PASS" and pc_status == "PASS"
            if mv_status == "PASS" and pc_status == "PASS":
                verdict = "matched"
                detail = "M1 model_validity and physical_consistency both PASS."
            elif mv_status == "FAIL" or pc_status == "FAIL":
                verdict = "contradicted"
                detail = f"M1 invalid: model_validity={mv_status}, physical_consistency={pc_status}."
            else:
                verdict = "indeterminate"
                detail = f"M1 incomplete: model_validity={mv_status}, physical_consistency={pc_status}."
        elif cvar in machine_by_param:
            comp = machine_by_param[cvar]
            archive_verified = bool(comp["provenance_verified"])
            p_delta = comp["changed_parameters"][cvar].get("delta")
            if not comp["is_single_variable"]:
                verdict = "indeterminate"
                detail = (
                    f"Machine comparison {comp['comparison_id']} changed multiple parameters "
                    f"({', '.join(comp['changed_parameter_names'])}); multi_variable_aliasing prevents causal attribution for {cvar}."
                )
            else:
                verdict = comp["verdict"]
                detail = f"Machine comparison {comp['comparison_id']} ({comp['reason']}): {cvar} delta={p_delta}, delta_pvs={comp['delta_pvs']}"
        elif cvar in comp_map:
            comp = comp_map[cvar]
            outcome = str(comp.get("verdict", "indeterminate"))
            verdict = outcome if outcome in ("matched", "contradicted", "not_tested", "indeterminate") else "indeterminate"
            detail = str(comp.get("detail", f"Controlled perturbation result on {cvar}.")) + " (self-reported without archive_dir verification)"
        else:
            verdict = "not_tested"
            detail = f"No single-variable controlled HFSS perturbation archived yet for {cvar}; cannot claim causal proof from single baseline."
        verifications.append(
            {
                "prediction_id": pred["prediction_id"],
                "hypothesis_id": hid,
                "classification": verdict,
                "archive_verified": archive_verified,
                "detail": detail,
            }
        )

    surviving = [
        h["hypothesis_id"]
        for h in hypotheses
        if not any(
            v["hypothesis_id"] == h["hypothesis_id"]
            and v["classification"] == "contradicted"
            and v["archive_verified"]
            for v in verifications
        )
    ]
    solves_remaining = max(0, solve_budget - solves_used)

    # Step 4: Discriminating test selection under budget
    if mv_status == "UNKNOWN" and solves_remaining >= 0:
        selected_test = {
            "action": "run_3d_model_audit_no_solve",
            "solve_cost": 0,
            "reason": "Model validity is UNKNOWN; complete independent 3D audit before attributing causes or consuming solve budget.",
        }
    elif mv_status == "FAIL" or pc_status == "FAIL":
        selected_test = {
            "action": "repair_model_validity_before_design_tuning",
            "solve_cost": 1 if solves_remaining >= 1 else 0,
            "reason": "Layer 1/2 validity failed; fix port/mesh/convergence first.",
        }
    elif not failing and sc["status"] == "PASS":
        selected_test = {
            "action": "none_required_all_specs_pass",
            "solve_cost": 0,
            "reason": "All M1 model validity, physical consistency, and spec compliance checks PASS.",
        }
    elif solves_remaining == 0:
        selected_test = {
            "action": "abstain_budget_exhausted",
            "solve_cost": 0,
            "reason": f"Fixed budget exhausted ({solves_used}/{solve_budget}); {len(surviving)} surviving hypotheses remain unresolved.",
        }
    else:
        untested = [v for v in verifications if v["classification"] == "not_tested"]
        target_pred = next((p for p in registered_predictions if untested and p["prediction_id"] == untested[0]["prediction_id"]), registered_predictions[0])
        selected_test = {
            "action": "single_variable_controlled_hfss_perturbation",
            "controlled_variable": target_pred["controlled_variable"],
            "expected_observable": target_pred["observable"],
            "solve_cost": 1,
            "reason": f"Best untested discriminator among {len(surviving)} surviving hypotheses within remaining budget ({solves_remaining}).",
        }

    eng_diag = m1.get("engineering_diagnostics") or {}
    pr_full: dict[str, Any] | None = None
    ts_path_str = (m1.get("artifacts") or {}).get("touchstone_path")
    if ts_path_str and Path(ts_path_str).is_file():
        ts_parsed_m2 = parse_touchstone(Path(ts_path_str))
        pr_full = compile_first_principle_symptom_vector(
            ts_parsed_m2,
            target_band_ghz=spec["target_band_ghz"],
            f0_ghz=float(spec["freq_cfg"][0]),
            s11_limit_db=float(spec.get("s11_limit_db", -10.0)),
            target_freqs_ghz=spec.get("target_freqs_ghz"),
            device_id=device_id,
        )

    jac_res: dict[str, Any] | None = None
    valid_jac_comps = [
        c
        for c in machine_comps
        if c.get("provenance_verified")
        and c.get("trial_pvs") is not None
        and not str(c.get("trial_gate_verdict") or "").startswith("INVALID")
    ]
    base_p_full = _load_archive_params(Path(m1["archive_dir"]) if m1.get("archive_dir") else None, m1)
    if valid_jac_comps:
        pnames = sorted({pn for c in valid_jac_comps for pn in (c.get("changed_parameter_names") or [])})
        base_p = base_p_full
        if not pnames:
            jac_res = None
        elif len(valid_jac_comps) < len(pnames):
            jac_res = {"tool": "tool_9_jacobian_svd", "available": False, "reason": "underdetermined_samples_lt_params"}
        elif all(isinstance(base_p.get(pn), (int, float)) for pn in pnames):
            mname = primary_metric if all(primary_metric in (c.get("metric_deltas") or {}) for c in valid_jac_comps) else "pvs"
            p_rows = [[float(base_p[pn]) for pn in pnames]]
            if mname == "pvs":
                if sc.get("pvs") is None:
                    jac_res = {"tool": "tool_9_jacobian_svd", "available": False, "reason": "missing_baseline_pvs"}
                else:
                    m_rows = [[float(sc["pvs"])]]
                    for comp in valid_jac_comps:
                        tp = comp.get("trial_parameters") or {}
                        p_rows.append([float(tp.get(pn, (comp.get("changed_parameters") or {}).get(pn, {}).get("trial", base_p[pn]))) for pn in pnames])
                        m_rows.append([float(comp["trial_pvs"])])
                    jac_res = jacobian_sensitivity_svd(p_rows, m_rows, pnames, [mname])
            else:
                base_val = float((valid_jac_comps[0].get("metric_deltas") or {})[mname]["base"])
                m_rows = [[base_val]]
                for comp in valid_jac_comps:
                    tp = comp.get("trial_parameters") or {}
                    p_rows.append([float(tp.get(pn, (comp.get("changed_parameters") or {}).get(pn, {}).get("trial", base_p[pn]))) for pn in pnames])
                    m_rows.append([float((comp.get("metric_deltas") or {})[mname]["trial"])])
                jac_res = jacobian_sensitivity_svd(p_rows, m_rows, pnames, [mname])

    mono_res = check_monotonicity_conflict(machine_comps, expected_signs=expected_signs)
    chain_validations = [validate_signed_causal_chain(ch) for ch in (causal_chains or [])]
    effective_grid = float(grid_mm_override) if grid_mm_override is not None else float(spec.get("grid_mm") or 0.1)
    joint_hint = (
        _build_budget_aware_joint_hint(
            device_id,
            spec,
            Path(m1["archive_dir"]) if m1.get("archive_dir") else None,
            m1,
            pr_full,
            effective_grid,
        )
        if sc.get("status") != "PASS" and pr_full is not None
        else None
    )
    m4_routing = m4_route_decision(
        m1_report=m1,
        physics_reduction=pr_full,
        hypotheses=hypotheses,
        verifications=verifications,
        machine_comps=machine_comps,
        solve_budget=solve_budget,
        solves_used=solves_used,
        var_meta=spec.get("var_meta"),
        current_params=base_p_full,
        grid_mm=effective_grid,
        expected_signs=expected_signs,
        zero_cost_actions=zero_cost_actions,
    )
    if (
        m4_routing.get("decision_token") == "RUN_CONTROLLED_TRIAL"
        and isinstance(joint_hint, dict)
        and isinstance(joint_hint.get("parameter_overrides"), dict)
        and joint_hint.get("parameter_overrides")
        and solves_remaining <= 3
    ):
        m4_routing["next_recommended_trial"] = {
            "circuit_level_prediction_unverified_by_hfss": True,
            "status": "candidate_unverified_by_hfss",
            "strategy": "physics_warm_start_joint_repair",
            "recommended_base_archive_dir": joint_hint.get("recommended_base_archive_dir"),
            "parameter_overrides": dict(joint_hint["parameter_overrides"]),
            "rationale": joint_hint.get("rationale"),
        }

    has_verified_evidence = any(
        v["archive_verified"] and v["classification"] in ("matched", "contradicted")
        for v in verifications
        if v["hypothesis_id"] != "H_model_validity"
    )
    if mv_status != "PASS" or pc_status != "PASS":
        uniqueness_proven = False
    elif not failing:
        uniqueness_proven = True
    else:
        uniqueness_proven = (len(surviving) == 1) and has_verified_evidence

    return {
        "module": "M2_predict_then_test_diagnosis",
        "device_id": device_id,
        "m1_gate_verdict": m1["gate_verdict"],
        "passing_metrics": passing,
        "failing_metrics": failing,
        "hypotheses": hypotheses,
        "registered_predictions": registered_predictions,
        "deterministic_verification": verifications,
        "surviving_hypotheses": surviving,
        "unresolved_hypotheses": surviving if (len(surviving) > 1 or bool(failing)) else [],
        "uniqueness_proven": uniqueness_proven,
        "discriminating_test_selection": selected_test,
        "budget": {
            "solve_budget": solve_budget,
            "solves_used": solves_used,
            "solves_remaining": solves_remaining,
        },
        "archive_comparisons": machine_comps,
        "engineering_diagnostics": eng_diag,
        "physics_reduction_brief": eng_diag.get("physics_reduction_brief"),
        "budget_aware_joint_hint": joint_hint,
        "jacobian_sensitivity": jac_res,
        "monotonicity_check": mono_res,
        "causal_chain_validation": chain_validations,
        "m4_routing": m4_routing,
        "artifacts": m1["artifacts"],
    }


def _extract_signed_margins_from_m1(m1_res: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in (m1_res.get("spec_compliance") or {}).get("metrics") or []:
        name = str(row.get("metric") or "")
        if not name:
            continue
        passed = row.get("passed")
        viol = row.get("violation")
        wv, th = row.get("worst_value"), row.get("threshold")
        if passed is False and isinstance(viol, (int, float)) and not isinstance(viol, bool):
            out[name] = round(-abs(float(viol)), 6)
        elif passed is True and isinstance(wv, (int, float)) and isinstance(th, (int, float)):
            out[name] = round(abs(float(wv) - float(th)), 6)
        elif isinstance(wv, (int, float)) and isinstance(th, (int, float)):
            out[name] = round(float(wv) - float(th), 6)
    return out


def _load_archive_params(arch: Path | None, m1_result: dict[str, Any] | None) -> dict[str, Any]:
    """Return full design parameters, falling back to design_variables.json if M1 truncated them."""
    cp = ((m1_result or {}).get("engineering_diagnostics") or {}).get("current_parameters")
    if isinstance(cp, dict) and cp and "_truncated_count" not in cp:
        return dict(cp)
    if arch is not None:
        dv_file = arch / "design_variables.json"
        if dv_file.is_file():
            dv = json.loads(_validate_artifact_path_in_sandbox(dv_file).read_text(encoding="utf-8-sig"))
            raw_p = (dv.get("geometry_ir") or {}).get("parameters")
            if isinstance(raw_p, dict) and raw_p:
                return dict(raw_p)
    return {}


def _snap_bounded_param(val: float, meta: dict[str, Any] | None, default_grid: float) -> float:
    unit = str((meta or {}).get("unit", "mm")).lower()
    step = float((meta or {}).get("grid_mm", 5.0 if unit == "ohm" else default_grid))
    snapped = round(round(float(val) / step) * step, 6)
    bounds = (meta or {}).get("bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
        lo, hi = float(bounds[0]), float(bounds[1])
        snapped = min(hi, max(lo, snapped))
        snapped = round(round(snapped / step) * step, 6)
        if snapped < lo:
            snapped = round(lo, 6)
        elif snapped > hi:
            snapped = round(hi, 6)
    return 0.0 if snapped == 0.0 else snapped


def _build_budget_aware_joint_hint(
    device_id: str,
    spec: dict[str, Any],
    active_arch: Path | None,
    active_m1: dict[str, Any],
    active_phys: dict[str, Any] | None,
    effective_grid: float,
) -> dict[str, Any] | None:
    """Propose an advisory multi-parameter physics jump from the best converged archive under scarce budget."""
    sc = active_m1.get("spec_compliance") or {}
    if sc.get("status") == "PASS" or not isinstance(active_phys, dict):
        return None
    active_params = _load_archive_params(active_arch, active_m1)
    if not isinstance(active_params, dict) or not active_params:
        return None
    var_meta = spec.get("var_meta") or {}
    editable = {
        k for k, v in var_meta.items() if isinstance(v, dict) and v.get("role", "independent") == "independent"
    }
    failing = [str(x).lower() for x in (sc.get("failing_metrics") or [])]
    scale_ok = bool(active_phys.get("scale_hint_applicable", False))
    scale_hint = float(active_phys.get("warm_start_length_scale_hint") or 1.0)
    mba = active_phys.get("matched_band_analysis") or {}
    cps = active_phys.get("band_checkpoints") or []

    overrides: dict[str, float] = {}
    notes: list[str] = []

    # Case 1: Electrical-length frequency shift (with TE10 waveguide dispersion when applicable) + odd-mode resistors
    muntoni_ar_only = (
        device_id == "paper_muntoni_access2024_cp_stacked_v4"
        and not any("s11" in fm for fm in failing)
        and any("ar" in fm or "axial" in fm for fm in failing)
    )
    if scale_ok and abs(scale_hint - 1.0) >= 0.02 and not muntoni_ar_only:
        effective_scale = scale_hint
        disp_note = ""
        sub_key = spec.get("substrate_key")
        sub_obj = SUBSTRATE_PRESETS.get(sub_key) if isinstance(sub_key, str) else None
        wg_w_key = "a_siw_mm" if isinstance(active_params.get("a_siw_mm"), (int, float)) else ("a_mm" if isinstance(active_params.get("a_mm"), (int, float)) else None)
        if wg_w_key is not None and sub_obj is not None:
            a_eff = float(active_params[wg_w_key]) - (0.25 if wg_w_key == "a_siw_mm" else 0.0)
            er_wg = float(sub_obj.er)
            f_obs = float(active_phys.get("observed_center_ghz") or 0.0)
            f_tgt = float(active_phys.get("target_center_ghz") or 0.0)
            if a_eff > 0.5 and er_wg > 0.0 and f_obs > 0.0 and f_tgt > 0.0:
                fc_ghz = 299.792458 / (2.0 * a_eff * math.sqrt(er_wg))
                if 0.0 < fc_ghz < 0.95 * min(f_obs, f_tgt):
                    effective_scale = math.sqrt(f_obs * f_obs - fc_ghz * fc_ghz) / math.sqrt(f_tgt * f_tgt - fc_ghz * fc_ghz)
                    disp_note = f" [TE10 waveguide dispersion fc={fc_ghz:.2f} GHz -> guided scale={effective_scale:.4f}]"
        if device_id == "paper_muntoni_access2024_cp_stacked_v4":
            ff_cp_c1 = ((active_m1.get("engineering_diagnostics") or {}).get("far_field_cp") or {})
            ar_min_f_c1 = ff_cp_c1.get("ar_min_freq_ghz")
            f0_c1 = float((spec.get("freq_cfg") or (2.6,))[0])
            if isinstance(ar_min_f_c1, (int, float)) and float(ar_min_f_c1) > 0.5 and abs(float(ar_min_f_c1) - f0_c1) >= 0.15:
                ar_ratio_c1 = float(ar_min_f_c1) / max(f0_c1, 1e-6)
                effective_scale = min(1.12, max(0.86, 0.5 * (effective_scale + ar_ratio_c1)))
                disp_note += f" [blended S11 + AR min freq {ar_min_f_c1} GHz -> scale={effective_scale:.4f}]"
        primary_hyps = spec.get("hypothesis_templates") or []
        len_candidates: list[str] = []
        for _hid, _comp, hparams, mech, _sig in primary_hyps:
            mlow = str(mech).lower()
            if any(tok in mlow for tok in ("length", "detuning", "cavity", "res", "degenerate", "patch")):
                len_candidates.extend(hparams)
        if not len_candidates and primary_hyps:
            len_candidates = list(primary_hyps[0][2])
        for pname in len_candidates:
            if (
                pname in editable
                and isinstance(active_params.get(pname), (int, float))
                and "taper" not in pname
                and "feed" not in pname
                and not (device_id == "paper_muntoni_access2024_cp_stacked_v4" and pname in ("lc1_mm", "lc2_mm"))
                and any(tok in pname for tok in ("len", "horiz", "cav", "lc", "lp"))
            ):
                cur_v = float(active_params[pname])
                new_v = _snap_bounded_param(cur_v * effective_scale, var_meta.get(pname), effective_grid)
                if abs(new_v - cur_v) > 1e-9:
                    overrides[pname] = new_v
        if overrides:
            notes.append(
                f"Matched band shifted vs f0 (scale_hint={scale_hint:.4f}{disp_note}); jointly scale electrical-length parameters {sorted(overrides)}."
            )
        if any("iso" in fm for fm in failing):
            res_added: list[str] = []
            for pname in sorted(editable):
                pmeta = var_meta.get(pname) or {}
                if str(pmeta.get("unit", "mm")).lower() == "ohm" and isinstance(active_params.get(pname), (int, float)):
                    cur_r = float(active_params[pname])
                    mult = 1.8 if cur_r < 100.0 else 1.3
                    new_r = _snap_bounded_param(cur_r * mult, pmeta, 5.0)
                    if abs(new_r - cur_r) > 1e-9:
                        overrides[pname] = new_r
                        res_added.append(pname)
            if res_added:
                notes.append(
                    f"Isolation failing simultaneously; scale odd-mode isolation resistors {res_added} orthogonally to even-mode S11 lengths."
                )
        if device_id == "paper_muntoni_access2024_cp_stacked_v4" and any("ar" in fm or "axial" in fm for fm in failing):
            cp_edited: list[str] = []
            cp_targets = (
                ("lp1_mm", "lc1_mm", 0.38, 0.34, 0.44),
                ("lp2_mm", "lc2_mm", 0.29, 0.25, 0.35),
            )
            for lp_k, lc_k, tgt_ratio, lo_r, hi_r in cp_targets:
                if (
                    lc_k in editable
                    and isinstance(active_params.get(lp_k), (int, float))
                    and isinstance(active_params.get(lc_k), (int, float))
                ):
                    lp_ref = float(overrides.get(lp_k, active_params[lp_k]))
                    cur_lc = float(active_params[lc_k])
                    ratio_c = cur_lc / max(lp_ref, 1.0)
                    if ratio_c < lo_r or ratio_c > hi_r:
                        tgt_lc = tgt_ratio * lp_ref
                        step_lc = math.copysign(min(4.0, abs(tgt_lc - cur_lc)), tgt_lc - cur_lc)
                        new_lc = _snap_bounded_param(cur_lc + step_lc, var_meta.get(lc_k), effective_grid)
                        if abs(new_lc - cur_lc) > 1e-9:
                            overrides[lc_k] = new_lc
                            cp_edited.append(lc_k)
            if cp_edited:
                notes.append(f"CP axial ratio failing with off-nominal corner ratio lc/lp; adjust driven/parasitic corner cuts {cp_edited} (lc1/lp1~0.38, lc2/lp2~0.29) for wideband dual-valley CP.")

    # Case 2: 4-port SIW coupler upper-edge TE30 cutoff collapse vs low-edge taper mismatch
    elif device_id == "mmw_28g_siw_coupler_v4" and cps:
        cp_lo = cps[0]
        cp_hi = cps[-1]
        cp_mid = cps[len(cps) // 2]
        if (
            float(cp_hi.get("s11_db", -99.0)) > -10.0
            and bool(mba.get("truncated_low"))
            and "w_coup_mm" in editable
            and isinstance(active_params.get("w_coup_mm"), (int, float))
        ):
            cur_w = float(active_params["w_coup_mm"])
            new_w = _snap_bounded_param(cur_w - 0.7, var_meta.get("w_coup_mm"), effective_grid)
            if abs(new_w - cur_w) > 1e-9:
                overrides["w_coup_mm"] = new_w
                notes.append(
                    f"Upper band edge collapses (S11={cp_hi.get('s11_db')} dB @ {cp_hi.get('f_ghz')} GHz, truncated_low); reduce w_coup_mm to raise higher-order TE30 cutoff above band."
                )
            split_lo = cp_lo.get("split_s21_minus_s31_db")
            if (
                isinstance(split_lo, (int, float))
                and "l_ap_mm" in editable
                and isinstance(active_params.get("l_ap_mm"), (int, float))
            ):
                cur_ap = float(active_params["l_ap_mm"])
                if float(split_lo) > 0.8:
                    delta_ap = min(1.5, max(0.5, _snap_bounded_param(float(split_lo) * 0.6, None, effective_grid)))
                    new_ap = _snap_bounded_param(cur_ap + delta_ap, var_meta.get("l_ap_mm"), effective_grid)
                    if abs(new_ap - cur_ap) > 1e-9:
                        overrides["l_ap_mm"] = new_ap
                        notes.append(f"Under-coupled at low edge (S21-S31={split_lo} dB); lengthen aperture l_ap_mm toward 3 dB split.")
                elif float(split_lo) < -0.8:
                    delta_ap = min(1.5, max(0.5, _snap_bounded_param(abs(float(split_lo)) * 0.6, None, effective_grid)))
                    new_ap = _snap_bounded_param(cur_ap - delta_ap, var_meta.get("l_ap_mm"), effective_grid)
                    if abs(new_ap - cur_ap) > 1e-9:
                        overrides["l_ap_mm"] = new_ap
                        notes.append(f"Over-coupled at low edge (S21-S31={split_lo} dB); shorten aperture l_ap_mm toward 3 dB split.")
        elif (
            float(cp_hi.get("s11_db", 0.0)) <= -14.0
            and (float(cp_lo.get("s11_db", -99.0)) > -15.0 or any("rl" in fm or "iso" in fm for fm in failing))
            and "taper_len_mm" in editable
            and isinstance(active_params.get("taper_len_mm"), (int, float))
        ):
            cur_tap = float(active_params["taper_len_mm"])
            new_tap = _snap_bounded_param(cur_tap + 0.5, var_meta.get("taper_len_mm"), effective_grid)
            if abs(new_tap - cur_tap) > 1e-9:
                overrides["taper_len_mm"] = new_tap
                notes.append(
                    "Upper band edge is matched while 4-port symmetric transition RL/ISO fails; lengthen taper_len_mm."
                )
            split_mid = cp_mid.get("split_s21_minus_s31_db")
            if (
                isinstance(split_mid, (int, float))
                and abs(float(split_mid)) > 0.9
                and "l_ap_mm" in editable
                and isinstance(active_params.get("l_ap_mm"), (int, float))
            ):
                cur_ap = float(active_params["l_ap_mm"])
                step_dir = 1.0 if float(split_mid) > 0 else -1.0
                new_ap = _snap_bounded_param(cur_ap + step_dir * 0.2, var_meta.get("l_ap_mm"), effective_grid)
                if abs(new_ap - cur_ap) > 1e-9:
                    overrides["l_ap_mm"] = new_ap
                    notes.append(f"Jointly trim l_ap_mm by {step_dir * 0.2:+.2f} mm for center S21-S31={split_mid} dB split.")
        elif (
            float(cp_hi.get("s11_db", 0.0)) <= -14.0
            and any(tok in fm for fm in failing for tok in ("imbalance", "balance", "phase", "split"))
            and "l_ap_mm" in editable
            and isinstance(active_params.get("l_ap_mm"), (int, float))
        ):
            splits = [float(c["split_s21_minus_s31_db"]) for c in cps if isinstance(c.get("split_s21_minus_s31_db"), (int, float))]
            mean_split = sum(splits) / len(splits) if splits else 0.0
            split_lo = float(cp_lo.get("split_s21_minus_s31_db", 0.0)) if isinstance(cp_lo.get("split_s21_minus_s31_db"), (int, float)) else 0.0
            cur_ap = float(active_params["l_ap_mm"])
            if mean_split > 0.25 or (split_lo > 0.9 and mean_split >= 0.0):
                delta = min(0.6, max(0.25, _snap_bounded_param(max(mean_split, 0.5 * split_lo) * 0.55, None, effective_grid)))
                new_ap = _snap_bounded_param(cur_ap + delta, var_meta.get("l_ap_mm"), effective_grid)
                if abs(new_ap - cur_ap) > 1e-9:
                    overrides["l_ap_mm"] = new_ap
                    notes.append("Upper-band RL/ISO already pass; hold w_coup_mm fixed (do NOT re-widen toward TE30 cutoff) and lengthen l_ap_mm alone to reduce under-coupling split.")
            elif mean_split < -0.25 or (split_lo < -0.9 and mean_split <= 0.0):
                delta = min(0.6, max(0.25, _snap_bounded_param(max(abs(mean_split), 0.5 * abs(split_lo)) * 0.55, None, effective_grid)))
                new_ap = _snap_bounded_param(cur_ap - delta, var_meta.get("l_ap_mm"), effective_grid)
                if abs(new_ap - cur_ap) > 1e-9:
                    overrides["l_ap_mm"] = new_ap
                    notes.append("Upper-band RL/ISO already pass; hold w_coup_mm fixed (do NOT re-widen toward TE30 cutoff) and shorten l_ap_mm alone to reduce over-coupling split.")

    # Case 3: Multi-band Alazemi 2025 tri-band BLC (1.5 GHz trunk shorted stubs + 4.2 GHz open stubs + 1.5 GHz coupling trim)
    elif device_id == "paper_alazemi_jmw2025_triband_blc_v4" and bool(active_phys.get("multi_band")):
        wf_v = float(active_params.get("wf_mm", 3.4))
        notches = mba.get("per_band_notches") or []
        notch_1p5 = next((n for n in notches if isinstance(n, dict) and abs(float(n.get("target_ghz", 0.0)) - 1.5) < 0.05), None)
        f_notch_15 = float(notch_1p5["nearest_s11_notch_ghz"]) if notch_1p5 else 1.5
        if notch_1p5 and any(m in failing for m in ("s11_1p5g_db", "s21_1p5g_db")) and (
            abs(float(notch_1p5.get("notch_shift_pct", 0.0))) >= 2.0
            or abs(f_notch_15 - 1.5) >= 0.02
        ):
            trunk_specs = (
                ("l11_mm", float(active_params.get("l3_mm", 6.7)) + float(active_params.get("l7_mm", 6.2)) + 2.0 * wf_v + float(active_params.get("l11_mm", 8.9))),
                ("l12_mm", float(active_params.get("l4_mm", 2.5)) + float(active_params.get("l8_mm", 11.3)) + 2.0 * wf_v + float(active_params.get("l12_mm", 9.2))),
            )
            s15_edited: list[str] = []
            for pname, l_trunk in trunk_specs:
                if pname in editable and isinstance(active_params.get(pname), (int, float)):
                    cur_v = float(active_params[pname])
                    delta_stub = min(2.6, max(-2.5, l_trunk * (f_notch_15 - 1.5) / 1.5))
                    new_v = _snap_bounded_param(cur_v + delta_stub, var_meta.get(pname), effective_grid)
                    if abs(new_v - cur_v) > 1e-9:
                        overrides[pname] = new_v
                        s15_edited.append(pname)
            if s15_edited:
                notes.append(f"1.5 GHz notch at {f_notch_15} GHz ({notch_1p5.get('notch_shift_pct'):+.2f}% shift); adjust shorted stubs {s15_edited} via total buffer trunk length.")

        cp_15 = min(cps, key=lambda c: abs(float(c.get("f_ghz", 0.0)) - 1.5)) if cps else None
        if (
            cp_15
            and abs(float(cp_15.get("f_ghz", 0.0)) - 1.5) < 0.2
            and ("kr_err_1p5g_db" in failing or (abs(f_notch_15 - 1.5) <= 0.06 and float(cp_15.get("split_s41_minus_s31_db", 0.0)) > 0.95))
            and "w1_mm" in editable
            and isinstance(active_params.get("w1_mm"), (int, float))
        ):
            split_15 = float(cp_15.get("split_s41_minus_s31_db", 0.0))
            cur_w1 = float(active_params["w1_mm"])
            if split_15 > 0.95:
                step_w1 = 0.2 if split_15 > 1.8 else 0.1
                new_w1 = _snap_bounded_param(cur_w1 + step_w1, var_meta.get("w1_mm"), effective_grid)
                if abs(new_w1 - cur_w1) > 1e-9:
                    overrides["w1_mm"] = new_w1
                    notes.append(f"1.5 GHz split S41-S31={split_15:+.2f} dB (under-coupled across series arm); widen w1_mm ({cur_w1:.1f}->{new_w1:.1f} mm) to lower Zm2 and balance P3/P4.")
            elif split_15 < -0.95:
                new_w1 = _snap_bounded_param(cur_w1 - 0.1, var_meta.get("w1_mm"), effective_grid)
                if abs(new_w1 - cur_w1) > 1e-9:
                    overrides["w1_mm"] = new_w1
                    notes.append(f"1.5 GHz split S41-S31={split_15:+.2f} dB (over-coupled across series arm); narrow w1_mm ({cur_w1:.1f}->{new_w1:.1f} mm) to balance P3/P4.")

        cp_42 = min(cps, key=lambda c: abs(float(c.get("f_ghz", 0.0)) - 4.2)) if cps else None
        if (
            cp_42
            and abs(float(cp_42.get("f_ghz", 0.0)) - 4.2) < 0.2
            and any("4p2g" in fm for fm in failing)
            and isinstance(cp_42.get("phase_s41_minus_s31_deg"), (int, float))
        ):
            ph_42 = float(cp_42["phase_s41_minus_s31_deg"])
            split_42 = float(cp_42.get("split_s41_minus_s31_db", 6.02))
            if abs(ph_42 - 60.0) > 20.0:
                sub_spec = SUBSTRATE_PRESETS[spec["substrate_key"]]
                er_v, h_v = float(sub_spec.er), float(sub_spec.height_mm)
                eps_eff_v = 0.5 * (er_v + 1.0) + 0.5 * (er_v - 1.0) / math.sqrt(1.0 + 12.0 * h_v / max(wf_v, 0.1))
                w_h = wf_v / max(h_v, 0.05)
                dl_oc = 0.412 * h_v * ((eps_eff_v + 0.3) * (w_h + 0.264)) / (max(eps_eff_v - 0.258, 0.1) * (w_h + 0.8))
                l_qw = 299.792458 / (4.0 * 4.2 * math.sqrt(eps_eff_v)) - dl_oc - 0.14 * wf_v
                s42_edited: list[str] = []
                for pname in ("l5_mm", "l6_mm"):
                    if pname in editable and isinstance(active_params.get(pname), (int, float)):
                        cur_v = float(active_params[pname])
                        if abs(cur_v - l_qw) > 0.3:
                            step_d = math.copysign(min(1.5, abs(l_qw - cur_v)), l_qw - cur_v)
                            new_v = _snap_bounded_param(cur_v + step_d, var_meta.get(pname), effective_grid)
                            if abs(new_v - cur_v) > 1e-9:
                                overrides[pname] = new_v
                                s42_edited.append(pname)
                if s42_edited:
                    notes.append(f"4.2 GHz phase {ph_42} deg vs 60 deg target; step open stubs {s42_edited} toward fringing-corrected quarter-wave l_qw={l_qw:.2f} mm.")
            elif ("kr_err_4p2g_db" in failing or "s21_4p2g_db" in failing or ph_42 > 63.0) and split_42 < 5.5:
                cur_w1_val = float(active_params.get("w1_mm", 1.0))
                w1_widened = float(overrides.get("w1_mm", cur_w1_val)) > cur_w1_val + 1e-9
                gap_db = max(0.0, 6.02 - split_42) + (0.4 if w1_widened else 0.0)
                step_down = min(0.6, max(0.2, round(gap_db * 0.25, 1)))
                s42_trim: list[str] = []
                for pname in ("l5_mm", "l6_mm"):
                    if pname in editable and isinstance(active_params.get(pname), (int, float)):
                        cur_v = float(active_params[pname])
                        new_v = _snap_bounded_param(cur_v - step_down, var_meta.get(pname), effective_grid)
                        if abs(new_v - cur_v) > 1e-9:
                            overrides[pname] = new_v
                            s42_trim.append(pname)
                if s42_trim:
                    notes.append(f"4.2 GHz split {split_42} dB < 5.5 dB (ph={ph_42} deg); shorten open stubs {s42_trim} by {step_down:.1f} mm to raise S41-S31 toward 6.02 dB.")
            elif "kr_err_4p2g_db" in failing and split_42 > 7.02:
                step_up = min(0.5, max(0.2, round((split_42 - 6.02) * 0.25, 1)))
                s42_trim_up: list[str] = []
                for pname in ("l5_mm", "l6_mm"):
                    if pname in editable and isinstance(active_params.get(pname), (int, float)):
                        cur_v = float(active_params[pname])
                        new_v = _snap_bounded_param(cur_v + step_up, var_meta.get(pname), effective_grid)
                        if abs(new_v - cur_v) > 1e-9:
                            overrides[pname] = new_v
                            s42_trim_up.append(pname)
                if s42_trim_up:
                    notes.append(f"4.2 GHz split {split_42} dB > 7.02 dB; lengthen open stubs {s42_trim_up} by {step_up:.1f} mm to lower S41-S31 toward 6.02 dB.")
        notch_4p2 = next((n for n in notches if isinstance(n, dict) and abs(float(n.get("target_ghz", 0.0)) - 4.2) < 0.05), None)
        z11_x42 = cp_42.get("z11_x_ohm") if cp_42 else None
        if (
            "s11_4p2g_db" in failing
            and cp_42
            and z11_x42 is not None
            and float(z11_x42) < -8.0
            and notch_4p2
            and float(notch_4p2.get("nearest_s11_notch_ghz", 4.2)) >= 4.35
        ):
            s42_m: list[str] = []
            for pname, dl_m in (("l3_mm", 0.4), ("l4_mm", 0.3)):
                if pname in editable and isinstance(active_params.get(pname), (int, float)):
                    cur_v = float(active_params[pname])
                    new_v = _snap_bounded_param(cur_v + dl_m, var_meta.get(pname), effective_grid)
                    if abs(new_v - cur_v) > 1e-9:
                        overrides[pname] = new_v
                        s42_m.append(pname)
            if s42_m:
                notes.append(
                    f"4.2 GHz S11 capacitive (z11_x={z11_x42} ohm, notch={notch_4p2.get('nearest_s11_notch_ghz')} GHz); lengthen first-stage trunks {s42_m} to align 4.2 GHz match pole."
                )

    # Case 4: Muntoni 1-port stacked CP antenna degenerate-mode AR band/corner repair (when AR fails or AR band shifted vs f0)
    elif device_id == "paper_muntoni_access2024_cp_stacked_v4" and any("ar" in fm or "axial" in fm for fm in failing):
        ff_cp = ((active_m1.get("engineering_diagnostics") or {}).get("far_field_cp") or {})
        ar_ctr_f = ff_cp.get("ar_3db_center_ghz")
        ar_min_f = ff_cp.get("ar_min_freq_ghz")
        ar_min_db = ff_cp.get("ar_min_db")
        ar_band_v = ff_cp.get("ar_3db_band_ghz")
        ar_saddle = ff_cp.get("ar_saddle_max_db")
        f0_m = float((spec.get("freq_cfg") or (2.6,))[0])
        ar_bw_ghz = (
            float(ar_band_v[1]) - float(ar_band_v[0])
            if isinstance(ar_band_v, list) and len(ar_band_v) == 2
            else 0.0
        )
        gentle_band_trim = (
            isinstance(ar_min_db, (int, float))
            and float(ar_min_db) <= 2.5
            and ar_bw_ghz >= 0.25
        )
        has_ar_band = isinstance(ar_band_v, list) and len(ar_band_v) == 2 and isinstance(ar_ctr_f, (int, float))
        ar_ref_f = float(ar_ctr_f) if has_ar_band else ar_min_f
        ar_shift_thresh = 0.08 - 1e-6 if has_ar_band else 0.15 - 1e-6
        if isinstance(ar_ref_f, (int, float)) and abs(float(ar_ref_f) - f0_m) >= ar_shift_thresh:
            raw_ratio = float(ar_ref_f) / max(f0_m, 1e-6)
            lp_scale = min(1.06, max(0.94, 0.5 * (1.0 + raw_ratio))) if gentle_band_trim else min(1.12, max(0.88, raw_ratio))
            lp_ed: list[str] = []
            for lp_k in ("lp1_mm", "lp2_mm"):
                if lp_k in editable and isinstance(active_params.get(lp_k), (int, float)):
                    cur_v = float(active_params[lp_k])
                    new_v = _snap_bounded_param(cur_v * lp_scale, var_meta.get(lp_k), effective_grid)
                    if abs(new_v - cur_v) > 1e-9:
                        overrides[lp_k] = new_v
                        lp_ed.append(lp_k)
            if lp_ed:
                notes.append(
                    f"CP AR 3-dB band center at {ar_ref_f} GHz vs {f0_m} GHz target; scale patch sizes {lp_ed} by {lp_scale:.4f} to center and expand AR<=3 dB bandwidth around {f0_m} GHz."
                )
        if (
            isinstance(ar_saddle, (int, float))
            and float(ar_saddle) > 2.3
            and "hb_mm" in editable
            and isinstance(active_params.get("hb_mm"), (int, float))
            and float(active_params["hb_mm"]) < 15.5
        ):
            cur_hb = float(active_params["hb_mm"])
            hb_step = 1.0 if cur_hb <= 14.0 else 0.5
            new_hb = _snap_bounded_param(min(15.5, cur_hb + hb_step), var_meta.get("hb_mm"), effective_grid)
            if abs(new_hb - cur_hb) > 1e-9:
                overrides["hb_mm"] = new_hb
                notes.append(
                    f"Over-coupled inter-valley AR saddle at {ar_saddle} dB (>2.3 dB); increase hb_mm ({cur_hb}->{new_hb} mm) to relieve stacked-patch over-coupling."
                )
        cp_edited = []
        cp_targets_c4 = (
            ("lp1_mm", "lc1_mm", 0.38, 0.34, 0.44),
            ("lp2_mm", "lc2_mm", 0.29, 0.25, 0.35),
        )
        for lp_k, lc_k, tgt_ratio, lo_r, hi_r in cp_targets_c4:
            if (
                lc_k in editable
                and isinstance(active_params.get(lp_k), (int, float))
                and isinstance(active_params.get(lc_k), (int, float))
            ):
                lp_ref = float(overrides.get(lp_k, active_params[lp_k]))
                cur_lc = float(active_params[lc_k])
                ratio_c = cur_lc / max(lp_ref, 1.0)
                if ratio_c < lo_r or ratio_c > hi_r:
                    tgt_lc = tgt_ratio * lp_ref
                    step_lc = math.copysign(min(4.0, abs(tgt_lc - cur_lc)), tgt_lc - cur_lc)
                    new_lc = _snap_bounded_param(cur_lc + step_lc, var_meta.get(lc_k), effective_grid)
                    if abs(new_lc - cur_lc) > 1e-9:
                        overrides[lc_k] = new_lc
                        cp_edited.append(lc_k)
        if cp_edited:
            notes.append(f"Adjust corner truncations {cp_edited} (lc1/lp1~0.38, lc2/lp2~0.29) for wideband dual-valley CP.")
        if (
            "ar_3db_fbw_pct" in failing
            and isinstance(ar_min_db, (int, float))
            and float(ar_min_db) <= 2.5
            and (ar_saddle is None or float(ar_saddle) <= 1.5)
        ):
            us_notes: list[str] = []
            if (
                "lc1_mm" in editable
                and isinstance(active_params.get("lp1_mm"), (int, float))
                and isinstance(active_params.get("lc1_mm"), (int, float))
            ):
                lp1_ref = float(overrides.get("lp1_mm", active_params["lp1_mm"]))
                cur_lc1 = float(active_params["lc1_mm"])
                if cur_lc1 / max(lp1_ref, 1.0) < 0.36:
                    step_lc1 = min(3.0, max(0.0, 0.38 * lp1_ref - cur_lc1))
                    new_lc1 = _snap_bounded_param(cur_lc1 + step_lc1, var_meta.get("lc1_mm"), effective_grid)
                    if abs(new_lc1 - cur_lc1) > 1e-9:
                        overrides["lc1_mm"] = new_lc1
                        us_notes.append(f"lc1_mm {cur_lc1}->{new_lc1} mm")
            if (
                "lc2_mm" in editable
                and isinstance(active_params.get("lp2_mm"), (int, float))
                and isinstance(active_params.get("lc2_mm"), (int, float))
            ):
                lp2_ref = float(overrides.get("lp2_mm", active_params["lp2_mm"]))
                cur_lc2 = float(active_params["lc2_mm"])
                r2 = cur_lc2 / max(lp2_ref, 1.0)
                if r2 < 0.26 or r2 > 0.34:
                    tgt_lc2 = 0.29 * lp2_ref
                    step_lc2 = math.copysign(min(2.5, abs(tgt_lc2 - cur_lc2)), tgt_lc2 - cur_lc2)
                    new_lc2 = _snap_bounded_param(cur_lc2 + step_lc2, var_meta.get("lc2_mm"), effective_grid)
                    if abs(new_lc2 - cur_lc2) > 1e-9:
                        overrides["lc2_mm"] = new_lc2
                        us_notes.append(f"lc2_mm {cur_lc2}->{new_lc2} mm")
            if (
                "hb_mm" in editable
                and isinstance(active_params.get("hb_mm"), (int, float))
                and float(active_params["hb_mm"]) > 13.5
                and "hb_mm" not in overrides
            ):
                cur_hb_us = float(active_params["hb_mm"])
                hb_drop = 1.0 if cur_hb_us >= 15.0 else 0.5
                new_hb_us = _snap_bounded_param(max(13.5, cur_hb_us - hb_drop), var_meta.get("hb_mm"), effective_grid)
                if abs(new_hb_us - cur_hb_us) > 1e-9:
                    overrides["hb_mm"] = new_hb_us
                    us_notes.append(f"hb_mm {cur_hb_us}->{new_hb_us} mm")
            if us_notes:
                notes.append(
                    f"Single/under-split AR valley (ar_min={ar_min_db} dB, saddle={ar_saddle} dB <= 1.5 dB, AR<=3 dB FBW < 16%): "
                    f"tighten stacked-patch coupling & strengthen CP corner cuts ({', '.join(us_notes)}) to spread dual AR valleys."
                )

    if not overrides:
        return None
    return {
        "advisory_only": True,
        "circuit_level_prediction_unverified_by_hfss": True,
        "recommended_base_archive_dir": str(active_arch) if active_arch else None,
        "parameter_overrides": overrides,
        "rationale": " ".join(notes),
    }


def m2_task_plan_loop(
    device_id: str,
    *,
    archive_dir: str | Path | None = None,
    trial_archive_dirs: list[str | Path] | None = None,
    solve_budget: int = 3,
    solves_used: int | None = None,
    objective: str | None = None,
    require_3d_audit: bool = True,
    sequential_parent: bool = False,
    grid_mm_override: float | None = None,
) -> dict[str, Any]:
    """Run zero-cost RF task decomposition, budgeted plan synthesis, and closed-loop routing."""
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    spec = M4_NON_ARRAY_DEVICES[device_id]
    arch = resolve_m4_archive_dir(device_id, archive_dir)
    if arch is not None:
        arch = validate_archive_dir_in_runs(arch)
    resolved_trials: list[Path] | None = None
    if trial_archive_dirs:
        resolved_trials = [validate_archive_dir_in_runs(p) for p in trial_archive_dirs]
    used_cnt = (len(resolved_trials) if resolved_trials else 0) if solves_used is None else int(solves_used)

    m1 = m1_validity_gate(device_id=device_id, archive_dir=arch, require_3d_audit=require_3d_audit)
    phys: dict[str, Any] | None = None
    ts_parsed: dict[str, Any] | None = None
    physics_status = "OK"
    physics_error: str | None = None
    try:
        if arch is not None:
            ts_parsed, _arch_ts, _ts_path = _load_touchstone_for_archive(device_id, arch, None)
        phys = m1_physics_reduce(device_id=device_id, archive_dir=arch)
    except (FileNotFoundError, ValueError) as exc:
        msg_low = str(exc).lower()
        if "sandbox" not in msg_low and ("touchstone" in msg_low or "missing" in msg_low):
            phys = None
            physics_status = "UNAVAILABLE"
            physics_error = str(exc)[:240]
        else:
            raise
    m2 = m2_diagnose(
        device_id=device_id,
        archive_dir=arch,
        solve_budget=int(solve_budget),
        solves_used=used_cnt,
        trial_archive_dirs=resolved_trials,
        require_3d_audit=require_3d_audit,
        sequential_parent=sequential_parent,
        grid_mm_override=grid_mm_override,
    )
    effective_grid = float(grid_mm_override) if grid_mm_override is not None else float(spec.get("grid_mm") if spec.get("grid_mm") is not None else 0.1)
    base_params_map = _load_archive_params(arch, m1)
    m1_for_plan = m1
    if base_params_map and "_truncated_count" in ((m1.get("engineering_diagnostics") or {}).get("current_parameters") or {}):
        m1_for_plan = dict(m1)
        m1_for_plan["engineering_diagnostics"] = dict(m1.get("engineering_diagnostics") or {}, current_parameters=base_params_map)
    planned = build_rf_task_plan_loop(
        m1_result=m1_for_plan,
        physics_reduction=phys,
        m2_diagnosis=m2,
        var_meta=spec.get("var_meta"),
        grid_mm=effective_grid,
        solve_budget=int(solve_budget),
        solves_used=used_cnt,
        objective=objective,
        physics_status=physics_status,
    )

    # Best converged trial tracking & branching guidance (evaluate convergence+SHA+port+physics without blocking on 3D audit)
    base_pvs_raw = (m1.get("spec_compliance") or {}).get("pvs")
    base_entry: dict[str, Any] = {
        "trial_name": "baseline",
        "archive_dir": str(arch) if arch else None,
        "pvs": float(base_pvs_raw) if isinstance(base_pvs_raw, (int, float)) else None,
        "all_constraints_passed": bool((m1.get("spec_compliance") or {}).get("all_constraints_passed")),
        "converged_and_physically_valid": bool(
            (m1["model_validity"]["checks"].get("convergence_gate") == "PASS")
            and (m1["model_validity"]["checks"].get("sha256_integrity") == "PASS")
            and (m1["model_validity"]["checks"].get("port_map") == "PASS")
            and (m1["physical_consistency"]["status"] == "PASS")
        ),
        "audit_3d_status": m1["model_validity"]["checks"].get("geometry_3d_audit"),
        "failing_metrics": list((m1.get("spec_compliance") or {}).get("failing_metrics") or []),
        "changed_from_baseline": {},
    }
    leaderboard: list[dict[str, Any]] = [base_entry]
    trial_m1_cache: dict[str, dict[str, Any]] = {}
    for tr_dir in resolved_trials or []:
        try:
            tr_m1 = m1_validity_gate(device_id=device_id, archive_dir=tr_dir, require_3d_audit=False)
            tr_checks = (tr_m1.get("model_validity") or {}).get("checks") or {}
            tr_ok = bool(
                tr_checks.get("artifacts_present") == "PASS"
                and tr_checks.get("sha256_integrity") == "PASS"
                and tr_checks.get("convergence_gate") == "PASS"
                and tr_checks.get("port_map") == "PASS"
                and (tr_m1.get("physical_consistency") or {}).get("status") == "PASS"
            )
            tr_pvs = (tr_m1.get("spec_compliance") or {}).get("pvs")
            tr_params = _load_archive_params(tr_dir, tr_m1)
            chg = {
                k: tr_params[k]
                for k in sorted(tr_params)
                if base_params_map.get(k) != tr_params.get(k)
            }
            tr_row = {
                "trial_name": tr_dir.name,
                "archive_dir": str(tr_dir),
                "pvs": float(tr_pvs) if isinstance(tr_pvs, (int, float)) else None,
                "all_constraints_passed": bool((tr_m1.get("spec_compliance") or {}).get("all_constraints_passed")),
                "converged_and_physically_valid": tr_ok,
                "audit_3d_status": tr_checks.get("geometry_3d_audit"),
                "failing_metrics": list((tr_m1.get("spec_compliance") or {}).get("failing_metrics") or []),
                "changed_from_baseline": chg,
            }
            leaderboard.append(tr_row)
            if tr_ok:
                trial_m1_cache[str(tr_dir)] = tr_m1
        except Exception:
            continue

    valid_lb = [r for r in leaderboard if r.get("converged_and_physically_valid") and isinstance(r.get("pvs"), (int, float))]
    best_lb = max(valid_lb, key=lambda r: (float(r["pvs"]), 1 if r.get("all_constraints_passed") else 0)) if valid_lb else base_entry
    best_dir_str = best_lb.get("archive_dir")
    beats_baseline = bool(best_dir_str and arch is not None and best_dir_str != str(arch))

    active_arch = Path(best_dir_str) if (beats_baseline and best_dir_str) else arch
    active_m1 = trial_m1_cache[best_dir_str] if (beats_baseline and best_dir_str in trial_m1_cache) else m1
    active_phys = phys
    if beats_baseline and active_arch is not None:
        try:
            active_phys = m1_physics_reduce(device_id=device_id, archive_dir=active_arch)
        except Exception:
            active_phys = phys

    rem_budget = max(0, int(solve_budget) - int(used_cnt))
    joint_hint: dict[str, Any] | None = None
    if rem_budget > 0 and not best_lb.get("all_constraints_passed"):
        joint_hint = _build_budget_aware_joint_hint(
            device_id,
            spec,
            active_arch,
            active_m1,
            active_phys,
            effective_grid,
        )

    branch_guidance: dict[str, Any] = {
        "recommended_base_archive_dir": best_dir_str,
        "best_trial_name": best_lb.get("trial_name"),
        "best_pvs": best_lb.get("pvs"),
        "beats_baseline": beats_baseline,
        "best_passed_all_constraints": bool(best_lb.get("all_constraints_passed")),
        "audit_3d_policy": "Run rf_m4_submit_audit_3d once on your final best archive; skip 3D audits on intermediate failing trials.",
    }
    if beats_baseline:
        branch_guidance["branching_rule"] = (
            "Use recommended_base_archive_dir as base_archive_dir on your next trial to keep gains instead of resetting to baseline."
        )
    if joint_hint is not None:
        n_jh = len(joint_hint.get("parameter_overrides") or {})
        if n_jh >= 2 and rem_budget <= 3:
            branch_guidance["execution_strategy"] = (
                "Scarce solve budget (<=3): use budget_aware_joint_hint on Trial 1 to fix coupled/orthogonal mechanisms together, then branch from recommended_base_archive_dir for fine-tuning."
            )
        elif n_jh == 1 and beats_baseline:
            branch_guidance["execution_strategy"] = (
                "Branch from recommended_base_archive_dir and apply the single-variable trim in budget_aware_joint_hint while holding already-passing parameters fixed."
            )
    if best_lb.get("all_constraints_passed"):
        branch_guidance["next_step"] = (
            "Best converged archive already passes all electrical constraints; run rf_m4_submit_audit_3d once if audit_3d_status != PASS, then run rf_m3_eval_audit."
        )

    var_meta = spec.get("var_meta") or {}
    editable_params = [
        k for k, v in var_meta.items() if isinstance(v, dict) and v.get("role", "independent") == "independent"
    ]
    editable_set = set(editable_params)

    # Assemble highest-signal actionable keys FIRST so DSH never truncates them
    out: dict[str, Any] = {
        "module": "M2_task_decompose_plan_loop",
        "device_id": device_id,
        "archive_dir": str(arch) if arch else None,
        "m1_gate_verdict": m1["gate_verdict"],
        "physics_status": physics_status,
        "branch_guidance": branch_guidance,
    }
    if joint_hint is not None:
        out["budget_aware_joint_hint"] = joint_hint
    if spec.get("physics_tuning_rules"):
        out["physics_tuning_rules"] = list(spec["physics_tuning_rules"])
    if active_m1 is not None:
        active_diag = active_m1.get("engineering_diagnostics") or {}
        active_full_p = _load_archive_params(active_arch, active_m1)
        active_edit_p = {k: active_full_p[k] for k in editable_params if k in active_full_p} or active_full_p
        raw_mba = (active_phys or {}).get("matched_band_analysis")
        slim_mba: dict[str, Any] | None = None
        if isinstance(raw_mba, dict):
            keep_mba = (
                "center_method", "selected_matched_band_ghz", "truncated_low", "truncated_high",
                "unmatched_edge", "multi_band", "scale_hint_applicable", "per_band_notches", "frequency_shift_note",
            )
            slim_mba = {k: raw_mba[k] for k in keep_mba if k in raw_mba and raw_mba[k] is not None}
            if not slim_mba.get("selected_matched_band_ghz") and not slim_mba.get("per_band_notches") and "s11_matched_runs_ghz" in raw_mba:
                slim_mba["s11_matched_runs_ghz"] = raw_mba["s11_matched_runs_ghz"]
        active_best_diag: dict[str, Any] = {
            "archive_dir": str(active_arch) if active_arch else None,
            "pvs": (active_m1.get("spec_compliance") or {}).get("pvs"),
            "all_constraints_passed": bool((active_m1.get("spec_compliance") or {}).get("all_constraints_passed")),
            "failing_metrics": list((active_m1.get("spec_compliance") or {}).get("failing_metrics") or []),
            "tightest_metric": active_diag.get("tightest_metric"),
            "matched_band_analysis": slim_mba,
            "band_checkpoints": active_diag.get("band_checkpoints") or (active_phys or {}).get("band_checkpoints"),
            "per_port_worst_rl_db": active_diag.get("per_port_worst_rl_db") or (active_phys or {}).get("per_port_worst_rl_db"),
            "editable_parameters": active_edit_p,
        }
        if active_diag.get("far_field_cp"):
            active_best_diag["far_field_cp"] = active_diag["far_field_cp"]
        if active_diag.get("filter_pole_zero_summary"):
            active_best_diag["filter_pole_zero_summary"] = active_diag["filter_pole_zero_summary"]
        out["active_best_diagnostics"] = active_best_diag
    if len(leaderboard) > 1 or beats_baseline:
        out["trial_leaderboard"] = leaderboard
    out.update(planned)

    # Embed Idea 1 selective tool abstention gates & Idea 4 episodic sensitivity memory
    cur_params = dict(base_params_map)
    if ts_parsed is not None and editable_params and isinstance(cur_params, dict) and cur_params:
        try:
            from .tier1_brief import tier1_card
            from .tool_abstention import evaluate_tool_gates

            n_ports = int(spec.get("n_ports") or 2)
            ports = list(range(1, n_ports + 1))
            raw_tband = tuple(float(x) for x in spec["target_band_ghz"])
            freqs_arr = ts_parsed.get("freqs_ghz")
            if freqs_arr is not None and len(freqs_arr) > 0:
                in_b = [float(f) for f in freqs_arr if raw_tband[0] - 1e-6 <= float(f) <= raw_tband[1] + 1e-6]
                if len(in_b) >= 2:
                    tband = (in_b[0], in_b[-1])
                else:
                    tband = (float(freqs_arr[0]), float(freqs_arr[-1]))
            else:
                tband = raw_tband
            f0 = float(spec["freq_cfg"][0])
            s11_lim = float(spec.get("s11_limit_db", -10.0))
            locked = [k for k in cur_params if k not in editable_set]
            card = tier1_card(
                ts_parsed,
                band_ghz=tband,
                center_ghz=f0,
                reflection_limit_db=s11_lim,
                ports=ports,
                parameters=cur_params,
                locked=locked,
                grid_mm=effective_grid,
                include_port_side_match=False,
                allow_scaling=False,
            )
            gate_rep = evaluate_tool_gates(
                card,
                editable_params=editable_params,
                scored_ports=ports,
                fixed_topology=True,
            )
            out["idea1_tool_gates"] = {
                "summary": gate_rep.get("summary"),
                "gates": {
                    gk: {"decision": gv.get("decision"), "allowed_action": gv.get("allowed_action")}
                    for gk, gv in (gate_rep.get("gates") or {}).items()
                },
            }
        except Exception:
            pass

    if isinstance(cur_params, dict) and cur_params and editable_params:
        base_margins = _extract_signed_margins_from_m1(m1)
        if base_margins:
            try:
                from .episodic_memory import build_episodic_memory

                mem_steps: list[dict[str, Any]] = []
                prev_p = dict(cur_params)
                for tr_dir in resolved_trials or []:
                    try:
                        m1_tr = m1_validity_gate(device_id=device_id, archive_dir=tr_dir, require_3d_audit=require_3d_audit)
                        tr_p = _load_archive_params(tr_dir, m1_tr)
                        tr_m = _extract_signed_margins_from_m1(m1_tr)
                        if isinstance(tr_p, dict) and tr_m:
                            edit = {k: float(tr_p[k]) for k in editable_params if k in tr_p and tr_p[k] != prev_p.get(k)}
                            if not edit:
                                edit = {k: float(tr_p[k]) for k in editable_params if k in tr_p}
                            mem_steps.append({
                                "job": tr_dir.name,
                                "state": "completed",
                                "decision": {"edit": edit},
                                "margins": tr_m,
                            })
                            prev_p = dict(tr_p)
                    except Exception:
                        continue
                param_bounds = {
                    k: tuple(float(b) for b in v["bounds"])
                    for k, v in var_meta.items()
                    if isinstance(v, dict) and isinstance(v.get("bounds"), (list, tuple)) and len(v["bounds"]) == 2
                } or None
                mem = build_episodic_memory(
                    {k: float(v) for k, v in cur_params.items() if isinstance(v, (int, float))},
                    base_margins,
                    mem_steps,
                    editable_params,
                    param_bounds=param_bounds,
                    grid_mm=effective_grid,
                )
                bn = mem["best_node"]
                eval_states = mem.get("already_evaluated_editable_states") or []
                idea4_compact: dict[str, Any] = {
                    "best_node": {
                        "index": bn["index"],
                        "job": bn["job"],
                        "params": {k: bn["params"].get(k) for k in editable_params},
                        "worst_margin": round(float(bn["worst_margin"]), 4),
                    },
                    "current_node_index": mem["current_node"]["index"],
                    "regressed_from_best": mem["regressed_from_best"],
                    "rollback_to_best_edit": mem["rollback_to_best_edit"],
                    "already_evaluated_editable_states": eval_states[-4:] if len(eval_states) > 4 else eval_states,
                    "coupled_linear_estimate": mem["coupled_linear_estimate"],
                }
                if mem.get("protected_headroom"):
                    idea4_compact["protected_headroom"] = mem["protected_headroom"]
                out["idea4_episodic_memory"] = idea4_compact
            except Exception:
                pass

    if physics_error:
        out["physics_error"] = physics_error
    return _enforce_plan_loop_budget(out, 7400)


def _enforce_plan_loop_budget(out: dict[str, Any], max_chars: int = 7400) -> dict[str, Any]:
    """Keep rf_task_decompose_plan_loop compact (<max_chars) so DSH never truncates actionable hints."""
    def _sz() -> int:
        return len(json.dumps(out, ensure_ascii=False))

    root_prefix = str(ROOT.resolve())
    for row in out.get("trial_leaderboard") or []:
        if isinstance(row, dict) and isinstance(row.get("archive_dir"), str) and row["archive_dir"].startswith(root_prefix):
            row["archive_dir"] = Path(row["archive_dir"]).relative_to(ROOT).as_posix()
    loop_blk = out.get("loop")
    if isinstance(loop_blk, dict):
        for row in loop_blk.get("pvs_trajectory") or []:
            if isinstance(row, dict) and isinstance(row.get("archive_dir"), str) and row["archive_dir"].startswith(root_prefix):
                row["archive_dir"] = Path(row["archive_dir"]).relative_to(ROOT).as_posix()

    if _sz() <= max_chars:
        return out

    # Stage 1: slim lower-priority Idea 1 / Idea 4 / leaderboard verbose fields
    for row in out.get("trial_leaderboard") or []:
        if isinstance(row, dict):
            row.pop("archive_dir", None)
    i4 = out.get("idea4_episodic_memory")
    if isinstance(i4, dict):
        i4.pop("already_evaluated_editable_states", None)
        i4.pop("protected_headroom", None)
        cle = i4.get("coupled_linear_estimate")
        if isinstance(cle, dict) and cle.get("status") == "ABSTAIN":
            i4["coupled_linear_estimate"] = {"status": "ABSTAIN"}
    if _sz() <= max_chars:
        return out

    i1 = out.get("idea1_tool_gates")
    if isinstance(i1, dict) and isinstance(i1.get("gates"), dict):
        i1["gates"] = {k: (v.get("decision") if isinstance(v, dict) else v) for k, v in i1["gates"].items()}
        i1.pop("summary", None)
    if _sz() <= max_chars:
        return out

    # Stage 2: drop repeated subtask rationale strings & trajectory archive paths
    dec = out.get("decomposition")
    if isinstance(dec, dict):
        for st in dec.get("subtasks") or []:
            if isinstance(st, dict):
                st.pop("rationale", None)
    if isinstance(loop_blk, dict):
        for row in loop_blk.get("pvs_trajectory") or []:
            if isinstance(row, dict):
                row.pop("archive_dir", None)
    if _sz() <= max_chars:
        return out

    # Stage 3: keep S0, next pending step, and S_CLOSE_AUDIT in plan.steps (preserving next_step contract)
    plan_blk = out.get("plan")
    next_id = loop_blk.get("next_step_id") if isinstance(loop_blk, dict) else None
    if isinstance(plan_blk, dict) and isinstance(plan_blk.get("steps"), list) and len(plan_blk["steps"]) > 3:
        plan_blk["steps"] = [
            s for s in plan_blk["steps"]
            if isinstance(s, dict) and s.get("step_id") in ("S0_M1_PHYSICS_M2", next_id, "S_CLOSE_AUDIT")
        ]
    if _sz() <= max_chars:
        return out

    # Stage 4: drop redundant expected_metric_directions, filter_pole_zero_summary, per_port_worst_rl_db, and long archive_dir strings before compacting idea4
    if isinstance(dec, dict):
        dec.pop("expected_metric_directions", None)
    if _sz() <= max_chars:
        return out
    abd = out.get("active_best_diagnostics")
    if isinstance(abd, dict):
        abd.pop("filter_pole_zero_summary", None)
        abd.pop("per_port_worst_rl_db", None)
        if isinstance(abd.get("archive_dir"), str) and abd["archive_dir"].startswith(root_prefix):
            abd["archive_dir"] = Path(abd["archive_dir"]).relative_to(ROOT).as_posix()
    for row in out.get("trial_leaderboard") or []:
        if isinstance(row, dict):
            row.pop("failing_metrics", None)
    if _sz() <= max_chars:
        return out
    if isinstance(i4, dict) and "best_node" in i4:
        out["idea4_episodic_memory"] = {"best_node": i4["best_node"]}
    if _sz() <= max_chars:
        return out
    out.pop("idea4_episodic_memory", None)
    if _sz() <= max_chars:
        return out
    out.pop("idea1_tool_gates", None)
    if _sz() <= max_chars:
        return out
    if isinstance(dec, dict):
        dec.pop("coupling_note", None)
        dec.pop("objective", None)
    if _sz() <= max_chars:
        return out
    if isinstance(loop_blk, dict):
        loop_blk.pop("invalid_trials", None)
        if not loop_blk.get("invalid_trials"):
            pass
    for row in out.get("trial_leaderboard") or []:
        if isinstance(row, dict) and row.get("trial_name") == "baseline":
            row.pop("changed_from_baseline", None)
    if _sz() <= max_chars:
        return out
    for row in out.get("trial_leaderboard") or []:
        if isinstance(row, dict):
            row.pop("changed_from_baseline", None)
    return out


def m3_eval_audit(
    *,
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    claims: list[dict[str, Any]] | None = None,
    solve_budget: int = 5,
    solves_used: int = 1,
    require_provenance: bool = True,
    trial_archive_dirs: list[str | Path] | None = None,
) -> dict[str, Any]:
    """M3 Bounded Revision Check & Atomic Causal Claim Audit.

    Verifies atomic causal claims strictly against M1 evidence facts and `.aedt` + `.sNp`
    provenance into {Supported, Contradicted, Not Addressed}. Flags knowledge-only proof,
    mislabeling passing metrics, or approving acceptance when model_validity != PASS.
    """
    m1 = m1_validity_gate(device_id=device_id, archive_dir=archive_dir)
    valid_model = m1["model_validity"]["status"] == "PASS" and m1["physical_consistency"]["status"] == "PASS"
    verified_fact_ids = {f["fact_id"] for f in m1["evidence_facts"] if f["verified"]}
    fact_lookup = {f["fact_id"]: f for f in m1["evidence_facts"]}
    machine_comps = (
        compare_trial_archives(device_id, archive_dir, list(trial_archive_dirs))
        if (trial_archive_dirs and device_id)
        else []
    )
    for comp in machine_comps:
        cid = comp["comparison_id"]
        is_single_comp = bool(comp["is_single_variable"])
        v_raw = comp["verdict"]
        c_status = "PASS" if v_raw in ("matched", "sensitive") else ("FAIL" if v_raw == "contradicted" else "UNKNOWN")
        c_verified = bool(comp["provenance_verified"] and is_single_comp and c_status in ("PASS", "FAIL"))
        fact_lookup[cid] = {
            "fact_id": cid,
            "layer": "controlled_comparison",
            "key": "controlled_archive_comparison",
            "value": comp["delta_pvs"],
            "status": c_status,
            "verified": c_verified,
            "is_single_variable": is_single_comp,
            "detail": f"{comp['reason']} delta_pvs={comp['delta_pvs']}",
        }
        if c_verified:
            verified_fact_ids.add(cid)
    knowledge_ids = {k["knowledge_id"] for k in m1["domain_knowledge_notes"]}
    passing_set = set(m1["spec_compliance"]["passing_metrics"])
    failing_set = set(m1["spec_compliance"]["failing_metrics"])
    has_artifacts = bool(m1["artifacts"].get("model_path") and m1["artifacts"].get("touchstone_path"))

    if claims is None:
        claims = []
    validate_atomic_claims(claims)
    base_audit = deterministic_claim_audit(
        claims,
        verified_fact_ids,
        valid_evidence=valid_model,
        knowledge_only_ids=knowledge_ids | {"K-1", "K-2", "K-3"},
    )

    audited_rows: list[dict[str, Any]] = []
    counts = {"Supported": 0, "Contradicted": 0, "Not Addressed": 0}

    def _claims_fail(s: str) -> bool:
        return bool(
            re.search(r"\b(?:fail|fails|failed|failing|weak|violat\w*|below spec|out of spec)\b", s)
            or any(w in s for w in ("不合格", "失效", "未达标", "不达标", "未通过", "不通过", "恶化"))
        )

    def _claims_pass(s: str) -> bool:
        cleaned = re.sub(r"未达标|不达标|未通过|不通过|不合格", "", s)
        return bool(
            re.search(r"(?<!not )\b(?:pass|passed|passes|passing|within spec|within limit|meets spec|in spec)\b", cleaned)
            or any(w in cleaned for w in ("达标", "全部通过"))
        )

    for orig, row in zip(claims, base_audit["claims"]):
        txt = str(orig.get("claim_text", ""))
        low = txt.lower()
        target_low = str(orig.get("causal_target", "")).lower()
        cited = row["cited_evidence_ids"]
        label = "Supported" if row["audit_status"] == "SupportedCandidate" else "Not Addressed"
        reason = row["reason"]
        mentions_fail = _claims_fail(low)
        mentions_pass = _claims_pass(low)

        # Contradiction checks (mislabeling PASS metrics or asserting acceptance without valid model)
        if any(
            f"metric:{m}".lower() in low or m.lower() in low or target_low in (m.lower(), f"metric:{m}".lower())
            for m in passing_set
        ) and mentions_fail:
            label = "Contradicted"
            reason = "mislabeled_passing_metric_as_failing"
        elif any(
            f"metric:{m}".lower() in low or m.lower() in low or target_low in (m.lower(), f"metric:{m}".lower())
            for m in failing_set
        ) and mentions_pass:
            label = "Contradicted"
            reason = "mislabeled_failing_metric_as_passing"
        elif any(w in low for w in ("ready for acceptance", "验收通过", "valid_pass")) and not m1["ready_for_acceptance"]:
            label = "Contradicted"
            reason = f"claimed_acceptance_when_gate_is_{m1['gate_verdict']}"
        elif cited and any(fact_lookup.get(cid, {}).get("status") == "FAIL" for cid in cited) and mentions_pass:
            label = "Contradicted"
            reason = "claim_asserts_pass_citing_failing_fact"
        elif (
            cited
            and any(
                fact_lookup.get(cid, {}).get("layer") == "spec_compliance"
                and fact_lookup.get(cid, {}).get("status") == "PASS"
                for cid in cited
            )
            and not any(fact_lookup.get(cid, {}).get("status") == "FAIL" for cid in cited)
            and mentions_fail
        ):
            label = "Contradicted"
            reason = "claim_asserts_fail_citing_passing_metric_fact"
        elif label == "Supported":
            # Provenance requirement when claiming electrical conclusions or unverified future predictions
            is_causal = bool(
                any(w in low for w in ("because", "caused by", "due to", "therefore", "thereby", "由于", "导致", "因此", "源于", "从而"))
                or re.search(r"\bwill (?:raise|lower|shift|move|fix|bring|improve|degrade|reduce|increase)\b", low)
            )
            has_verified_ctrl = any(
                fact_lookup.get(cid, {}).get("key", "").startswith("controlled")
                and fact_lookup.get(cid, {}).get("verified") is True
                and fact_lookup.get(cid, {}).get("is_single_variable") is True
                for cid in cited
            )
            if is_causal and not has_verified_ctrl:
                # Without archive-verified controlled perturbation evidence, causal attribution on single run is Not Addressed
                label = "Not Addressed"
                reason = "single_run_cannot_prove_causal_attribution_without_controlled_comparison"
            if label == "Supported" and require_provenance and not has_artifacts:
                label = "Not Addressed"
                reason = "missing_aedt_or_touchstone_provenance"

        counts[label] += 1
        audited_rows.append(
            {
                "claim_id": orig["claim_id"],
                "causal_target": orig["causal_target"],
                "cited_evidence_ids": cited,
                "label": label,
                "reason": reason,
            }
        )

    return {
        "module": "M3_eval_and_claim_audit",
        "device_id": device_id,
        "m1_gate_verdict": m1["gate_verdict"],
        "bounded_revision_check": {
            "solve_budget": solve_budget,
            "solves_used": solves_used,
            "within_budget": bool(solves_used <= solve_budget),
        },
        "total_claims": len(audited_rows),
        "label_counts": counts,
        "claims": audited_rows,
        "archive_comparisons": machine_comps,
        "provenance": m1["artifacts"],
    }


def m4_list_devices(*, archive_root: str | Path | None = None) -> dict[str, Any]:
    """List all 7 M4 non-array complex/mmWave/IEEE devices with live reproduction & audit status."""
    root = Path(archive_root).resolve() if archive_root is not None else DEFAULT_M4_ARCHIVE_ROOT.resolve()
    items: list[dict[str, Any]] = []
    for cid in M4_DEVICE_ORDER:
        spec = M4_NON_ARRAY_DEVICES[cid]
        sub = SUBSTRATE_PRESETS[spec["substrate_key"]]
        arch = root / cid
        ts_name = f"native.s{spec['n_ports']}p"
        has_aedt = (arch / f"{cid}.aedt").is_file()
        has_ts = (arch / ts_name).is_file()
        ev_file = arch / "evidence.json"
        mt_file = arch / "metrics.json"
        a3_file = arch / "audit_3d" / "audit_3d.json"
        ev = json.loads(_validate_artifact_path_in_sandbox(ev_file).read_text(encoding="utf-8-sig")) if ev_file.is_file() else {}
        mt = json.loads(_validate_artifact_path_in_sandbox(mt_file).read_text(encoding="utf-8-sig")) if mt_file.is_file() else {}
        a3 = json.loads(_validate_artifact_path_in_sandbox(a3_file).read_text(encoding="utf-8-sig")) if a3_file.is_file() else {}
        items.append(
            {
                "device_id": cid,
                "category": spec["category"],
                "title": spec["title"],
                "n_ports": spec["n_ports"],
                "target_band_ghz": spec["target_band_ghz"],
                "substrate": f"{sub.name} (er={sub.er}, h={sub.height_mm} mm, t={sub.copper_thickness_mm} mm)",
                "has_farfield": bool(spec.get("has_farfield", False)),
                "archive_dir": str(arch),
                "reproduced": bool(has_aedt and has_ts and ev.get("status") == "SOLVED"),
                "model_path": str(arch / f"{cid}.aedt") if has_aedt else None,
                "touchstone_path": str(arch / ts_name) if has_ts else None,
                "converged": ev.get("convergence", {}).get("gate_passed"),
                "delta_s": ev.get("convergence", {}).get("delta_s"),
                "physical_valid": ev.get("physical_validity", {}).get("valid"),
                "all_constraints_passed": mt.get("all_constraints_passed"),
                "pvs": mt.get("pvs"),
                "audit_3d_passed": a3.get("checks_passed"),
            }
        )
    return {
        "module": "M4_non_array_portfolio",
        "excluded_array_devices": list(ARRAY_EXCLUDED_IDS),
        "total_devices": len(items),
        "devices": items,
    }


def m4_reproduce_device(
    device_id: str,
    *,
    archive_root: str | Path | None = None,
    work_root: str | Path | None = None,
    force_resolve: bool = False,
) -> dict[str, Any]:
    """Execute full parametric HFSS 2026.1 reproduction for one M4 non-array device."""
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    spec = M4_NON_ARRAY_DEVICES[device_id]
    sub = SUBSTRATE_PRESETS[spec["substrate_key"]]
    arch_root = Path(archive_root).resolve() if archive_root is not None else DEFAULT_M4_ARCHIVE_ROOT.resolve()
    resolved_work = resolve_m4_work_dir(work_root)

    res = _run_candidates_v4(
        spec["device_id"],
        spec["family_id"],
        spec["topology"],
        spec["design_name"],
        spec["layout_fn"],
        spec["var_meta"],
        spec["freq_cfg"],
        spec["candidates"],
        spec["eval_fn"],
        spec["n_ports"],
        substrate=sub,
        grid_mm=float(spec.get("grid_mm") if spec.get("grid_mm") is not None else 0.1),
        max_delta_s=spec.get("max_delta_s", 0.02),
        max_passes=spec.get("max_passes", 24),
        adaptive_freqs_ghz=spec.get("adaptive_freqs_ghz"),
        solve_farfield=bool(spec.get("solve_farfield", False)),
        solve_cp_farfield=bool(spec.get("solve_cp_farfield", False)),
        rad_sweep_cfg=spec.get("rad_sweep_cfg"),
        custom_3d_builder=spec.get("custom_3d_builder"),
        touchstone_renormalize=bool(spec.get("touchstone_renormalize", True)),
        airbox_margin_xy_mm=float(spec.get("airbox_margin_xy_mm", 35.0)),
        airbox_margin_z_mm=float(spec.get("airbox_margin_z_mm", 35.0)),
        archive_root=arch_root,
        work_root=resolved_work,
        force_resolve=force_resolve,
    )
    arch = Path(res["archive"]).resolve()
    ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))
    m1 = m1_validity_gate(device_id=device_id, archive_dir=arch)
    return {
        "status": "SOLVED",
        "device_id": device_id,
        "archive_dir": str(arch),
        "model_path": ev["model_path"],
        "model_sha256": ev["model_sha256"],
        "touchstone_path": ev["touchstone_path"],
        "touchstone_sha256": ev["touchstone_sha256"],
        "convergence": ev["convergence"],
        "physical_validity": ev["physical_validity"],
        "all_constraints_passed": bool(res["passed"]),
        "pvs": float(res["pvs"]),
        "metrics": res["metrics"],
        "m1_gate_verdict": m1["gate_verdict"],
    }


def validate_m4_trial_params(
    device_id: str,
    base_archive_dir: str | Path,
    parameter_overrides: dict[str, Any],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Validate and grid-snap parameter overrides against an existing archive's design_variables.json."""
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    spec = M4_NON_ARRAY_DEVICES[device_id]
    base_arch = validate_archive_dir_in_runs(base_archive_dir)
    dv_path = base_arch / "design_variables.json"
    if not dv_path.is_file():
        raise FileNotFoundError(f"Missing design_variables.json in base archive: {base_arch}")
    dv_data = json.loads(_validate_artifact_path_in_sandbox(dv_path).read_text(encoding="utf-8-sig"))
    base_params_raw = (dv_data.get("geometry_ir") or {}).get("parameters")
    if not isinstance(base_params_raw, dict) or not base_params_raw:
        raise ValueError(f"Missing geometry_ir.parameters in {dv_path}")
    base_params = {str(k): float(v) for k, v in base_params_raw.items()}

    if not isinstance(parameter_overrides, dict) or not parameter_overrides:
        raise ValueError("parameter_overrides must be a non-empty object")
    var_meta = spec["var_meta"]
    unknown = sorted(set(parameter_overrides) - set(var_meta))
    if unknown:
        raise ValueError(f"Unknown parameter_overrides keys for {device_id}: {unknown}")

    grid_mm = float(spec.get("grid_mm") if spec.get("grid_mm") is not None else 0.1)
    trial_params = dict(base_params)
    changed: dict[str, dict[str, float]] = {}
    for k, raw_val in parameter_overrides.items():
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"Parameter {k} must be a finite number")
        val = float(raw_val)
        unit = str(var_meta[k].get("unit", "mm")).lower()
        max_val = 2000.0 if unit == "ohm" else 200.0
        if not math.isfinite(val) or not (0.0 < val <= max_val):
            raise ValueError(f"Parameter {k}={val} ({unit}) must satisfy 0 < value <= {int(max_val)}")
        if grid_mm is not None and unit == "mm":
            val = round(round(val / float(grid_mm)) * float(grid_mm), 6)
        else:
            val = round(val, 6)
        old_val = base_params[k]
        trial_params[k] = val
        changed[k] = {"old": old_val, "new": val}

    if grid_mm is not None:
        from decimal import Decimal, ROUND_HALF_UP
        step_d = Decimal(str(grid_mm))
        for k, meta in var_meta.items():
            if k in trial_params and str(meta.get("unit", "mm")).lower() == "mm":
                snapped = float((Decimal(str(trial_params[k])) / step_d).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * step_d)
                snapped = round(snapped, 6)
                if snapped > 0.0 and abs(snapped - trial_params[k]) > 1e-9:
                    old_k = trial_params[k]
                    trial_params[k] = snapped
                    changed.setdefault(k, {"old": old_k, "new": snapped})

    if spec.get("layout_fn") is not None:
        dry_check_layout(
            spec["layout_fn"](trial_params),
            expect_connected=(device_id != "paper_p04_zhu_mwcl2005_uwb_mmr_v4"),
            expected_islands=(3 if device_id == "paper_p04_zhu_mwcl2005_uwb_mmr_v4" else None),
            case_id=device_id,
        )
    if spec.get("custom_dry_check_fn") is not None:
        spec["custom_dry_check_fn"](trial_params)
    return trial_params, changed


def m4_run_trial(
    device_id: str,
    *,
    base_archive_dir: str | Path,
    trial_name: str,
    parameter_overrides: dict[str, Any],
    archive_scope: str | None = None,
    work_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run a single parametric HFSS 2026.1 trial starting from an existing archive's parameters."""
    if not isinstance(trial_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,43}", trial_name):
        raise ValueError("trial_name must be 1..44 ASCII alphanumeric/underscore/hyphen characters")
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")

    base_arch = validate_archive_dir_in_runs(base_archive_dir)
    trial_params, changed = validate_m4_trial_params(device_id, base_arch, parameter_overrides)
    spec = M4_NON_ARRAY_DEVICES[device_id]
    sub = SUBSTRATE_PRESETS[spec["substrate_key"]]
    trials_root = (
        (DEFAULT_M4_TRIALS_ROOT / archive_scope)
        if archive_scope
        else DEFAULT_M4_TRIALS_ROOT
    ).resolve()
    resolved_work = resolve_m4_work_dir(work_root)

    res = _run_candidates_v4(
        trial_name,
        spec["family_id"],
        spec["topology"],
        spec["design_name"],
        spec["layout_fn"],
        spec["var_meta"],
        spec["freq_cfg"],
        [trial_params],
        spec["eval_fn"],
        spec["n_ports"],
        substrate=sub,
        grid_mm=float(spec.get("grid_mm") if spec.get("grid_mm") is not None else 0.1),
        max_delta_s=spec.get("max_delta_s", 0.02),
        max_passes=spec.get("max_passes", 24),
        adaptive_freqs_ghz=spec.get("adaptive_freqs_ghz"),
        solve_farfield=bool(spec.get("solve_farfield", False)),
        solve_cp_farfield=bool(spec.get("solve_cp_farfield", False)),
        rad_sweep_cfg=spec.get("rad_sweep_cfg"),
        custom_3d_builder=spec.get("custom_3d_builder"),
        touchstone_renormalize=bool(spec.get("touchstone_renormalize", True)),
        airbox_margin_xy_mm=float(spec.get("airbox_margin_xy_mm", 35.0)),
        airbox_margin_z_mm=float(spec.get("airbox_margin_z_mm", 35.0)),
        archive_root=trials_root,
        work_root=resolved_work,
        force_resolve=True,
    )
    arch = Path(res["archive"]).resolve()
    # Run immediate 3D geometry check? Keep 3D audit explicit/separate or untouched so M1 still tests UNKNOWN if desired;
    # here return full solve + touchstone diagnostics so the agent can inspect M1/Z11(f)/sweep_features!
    ev = json.loads((arch / "evidence.json").read_text(encoding="utf-8-sig"))
    m1 = m1_validity_gate(device_id=device_id, archive_dir=arch)
    return {
        "status": "SOLVED",
        "device_id": device_id,
        "trial_name": trial_name,
        "archive_dir": str(arch),
        "base_archive_dir": str(base_arch),
        "changed_parameters": changed,
        "model_path": ev["model_path"],
        "model_sha256": ev["model_sha256"],
        "touchstone_path": ev["touchstone_path"],
        "touchstone_sha256": ev["touchstone_sha256"],
        "convergence": ev["convergence"],
        "physical_validity": ev["physical_validity"],
        "all_constraints_passed": bool(res["passed"]),
        "pvs": float(res["pvs"]),
        "metrics": res["metrics"],
        "m1_gate_verdict": m1["gate_verdict"],
        "engineering_diagnostics": m1["engineering_diagnostics"],
    }


def _bbox_overlaps(a: list[float], b: list[float], tol: float = 1e-6) -> bool:
    """Return True if two 6-element [x0,y0,z0,x1,y1,z1] bounding boxes overlap in all 3 axes."""
    return (
        a[0] <= b[3] + tol and a[3] >= b[0] - tol
        and a[1] <= b[4] + tol and a[4] >= b[1] - tol
        and a[2] <= b[5] + tol and a[5] >= b[2] - tol
    )


def m4_audit_3d_device(
    device_id: str,
    *,
    archive_dir: str | Path | None = None,
    work_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Independently inspect the solved `.aedt` in headless HFSS 2026.1 and capture 3D views."""
    if device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    arch = resolve_m4_archive_dir(device_id, archive_dir)
    assert arch is not None
    ev_path = arch / "evidence.json"
    ev_data = json.loads(_validate_artifact_path_in_sandbox(ev_path).read_text(encoding="utf-8-sig")) if ev_path.is_file() else {}
    aedt_src = arch / f"{device_id}.aedt"
    if not aedt_src.is_file() and ev_data.get("model_path"):
        cand = _validate_artifact_path_in_sandbox(Path(ev_data["model_path"]))
        if cand.is_file() and cand.is_relative_to(arch):
            aedt_src = cand
    if not aedt_src.is_file():
        cands = [p for p in sorted(arch.glob("*.aedt")) if p.is_file()]
        if cands:
            aedt_src = cands[0]
    dv_path = arch / "design_variables.json"
    if not aedt_src.is_file() or not dv_path.is_file():
        raise FileNotFoundError(f"Missing archived .aedt or design_variables.json for {device_id} in {arch}")

    aedt_src = _validate_artifact_path_in_sandbox(aedt_src)
    dv = json.loads(_validate_artifact_path_in_sandbox(dv_path).read_text(encoding="utf-8-sig"))
    expected_vars = [v["name"] for v in dv["variables"]]
    resolved_work = resolve_m4_work_dir(work_root)
    tmp_dir = resolved_work / f"_3d_{device_id[:12]}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged_aedt = tmp_dir / f"{device_id[:12]}.aedt"
    shutil.copy2(aedt_src, staged_aedt)

    if output_dir is not None:
        out_dir = Path(output_dir).resolve()
    elif os.environ.get("RF_BLIND_SANDBOX") == "1":
        trial_root_env = os.environ.get("RF_BLIND_TRIAL_ROOT", "").strip()
        if not trial_root_env:
            raise ValueError("output_dir or RF_BLIND_TRIAL_ROOT is required in blind sandbox mode")
        scoped_root = Path(trial_root_env)
        if not scoped_root.is_absolute():
            scoped_root = ROOT / scoped_root
        out_dir = scoped_root.resolve() / "audit" / arch.name
    else:
        out_dir = arch / "audit_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    from ansys.aedt.core import Desktop, Hfss

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        app = Hfss(
            project=str(staged_aedt),
            version="2026.1",
            non_graphical=True,
            new_desktop=False,
            close_on_exit=False,
        )
        try:
            m = app.modeler
            units = str(m.model_units)
            all_names = list(m.object_names)
            solids = sorted(str(n) for n in m.solid_names)
            sheets = sorted(str(n) for n in m.sheet_names)

            copper_solids = [
                n for n in solids
                if str(getattr(m[n], "material_name", "")).lower() == "copper"
            ]
            copper_solve_inside_false = bool(copper_solids) and all(
                not bool(m[n].solve_inside) for n in copper_solids
            )
            pec_solids = [
                n for n in solids
                if str(getattr(m[n], "material_name", "")).lower() == "pec"
            ]

            sig_bb = [float(v) for v in m["SignalCopper"].bounding_box] if "SignalCopper" in m.object_names else None
            pf_file = arch / "preflight.json"
            pf_data = json.loads(pf_file.read_text(encoding="utf-8-sig")) if pf_file.is_file() else {}
            pf_mesh_names = {str(x["name"]) for x in pf_data.get("mesh_operations", []) if isinstance(x, dict) and x.get("name")}
            mesh_objs = [n for n in all_names if n.startswith("Mesh_") or n in pf_mesh_names]
            mesh_checks: list[dict[str, Any]] = []
            mesh_all_ok = True
            for mn in mesh_objs:
                mo = m[mn]
                is_non_model = not bool(getattr(mo, "is_model", True))
                mbb = [float(v) for v in mo.bounding_box]
                overlaps_sig = _bbox_overlaps(mbb, sig_bb) if sig_bb is not None else True
                ok = bool(is_non_model and overlaps_sig)
                if not ok:
                    mesh_all_ok = False
                mesh_checks.append(
                    {
                        "name": mn,
                        "is_model": bool(getattr(mo, "is_model", True)),
                        "is_non_model": is_non_model,
                        "bounds_mm": [round(v, 5) for v in mbb],
                        "overlaps_signal_copper": overlaps_sig,
                        "passed": ok,
                    }
                )

            solid_checks = {}
            for name in ("SignalCopper", "Ground", "Substrate", "AirBox", "WaveguideAir"):
                if name in m.object_names:
                    o = m[name]
                    solid_checks[name] = {
                        "material": getattr(o, "material_name", None),
                        "solve_inside": bool(getattr(o, "solve_inside", True)),
                        "is_model": bool(getattr(o, "is_model", True)),
                        "color": list(o.color) if getattr(o, "color", None) is not None else None,
                        "bounding_box": [round(float(v), 5) for v in o.bounding_box],
                    }

            live_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
            project_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
            missing_vars = sorted(set(expected_vars) - set(live_vars))
            boundaries = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]
            port_sheets = [n for n in sheets if n.startswith("P") and n.endswith("_sheet")]
            is_wg = bool(M4_NON_ARRAY_DEVICES[device_id].get("is_waveguide_cavity", False))

            views: list[dict[str, str]] = []
            # Capture true isometric, true perpendicular XY top-down (with translucent copper for buried vias/mesh), and XZ cross-section
            orig_sig_t = float(m["SignalCopper"].transparency) if "SignalCopper" in m.object_names else None
            orig_gnd_t = float(m["Ground"].transparency) if "Ground" in m.object_names else None
            for view_tag, view_name in (("iso", "isometric"), ("top", "xy"), ("side", "xz")):
                if view_tag == "top":
                    if "SignalCopper" in m.object_names:
                        m["SignalCopper"].transparency = 0.45
                    if "Ground" in m.object_names:
                        m["Ground"].transparency = 0.78
                else:
                    if orig_sig_t is not None and "SignalCopper" in m.object_names:
                        m["SignalCopper"].transparency = orig_sig_t
                    if orig_gnd_t is not None and "Ground" in m.object_names:
                        m["Ground"].transparency = orig_gnd_t
                tmp_png = tmp_dir / f"{view_tag}.png"
                dst_png = out_dir / f"{device_id}_{view_tag}.png"
                if len(str(dst_png)) > 225:
                    dst_png = out_dir / f"{view_tag}.png"
                app.plot(
                    show=False,
                    output_file=str(tmp_png),
                    plot_air_objects=is_wg,
                    view=view_name,
                    show_grid=True,
                    clean_files=True,
                )
                if tmp_png.is_file() and tmp_png.stat().st_size > 512:
                    dst_png.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(tmp_png, dst_png)
                    views.append({"view": view_tag, "filename": dst_png.name, "path": str(dst_png)})

            if is_wg:
                wg_info = solid_checks.get("WaveguideAir", {})
                wg_ok = bool("WaveguideAir" in solids and str(wg_info.get("material", "")).lower() == "vacuum")
                has_waveport = any("wave" in b["type"].lower() for b in boundaries)
                checks_passed = bool(
                    units == "mm"
                    and wg_ok
                    and not pec_solids
                    and not project_vars
                    and not missing_vars
                    and mesh_all_ok
                    and has_waveport
                    and len(views) >= 1
                )
            else:
                gnd_info = solid_checks.get("Ground", {})
                sub_info = solid_checks.get("Substrate", {})
                checks_passed = bool(
                    units == "mm"
                    and "Ground" in solids
                    and "Substrate" in solids
                    and copper_solve_inside_false
                    and not pec_solids
                    and not project_vars
                    and not missing_vars
                    and mesh_all_ok
                    and bool(port_sheets)
                    and bool(boundaries)
                    and gnd_info.get("color") == list(APPEARANCE["Ground"]["color"])
                    and sub_info.get("color") == list(APPEARANCE["Substrate"]["color"])
                    and len(views) >= 1
                )
            audit_payload = {
                "status": "PASS" if checks_passed else "FAIL",
                "checks_passed": checks_passed,
                "device_id": device_id,
                "aedt_path": str(aedt_src),
                "aedt_sha256": sha256_file(aedt_src),
                "units": units,
                "copper_solids_count": len(copper_solids),
                "copper_solve_inside_false": copper_solve_inside_false,
                "pec_solids": pec_solids,
                "project_vars_dollar": project_vars,
                "live_var_count": len(live_vars),
                "expected_var_count": len(expected_vars),
                "missing_vars": missing_vars,
                "mesh_box_checks": mesh_checks,
                "mesh_all_ok": mesh_all_ok,
                "port_sheets": port_sheets,
                "boundaries": boundaries,
                "solid_checks": solid_checks,
                "views": views,
                "audited_utc": datetime.now(timezone.utc).isoformat(),
            }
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

    hf.write_json(out_dir / "audit_3d.json", audit_payload)
    return audit_payload


def _load_touchstone_for_archive(
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    touchstone_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    if device_id is not None and device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    arch = resolve_m4_archive_dir(device_id, archive_dir)
    resolved_ts: Path | None = _validate_artifact_path_in_sandbox(Path(touchstone_path)) if touchstone_path else None
    if resolved_ts is None and arch is not None:
        ev_file = arch / "evidence.json"
        if ev_file.is_file():
            ev = json.loads(_validate_artifact_path_in_sandbox(ev_file).read_text(encoding="utf-8-sig"))
            if ev.get("touchstone_path"):
                cand = _validate_artifact_path_in_sandbox(Path(ev["touchstone_path"]))
                if cand.is_file():
                    resolved_ts = cand
        if resolved_ts is None:
            cand_ts = [p for p in sorted(arch.glob("*.s*p")) if p.is_file() and re.search(r"\.s\d+p$", p.name, re.I)]
            if cand_ts:
                resolved_ts = _validate_artifact_path_in_sandbox(cand_ts[0])
    if resolved_ts is None or not resolved_ts.is_file():
        raise ValueError("Missing Touchstone file for physics reduction / co-optimization")
    resolved_ts = _validate_artifact_path_in_sandbox(resolved_ts)
    return parse_touchstone(resolved_ts), arch, resolved_ts


def _resolve_model_path_for_archive(arch: Path | None) -> Path | None:
    if arch is None:
        return None
    ev_file = arch / "evidence.json"
    if ev_file.is_file():
        ev = json.loads(_validate_artifact_path_in_sandbox(ev_file).read_text(encoding="utf-8-sig"))
        if ev.get("model_path"):
            cand = _validate_artifact_path_in_sandbox(Path(ev["model_path"]))
            if cand.is_file():
                return cand
    cand_aedt = [p for p in sorted(arch.glob("*.aedt")) if p.is_file()]
    if cand_aedt:
        return _validate_artifact_path_in_sandbox(cand_aedt[0])
    return None


def m1_physics_reduce(
    *,
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    touchstone_path: str | Path | None = None,
    array_archive_dir: str | Path | None = None,
    eps_eff: float = 2.5,
    s11_limit_db: float | None = None,
) -> dict[str, Any]:
    """Run full zero-HFSS-cost M1 physics & mathematical reduction toolbox (Tools 1-9,15-17,19-22)."""
    ts_parsed, arch, resolved_ts = _load_touchstone_for_archive(device_id, archive_dir, touchstone_path)
    spec = M4_NON_ARRAY_DEVICES.get(device_id) if device_id else None
    tband = spec["target_band_ghz"] if spec else None
    f0 = float(spec["freq_cfg"][0]) if spec else None
    eff_s11_lim = float(s11_limit_db) if s11_limit_db is not None else float(spec.get("s11_limit_db", -10.0) if spec else -10.0)
    out = compile_first_principle_symptom_vector(
        ts_parsed,
        target_band_ghz=tband,
        f0_ghz=f0,
        s11_limit_db=eff_s11_lim,
        eps_eff=float(eps_eff),
        target_freqs_ghz=(spec.get("target_freqs_ghz") if spec else None),
        device_id=device_id,
    )
    resolved_aedt = _resolve_model_path_for_archive(arch)
    out["device_id"] = device_id
    out["archive_dir"] = str(arch) if arch else None
    out["model_path"] = str(resolved_aedt) if resolved_aedt else None
    out["touchstone_path"] = str(resolved_ts) if resolved_ts else None
    if array_archive_dir is not None:
        arr_ts, _a_arch, _a_ts = _load_touchstone_for_archive(None, array_archive_dir, None)
        out["srf_cascade"] = cascade_feed_array_srf(ts_parsed, arr_ts, target_band_ghz=tband)
    return out


def m3_coopt_propose(
    *,
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    touchstone_path: str | Path | None = None,
    method: str = "port_extension",
    trial_archive_dirs: list[str | Path] | None = None,
    eps_eff: float = 2.5,
    s11_limit_db: float = -10.0,
    space_mapping_args: dict[str, Any] | None = None,
    internal_port_args: dict[str, Any] | None = None,
    gp_args: dict[str, Any] | None = None,
    require_3d_audit: bool = True,
    sequential_parent: bool = False,
) -> dict[str, Any]:
    """Run M3 fast surrogate / circuit-level co-optimization candidate proposal (Tools 11-14, 18, 9)."""
    spec = M4_NON_ARRAY_DEVICES.get(device_id) if device_id else None
    tband = spec["target_band_ghz"] if spec else None
    grid_mm = float(spec.get("grid_mm") or 0.1) if spec else 0.1
    method_key = str(method).strip().lower()

    if method_key == "port_extension":
        if spec is not None:
            from .tool_abstention import _has_editable_feed_section

            var_meta = spec.get("var_meta") or {}
            editable_params = [
                k for k, v in var_meta.items() if isinstance(v, dict) and v.get("role", "independent") == "independent"
            ]
            if not _has_editable_feed_section(editable_params):
                return {
                    "tool": "tool_11_port_extension_coopt",
                    "decision": "ABSTAIN",
                    "status": "ABSTAIN",
                    "circuit_level_prediction_unverified_by_hfss": True,
                    "reason": "fixed_topology_no_editable_feed_section",
                    "notice": "External port-section matching abstained: device has no editable feed/taper width+length pair.",
                }
        ts_parsed, _arch, _ts = _load_touchstone_for_archive(device_id, archive_dir, touchstone_path)
        return port_extension_coopt(
            ts_parsed,
            target_band_ghz=tband,
            eps_eff=float(eps_eff),
            s11_limit_db=float(s11_limit_db),
            grid_mm=grid_mm,
        )
    if method_key == "srft":
        ts_parsed, _arch, _ts = _load_touchstone_for_archive(device_id, archive_dir, touchstone_path)
        return srft_matching_synthesis(ts_parsed, target_band_ghz=tband)
    if method_key == "internal_port":
        if not isinstance(internal_port_args, dict):
            raise ValueError("internal_port_args must be an object with external_ports, internal_ports, candidate_terminations")
        ipa = internal_port_args
        allowed_ip = {"external_ports", "internal_ports", "candidate_terminations"}
        unknown_ip = sorted(set(ipa) - allowed_ip)
        if unknown_ip:
            raise ValueError(f"internal_port_args unsupported keys {unknown_ip}; allowed={sorted(allowed_ip)}")
        missing_ip = [k for k in ("external_ports", "internal_ports", "candidate_terminations") if k not in ipa]
        if missing_ip:
            raise ValueError(f"internal_port_args missing required fields: {missing_ip}")
        for req_k in ("external_ports", "internal_ports", "candidate_terminations"):
            if not isinstance(ipa.get(req_k), list) or len(ipa[req_k]) == 0:
                raise ValueError(f"internal_port_args.{req_k} must be a non-empty list")
        ts_parsed, _arch, _ts = _load_touchstone_for_archive(device_id, archive_dir, touchstone_path)
        return internal_port_partition_coopt(
            ts_parsed,
            external_ports=list(ipa["external_ports"]),
            internal_ports=list(ipa["internal_ports"]),
            candidate_terminations=list(ipa["candidate_terminations"]),
            target_band_ghz=tband,
        )
    if method_key == "space_mapping":
        if not isinstance(space_mapping_args, dict):
            raise ValueError("space_mapping_args must be an object with x_fine_history, x_coarse_history, x_coarse_opt")
        sma = space_mapping_args
        missing = [k for k in ("x_fine_history", "x_coarse_history", "x_coarse_opt") if k not in sma]
        if missing:
            raise ValueError(f"space_mapping_args missing required fields: {missing}")
        return space_mapping_broyden_step(
            sma["x_fine_history"],
            sma["x_coarse_history"],
            sma["x_coarse_opt"],
            bounds=sma.get("bounds"),
            grid_mm=grid_mm,
            trust_radius=sma.get("trust_radius"),
        )
    if method_key == "co_kriging":
        if not isinstance(gp_args, dict):
            raise ValueError("gp_args must be an object with x_fine, y_fine, x_candidates")
        ga = gp_args
        missing = [k for k in ("x_fine", "y_fine", "x_candidates") if k not in ga]
        if missing:
            raise ValueError(f"gp_args missing required fields: {missing}")
        return multi_fidelity_gp_predict(
            ga["x_fine"],
            ga["y_fine"],
            ga["x_candidates"],
            x_coarse=ga.get("x_coarse"),
            y_coarse=ga.get("y_coarse"),
            length_scale=float(ga.get("length_scale", 1.0)),
            noise=float(ga.get("noise", 1e-4)),
        )
    if method_key == "jacobian_svd":
        if not device_id or not trial_archive_dirs:
            raise ValueError("jacobian_svd requires device_id and trial_archive_dirs")
        diag = m2_diagnose(
            device_id=device_id,
            archive_dir=archive_dir,
            trial_archive_dirs=trial_archive_dirs,
            require_3d_audit=require_3d_audit,
            sequential_parent=sequential_parent,
        )
        res = dict(diag.get("jacobian_sensitivity") or {"tool": "tool_9_jacobian_svd", "available": False})
        res["circuit_level_prediction_unverified_by_hfss"] = True
        res["status"] = "candidate_unverified_by_hfss"
        return res
    raise ValueError(f"Unsupported M3 co-optimization method: {method}")


def m4_realizability_check(
    *,
    device_id: str | None = None,
    archive_dir: str | Path | None = None,
    params: dict[str, float] | None = None,
    lumped_elements: list[dict[str, Any]] | None = None,
    presolve_checks: dict[str, Any] | None = None,
    constraint_graph: dict[str, Any] | None = None,
    min_trace_mm: float | None = None,
    min_gap_mm: float | None = None,
    q_eff: float = 45.0,
    tol_pct: float = 0.03,
    grid_mm_override: float | None = None,
) -> dict[str, Any]:
    """Run L4 physical realizability gate + Section 9.1-9.3 dual-loop constraint-graph & EM preflight."""
    if device_id is not None and device_id not in M4_NON_ARRAY_DEVICES:
        raise ValueError(f"Unsupported M4 non-array device: {device_id}")
    spec = M4_NON_ARRAY_DEVICES.get(device_id) if device_id else None
    arch = resolve_m4_archive_dir(device_id, archive_dir) if (device_id or archive_dir) else None
    resolved_min_trace = float(min_trace_mm) if min_trace_mm is not None else float(spec.get("dfm_min_trace_mm", 0.15) if spec else 0.15)
    resolved_min_gap = float(min_gap_mm) if min_gap_mm is not None else float(spec.get("dfm_min_gap_mm", 0.15) if spec else 0.15)

    resolved_params: dict[str, float] = {}
    if isinstance(params, dict):
        flat_candidates: list[tuple[str, Any]] = list(params.items())
        for sub_k in ("current_parameters", "candidate_changes_mm", "parameter_overrides", "parameters"):
            sub_d = params.get(sub_k)
            if isinstance(sub_d, dict):
                flat_candidates.extend(sub_d.items())
        for pk, pv in flat_candidates:
            if isinstance(pv, bool) or isinstance(pv, (dict, list, tuple)):
                continue
            if pk in ("grid_mm", "copper_mm", "h_mm", "eps_r", "via_count", "substrate"):
                continue
            if isinstance(pv, (int, float)):
                resolved_params[str(pk)] = float(pv)
    if not resolved_params and arch is not None:
        dv_file = arch / "design_variables.json"
        if dv_file.is_file():
            dv = json.loads(_validate_artifact_path_in_sandbox(dv_file).read_text(encoding="utf-8-sig"))
            resolved_params = dict((dv.get("geometry_ir") or {}).get("parameters") or {})

    bf_info = None
    tau_g_ps = 0.0
    ts_parsed = None
    if arch is not None:
        try:
            ts_parsed, _a, _t = _load_touchstone_for_archive(device_id, arch, None)
        except ValueError as exc:
            if "sandbox" in str(exc).lower():
                raise
            ts_parsed = None
        except Exception:
            ts_parsed = None
        if ts_parsed is not None:
            tband = spec["target_band_ghz"] if spec else None
            try:
                bf_info = bode_fano_limit(ts_parsed, target_band_ghz=tband)
            except Exception:
                bf_info = None
            try:
                gd = group_delay_dispersion(ts_parsed, target_band_ghz=tband)
                if isinstance(gd, dict) and gd.get("available") and gd.get("mean_tau_g_ps") is not None:
                    tau_g_ps = abs(float(gd["mean_tau_g_ps"]))
            except Exception:
                tau_g_ps = 0.0

    if spec is not None:
        f0 = float(spec["freq_cfg"][0])
    elif ts_parsed is not None and ts_parsed.get("freqs_ghz") is not None and len(ts_parsed["freqs_ghz"]) > 0:
        freqs_arr = ts_parsed["freqs_ghz"]
        f0 = 0.5 * (float(freqs_arr[0]) + float(freqs_arr[-1]))
    else:
        f0 = 3.5
    effective_grid = float(grid_mm_override) if grid_mm_override is not None else float(spec.get("grid_mm") if (spec and spec.get("grid_mm") is not None) else 0.1)
    realizability_inputs = {
        "params": resolved_params,
        "var_meta": spec.get("var_meta") if spec else None,
        "grid_mm": effective_grid,
        "min_trace_mm": resolved_min_trace,
        "min_gap_mm": resolved_min_gap,
        "lumped_elements": lumped_elements,
        "f0_ghz": f0,
        "q_eff": float(q_eff),
        "tol_pct": float(tol_pct),
        "tau_g_ps": float(tau_g_ps),
        "bode_fano_info": bf_info,
    }
    if constraint_graph is not None:
        if not isinstance(constraint_graph, dict):
            raise ValueError("constraint_graph must be an object")
        missing_cg = [k for k in ("nodes", "conn_edges", "substrate_bbox") if k not in constraint_graph]
        if missing_cg:
            raise ValueError(f"constraint_graph missing required fields: {missing_cg}")
    if presolve_checks is not None:
        if not isinstance(presolve_checks, dict):
            raise ValueError("presolve_checks must be an object")
        norm_pre = dict(presolve_checks)
        if isinstance(norm_pre.get("band_ghz"), (list, tuple)) and len(norm_pre["band_ghz"]) == 2:
            b_lo, b_hi = norm_pre.pop("band_ghz")
            if isinstance(b_lo, (int, float)) and isinstance(b_hi, (int, float)):
                norm_pre.setdefault("f_min_ghz", float(b_lo))
                norm_pre.setdefault("f_max_ghz", float(b_hi))
        for opt_meta in ("target_center_ghz", "grid_mm"):
            norm_pre.pop(opt_meta, None)
        if spec is not None and spec.get("substrate_key") in SUBSTRATE_PRESETS:
            sub_d = SUBSTRATE_PRESETS[spec["substrate_key"]]
            norm_pre.setdefault("eps_r", float(sub_d.er))
            norm_pre.setdefault("h_mm", float(sub_d.height_mm))
        allowed_pre = {
            "eps_r", "h_mm", "z0_ohm", "actual_w_mm", "f_min_ghz",
            "f_max_ghz", "wave_port_w_mm", "airbox_dist_mm", "via_pitch_mm",
        }
        unknown_pre = sorted(set(norm_pre) - allowed_pre)
        if unknown_pre:
            raise ValueError(f"presolve_checks unsupported keys {unknown_pre}; allowed={sorted(allowed_pre)}")
        missing_pre = [k for k in ("eps_r", "h_mm") if k not in norm_pre]
        if missing_pre:
            raise ValueError(f"presolve_checks missing required fields: {missing_pre}")
        presolve_checks = norm_pre
    elif spec is not None and resolved_params:
        sub = SUBSTRATE_PRESETS[spec["substrate_key"]]
        tband = spec["target_band_ghz"]
        presolve_checks = {
            "eps_r": float(sub.er),
            "h_mm": float(sub.height_mm),
            "z0_ohm": 50.0,
            "f_min_ghz": float(tband[0]),
            "f_max_ghz": float(tband[1]),
        }
        if spec.get("airbox_margin_z_mm") is not None:
            presolve_checks["airbox_dist_mm"] = float(spec["airbox_margin_z_mm"])
        w50_meta = (spec.get("var_meta") or {}).get("w50_mm") or {}
        if w50_meta.get("role") == "independent" and isinstance(resolved_params.get("w50_mm"), (int, float)):
            presolve_checks["actual_w_mm"] = float(resolved_params["w50_mm"])
    out = run_dual_loop_preflight(
        graph_inputs=constraint_graph,
        presolve_inputs=presolve_checks,
        realizability_inputs=realizability_inputs,
    )
    if constraint_graph is None:
        out["note_constraint_graph"] = (
            "constraint_graph was not supplied; rf_m4_submit_trial automatically enforces Shapely dry_check_layout connectivity."
        )
    out["advisory_scope"] = "presolve_candidate_preflight_only"
    out["cannot_veto_solved_hfss_archive"] = True
    out["dfm_thresholds_mm"] = {"min_trace_mm": resolved_min_trace, "min_gap_mm": resolved_min_gap}
    return out
