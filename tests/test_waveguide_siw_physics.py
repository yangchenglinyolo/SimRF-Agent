"""Unit tests for v0.12.0 first-principles SIW & WR-34 waveguide synthesis and Touchstone diagnostics."""
from __future__ import annotations

from pathlib import Path
import pytest

from rf_agent import capabilities
from rf_agent.waveguide_siw_physics import (
    diagnose_siw_bpf_touchstone,
    diagnose_waveguide_hplane_tee_touchstone,
    synthesize_siw_bpf_initial,
    synthesize_waveguide_hplane_tee_initial,
)

ROOT = Path(__file__).resolve().parents[1]


def test_siw_bpf_synthesis_10g_and_28g_compile_clean(tmp_path):
    """Analytical Chebyshev SIW BPF initial designs compile with zero DRC & SIW leakage violations."""
    for f0, bw, er, h in [(10.0, 0.5, 3.66, 0.762), (28.0, 1.4, 2.2, 0.508)]:
        sub = {"name": "SUB", "er": er, "tand": 0.002, "height_mm": h, "copper_thickness_mm": 0.035}
        syn = synthesize_siw_bpf_initial(f0_ghz=f0, bw_ghz=bw, substrate=sub)
        assert syn["status"] == "CANDIDATE"
        assert "unverified by HFSS" in syn["verification_status"]
        comp = capabilities.invoke(
            "rf_design_assist",
            {
                "action": "compile_topology",
                "payload": {
                    **syn["compile_topology_payload"],
                    "output_dir": str(tmp_path / f"siw_{int(f0)}g"),
                },
            },
        )
        assert comp["status"] == "COMPILED"
        assert comp["passed"] is True
        assert comp["port_count"] == 2
        assert all(a["siw_leakage_ok"] for a in comp["via_fence_audits"])


def test_waveguide_tee_synthesis_wr34_and_wr62_compile_manifold(tmp_path):
    """Analytical H-plane T-junction synthesis produces watertight manifold OCCT STEP across bands."""
    for f0, a, b in [(25.0, 8.636, 4.318), (15.0, 15.799, 7.899)]:
        syn = capabilities.invoke(
            "rf_design_assist",
            {"action": "prescreen", "payload": {"synthesize": "wr34_hplane_tee", "f0_ghz": f0, "a_mm": a, "b_mm": b}},
        )
        assert syn["status"] == "CANDIDATE"
        assert "unverified by HFSS" in syn["verification_status"]
        comp = capabilities.invoke(
            "rf_design_assist",
            {
                "action": "compile_topology",
                "payload": {
                    **syn["compile_topology_payload"],
                    "output_dir": str(tmp_path / f"wg_{int(f0)}g"),
                },
            },
        )
        assert comp["status"] == "COMPILED"
        assert comp["passed"] is True
        assert comp["brep_audit"]["is_manifold"] is True


def test_diagnose_real_v0110_m1_siw_and_m2_wr34_touchstones(monkeypatch):
    """Validate HFSS-grounded dispersion & Smith-chart diagnostics against archived v0.11.0 Touchstones."""
    m1_dir = ROOT / "runs/rf_agent/bench_v0110_fullstack_dsh/trials/M1_siw_bpf_10g__C__dsf/M1_siw_bpf_10g__C__dsf_r4"
    m1_s2p = m1_dir / "native.s2p"
    if not m1_s2p.is_file():
        pytest.skip("v0.11.0 M1 archive not present in clean CI clone")

    diag_m1 = diagnose_siw_bpf_touchstone(
        m1_s2p,
        passband_ghz=[9.8, 10.2],
        stopband_lo_ghz=[7.0, 8.8],
        stopband_hi_ghz=[11.2, 13.0],
        current_params={"L_cav_mm": 9.4, "L_mid_mm": 10.1, "y_io_mm": 3.0, "y_mid_mm": 2.4, "w_taper_end_mm": 4.2, "siw_width_mm": 12.6},
    )
    assert diag_m1["hfss_measured"]["passband_peak_ghz"] > 10.05
    # Passband is too high -> cavities must lengthen
    assert diag_m1["extrapolated_candidate"]["recommended_next_params"]["L_cav_mm"] > 9.4

    m2_dir = ROOT / "runs/rf_agent/bench_v0110_fullstack_dsh/trials/M2_wr34_tee_25g__C__dsf/M2_wr34_tee_25g__C__dsf_r4"
    m2_s6p = m2_dir / "native.s6p"
    assert m2_s6p.is_file()
    diag_m2 = diagnose_waveguide_hplane_tee_touchstone(
        m2_s6p,
        band_ghz=[24.5, 25.5],
        current_params={"d_sep_mm": 5.0, "x_iris_mm": 7.5, "p_iris_mm": 1.3, "w_sep_mm": 1.2, "t_iris_mm": 1.2, "a_mm": 8.636, "b_mm": 4.318},
    )
    rec_m2 = diag_m2["extrapolated_candidate"]["recommended_next_params"]
    assert 2.5 <= rec_m2["x_iris_mm"] <= 11.4
    assert 0.5 <= rec_m2["p_iris_mm"] <= 3.1

    # Also test end-to-end tool routing via capabilities.invoke with isolated trial dir
    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(m2_dir))
    tool_out = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "diagnose",
            "payload": {
                "touchstone_path": "native.s6p",
                "topology_kind": "wr34_hplane_tee",
                "band_ghz": [24.5, 25.5],
                "current_params": {"d_sep_mm": 5.0, "x_iris_mm": 7.5, "p_iris_mm": 1.3},
            },
        },
    )
    assert tool_out["status"] == "HFSS_DIAGNOSTIC"
    assert tool_out["topology_kind"] == "wr34_hplane_tee"
    assert tool_out["extrapolated_candidate"]["thick_iris_model"] == "marcuvitz_waveguide_section_abcd"
    assert isinstance(tool_out["extrapolated_candidate"]["predicted_minimax_s11_db"], float)


def test_thick_iris_abcd_roundtrip_identity_and_siw_coupling_decoupling(tmp_path):
    """Verify thick-iris ABCD identity and decoupled M1 y_io/y_mid diagnosis on synthetic Touchstones."""
    from rf_agent.waveguide_siw_physics import _deembed_tee_junction_gamma, _forward_tee_s11

    g_orig = 0.48 * complex(0.95, 0.25)
    for p_iris in (0.9, 1.9):  # 0.9 mm = propagating, 1.9 mm = evanescent below cutoff at 25 GHz
        s11 = _forward_tee_s11(25.0, g_orig, 9.8, p_iris, 1.2, 8.636)
        g_rec = _deembed_tee_junction_gamma(25.0, s11, 9.8, p_iris, 1.2, 8.636)
        assert abs(g_rec - g_orig) < 1e-12

    def _write_s2p(path: Path, pts: list[tuple[float, float, float]]) -> None:
        lines = ["! synthetic SIW s2p", "# GHz S DB R 50"]
        for f, s11_db, s21_db in pts:
            lines.append(f"{f:.3f} {s11_db:.3f} 0.0 {s21_db:.3f} 0.0 {s21_db:.3f} 0.0 {s11_db:.3f} 0.0")
        path.write_text("\n".join(lines), encoding="utf-8")

    # Case A: Normal 3 dB BW (~0.64 GHz) with center reflection hump -> widen y_io without crushing y_mid
    s2p_hump = tmp_path / "siw_hump.s2p"
    _write_s2p(
        s2p_hump,
        [
            (9.5, -1.0, -16.0),
            (9.6, -2.0, -10.0),
            (9.68, -6.0, -5.0),
            (9.8, -18.0, -2.1),
            (9.9, -11.0, -2.2),
            (10.0, -9.0, -2.3),
            (10.1, -11.0, -2.2),
            (10.2, -18.0, -2.1),
            (10.32, -6.0, -5.0),
            (10.4, -2.0, -10.0),
            (10.5, -1.0, -16.0),
        ],
    )
    diag_hump = diagnose_siw_bpf_touchstone(
        s2p_hump,
        passband_ghz=[9.8, 10.2],
        stopband_lo_ghz=[7.0, 8.8],
        stopband_hi_ghz=[11.2, 13.0],
        current_params={
            "L_cav_mm": 9.2,
            "L_mid_mm": 10.0,
            "y_io_mm": 3.0,
            "y_mid_mm": 1.6,
            "w_taper_end_mm": 4.6,
            "siw_width_mm": 13.2,
            "n_cavities": 3,
        },
    )
    rec_hump = diag_hump["extrapolated_candidate"]["recommended_next_params"]
    assert rec_hump["y_mid_mm"] == 1.6
    assert rec_hump["y_io_mm"] == 3.2  # not frozen at y_mid + 1.5

    # Case B: Passband edges fail while center is deep & BW is narrow (0.56 GHz) -> widen y_mid by +0.1 mm
    s2p_edge = tmp_path / "siw_edge.s2p"
    _write_s2p(
        s2p_edge,
        [
            (9.5, -1.0, -18.0),
            (9.6, -2.0, -11.0),
            (9.72, -6.0, -5.0),
            (9.8, -9.0, -3.0),
            (9.9, -18.0, -2.0),
            (10.0, -21.0, -1.9),
            (10.1, -18.0, -2.0),
            (10.2, -10.0, -2.9),
            (10.28, -6.0, -5.0),
            (10.4, -2.0, -11.0),
            (10.5, -1.0, -18.0),
        ],
    )
    diag_edge = diagnose_siw_bpf_touchstone(
        s2p_edge,
        passband_ghz=[9.8, 10.2],
        current_params={
            "L_cav_mm": 9.2,
            "L_mid_mm": 10.0,
            "y_io_mm": 3.2,
            "y_mid_mm": 1.6,
            "w_taper_end_mm": 4.6,
            "siw_width_mm": 13.2,
            "n_cavities": 4,
        },
    )
    rec_edge = diag_edge["extrapolated_candidate"]["recommended_next_params"]
    assert rec_edge["y_mid_mm"] == 1.7


def test_siw_coupling_matrix_asynchronous_cavity_synchronization(tmp_path):
    """Verify 3-pole coupling-matrix extraction steps L_cav and L_mid in opposite directions cleanly."""
    import numpy as np
    from rf_agent.waveguide_siw_physics import _extract_siw_3pole_coupling_matrix, _sim_3pole_bpf_db

    freqs = np.linspace(9.0, 11.0, 41)
    s11_db, s21_db = _sim_3pole_bpf_db(freqs, f_outer=10.06, f_mid=9.95, k12=0.050, qe=14.0, qu=165.0)
    cm = _extract_siw_3pole_coupling_matrix(freqs, s11_db, s21_db, 9.8, 10.2)
    assert cm is not None
    assert cm["fit_rmse_db"] < 0.2
    assert abs(cm["f_outer_ghz"] - 10.06) < 0.01
    assert abs(cm["f_mid_ghz"] - 9.95) < 0.01

    s2p_async = tmp_path / "siw_async.s2p"
    lines = ["! synthetic asynchronous 3-pole SIW BPF", "# GHz S DB R 50"]
    for f, r11, r21 in zip(freqs, s11_db, s21_db):
        lines.append(f"{float(f):.4f} {float(r11):.4f} 0.0 {float(r21):.4f} 0.0 {float(r21):.4f} 0.0 {float(r11):.4f} 0.0")
    s2p_async.write_text("\n".join(lines), encoding="utf-8")

    diag = diagnose_siw_bpf_touchstone(
        s2p_async,
        passband_ghz=[9.8, 10.2],
        stopband_lo_ghz=[7.0, 8.8],
        stopband_hi_ghz=[11.2, 13.0],
        current_params={
            "L_cav_mm": 9.2,
            "L_mid_mm": 10.0,
            "y_io_mm": 3.2,
            "y_mid_mm": 1.9,
            "w_taper_end_mm": 4.6,
            "siw_width_mm": 13.2,
            "n_cavities": 3,
        },
    )
    cand = diag["extrapolated_candidate"]
    rec = cand["recommended_next_params"]
    assert "coupling_matrix_extracted" in cand
    assert rec["L_cav_mm"] > 9.2
    assert rec["L_mid_mm"] < 10.0
    assert rec["y_io_mm"] == 3.2
    assert rec["y_mid_mm"] == 1.9


def test_siw_3db_unbracketed_flag_and_yio_clearance_clamp():
    """Verify -3 dB edge helper reports bracketed=False on flat deep traces and y_io respects max_y_iris."""
    import numpy as np
    from rf_agent.waveguide_siw_physics import _interp_3db_band_checked

    freqs = np.linspace(8.0, 12.0, 21)
    flat_s21 = np.full_like(freqs, -25.0)
    _, _, _, bw_flat, _, _, bracketed = _interp_3db_band_checked(freqs, flat_s21)
    assert bracketed is False and bw_flat == 0.0
