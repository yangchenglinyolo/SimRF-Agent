"""Radiation reductions and the Tier-1 card on analytic data. No HFSS solve."""
import math

import numpy as np
import pytest

from rf_agent import radiation_reduction as rr
from rf_agent import tier1_brief

THETA = np.arange(0, 181, 5.0)
PHI = np.arange(0, 360, 5.0)


def _grid(pattern):
    th, ph = np.meshgrid(np.radians(THETA), np.radians(PHI), indexing="ij")
    return {"theta_deg": THETA, "phi_deg": PHI, "gain": pattern(th, ph), "frequency_ghz": 5.5}


def _cos_q(q, tilt_deg=0.0, back=1e-4):
    tilt = math.radians(tilt_deg)

    def pattern(th, ph):
        # Direction cosine against a beam axis tilted in the phi = 0 plane.
        c = np.sin(th) * np.cos(ph) * math.sin(tilt) + np.cos(th) * math.cos(tilt)
        return np.where(c > 0, np.maximum(c, 0) ** q, 0) + back
    return pattern


def _normalise(grid):
    eta = rr.radiation_efficiency(grid)["value"]
    grid["gain"] = grid["gain"] / eta
    return grid


def test_cos_q_beamwidth_efficiency_and_front_to_back():
    q = 4.0
    grid = _normalise(_grid(_cos_q(q)))
    beam = rr.beam_summary(grid)
    expected = 2 * math.degrees(math.acos(0.5 ** (1 / q)))           # -3 dB full width of cos^q
    for plane in ("E", "H"):
        row = beam["planes"][plane]
        assert row["peak_angle_deg"] == 0.0
        assert row["beamwidth_3db_deg"] == pytest.approx(expected, abs=1.0)
        assert row["asymmetry_3db_deg"] == pytest.approx(0.0, abs=1e-6)
    assert beam["eh_3db_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert beam["front_to_back_db"] > 30
    assert rr.radiation_efficiency(grid)["value"] == pytest.approx(1.0, rel=1e-9)
    # Peak directivity of cos^q is 2(q+1); 5 deg sampling keeps it within 2 %.
    assert grid["gain"][0].mean() == pytest.approx(2 * (q + 1), rel=0.02)


def test_squint_and_asymmetry_are_reported():
    beam = rr.beam_summary(_normalise(_grid(_cos_q(6.0, tilt_deg=10.0))))
    e, h = beam["planes"]["E"], beam["planes"]["H"]
    assert e["peak_angle_deg"] == pytest.approx(10.0, abs=0.1)
    assert e["centre_3db_deg"] == pytest.approx(10.0, abs=1.0)
    assert e["asymmetry_3db_deg"] > 15
    assert h["peak_angle_deg"] == 0.0


def test_phase_centre_recovers_offset():
    k = 2 * math.pi * 5.5 / rr.C0_MM_GHZ
    th, ph = np.meshgrid(THETA[THETA <= 40], PHI[::3], indexing="ij")
    t, p = np.radians(th.ravel()), np.radians(ph.ravel())
    x0, y0, z0 = 1.5, -0.8, -12.0
    psi = 0.3 + k * (x0 * np.sin(t) * np.cos(p) + y0 * np.sin(t) * np.sin(p) + z0 * np.cos(t))
    fit = rr.phase_centre_fit(th.ravel(), ph.ravel(), np.angle(np.exp(1j * psi)), 5.5, max_theta_deg=30)
    assert (fit["x0_mm"], fit["y0_mm"], fit["z0_mm"]) == pytest.approx((x0, y0, z0), abs=1e-6)
    assert fit["rms_residual_deg"] < 1e-6


def test_reflector_efficiency_of_ideal_and_tapered_feeds():
    th0 = 60.0

    def ideal(th, ph):
        return np.where(th <= math.radians(th0) + 1e-9, 1 / np.cos(th / 2) ** 4, 0.0)
    fine_theta = np.arange(0, 180.01, 0.25)
    grid = {"theta_deg": fine_theta, "phi_deg": PHI, "frequency_ghz": 5.5}
    th, ph = np.meshgrid(np.radians(fine_theta), np.radians(PHI), indexing="ij")
    grid["gain"] = ideal(th, ph)
    out = rr.reflector_efficiencies(grid, th0)
    # The trapezoid slice between the last sample inside the cone and the first outside costs ~0.5 %.
    assert out["spillover_efficiency"] == pytest.approx(1.0, abs=0.01)
    assert out["illumination_efficiency"] == pytest.approx(1.0, abs=0.01)
    grid["gain"] = _cos_q(4.0)(th, ph)
    taper = rr.reflector_efficiencies(grid, th0)
    assert 0.5 < taper["spillover_efficiency"] < 1.0 and 0.5 < taper["illumination_efficiency"] < 1.0
    assert taper["aperture_efficiency"] == pytest.approx(
        taper["spillover_efficiency"] * taper["illumination_efficiency"], rel=1e-9)


def test_scan_drift(tmp_path):
    f = np.round(np.arange(5.0, 6.0001, 0.05), 4)
    data = {0.0: np.full(len(f), 0.1 + 0j), 30.0: np.full(len(f), 0.2 + 0j), 45.0: np.full(len(f), 0.3 + 0j)}
    out = rr.scan_active_reflection(data, f, [5.2, 5.8])
    assert out["worst_angle_deg"] == 45.0
    assert out["max_drift_db"] == pytest.approx(20 * math.log10(3), abs=1e-9)


def test_hfss_csv_round_trip(tmp_path):
    grid = _normalise(_grid(_cos_q(4.0)))
    lines = ["Freq [GHz];Phi [deg];Theta [deg];GainTotal (Real);GainTotal (Imag)"]
    for j, p in enumerate(PHI):
        for i, t in enumerate(THETA):
            lines.append(f"5.5;{p};{t};{float(grid['gain'][i, j])!r};0.0")
    path = tmp_path / "far_field_5p5.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    brief = rr.radiation_brief(path)
    assert brief["radiation_efficiency"]["value"] == pytest.approx(1.0, rel=1e-9)
    assert brief["phase_centre"]["available"] is False
    path.write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        rr.load_gain_grid(path, "GainTotal")


def _one_port(freqs, z_load):
    g = (z_load - 50) / (z_load + 50)
    return {"freqs_ghz": freqs, "S": g.reshape(-1, 1, 1), "z0_ohm": 50.0, "n_ports": 1}


def test_tier1_card_inductive_mismatch_and_port_side_match():
    f = np.round(np.arange(5.0, 6.0001, 0.02), 4)
    ts = _one_port(f, np.full(len(f), 50.0 + 25.0j))
    card = tier1_brief.tier1_card(ts, band_ghz=[5.2, 5.8], center_ghz=5.5, reflection_limit_db=-15)
    assert card["validity"]["physically_valid"] and not card["meets_reflection_limit"]
    imp = card["impedance"][0]["at_worst"]
    assert "inductive" in imp["tag"] and imp["x_norm"] == pytest.approx(0.5, abs=1e-6)
    match = card["port_side_match"]
    # z = 1 + 0.5j is -12.3 dB; one section over an 11 % band reaches about -19 dB.
    assert match["status"] == "CANDIDATE" and match["baseline_worst_db"] == pytest.approx(-12.30, abs=0.01)
    assert match["predicted_worst_db"] < -18 and match["predicted_improvement_db"] > 6
    assert any("section" in action for action in card["next_actions"])
    assert card["tier2"]["tdr"]["allowed"] is False and card["tier2"]["jacobian_svd"]["allowed"] is False


def test_tier1_card_detuned_resonance_proposes_scaling():
    f = np.round(np.arange(4.5, 7.0001, 0.02), 4)
    q = 8.0
    z = 50 * (1 + 1j * q * (f / 5.9 - 5.9 / f))          # series resonance centred at 5.9 GHz
    card = tier1_brief.tier1_card(_one_port(f, z), band_ghz=[5.2, 5.8], center_ghz=5.5, reflection_limit_db=-15,
                                  parameters={"h_mm": 0.813, "patch_mm": 14.0}, locked=["h_mm"])
    assert card["detuning"]["observed_center_ghz"] == pytest.approx(5.9, abs=0.03)
    cand = card["scaling_candidate"]
    assert cand["status"] == "CANDIDATE" and cand["parameters"]["h_mm"] == 0.813
    assert cand["parameters"]["patch_mm"] == pytest.approx(15.0, abs=0.1)


def test_tier1_card_refuses_unexported_band_edges_and_invalid_data():
    f = np.round(np.arange(5.0, 6.0001, 0.02), 4)
    ts = _one_port(f, np.full(len(f), 50.0 + 0j))
    with pytest.raises(ValueError, match="not an exported sample"):
        tier1_brief.tier1_card(ts, band_ghz=[5.21, 5.8], center_ghz=5.5)
    active = {"freqs_ghz": f, "S": np.full((len(f), 1, 1), 1.2 + 0j), "z0_ohm": 50.0, "n_ports": 1}
    card = tier1_brief.tier1_card(active, band_ghz=[5.2, 5.8], center_ghz=5.5)
    assert card["validity"]["physically_valid"] is False and "passivity" in card["next_actions"][0]


def test_tier2_gates():
    f = np.linspace(4.9, 6.1, 121)
    gates = tier1_brief.tier2_gates(freqs_ghz=f, eps_eff=2.2, device_length_mm=24.5, solved_samples=3,
                                    free_parameters=2, rounds_without_progress=2, monotonicity_conflict=True)
    assert gates["tdr"]["allowed"] is False and gates["jacobian_svd"]["allowed"] is False
    assert gates["bode_fano"]["allowed"] and gates["l3_fields"]["allowed"]
    assert tier1_brief.tier2_gates(solved_samples=4, free_parameters=2)["jacobian_svd"]["allowed"]


def test_dual_band_detuning_uses_the_run_of_the_target_band():
    f = np.round(np.arange(0.75, 2.2501, 0.01), 4)
    s11 = np.full(len(f), 0.5 + 0j)
    s11[(f >= 0.94) & (f <= 0.98)] = 0.05          # band 1 matched but 40 MHz high
    s11[(f >= 2.00) & (f <= 2.10)] = 0.05          # band 2, wider
    obs = tier1_brief.observed_center_ghz(f, s11, -15, 0.92)
    assert obs["run_ghz"] == [0.94, 0.98] and obs["basis"] == "run nearest the target"
    assert tier1_brief.observed_center_ghz(f, s11, -15, 2.03)["basis"] == "run containing the target"
    assert tier1_brief.observed_center_ghz(f, s11, -15)["run_ghz"] == [2.0, 2.1]


def test_single_section_on_the_search_bound_is_not_recommended():
    f = np.round(np.arange(5.0, 6.0001, 0.02), 4)
    ts = _one_port(f, np.full(len(f), 400.0 + 0j))   # far beyond what one 20-120 ohm section can match
    card = tier1_brief.tier1_card(ts, band_ghz=[5.2, 5.8], center_ghz=5.5, reflection_limit_db=-15)
    assert card["port_side_match"]["at_search_bound"] is True
    assert not any("section at P1" in action for action in card["next_actions"])


def test_tier1_card_multiport_split_isolation_and_truncated_detuning():
    f = np.round(np.arange(3.1, 3.9001, 0.05), 4)
    nf = len(f)
    # 4-port coupler: |S11| passes (-26 dB), |S41| fails (-14 dB), |S21| > |S31| (P2 heavier than P3), passive (||S||_inf < 1) & reciprocal.
    s4 = np.zeros((nf, 4, 4), dtype=np.complex128)
    s4[:, 0, 0] = s4[:, 1, 1] = s4[:, 2, 2] = s4[:, 3, 3] = 0.05
    s4[:, 1, 0] = s4[:, 0, 1] = 0.40
    s4[:, 2, 0] = s4[:, 0, 2] = -0.27j
    s4[:, 3, 0] = s4[:, 0, 3] = 0.20  # -13.98 dB isolation failure
    s4[:, 2, 1] = s4[:, 1, 2] = 0.20
    s4[:, 3, 1] = s4[:, 1, 3] = -0.27j
    s4[:, 3, 2] = s4[:, 2, 3] = 0.40
    ts4 = {"freqs_ghz": f, "S": s4, "z0_ohm": 50.0, "n_ports": 4}
    card4 = tier1_brief.tier1_card(
        ts4, band_ghz=[3.1, 3.9], center_ghz=3.5, reflection_limit_db=-15.0,
        ports=[1], split_limit_db=1.0, include_port_side_match=False
    )
    assert len(card4["reflection"]) == 1 and card4["reflection"][0]["port"] == 1
    assert "port_side_match" not in card4
    assert card4["detuning"]["truncated"] is True
    assert card4["detuning"]["center_bound"] == "covers_entire_sweep"
    assert "scaling_candidate" not in card4
    assert card4["network"]["split"]["signed_split_center_db"] > 3.0
    assert card4["network"]["isolation"]["channel"] == "S41"
    assert card4["network"]["isolation"]["meets_limit"] is False
    assert any("P2 > P3" in a and "Ys^2 - Yp^2 = Y0^2" in a for a in card4["next_actions"])
    assert any("Isolation S41" in a for a in card4["next_actions"])

    # 3-port Wilkinson: matched band clipped at upper sweep edge + strong odd-mode reflection (passive ||S||_1 < 1).
    fw = np.round(np.arange(2.5, 4.5001, 0.05), 4)
    s3 = np.zeros((len(fw), 3, 3), dtype=np.complex128)
    s11_w = np.where(fw >= 3.8, 0.08, 0.30).astype(np.complex128)
    s11_w[fw == 4.5] = 0.02
    s3[:, 0, 0] = s11_w
    s3[:, 1, 1] = s3[:, 2, 2] = -0.25
    s3[:, 1, 2] = s3[:, 2, 1] = 0.25  # gamma_e = 0, gamma_o = -0.5 => pure odd-mode reflection
    s3[:, 1, 0] = s3[:, 0, 1] = s3[:, 2, 0] = s3[:, 0, 2] = 0.34
    ts3 = {"freqs_ghz": fw, "S": s3, "z0_ohm": 50.0, "n_ports": 3}
    card3 = tier1_brief.tier1_card(
        ts3, band_ghz=[3.4, 3.6], center_ghz=3.5, reflection_limit_db=-15.0,
        parameters={"arm_end_x_mm": 16.0, "w70_mm": 0.9}, locked=["w70_mm"], scale_origins={"arm_end_x_mm": 6.0},
        include_port_side_match=False
    )
    assert "port_side_match" not in card3
    assert card3["detuning"]["center_bound"] == "lower_bound"
    assert "scaling_candidate" not in card3
    assert any("undershoots" in a for a in card3["next_actions"])
    assert card3["network"]["output_even_odd_center"]["dominant_mode"] == "odd_mode"
    assert any("tune arm length first" in a for a in card3["next_actions"])

    # Spot-frequency card (BANDS["p02"] style) + allow_scaling=False
    card_spot = tier1_brief.tier1_card(
        ts4, band_ghz=[3.5, 3.5], center_ghz=3.5, ports=[1], split_limit_db=5.0,
        include_port_side_match=False, allow_scaling=False
    )
    assert card_spot["samples_in_band"] == 1
    assert not any("Power split" in a for a in card_spot["next_actions"])

    # Topology-aware SIW coupler hint
    card_siw = tier1_brief.tier1_card(
        ts4, band_ghz=[3.1, 3.9], center_ghz=3.5, ports=[1, 2, 3, 4],
        split_limit_db=0.9, include_port_side_match=False, allow_scaling=False, topology_hint="siw_coupler"
    )
    assert any("TE10/TE20" in a and "l_ap_mm" in a for a in card_siw["next_actions"])
    assert not any("Ys^2 - Yp^2" in a for a in card_siw["next_actions"])
