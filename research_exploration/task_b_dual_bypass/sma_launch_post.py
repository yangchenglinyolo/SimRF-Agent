"""Turn 4 post-processing: SMA 2x-Thru metrics, symmetric ABCD square-root split -> sma_half.s2p (de-embedding fixture model
derived from HFSS 2x-Thru), cascade sma_half + tapeout_resistor_3d_127ohm/native.s2p + flip(sma_half) -> c3_with_sma_cascade.s2p
(cascade of HFSS blocks, not a single full-wave solve). Frozen archives only read."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

BASE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT = BASE / "tapeout_sma_2xthru"
DUT = BASE / "tapeout_resistor_3d_127ohm" / "native.s2p"     # READ-ONLY
DUT_AEDT = BASE / "tapeout_resistor_3d_127ohm" / "c3_v4_dStub2_127ohm_0805.aedt"
Z0 = 50.0
db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-15))


def s2abcd(S):
    s11, s12, s21, s22 = S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1]
    A = ((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21)
    B = Z0 * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)
    C = ((1 - s11) * (1 - s22) - s12 * s21) / (2 * s21) / Z0
    D = ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21)
    return np.stack([np.stack([A, B], -1), np.stack([C, D], -1)], -2)


def abcd2s(T):
    A, B, C, D = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1]
    den = A + B / Z0 + C * Z0 + D
    s11 = (A + B / Z0 - C * Z0 - D) / den
    s12 = 2 * (A * D - B * C) / den
    s21 = 2 / den
    s22 = (-A + B / Z0 - C * Z0 + D) / den
    return np.stack([np.stack([s11, s12], -1), np.stack([s21, s22], -1)], -2)


def flip(S):
    return S[:, ::-1, ::-1].copy()


def cascade(*Ss):
    T = s2abcd(Ss[0])
    for S in Ss[1:]:
        T = T @ s2abcd(S)
    return abcd2s(T)


def _line(Z, tau_ps, a_np_sqrtghz, f):
    g = a_np_sqrtghz * np.sqrt(f) + 1j * 2 * np.pi * f * 1e9 * tau_ps * 1e-12
    ch, sh = np.cosh(g), np.sinh(g)
    return np.stack([np.stack([ch, Z * sh], -1), np.stack([sh / Z, ch], -1)], -2)


def half_model(x, f):
    """Passive half fixture: coax line (Zc, tau_c) | series L (nH) | shunt C (pF) | microstrip (Zm, tau_m); skin loss on both lines."""
    Zc, tc, L, Cp, Zm, tm, al = x
    w = 2 * np.pi * f * 1e9
    one, zero = np.ones_like(f, dtype=complex), np.zeros_like(f, dtype=complex)
    Ts = np.stack([np.stack([one, 1j * w * L * 1e-9], -1), np.stack([zero, one], -1)], -2)
    Tp = np.stack([np.stack([one, zero], -1), np.stack([1j * w * Cp * 1e-12, one], -1)], -2)
    T = _line(Zc, tc, al, f) @ Ts @ Tp @ _line(Zm, tm, al, f)
    return abcd2s(T)


def _rejected_exact_splits(Ssym: np.ndarray, f: np.ndarray, source_sha256: str) -> dict[str, dict]:
    """Compute exact mirror splits dynamically from input Ssym so diagnostics bind to actual inputs."""
    s11, s21 = Ssym[:, 0, 0], Ssym[:, 1, 0]
    # Gauge 1: centre_matched (S22h = 0) -> H11 = s11, H22 = 0, H21 = H12 = sqrt(s21) continuous branch
    h21_g1 = np.sqrt(np.abs(s21)) * np.exp(0.5j * np.unwrap(np.angle(s21)))
    H1 = np.zeros_like(Ssym)
    H1[:, 0, 0] = s11
    H1[:, 0, 1] = H1[:, 1, 0] = h21_g1
    sig1 = float(np.linalg.svd(H1, compute_uv=False).max())
    rec1 = float(np.max(np.abs(cascade(H1, flip(H1)) - Ssym)))

    # Gauge 2: symmetric ABCD square root (H11 = H22) with continuous branch tracking
    Tsym = s2abcd(Ssym)
    Th = np.zeros_like(Tsym)
    for k in range(len(f)):
        vals, vecs = np.linalg.eig(Tsym[k])
        Tk = vecs @ np.diag(np.sqrt(vals)) @ np.linalg.inv(vecs)
        Sk = abcd2s(Tk[None, ...])[0]
        if k == 0:
            if np.real(Sk[1, 0]) < 0:
                Tk = -Tk
        else:
            prev = abcd2s(Th[k - 1 : k])[0][1, 0]
            if abs(Sk[1, 0] - prev) > abs(-Sk[1, 0] - prev):
                Tk = -Tk
        Th[k] = Tk
    H2 = abcd2s(Th)
    sig2 = float(np.linalg.svd(H2, compute_uv=False).max())
    rec2 = float(np.max(np.abs(cascade(H2, flip(H2)) - Ssym)))

    return {
        "source_2xthru_sha256": source_sha256,
        "centre_matched_S22h_0": {"sigma_max": sig1, "passive": bool(sig1 <= 1.0 + 1e-6), "max_recon_err": rec1},
        "symmetric_abcd_sqrt_H11_eq_H22": {"sigma_max": sig2, "passive": bool(sig2 <= 1.0 + 1e-6), "max_recon_err": rec2},
    }


def sqrt_split(S, f, source_sha256: str = ""):
    """Circuit-level surrogate half fixture H with H * flip(H) ~= symmetrised 2x-Thru (unverified by HFSS).
    Exact per-frequency mirror splits are non-unique and typically non-passive on short low-loss 2x-Thrus;
    all rejected split diagnostics are recomputed dynamically from Ssym and bound to source_sha256."""
    s11 = 0.5 * (S[:, 0, 0] + S[:, 1, 1])
    s21 = 0.5 * (S[:, 1, 0] + S[:, 0, 1])
    Ss = np.empty_like(S)
    Ss[:, 0, 0] = Ss[:, 1, 1] = s11
    Ss[:, 0, 1] = Ss[:, 1, 0] = s21
    rejected = _rejected_exact_splits(Ss, f, source_sha256)

    def resid(x):
        H = half_model(x, f)
        R = cascade(H, flip(H))
        r = np.concatenate([R[:, 0, 0] - s11, R[:, 1, 0] - s21])
        return np.concatenate([r.real, r.imag])

    best = None
    for L0 in (0.0, 0.3, 0.8):
        for C0 in (0.0, 0.2, 0.5):
            x = np.array([48.5, 24.2, L0, C0, 50.0, 27.9, 1e-3])
            lam = 1e-2
            r = resid(x); c = r @ r
            for _ in range(300):
                J = np.empty((r.size, x.size))
                for k in range(x.size):
                    dx = np.zeros_like(x); dx[k] = 1e-6 * max(1.0, abs(x[k]))
                    J[:, k] = (resid(x + dx) - r) / dx[k]
                A = J.T @ J; g = J.T @ r
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
                xn = x + step
                xn[2] = max(xn[2], 0.0); xn[3] = max(xn[3], 0.0); xn[6] = max(xn[6], 0.0)
                rn = resid(xn); cn = rn @ rn
                if cn < c:
                    x, r, c, lam = xn, rn, cn, lam / 3
                    if abs(c - cn) < 1e-18 and np.max(np.abs(step)) < 1e-9:
                        break
                else:
                    lam *= 4
                    if lam > 1e8:
                        break
            if best is None or c < best[1]:
                best = (x, c)
    x = best[0]
    sqrt_split.fit = {"model": "coax line(Zc,tau_c) + series L + shunt C + microstrip(Zm,tau_m), skin loss alpha*sqrt(f)",
                      "Zc_ohm": float(x[0]), "tau_c_ps": float(x[1]), "L_nH": float(x[2]), "C_pF": float(x[3]),
                      "Zm_ohm": float(x[4]), "tau_m_ps": float(x[5]), "alpha_Np_per_sqrtGHz": float(x[6]),
                      "rms_complex_residual": float(np.sqrt(best[1] / (2 * len(f)))),
                      "rejected_exact_splits": rejected}
    return half_model(x, f), Ss


def write_s2p(path: Path, f, S, header: list[str]):
    lines = [f"! {h}" for h in header] + ["# GHz S MA R 50"]
    for k in range(len(f)):
        v = []
        for (i, j) in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x = S[k, i, j]
            v += [f"{abs(x):.9e}", f"{np.degrees(np.angle(x)):.6f}"]
        lines.append(f"{f[k]:.9g} " + " ".join(v))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def band(f, lo, hi):
    return (f >= lo - 1e-9) & (f <= hi + 1e-9)


def metrics_dut(f, S):
    s11, s21, s12, s22 = S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1]
    A1 = 1 - np.abs(s11) ** 2 - np.abs(s21) ** 2
    A2 = 1 - np.abs(s22) ** 2 - np.abs(s12) ** 2
    sb = band(f, 3.3, 3.7)
    pb = band(f, 2.0, 2.8) | band(f, 4.2, 5.0)
    i35 = int(np.argmin(abs(f - 3.5)))
    return {"stopband_3p3_3p7": {"max_S11_dB": float(db(s11[sb]).max()), "max_S22_dB": float(db(s22[sb]).max()),
                                 "max_S21_dB": float(db(s21[sb]).max()), "min_A1": float(A1[sb].min()), "min_A2": float(A2[sb].min())},
            "passband_2p0_2p8": {"max_IL_dB": float((-db(s21[band(f, 2.0, 2.8)])).max())},
            "passband_4p2_5p0": {"max_IL_dB": float((-db(s21[band(f, 4.2, 5.0)])).max())},
            "passband_both_max_IL_dB": float((-db(s21[pb])).max()),
            "at_3p5": {"S11_dB": float(db(s11[i35])), "S21_dB": float(db(s21[i35])), "S22_dB": float(db(s22[i35])), "A1": float(A1[i35])}}


def run_post(
    *,
    out_dir: Path = OUT,
    dut_path: Path = DUT,
    dut_aedt: Path = DUT_AEDT,
    sma_half_feed_mm: float = 5.0,
    dut_feed_mm: float = 5.0,
    write_plot: bool = True,
) -> dict:
    tx = parse_touchstone(out_dir / "sma_2xthru.s2p", n_ports=2)
    td = parse_touchstone(dut_path, n_ports=2)
    f, S = np.asarray(tx["freqs_ghz"], float), np.asarray(tx["S"])
    fd, Sd = np.asarray(td["freqs_ghz"], float), np.asarray(td["S"])
    if len(f) != len(fd) or np.max(np.abs(f - fd)) > 1e-9:
        raise RuntimeError("frequency grids differ; refusing to interpolate")
    i35 = int(np.argmin(abs(f - 3.5)))
    thru = {"max_S11_dB": float(db(S[:, 0, 0]).max()), "f_max_S11_GHz": float(f[np.argmax(abs(S[:, 0, 0]))]),
            "max_S22_dB": float(db(S[:, 1, 1]).max()), "f_max_S22_GHz": float(f[np.argmax(abs(S[:, 1, 1]))]),
            "max_IL_dB": float((-db(S[:, 1, 0])).max()), "f_max_IL_GHz": float(f[np.argmin(abs(S[:, 1, 0]))]),
            "at_3p5": {"S11_dB": float(db(S[i35, 0, 0])), "S22_dB": float(db(S[i35, 1, 1])), "IL_dB": float(-db(S[i35, 1, 0]))},
            "asymmetry_max_abs_S11_minus_S22": float(np.max(abs(S[:, 0, 0] - S[:, 1, 1]))),
            "reciprocity_max_abs_S21_minus_S12": float(np.max(abs(S[:, 1, 0] - S[:, 0, 1])))}

    H, Ssym = sqrt_split(S, f, source_sha256=str(tx["sha256"]))
    R = cascade(H, flip(H))
    recon = {"max_abs_err_vs_symmetrised": float(np.max(abs(R - Ssym))), "max_abs_err_vs_raw": float(np.max(abs(R - S))),
             "max_dB_err_S21_vs_raw": float(np.max(abs(db(R[:, 1, 0]) - db(S[:, 1, 0])))),
             "max_phase_err_deg_S21_vs_raw": float(np.max(abs(np.degrees(np.angle(R[:, 1, 0] / S[:, 1, 0])))))}
    pas = np.linalg.svd(H, compute_uv=False).max(axis=1)
    half = {"max_S11_dB": float(db(H[:, 0, 0]).max()), "f_max_S11_GHz": float(f[np.argmax(abs(H[:, 0, 0]))]),
            "max_S22_dB": float(db(H[:, 1, 1]).max()), "max_IL_dB": float((-db(H[:, 1, 0])).max()),
            "at_3p5": {"S11_dB": float(db(H[i35, 0, 0])), "S22_dB": float(db(H[i35, 1, 1])), "IL_dB": float(-db(H[i35, 1, 0]))},
            "max_singular_value": float(pas.max()), "passive": bool(pas.max() <= 1 + 1e-6)}

    src_2x = (out_dir / "sma_2xthru.s2p").relative_to(ROOT).as_posix() if (out_dir / "sma_2xthru.s2p").is_relative_to(ROOT) else str(out_dir / "sma_2xthru.s2p")
    hdr0 = ["generic SMA end-launch, pending vendor selection", f"source 2x-Thru: {src_2x} sha256 {tx['sha256']}"]
    write_s2p(out_dir / "sma_half.s2p", f, H, [
        "circuit-level prediction, unverified by HFSS (passive surrogate half model fitted to HFSS 2x-Thru S11/S21)",
        "port1 = SMA coaxial plane (P1_SMA), port2 = 5.0 mm into board / 2x-Thru symmetry plane",
        *hdr0,
    ])

    overlap_mm = min(float(sma_half_feed_mm), float(dut_feed_mm))
    cascade_file = out_dir / "c3_with_sma_cascade.s2p"
    if overlap_mm > 0.0:
        # Refuse to emit or validate a cascade when both blocks contain the same feed section.
        cascade_file.unlink(missing_ok=True)
        cascade_block = {
            "status": "blocked_reference_plane_overlap",
            "verdict": "待验证",
            "overlap_per_side_mm": overlap_mm,
            "classification": "电路级预测，未经 HFSS 整机验证 (blocked: would double-count 5.0 mm feed per side)",
            "reason": (
                "sma_half includes 5.0 mm microstrip up to the 2x-Thru center, and tapeout_resistor_3d_127ohm/native.s2p "
                "already includes 5.0 mm FEED_MM leads at each port. Cascading them alters electrical phase and produces "
                "an indeterminate reflection error sign, so connector-plane cascade conclusions are withheld pending a "
                "single full-board HFSS solve with physical SMA ports keeping each 5.0 mm feed once."
            ),
        }
    else:
        C = cascade(H, Sd, flip(H))
        dut_rel = dut_path.relative_to(ROOT).as_posix() if dut_path.is_relative_to(ROOT) else str(dut_path)
        write_s2p(cascade_file, f, C, [
            "circuit-level prediction, unverified by full-wave HFSS (cascade of HFSS blocks, non-overlapping reference planes)",
            f"DUT {dut_rel} sha256 {td['sha256']}",
            *hdr0,
        ])
        cascade_block = {
            **metrics_dut(f, C),
            "status": "CANDIDATE_CASCADE_ONLY",
            "classification": "电路级预测，未经 HFSS 整机验证",
            "sha256": sha256_file(cascade_file),
        }

    m_board = metrics_dut(fd, Sd)
    aedt_2x = out_dir / "sma_2xthru.aedt"
    out = {
        "part": "generic, pending vendor selection",
        "sources": {
            "sma_2xthru_s2p": str(out_dir / "sma_2xthru.s2p"),
            "sma_2xthru_sha256": tx["sha256"],
            "sma_2xthru_aedt": str(aedt_2x),
            "sma_2xthru_aedt_sha256": sha256_file(aedt_2x) if aedt_2x.is_file() else None,
            "board_edge_s2p": str(dut_path),
            "board_edge_sha256": td["sha256"],
            "board_edge_aedt": str(dut_aedt),
            "board_edge_aedt_sha256": sha256_file(dut_aedt) if dut_aedt.is_file() else None,
        },
        "sma_2xthru_hfss": thru,
        "sma_half": {
            **half,
            "label": "电路级预测，未经 HFSS 验证 (passive surrogate half fitted to HFSS 2x-Thru)",
            "sha256": sha256_file(out_dir / "sma_half.s2p"),
            "reconstruction_check": recon,
            "fit": sqrt_split.fit,
        },
        "fixture_acceptance": {
            "criterion": "single-end SMA half-fixture |S11| <= -20 dB over 2-5 GHz",
            "status": "待独立验证",
            "passed": None,
            "classification": "电路级预测，未经 HFSS 验证",
            "surrogate_fit_max_S11_dB": half["max_S11_dB"],
            "reason": (
                "Full 2x-Thru HFSS passes |S11| <= -20 dB (-20.76 dB worst, -21.57 dB @ 3.5 GHz), "
                "while the fitted sma_half surrogate gives -17.21 dB @ 5 GHz only as an unverified circuit fit. "
                "Because two launch reflections can partially cancel inside a 2x-Thru, fitting the 2x-Thru cannot "
                "uniquely identify single-end mismatch or justify shortening sma_pin_ov prior to real SMA vendor selection."
            ),
        },
        "c3_board_edge_plane_HFSS": m_board,
        "c3_sma_connector_plane_cascade": cascade_block,
        "reference_plane_note": (
            "sma_half inner plane is 5.0 mm into the board, overlapping the 5.0 mm FEED_MM leads already inside "
            "tapeout_resistor_3d_127ohm/native.s2p. Direct connector-plane verification requires one full-board 3D "
            "HFSS solve using the chosen 0.762 mm SMA footprint with each 5.0 mm feed retained exactly once."
        ),
        "vna_protocol": [
            "Finalize physical 0.762 mm SMA part/footprint, then solve one full-board 3D HFSS model with coax wave ports (each 5.0 mm feed kept once).",
            "SOLT 2-port calibration at the SMA coaxial plane (3.5 mm/SMA cal kit, IFBW <= 1 kHz, 2.0-5.0 GHz 301 pt).",
            "Measure both the C3 DUT (compare raw against the full-board coax-port HFSS S2P) and the same-panel 2x-Thru coupon.",
            "De-embed back to P1/P2 via IEEE P370 2x-Thru on the measured coupon and compare against tapeout_resistor_3d_127ohm/native.s2p.",
        ],
    }
    hf.write_json(out_dir / "sma_launch.json", out)
    if write_plot:
        plot(out_dir, f, S, H, R)
    return out


def main() -> int:
    out = run_post()
    print(json.dumps({
        "sma_2xthru_hfss": out["sma_2xthru_hfss"],
        "fixture_acceptance": out["fixture_acceptance"],
        "c3_board_edge_plane_HFSS": out["c3_board_edge_plane_HFSS"],
        "c3_sma_connector_plane_cascade": out["c3_sma_connector_plane_cascade"],
    }, indent=1, ensure_ascii=False))
    return 0


def plot(out_dir: Path, f, S, H, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    ax = axs[0]
    ax.plot(f, db(S[:, 0, 0]), label="2x-Thru S11 (HFSS)")
    ax.plot(f, db(S[:, 1, 1]), "--", label="2x-Thru S22 (HFSS)")
    ax.plot(f, db(S[:, 1, 0]), label="2x-Thru S21 (HFSS)")
    ax.plot(f, db(R[:, 1, 0]), ":", label="surrogate recon S21")
    ax.axhline(-20, color="k", lw=0.6)
    ax.set_ylabel("dB")
    ax.set_title("HFSS 2x-Thru with generic SMA launches (pending vendor selection)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    ax = axs[1]
    ax.plot(f, db(H[:, 0, 0]), label="surrogate half S11 (unverified)")
    ax.plot(f, db(H[:, 1, 1]), "--", label="surrogate half S22 (unverified)")
    ax.plot(f, db(H[:, 1, 0]), label="surrogate half S21 (unverified)")
    ax.set_ylabel("dB")
    ax.set_xlabel("GHz")
    ax.set_title("sma_half.s2p: circuit-level surrogate fit (pending independent verification; unverified by HFSS)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_dir / "sma_launch.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
