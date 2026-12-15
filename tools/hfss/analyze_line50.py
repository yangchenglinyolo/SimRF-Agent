"""Extract exact 2-port HFSS metrics (S-params, Z0, eps_eff, lambda_g) and plot 2x2 verification charts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C0_M_S = 299792458.0


def _long_path(path: Path) -> str:
    abs_p = str(path.resolve())
    if not abs_p.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_p
    return abs_p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(_long_path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_touchstone_s2p(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse a Touchstone v1 .s2p file into (freqs_ghz, S_Nx2x2, z_ref_ohm)."""
    freq_mult_to_ghz = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}
    unit_scale = 1.0
    fmt = "RI"
    z_ref = 50.0
    tokens: list[str] = []

    raw_lines = Path(_long_path(path)).read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw_lines:
        body = line.split("!", 1)[0].strip()
        if not body:
            continue
        if body.startswith("#"):
            parts = body[1:].upper().split()
            i = 0
            while i < len(parts):
                tok = parts[i]
                if tok in freq_mult_to_ghz:
                    unit_scale = freq_mult_to_ghz[tok]
                elif tok in ("RI", "MA", "DB"):
                    fmt = tok
                elif tok == "R" and i + 1 < len(parts):
                    z_ref = float(parts[i + 1])
                    i += 1
                i += 1
            continue
        if body.startswith("["):
            continue
        tokens.extend(body.split())

    if len(tokens) % 9 != 0:
        raise ValueError(f"Expected multiple of 9 numeric tokens in {path}, got {len(tokens)}")

    arr = np.asarray([float(t) for t in tokens], dtype=float).reshape(-1, 9)
    freqs_ghz = arr[:, 0] * unit_scale

    def _to_complex(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        if fmt == "RI":
            return v1 + 1j * v2
        if fmt == "MA":
            rad = np.deg2rad(v2)
            return v1 * (np.cos(rad) + 1j * np.sin(rad))
        if fmt == "DB":
            mag = np.power(10.0, v1 / 20.0)
            rad = np.deg2rad(v2)
            return mag * (np.cos(rad) + 1j * np.sin(rad))
        raise ValueError(f"Unsupported Touchstone format: {fmt}")

    # Touchstone v1 2-port row order: f, S11, S21, S12, S22
    s11 = _to_complex(arr[:, 1], arr[:, 2])
    s21 = _to_complex(arr[:, 3], arr[:, 4])
    s12 = _to_complex(arr[:, 5], arr[:, 6])
    s22 = _to_complex(arr[:, 7], arr[:, 8])
    s_mat = np.zeros((len(freqs_ghz), 2, 2), dtype=complex)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s12
    s_mat[:, 1, 1] = s22
    return freqs_ghz, s_mat, z_ref


def compute_line_arrays(run_dir: Path) -> dict:
    """Compute S-parameter and multi-wavelength ABCD arrays for a solved 2-port thru-line."""
    s2p_path = run_dir / "native.s2p"
    dv_path = run_dir / "design_variables.json"
    if not s2p_path.is_file():
        raise FileNotFoundError(f"Missing Touchstone file: {s2p_path}")
    if not dv_path.is_file():
        raise FileNotFoundError(f"Missing design_variables.json: {dv_path}")

    spec = json.loads(Path(_long_path(dv_path)).read_text(encoding="utf-8"))
    length_mm = float(spec["params"]["length_mm"])
    width_mm = float(spec["params"]["width_mm"])
    length_m = length_mm * 1e-3

    aedt_candidates = list(run_dir.glob("*.aedt"))
    if not aedt_candidates:
        raise FileNotFoundError(f"No .aedt file found in {run_dir}")
    aedt_path = aedt_candidates[0]

    freqs_ghz, s_mat, z_ref = parse_touchstone_s2p(s2p_path)
    if abs(z_ref - 50.0) > 1e-6:
        raise ValueError(f"Expected 50 ohm reference impedance in {s2p_path}, got {z_ref}")

    sv = np.linalg.svd(s_mat, compute_uv=False)
    max_sv = float(np.max(sv))
    if max_sv > 1.0 + 1e-4:
        raise RuntimeError(f"Passivity violation: max singular value = {max_sv:.6f}")

    s11 = s_mat[:, 0, 0]
    s21 = s_mat[:, 1, 0]
    s12 = s_mat[:, 0, 1]
    s22 = s_mat[:, 1, 1]

    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
    s22_db = 20.0 * np.log10(np.maximum(np.abs(s22), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    s12_db = 20.0 * np.log10(np.maximum(np.abs(s12), 1e-12))
    il_db_per_cm = -s21_db / (length_mm / 10.0)

    # Multi-wavelength continuous phase unwrapping anchored to broadband delay slope
    phi_raw = -np.unwrap(np.angle(s21))
    slope = (phi_raw[-1] - phi_raw[0]) / (freqs_ghz[-1] - freqs_ghz[0])
    k_cycles = int(round((freqs_ghz[0] * slope - phi_raw[0]) / (2.0 * math.pi)))
    phi21_rad = phi_raw + 2.0 * math.pi * k_cycles
    phi21_deg = np.rad2deg(phi21_rad)

    # Exact ABCD extraction
    a_param = ((1.0 + s11) * (1.0 - s22) + s12 * s21) / (2.0 * s21)
    b_param = z_ref * ((1.0 + s11) * (1.0 + s22) - s12 * s21) / (2.0 * s21)
    c_param = (1.0 / z_ref) * ((1.0 - s11) * (1.0 - s22) - s12 * s21) / (2.0 * s21)

    z0 = np.sqrt(b_param / c_param)
    z0 = np.where(np.real(z0) < 0, -z0, z0)

    gamma_l = np.arccosh(a_param)
    gamma_l = np.where(np.real(gamma_l) < 0, -gamma_l, gamma_l)

    imag_unwrapped = np.empty(len(freqs_ghz), dtype=float)
    for idx in range(len(freqs_ghz)):
        imag_p = abs(float(np.imag(gamma_l[idx])))
        target = float(phi21_rad[idx])
        m0 = int(round(target / (2.0 * math.pi)))
        cands = []
        for m in range(m0 - 2, m0 + 3):
            cands.append(imag_p + 2.0 * math.pi * m)
            cands.append(-imag_p + 2.0 * math.pi * m)
        imag_unwrapped[idx] = min(cands, key=lambda val: abs(val - target))

    beta_abcd = imag_unwrapped / length_m
    beta_phase = phi21_rad / length_m

    # Mask half-wavelength neighborhoods where sin(beta*L) ~= 0 amplifies Z0 extraction noise
    z0_valid = np.abs(np.sin(phi21_rad)) >= 0.15
    z0_masked_points = int(np.sum(~z0_valid))

    if np.any(z0_valid):
        rel_diff_beta = np.abs(beta_abcd[z0_valid] - beta_phase[z0_valid]) / np.maximum(beta_phase[z0_valid], 1e-9)
        max_beta_rel_diff = float(np.max(rel_diff_beta))
    else:
        max_beta_rel_diff = float("nan")

    omega = 2.0 * math.pi * freqs_ghz * 1e9
    eps_eff_abcd = (beta_abcd * C0_M_S / omega) ** 2
    eps_eff_phase = (beta_phase * C0_M_S / omega) ** 2
    lambda_g_mm = (2.0 * math.pi / beta_phase) * 1000.0

    return {
        "run_dir": run_dir,
        "aedt_path": aedt_path,
        "s2p_path": s2p_path,
        "spec": spec,
        "width_mm": width_mm,
        "length_mm": length_mm,
        "freqs_ghz": freqs_ghz,
        "max_sv": max_sv,
        "s11_db": s11_db,
        "s22_db": s22_db,
        "s21_db": s21_db,
        "s12_db": s12_db,
        "il_db_per_cm": il_db_per_cm,
        "phi21_rad": phi21_rad,
        "phi21_deg": phi21_deg,
        "z0": z0,
        "z0_valid": z0_valid,
        "z0_masked_points": z0_masked_points,
        "max_beta_rel_diff": max_beta_rel_diff,
        "eps_eff_abcd": eps_eff_abcd,
        "eps_eff_phase": eps_eff_phase,
        "lambda_g_mm": lambda_g_mm,
    }


def analyze_run(run_dir: Path, band_low: float = 5.70, band_high: float = 5.90, f0: float = 5.80) -> tuple[dict, dict]:
    data = compute_line_arrays(run_dir)
    freqs_ghz = data["freqs_ghz"]
    s11_db = data["s11_db"]
    s22_db = data["s22_db"]
    s21_db = data["s21_db"]
    s12_db = data["s12_db"]
    il_db_per_cm = data["il_db_per_cm"]
    z0 = data["z0"]
    z0_valid = data["z0_valid"]
    eps_eff_abcd = data["eps_eff_abcd"]
    eps_eff_phase = data["eps_eff_phase"]
    lambda_g_mm = data["lambda_g_mm"]
    spec = data["spec"]

    idx_f0 = int(np.argmin(np.abs(freqs_ghz - f0)))
    band_mask = (freqs_ghz >= band_low - 1e-9) & (freqs_ghz <= band_high + 1e-9)
    if not np.any(band_mask):
        raise ValueError(f"No frequency points in [{band_low}, {band_high}] GHz")

    z0_re = np.real(z0)
    band_z0_mask = band_mask & z0_valid
    if not np.any(band_z0_mask):
        band_z0_mask = band_mask

    metrics = {
        "run_dir": str(run_dir),
        "aedt_path": str(data["aedt_path"]),
        "aedt_sha256": _sha256_file(data["aedt_path"]),
        "touchstone_path": str(data["s2p_path"]),
        "touchstone_sha256": _sha256_file(data["s2p_path"]),
        "geometry": {
            "width_mm": data["width_mm"],
            "length_mm": data["length_mm"],
            "board_width_mm": float(spec["params"]["board_width_mm"]),
            "substrate": spec["substrate"],
        },
        "sweep_ghz": [float(freqs_ghz[0]), float(freqs_ghz[-1]), int(len(freqs_ghz))],
        "max_singular_value": data["max_sv"],
        "z0_masked_points": data["z0_masked_points"],
        "max_beta_abcd_vs_phase_rel_diff": data["max_beta_rel_diff"],
        "at_f0": {
            "freq_ghz": float(freqs_ghz[idx_f0]),
            "S11_dB": float(s11_db[idx_f0]),
            "S22_dB": float(s22_db[idx_f0]),
            "S21_dB": float(s21_db[idx_f0]),
            "S12_dB": float(s12_db[idx_f0]),
            "IL_dB_per_cm": float(il_db_per_cm[idx_f0]),
            "phi21_deg": float(data["phi21_deg"][idx_f0]),
            "electrical_length_wavelengths": float(data["phi21_rad"][idx_f0] / (2.0 * math.pi)),
            "Z0_real_ohm": float(z0_re[idx_f0]),
            "Z0_imag_ohm": float(np.imag(z0[idx_f0])),
            "eps_eff_abcd": float(eps_eff_abcd[idx_f0]),
            "eps_eff_phase": float(eps_eff_phase[idx_f0]),
            "lambda_g_mm": float(lambda_g_mm[idx_f0]),
            "quarter_wave_mm": float(lambda_g_mm[idx_f0] / 4.0),
        },
        "in_band_5p70_5p90": {
            "S11_max_dB": float(np.max(s11_db[band_mask])),
            "S11_min_dB": float(np.min(s11_db[band_mask])),
            "S22_max_dB": float(np.max(s22_db[band_mask])),
            "S21_min_dB": float(np.min(s21_db[band_mask])),
            "S21_max_dB": float(np.max(s21_db[band_mask])),
            "IL_max_dB_per_cm": float(np.max(il_db_per_cm[band_mask])),
            "Z0_real_min_ohm": float(np.min(z0_re[band_z0_mask])),
            "Z0_real_max_ohm": float(np.max(z0_re[band_z0_mask])),
            "eps_eff_min": float(np.min(eps_eff_phase[band_mask])),
            "eps_eff_max": float(np.max(eps_eff_phase[band_mask])),
        },
        "full_sweep_4p00_7p50": {
            "S11_max_dB": float(np.max(s11_db)),
            "S22_max_dB": float(np.max(s22_db)),
            "S21_min_dB": float(np.min(s21_db)),
            "S21_max_dB": float(np.max(s21_db)),
            "Z0_real_min_ohm": float(np.min(z0_re[z0_valid])),
            "Z0_real_max_ohm": float(np.max(z0_re[z0_valid])),
            "eps_eff_min": float(np.min(eps_eff_phase)),
            "eps_eff_max": float(np.max(eps_eff_phase)),
        },
    }

    (run_dir / "line50_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "line50_verification.png"

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8), dpi=300)
    (ax_s11, ax_z0), (ax_s21, ax_eps) = axes
    el_lam = data["phi21_rad"][idx_f0] / (2.0 * math.pi)
    fig.suptitle(
        f"HFSS 2-Port Microstrip Thru-Line Verification  (w = {data['width_mm']:.1f} mm, L = {data['length_mm']:.1f} mm ≈ {el_lam:.2f} λg @ 5.8 GHz, RO4350B h = {spec['substrate']['height_mm']:.3f} mm)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # (a) Top-left: |S11| & |S22|
    ax_s11.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"目标工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax_s11.axhline(-20.0, color="#555555", linestyle="--", linewidth=1.0, label="-20 dB 参考线")
    ax_s11.axhline(-30.0, color="#999999", linestyle=":", linewidth=1.0, label="-30 dB 参考线")
    ax_s11.plot(freqs_ghz, s11_db, color="#1f5aa6", linewidth=2.0, label="|S11| (dB)")
    ax_s11.plot(freqs_ghz, s22_db, color="#e67e22", linewidth=1.5, linestyle="-.", label="|S22| (dB)")
    s11_floor = min(-48.0, math.floor(float(np.min(s11_db)) / 5.0) * 5.0 - 4.0)
    ax_s11.set_xlim(float(freqs_ghz[0]), float(freqs_ghz[-1]))
    ax_s11.set_ylim(s11_floor, -4.0)
    ax_s11.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax_s11.set_ylabel("回波损耗 (dB)", fontsize=10.0)
    ax_s11.grid(True, linestyle=":", alpha=0.45)
    ax_s11.legend(loc="upper left", fontsize=8.0, ncol=2, framealpha=0.92)
    ax_s11.annotate(
        f"5.80 GHz:\n|S11| = {s11_db[idx_f0]:.2f} dB\n带内最差 = {np.max(s11_db[band_mask]):.2f} dB",
        xy=(freqs_ghz[idx_f0], s11_db[idx_f0]),
        xytext=(5.98, -14.5),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1f5aa6", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.1),
    )
    ax_s11.set_title("(a) 回波损耗 |S11|, |S22| (50 Ω 端口归一化)", fontsize=10.8, pad=7)

    # (b) Bottom-left: |S21|
    ax_s21.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"目标工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax_s21.plot(freqs_ghz, s21_db, color="#117a37", linewidth=2.1, label="|S21| (dB)")
    s21_min = float(np.min(s21_db))
    ax_s21.set_xlim(float(freqs_ghz[0]), float(freqs_ghz[-1]))
    ax_s21.set_ylim(s21_min - 0.08, 0.02)
    ax_s21.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax_s21.set_ylabel("传输系数 |S21| (dB)", fontsize=10.0)
    ax_s21.grid(True, linestyle=":", alpha=0.45)
    ax_s21.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    ax_s21.annotate(
        f"5.80 GHz:\n|S21| = {s21_db[idx_f0]:.3f} dB\n单位插损 = {il_db_per_cm[idx_f0]:.3f} dB/cm",
        xy=(freqs_ghz[idx_f0], s21_db[idx_f0]),
        xytext=(5.98, s21_min - 0.055 if s21_db[idx_f0] > (s21_min - 0.02) else 0.02 - 0.06),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#117a37", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#117a37", lw=1.1),
    )
    ax_s21.set_title("(b) 传输插损 |S21| (独立纵轴，无重叠误导)", fontsize=10.8, pad=7)

    # (c) Top-right: HFSS Re(Z0)
    z0_plot = np.where(z0_valid, z0_re, np.nan)
    ax_z0.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"目标工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax_z0.axhspan(48.0, 52.0, color="#dce8f8", alpha=0.55, label="50 ± 2 Ω 容差带")
    ax_z0.axhline(50.0, color="#444444", linestyle="--", linewidth=1.1, label="50.0 Ω 目标")
    ax_z0.plot(freqs_ghz, z0_plot, color="#b03a2e", linewidth=2.1, label=r"HFSS ABCD $\mathrm{Re}(Z_0)$ ($\Omega$)")
    ax_z0.set_xlim(float(freqs_ghz[0]), float(freqs_ghz[-1]))
    ax_z0.set_ylim(42.0, 58.0)
    ax_z0.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax_z0.set_ylabel(r"特征阻抗 $\mathrm{Re}(Z_0)$ ($\Omega$)", fontsize=10.0)
    ax_z0.grid(True, linestyle=":", alpha=0.45)
    ax_z0.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax_z0.annotate(
        "5.80 GHz:\n" + rf"$Z_0$ = {z0_re[idx_f0]:.2f} Ω" + f"\n带内: {np.min(z0_re[band_z0_mask]):.2f}–{np.max(z0_re[band_z0_mask]):.2f} Ω",
        xy=(freqs_ghz[idx_f0], z0_re[idx_f0]),
        xytext=(4.18, 53.5),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#b03a2e", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=1.1),
    )
    ax_z0.set_title(r"(c) HFSS ABCD 提取特征阻抗 $\mathrm{Re}(Z_0)$", fontsize=10.8, pad=7)

    # (d) Bottom-right: HFSS eps_eff
    eps_abcd_plot = np.where(z0_valid, eps_eff_abcd, np.nan)
    ax_eps.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"目标工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax_eps.plot(freqs_ghz, eps_eff_phase, color="#6c3483", linewidth=2.1, label=r"相位提取 $\varepsilon_{\mathrm{eff}}$")
    ax_eps.plot(freqs_ghz, eps_abcd_plot, color="#2980b9", linewidth=1.4, linestyle="--", label=r"ABCD 提取 $\varepsilon_{\mathrm{eff}}$")
    ax_eps.set_xlim(float(freqs_ghz[0]), float(freqs_ghz[-1]))
    ax_eps.set_ylim(2.70, 3.30)
    ax_eps.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax_eps.set_ylabel(r"有效介电常数 $\varepsilon_{\mathrm{eff}}$", fontsize=10.0)
    ax_eps.grid(True, linestyle=":", alpha=0.45)
    ax_eps.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax_eps.annotate(
        "5.80 GHz:\n"
        + rf"$\varepsilon_{{\mathrm{{eff}}}}$ = {eps_eff_phase[idx_f0]:.3f}"
        + f"\n"
        + rf"$\lambda_g$ = {lambda_g_mm[idx_f0]:.2f} mm ($\lambda_g/4$ = {lambda_g_mm[idx_f0]/4.0:.2f} mm)",
        xy=(freqs_ghz[idx_f0], eps_eff_phase[idx_f0]),
        xytext=(4.18, 2.83),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#6c3483", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.1),
    )
    ax_eps.set_title(r"(d) HFSS 提取有效介电常数 $\varepsilon_{\mathrm{eff}}$", fontsize=10.8, pad=7)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(_long_path(fig_path), dpi=300)
    plt.close(fig)
    return metrics, data


def plot_length_comparison(primary_data: dict, compare_data: dict, band_low: float = 5.70, band_high: float = 5.90) -> Path:
    """Plot a clean 2x2 comparison between shorter and longer thru-lines."""
    out_path = primary_data["run_dir"] / "figures" / "line50_length_comparison.png"
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), dpi=300)
    (ax1, ax3), (ax2, ax4) = axes

    l_long = primary_data["length_mm"]
    l_short = compare_data["length_mm"]
    fig.suptitle(
        f"HFSS 2-Port 50 Ω 微带线不同长度对比: L = {l_short:.1f} mm vs L = {l_long:.1f} mm (w = {primary_data['width_mm']:.1f} mm, RO4350B h = 0.508 mm)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    f_s, f_l = compare_data["freqs_ghz"], primary_data["freqs_ghz"]

    # (a) |S11|
    ax1.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax1.axhline(-20.0, color="#555555", linestyle="--", linewidth=1.0, label="-20 dB 参考线")
    ax1.axhline(-30.0, color="#999999", linestyle=":", linewidth=1.0, label="-30 dB 参考线")
    ax1.plot(f_s, compare_data["s11_db"], color="#1f5aa6", linewidth=2.0, label=f"L = {l_short:.1f} mm |S11|")
    ax1.plot(f_l, primary_data["s11_db"], color="#d35400", linewidth=2.0, label=f"L = {l_long:.1f} mm |S11|")
    floor = min(-48.0, math.floor(float(min(np.min(compare_data["s11_db"]), np.min(primary_data["s11_db"]))) / 5.0) * 5.0 - 4.0)
    ax1.set_xlim(float(f_l[0]), float(f_l[-1]))
    ax1.set_ylim(floor, -4.0)
    ax1.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax1.set_ylabel("|S11| (dB)", fontsize=10.0)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.2, ncol=2, framealpha=0.92)
    ax1.set_title("(a) 驻波/回波损耗 |S11| 对比", fontsize=10.8, pad=7)

    # (b) Total |S21|
    ax2.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax2.plot(f_s, compare_data["s21_db"], color="#1f5aa6", linewidth=2.0, label=f"L = {l_short:.1f} mm |S21|")
    ax2.plot(f_l, primary_data["s21_db"], color="#d35400", linewidth=2.0, label=f"L = {l_long:.1f} mm |S21|")
    ax2.set_xlim(float(f_l[0]), float(f_l[-1]))
    ax2.set_ylim(float(np.min(primary_data["s21_db"])) - 0.05, 0.02)
    ax2.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax2.set_ylabel("|S21| (dB)", fontsize=10.0)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8.4, framealpha=0.92)
    ax2.set_title("(b) 总传输损耗 |S21| 对比", fontsize=10.8, pad=7)

    # (c) Unit-length loss dB/cm
    ax3.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax3.plot(f_s, compare_data["il_db_per_cm"], color="#1f5aa6", linewidth=2.0, label=f"L = {l_short:.1f} mm 单位插损")
    ax3.plot(f_l, primary_data["il_db_per_cm"], color="#d35400", linewidth=2.0, linestyle="--", label=f"L = {l_long:.1f} mm 单位插损")
    ax3.set_xlim(float(f_l[0]), float(f_l[-1]))
    ax3.set_ylim(0.0, max(float(np.max(compare_data["il_db_per_cm"])), float(np.max(primary_data["il_db_per_cm"]))) + 0.03)
    ax3.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax3.set_ylabel("单位长度插损 (dB/cm)", fontsize=10.0)
    ax3.grid(True, linestyle=":", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=8.4, framealpha=0.92)
    ax3.set_title("(c) 单位长度衰减一致性验证 (dB/cm)", fontsize=10.8, pad=7)

    # (d) Re(Z0)
    z_s = np.where(compare_data["z0_valid"], np.real(compare_data["z0"]), np.nan)
    z_l = np.where(primary_data["z0_valid"], np.real(primary_data["z0"]), np.nan)
    ax4.axvspan(band_low, band_high, color="#d8eedc", alpha=0.65, label=f"工作带 ({band_low:.2f}–{band_high:.2f} GHz)")
    ax4.axhspan(48.0, 52.0, color="#dce8f8", alpha=0.55, label="50 ± 2 Ω 容差带")
    ax4.axhline(50.0, color="#444444", linestyle="--", linewidth=1.0, label="50.0 Ω 目标")
    ax4.plot(f_s, z_s, color="#1f5aa6", linewidth=2.0, label=rf"L = {l_short:.1f} mm $\mathrm{{Re}}(Z_0)$")
    ax4.plot(f_l, z_l, color="#d35400", linewidth=2.0, label=rf"L = {l_long:.1f} mm $\mathrm{{Re}}(Z_0)$ (半波奇异处留空)")
    ax4.set_xlim(float(f_l[0]), float(f_l[-1]))
    ax4.set_ylim(42.0, 58.0)
    ax4.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax4.set_ylabel(r"特征阻抗 $\mathrm{Re}(Z_0)$ ($\Omega$)", fontsize=10.0)
    ax4.grid(True, linestyle=":", alpha=0.45)
    ax4.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax4.set_title(r"(d) ABCD 提取特征阻抗 $\mathrm{Re}(Z_0)$ 对比", fontsize=10.8, pad=7)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(_long_path(out_path), dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs" / "subarray_20261201" / "line50_5p8_w1p1",
    )
    p.add_argument("--compare-dir", type=Path, default=None)
    args = p.parse_args()
    metrics, primary_data = analyze_run(args.run_dir.resolve())
    if args.compare_dir is not None:
        compare_data = compute_line_arrays(args.compare_dir.resolve())
        comp_path = plot_length_comparison(primary_data, compare_data)
        metrics["comparison_figure"] = str(comp_path)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
