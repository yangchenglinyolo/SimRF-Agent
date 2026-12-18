"""Generate Figure for RFDesignBench v0.12.0-v0.12.3 full-stack physics closure, SMA de-embedding & 3D builds."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import parse_touchstone


def _tight_crop(path: Path, pad: int = 6, strip_left_frac: float = 0.14) -> Image.Image:
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        w, h = im.size
        im = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    if strip_left_frac > 0.0:
        cw, ch = im.size
        im = im.crop((int(cw * strip_left_frac), 0, cw, ch))
    return im


def main() -> None:
    out_dir = ROOT / "paper" / "preprint_arxiv" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real HFSS 2026.1 Touchstones: X-band SIW BPF + SMA + Tool #21 de-embedding
    s_m1 = parse_touchstone(ROOT / "runs/rf_agent/verify_v0120_phase_a/m1_siw_bpf_10g/m1_r2/native.s2p", n_ports=2)
    f_m1 = np.array(s_m1["freqs_ghz"], dtype=float)
    S_m1 = np.array(s_m1["S"], dtype=complex)
    m1_s11 = 20.0 * np.log10(np.maximum(np.abs(S_m1[:, 0, 0]), 1e-12))
    m1_s21 = 20.0 * np.log10(np.maximum(np.abs(S_m1[:, 1, 0]), 1e-12))

    s_sma = parse_touchstone(ROOT / "runs/rf_agent/verify_v0121_phase_b/siw_bpf_10g_sma/native.s2p", n_ports=2)
    f_sma = np.array(s_sma["freqs_ghz"], dtype=float)
    S_sma = np.array(s_sma["S"], dtype=complex)
    sma_s21 = 20.0 * np.log10(np.maximum(np.abs(S_sma[:, 1, 0]), 1e-12))

    s_de = parse_touchstone(ROOT / "runs/rf_agent/verify_v0121_phase_b/siw_bpf_10g_sma/deembedded.s2p", n_ports=2)
    f_de = np.array(s_de["freqs_ghz"], dtype=float)
    S_de = np.array(s_de["S"], dtype=complex)
    de_s21 = 20.0 * np.log10(np.maximum(np.abs(S_de[:, 1, 0]), 1e-12))

    # Load real HFSS 2026.1 Touchstone: Ka-band WR-34 Tee (ports 0, 2, 4 = TE10 modes)
    s_m2 = parse_touchstone(ROOT / "runs/rf_agent/verify_v0120_phase_a/m2_wr34_tee_25g/m2_r2/native.s6p", n_ports=6)
    f_m2 = np.array(s_m2["freqs_ghz"], dtype=float)
    S_m2 = np.array(s_m2["S"], dtype=complex)
    m2_s11 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 0, 0]), 1e-12))
    m2_s21 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 2, 0]), 1e-12))
    m2_s31 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 4, 0]), 1e-12))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "legend.fontsize": 6.9,
    })

    fig = plt.figure(figsize=(13.8, 4.9), dpi=300, facecolor="white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.32, 1.28], wspace=0.26)

    # Panel (a): Stock DSH End-to-End Benchmarks (v0.10.1 - v0.12.0)
    ax_a = fig.add_subplot(gs[0, 0])
    cats = [
        "v0.10.2\nPlanar DFM\nPass@4",
        "v0.11.0\n2.5D/3D\nR1 Geom.",
        "v0.11.0\n2.5D/3D\nEM Pass@4",
        "v0.12.0\n2.5D/3D\nEM Pass@4",
    ]
    arm_a_vals = [0.0, 25.0, 0.0, 0.0]
    arm_c_vals = [100.0 * 5 / 6, 75.0, 0.0, 100.0]
    arm_a_lbls = ["0/6\n(0%)", "1/4\n(25%)", "0/4\n(0%)", "0/4*\n(0%)"]
    arm_c_lbls = ["5/6\n(83.3%)", "3/4\n(75.0%)", "0/4\n(0%)", "4/4\n(100%)"]

    x = np.arange(len(cats))
    w = 0.35
    bars_a = ax_a.bar(x - w / 2, arm_a_vals, width=w, color="#64748b", edgecolor="#334155", linewidth=0.7, label="Arm A (Raw JSON)")
    bars_c = ax_a.bar(x + w / 2, arm_c_vals, width=w, color="#0d9488", edgecolor="#115e59", linewidth=0.7, label="Arm C (compile_topology + Physics)")
    for b, txt in zip(bars_a, arm_a_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, txt, ha="center", va="bottom", fontsize=6.8, color="#334155")
    for b, txt in zip(bars_c, arm_c_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#115e59")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=7.4)
    ax_a.set_ylim(0, 126)
    ax_a.set_ylabel("Rate (%)")
    ax_a.set_title("(a) Stock DSH Benchmarks (v0.10.2–v0.12.0)", fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.45, linewidth=0.6)
    ax_a.legend(loc="upper left", ncol=1, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.1)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.text(0.0, -0.17, "*Arm A baseline on identical M1+M2 gates from v0.11.0; v0.12.0 Arm C: 2 rds/trial, 0 blocks.", transform=ax_a.transAxes, fontsize=6.5, color="#475569")

    # Panel (b): Stacked real HFSS Touchstones (SIW De-embedding top + WR-34 Tee bottom)
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.42)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    ax_b1.axvspan(9.8, 10.2, color="#ccfbf1", alpha=0.75, zorder=0, label="9.8–10.2 GHz")
    ax_b1.plot(f_m1, m1_s21, color="#0f766e", lw=1.9, label="Bare SIW m1_r2 |S21|")
    ax_b1.plot(f_sma, sma_s21, color="#d97706", lw=1.5, ls="--", label="SMA-Loaded |S21|")
    ax_b1.plot(f_de, de_s21, color="#2563eb", lw=1.5, ls=":", label="Tool #21 De-Emb (0.37 dB RMS)")
    ax_b1.plot(f_m1, m1_s11, color="#64748b", lw=1.2, ls="-.", label="Bare m1_r2 |S11|")
    ax_b1.axhline(-14.0, color="#94a3b8", lw=0.75, ls=":")
    ax_b1.set_xlim(7.0, 13.0)
    ax_b1.set_ylim(-58.0, 3.0)
    ax_b1.set_xlabel("Frequency (GHz)", labelpad=2)
    ax_b1.set_ylabel("Mag. (dB)")
    ax_b1.set_title("(b) HFSS 2026.1 Native Touchstones (SIW+SMA & WR-34)", fontweight="bold", pad=7)
    ax_b1.grid(True, linestyle="--", alpha=0.4, linewidth=0.55)
    ax_b1.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.3)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    ax_b2.axvspan(24.5, 25.5, color="#fef3c7", alpha=0.75, zorder=0, label="24.5–25.5 GHz")
    ax_b2.plot(f_m2, m2_s21, color="#0f766e", lw=1.9, label="WR-34 m2_r2 |S21| (TE10)")
    ax_b2.plot(f_m2, m2_s31, color="#d97706", lw=1.5, ls="--", label="WR-34 m2_r2 |S31| (imb 0.02 dB)")
    ax_b2.plot(f_m2, m2_s11, color="#1d4ed8", lw=1.6, ls="-.", label="WR-34 m2_r2 |S11| (≤ -21.5 dB)")
    ax_b2.axhline(-20.0, color="#94a3b8", lw=0.75, ls=":")
    ax_b2.set_xlim(22.0, 28.0)
    ax_b2.set_ylim(-44.0, 2.5)
    ax_b2.set_xlabel("Frequency (GHz)", labelpad=2)
    ax_b2.set_ylabel("Mag. (dB)")
    ax_b2.grid(True, linestyle="--", alpha=0.4, linewidth=0.55)
    ax_b2.legend(loc="lower left", ncol=1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.4)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    # Panel (c): 2x2 grid of audited HFSS 2026.1 3D renders
    gs_c = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 2], wspace=0.08, hspace=0.26)
    iso_specs = [
        (ROOT / "runs/rf_agent/verify_v0121_phase_b/siw_bpf_10g_sma/audit3d/siw_bpf_10g_sma_iso.png", "siw_bpf_10g_sma\n(76 vias + 2x SMA, 5p PASS)"),
        (ROOT / "runs/rf_agent/verify_v0121_phase_b/wilkinson_1to4_sma/audit3d/wilkinson_1to4_sma_iso.png", "wilkinson_1to4_sma\n(5x SMA + 3x 0603, 7p PASS)"),
        (ROOT / "runs/rf_agent/verify_v0120_phase_a/m2_wr34_tee_25g/m2_r2/audit3d/m2_r2_iso.png", "m2_r2 WR-34 Tee\n(CNC fillet STEP, 2p PASS)"),
        (ROOT / "runs/rf_agent/verify_v0122_phase_c/patch_array_2x2_5p8g/audit3d/patch_array_2x2_5p8g_iso.png", "patch_array_2x2_5p8g\n(5.8 GHz 2x2 array, 18p PASS)"),
    ]
    for idx, (img_p, cap) in enumerate(iso_specs):
        r, c = divmod(idx, 2)
        ax_i = fig.add_subplot(gs_c[r, c])
        im_focus = _tight_crop(img_p, pad=4, strip_left_frac=0.14)
        ax_i.imshow(im_focus)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        for sp in ax_i.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        ax_i.set_xlabel(cap, fontsize=6.6, fontweight="bold", color="#0f172a", labelpad=2)
        if idx == 0:
            ax_i.set_title("(c) Audited HFSS 3D Builds (v0.12.0–v0.12.3)", fontweight="bold", pad=8, loc="left")

    fig.subplots_adjust(left=0.05, right=0.988, top=0.88, bottom=0.15)
    fig.savefig(out_dir / "fig_v0123_fullstack_closure.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v0123_fullstack_closure.png", dpi=300, bbox_inches="tight")
    print("WROTE:", out_dir / "fig_v0123_fullstack_closure.pdf")


if __name__ == "__main__":
    main()
