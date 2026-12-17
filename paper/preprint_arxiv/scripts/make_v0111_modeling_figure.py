"""Generate Figure for RFDesignBench v0.11.1 declarative modeling, DFM & HFSS 2026.1 hardware verification."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import parse_touchstone


def _tight_crop(path: Path, pad: int = 8) -> Image.Image:
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    # Also crop away very faint grid/legend left margin if needed via bounding box
    bbox = diff.getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        # Trim tiny left legend in PyVista PNG (leftmost ~15% only if wide whitespace gap exists)
        w, h = im.size
        im_crop = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
        return im_crop
    return im


def main() -> None:
    out_dir = ROOT / "paper" / "preprint_arxiv" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real HFSS Touchstones
    s_thru = parse_touchstone(ROOT / "runs/rf_agent/modeling_v0111_phase_b_verify/b1_thru_sma/native.s2p", n_ports=2)
    f_t = np.array(s_thru["freqs_ghz"], dtype=float)
    S_t = np.array(s_thru["S"], dtype=complex)
    s11_t = 20.0 * np.log10(np.maximum(np.abs(S_t[:, 0, 0]), 1e-12))
    s21_t = 20.0 * np.log10(np.maximum(np.abs(S_t[:, 1, 0]), 1e-12))

    s_hp = parse_touchstone(ROOT / "runs/rf_agent/modeling_v0111_phase_b_verify/b2b_hairpin_bpf/native.s2p", n_ports=2)
    f_h = np.array(s_hp["freqs_ghz"], dtype=float)
    S_h = np.array(s_hp["S"], dtype=complex)
    s11_h = 20.0 * np.log10(np.maximum(np.abs(S_h[:, 0, 0]), 1e-12))
    s21_h = 20.0 * np.log10(np.maximum(np.abs(S_h[:, 1, 0]), 1e-12))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
    })

    fig = plt.figure(figsize=(13.2, 4.4), dpi=300, facecolor="white")
    gs = GridSpec(3, 3, figure=fig, width_ratios=[1.12, 1.38, 1.05], wspace=0.28, hspace=0.16)

    # Panel (a): Stock DSH Benchmarks (Arm A vs Arm C)
    ax_a = fig.add_subplot(gs[:, 0])
    cats = ["v0.10.1\nPlanar EM\nPass@4", "v0.10.2\nDFM-Realizable\nPass@4", "v0.11.0\n2.5D/3D 1st-Try\nValid Geom."]
    arm_a_vals = [100.0 * 1 / 6, 0.0, 100.0 * 1 / 4]
    arm_c_vals = [100.0 * 5 / 6, 100.0 * 5 / 6, 100.0 * 3 / 4]
    arm_a_lbls = ["1/6\n(16.7%)", "0/6\n(0.0%)*", "1/4\n(25.0%)"]
    arm_c_lbls = ["5/6\n(83.3%)", "5/6\n(83.3%)", "3/4\n(75.0%)"]

    x = np.arange(len(cats))
    w = 0.34
    bars_a = ax_a.bar(x - w / 2, arm_a_vals, width=w, color="#64748b", edgecolor="#334155", linewidth=0.7, label="Arm A (Raw JSON)")
    bars_c = ax_a.bar(x + w / 2, arm_c_vals, width=w, color="#0d9488", edgecolor="#115e59", linewidth=0.7, label="Arm C (compile_topology)")
    for b, txt in zip(bars_a, arm_a_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=7.2, color="#334155")
    for b, txt in zip(bars_c, arm_c_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#115e59")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=7.8)
    ax_a.set_ylim(0, 118)
    ax_a.set_ylabel("Rate (%)")
    ax_a.set_title("(a) Stock DSH Benchmarks (v0.10.1–v0.11.0)", fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.45, linewidth=0.6)
    ax_a.legend(loc="upper center", ncol=1, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.99))
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.text(0.02, -0.21, "*Arm A's sole v0.10.1 pass failed v0.10.2 EIA SMD & 50-ohm launch DFM.", transform=ax_a.transAxes, fontsize=6.7, color="#475569")

    # Panel (b): HFSS 2026.1 Touchstone Curves
    ax_b = fig.add_subplot(gs[:, 1])
    ax_b.axvspan(2.0, 5.0, color="#fff7ed", alpha=0.75, zorder=0)
    ax_b.plot(f_t, s21_t, color="#0f766e", lw=2.0, label="SMA Thru |S21| (Zo ≈ 50.0 Ω)")
    ax_b.plot(f_t, s11_t, color="#0284c7", lw=1.7, ls="--", label="SMA Thru |S11| (≤ -28.4 dB)")
    ax_b.plot(f_h, s21_h, color="#d97706", lw=2.0, label="Hairpin BPF |S21| (peak -1.21 dB)")
    ax_b.plot(f_h, s11_h, color="#dc2626", lw=1.5, ls="-.", label="Hairpin BPF |S11| (min -20.9 dB)")

    ax_b.axhline(-15.0, color="#94a3b8", lw=0.8, ls=":")
    ax_b.text(9.85, -14.1, "-15 dB", fontsize=7.0, color="#64748b", ha="right")
    ax_b.set_xlim(1.0, 10.0)
    ax_b.set_ylim(-50.0, 3.0)
    ax_b.set_xlabel("Frequency (GHz)")
    ax_b.set_ylabel("Magnitude (dB)")
    ax_b.set_title("(b) Verified HFSS 2026.1 Native Touchstones (v0.11.1)", fontweight="bold", pad=8)
    ax_b.grid(True, linestyle="--", alpha=0.45, linewidth=0.6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel (c): Cropped HFSS 2026.1 3D Audit ISO renders
    iso_specs = [
        (ROOT / "runs/rf_agent/modeling_v0111_phase_b_verify/b1_thru_sma/audit3d/b1_thru_sma_iso.png", "b1_thru_sma (7p PASS)"),
        (ROOT / "runs/rf_agent/modeling_v0111_phase_b_verify/b2a_wilkinson_1to4/audit3d/b2a_wilkinson_1to4_iso.png", "b2a_wilkinson_1to4 (8p PASS)"),
        (ROOT / "runs/rf_agent/modeling_v0111_phase_b_verify/b2b_hairpin_bpf/audit3d/b2b_hairpin_bpf_iso.png", "b2b_hairpin_bpf (20p PASS)"),
    ]
    for r_idx, (img_p, cap) in enumerate(iso_specs):
        ax_i = fig.add_subplot(gs[r_idx, 2])
        im_crop = _tight_crop(img_p, pad=4)
        # Drop left ~14% legend margin on PyVista screenshot to maximize 3D geometry visibility
        cw, ch = im_crop.size
        im_focus = im_crop.crop((int(cw * 0.14), 0, cw, ch))
        ax_i.imshow(im_focus)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        for sp in ax_i.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        ax_i.set_xlabel(cap, fontsize=7.2, fontweight="bold", color="#0f172a", labelpad=2)
        if r_idx == 0:
            ax_i.set_title("(c) Audited HFSS 3D Builds", fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.18)
    fig.savefig(out_dir / "fig_v0111_modeling_showcase.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v0111_modeling_showcase.png", dpi=300, bbox_inches="tight")
    print("WROTE:", out_dir / "fig_v0111_modeling_showcase.pdf")


if __name__ == "__main__":
    main()
