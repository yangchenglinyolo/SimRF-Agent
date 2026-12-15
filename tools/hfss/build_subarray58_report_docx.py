"""Generate 4-page staged 5.8 GHz feed-network DOCX & PDF report cloned from the HFSS template."""

from __future__ import annotations

import copy
import math
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_line50 import compute_line_arrays

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUNS_DIR = ROOT / "runs" / "subarray_20261201"
TEMPLATE_DOCX = RUNS_DIR / "双频单元设计.docx"
OUT_DOCX = RUNS_DIR / "5p8GHz功分馈网分阶段设计与HFSS结果.docx"
OUT_PDF = RUNS_DIR / "5p8GHz功分馈网分阶段设计与HFSS结果.pdf"
FIG_OUT_DIR = RUNS_DIR / "report_figures_5p8"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"


def _long_path(path: Path) -> str:
    abs_p = str(path.resolve())
    if not abs_p.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_p
    return abs_p


def parse_touchstone_snp(path: Path, nports: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse Touchstone v1 .sNp into (freqs_ghz, S_FxNxN)."""
    freq_mult = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}
    scale = 1.0
    fmt = "RI"
    tokens: list[str] = []
    for raw in Path(_long_path(path)).read_text(encoding="utf-8", errors="replace").splitlines():
        body = raw.split("!", 1)[0].strip()
        if not body:
            continue
        if body.startswith("#"):
            for tok in body[1:].upper().split():
                if tok in freq_mult:
                    scale = freq_mult[tok]
                elif tok in ("RI", "MA", "DB"):
                    fmt = tok
            continue
        if body.startswith("["):
            continue
        tokens.extend(body.split())
    row_len = 1 + 2 * nports * nports
    if len(tokens) % row_len != 0:
        raise ValueError(f"Expected multiple of {row_len} tokens in {path}, got {len(tokens)}")
    arr = np.asarray([float(t) for t in tokens], dtype=float).reshape(-1, row_len)
    freqs_ghz = arr[:, 0] * scale
    vals = arr[:, 1:].reshape(-1, nports, nports, 2)
    if fmt == "RI":
        s_mat = vals[..., 0] + 1j * vals[..., 1]
    elif fmt == "MA":
        rad = np.deg2rad(vals[..., 1])
        s_mat = vals[..., 0] * (np.cos(rad) + 1j * np.sin(rad))
    elif fmt == "DB":
        mag = np.power(10.0, vals[..., 0] / 20.0)
        rad = np.deg2rad(vals[..., 1])
        s_mat = mag * (np.cos(rad) + 1j * np.sin(rad))
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return freqs_ghz, s_mat


def db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def trim_whitespace_to_png(src: Path, dst: Path, pad: int = 18, left_frac: float = 0.0) -> Path:
    """Trim pure-white margins around HFSS/2D renders, optionally cropping sub-region from left_frac."""
    with Image.open(_long_path(src)) as im:
        rgb = im.convert("RGB")
        if left_frac > 0.0:
            rgb = rgb.crop((int(rgb.width * left_frac), 0, rgb.width, rgb.height))
        bg = Image.new("RGB", rgb.size, (255, 255, 255))
        diff = ImageChops.difference(rgb, bg)
        bbox = diff.getbbox()
        if bbox is not None:
            x0 = max(0, bbox[0] - pad)
            y0 = max(0, bbox[1] - pad)
            x1 = min(rgb.width, bbox[2] + pad)
            y1 = min(rgb.height, bbox[3] + pad)
            rgb = rgb.crop((x0, y0, x1, y1))
        rgb.save(_long_path(dst), format="PNG")
    return dst


def generate_all_figures() -> dict[str, Path]:
    """Prepare all 12 report PNGs from solved HFSS datasets and native renders."""
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs: dict[str, Path] = {}

    # ------------------------------------------------------------------
    # Page 1: line50_5p8_w1p1_L37 (Microstrip Thru-Line)
    # ------------------------------------------------------------------
    line_dir = RUNS_DIR / "line50_5p8_w1p1_L37"
    figs["p1_model"] = trim_whitespace_to_png(
        line_dir / "figures" / "hfss_isometric.png", FIG_OUT_DIR / "p1_model.png", left_frac=0.14
    )
    ldata = compute_line_arrays(line_dir)
    f1 = ldata["freqs_ghz"]
    i0_1 = int(np.argmin(np.abs(f1 - 5.80)))
    band1 = (f1 >= 5.70 - 1e-9) & (f1 <= 5.90 + 1e-9)
    z0_re = np.where(ldata["z0_valid"], np.real(ldata["z0"]), np.nan)

    # p1_z0.png (panel aspect ~649:418)
    p1_z0 = FIG_OUT_DIR / "p1_z0.png"
    fig, ax = plt.subplots(figsize=(6.49, 4.18), dpi=240)
    ax.axvspan(5.70, 5.90, color="#d8eedc", alpha=0.70, label="5.70–5.90 GHz")
    ax.axhspan(48.0, 52.0, color="#dce8f8", alpha=0.55, label="50 ± 2 Ω")
    ax.axhline(50.0, color="#444444", linestyle="--", linewidth=1.0, label="50.0 Ω 目标")
    ax.plot(f1, z0_re, color="#b03a2e", linewidth=2.1, label=r"ABCD 提取 $\mathrm{Re}(Z_0)$")
    ax.set_xlim(float(f1[0]), float(f1[-1]))
    ax.set_ylim(42.0, 58.0)
    ax.set_xlabel("频率 (GHz)", fontsize=9.5)
    ax.set_ylabel(r"特征阻抗 $\mathrm{Re}(Z_0)$ ($\Omega$)", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)
    z_band = z0_re[band1]
    ax.annotate(
        f"5.80 GHz:\n"
        + rf"$Z_0$ = {np.real(ldata['z0'][i0_1]):.2f} Ω"
        + f"\n带内: {np.nanmin(z_band):.2f}–{np.nanmax(z_band):.2f} Ω\n"
        + rf"$\varepsilon_{{\mathrm{{eff}}}}$ = {ldata['eps_eff_phase'][i0_1]:.3f}, $\lambda_g$ = {ldata['lambda_g_mm'][i0_1]:.2f} mm",
        xy=(5.80, np.real(ldata["z0"][i0_1])),
        xytext=(4.12, 53.0),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#b03a2e", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=1.0),
    )
    ax.set_title(r"HFSS 提取分布特征阻抗 $\mathrm{Re}(Z_0)$ (半波奇异点留空)", fontsize=10.0)
    fig.tight_layout()
    fig.savefig(_long_path(p1_z0), dpi=240)
    plt.close(fig)
    figs["p1_z0"] = p1_z0

    # p1_sparams.png (stacked 2 panels, aspect 1120:670, no twinx)
    p1_sp = FIG_OUT_DIR / "p1_sparams.png"
    fig, (ax_t, ax_b) = plt.subplots(
        2, 1, figsize=(11.2, 6.7), dpi=220, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.55]}
    )
    ax_t.axvspan(5.70, 5.90, color="#d8eedc", alpha=0.70)
    ax_t.plot(f1, ldata["s21_db"], color="#117a37", linewidth=2.1, label=r"$|S_{21}|$ (L = 37.0 mm)")
    ax_t.set_ylim(-0.26, 0.02)
    ax_t.set_ylabel(r"$|S_{21}|$ (dB)", fontsize=10.0)
    ax_t.grid(True, linestyle=":", alpha=0.45)
    ax_t.legend(loc="lower left", fontsize=8.8, framealpha=0.92)
    ax_t.annotate(
        f"5.80 GHz: |S21| = {ldata['s21_db'][i0_1]:.3f} dB ({ldata['il_db_per_cm'][i0_1]:.3f} dB/cm)",
        xy=(5.80, ldata["s21_db"][i0_1]),
        xytext=(5.98, -0.10),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#117a37", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#117a37", lw=1.0),
    )
    ax_t.set_title("L = 37.0 mm、w = 1.1 mm 50 Ω 微带直通线 HFSS S 参数 (RO4350B h = 0.508 mm)", fontsize=11.0)

    ax_b.axvspan(5.70, 5.90, color="#d8eedc", alpha=0.70, label="目标工作带 (5.70–5.90 GHz)")
    ax_b.axhline(-20.0, color="#555555", linestyle="--", linewidth=1.0, label="-20 dB 参考线")
    ax_b.axhline(-30.0, color="#999999", linestyle=":", linewidth=1.0, label="-30 dB 参考线")
    ax_b.plot(f1, ldata["s11_db"], color="#1f5aa6", linewidth=2.1, label=r"$|S_{11}|$")
    ax_b.plot(f1, ldata["s22_db"], color="#e67e22", linewidth=1.5, linestyle="-.", label=r"$|S_{22}|$")
    ax_b.set_xlim(4.00, 7.50)
    ax_b.set_ylim(-62.0, -5.0)
    ax_b.set_xlabel("频率 (GHz)", fontsize=10.0)
    ax_b.set_ylabel(r"$|S_{11}|,\ |S_{22}|$ (dB)", fontsize=10.0)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper left", fontsize=8.5, ncol=2, framealpha=0.92)
    ax_b.annotate(
        f"5.80 GHz: |S11| = {ldata['s11_db'][i0_1]:.2f} dB\n带内最差 = {np.max(ldata['s11_db'][band1]):.2f} dB\n全频带最差 = {np.max(ldata['s11_db']):.2f} dB",
        xy=(5.80, ldata["s11_db"][i0_1]),
        xytext=(5.98, -17.5),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1f5aa6", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0),
    )
    fig.tight_layout()
    fig.savefig(_long_path(p1_sp), dpi=220)
    plt.close(fig)
    figs["p1_sparams"] = p1_sp

    # Helper for 3-port Wilkinson plots (Pages 2 & 3)
    def _plot_wk3(run_name: str, title: str, out_sp: Path) -> None:
        rdir = RUNS_DIR / run_name
        f3, s3 = parse_touchstone_snp(rdir / "native.s3p", 3)
        i0 = int(np.argmin(np.abs(f3 - 5.80)))
        m_band = (f3 >= 5.70 - 1e-9) & (f3 <= 5.90 + 1e-9)
        s11 = db(s3[:, 0, 0])
        s22 = db(s3[:, 1, 1])
        s33 = db(s3[:, 2, 2])
        s23 = db(s3[:, 1, 2])
        s21 = db(s3[:, 1, 0])
        s31 = db(s3[:, 2, 0])
        bw_idx = np.where(np.maximum.reduce([s11, s22, s33, s23]) <= -20.0)[0]
        bw_lo, bw_hi = float(f3[bw_idx[0]]), float(f3[bw_idx[-1]])

        fig, ax = plt.subplots(figsize=(11.2, 6.7), dpi=220)
        ax.axvspan(bw_lo, bw_hi, color="#e8f3ff", alpha=0.55, label=f"全端口 ≤ -20 dB 带宽 ({bw_lo:.2f}–{bw_hi:.2f} GHz)")
        ax.axvspan(5.70, 5.90, color="#c8ebd1", alpha=0.80, label="目标工作带 (5.70–5.90 GHz)")
        ax.axhline(-20.0, color="#444444", linestyle="--", linewidth=1.1, label="-20 dB 指标线")
        ax.plot(f3, s21, color="#117a37", linewidth=2.1, label=r"$|S_{21}|$ (传输)")
        ax.plot(f3, s31, color="#27ae60", linewidth=1.7, linestyle="--", label=r"$|S_{31}|$ (传输)")
        ax.plot(f3, s11, color="#1f5aa6", linewidth=2.2, label=r"$|S_{11}|$ (输入回损)")
        ax.plot(f3, s22, color="#d35400", linewidth=1.9, label=r"$|S_{22}|$ (输出回损)")
        ax.plot(f3, s33, color="#e67e22", linewidth=1.5, linestyle="-.", label=r"$|S_{33}|$ (输出回损)")
        ax.plot(f3, s23, color="#8e44ad", linewidth=2.0, label=r"$|S_{23}|$ (端口隔离)")
        ax.set_xlim(float(f3[0]), float(f3[-1]))
        ax.set_ylim(-48.0, 0.0)
        ax.set_xlabel("频率 (GHz)", fontsize=10.5)
        ax.set_ylabel("S 参数幅度 (dB)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=8.3, ncol=2, framealpha=0.92)
        ax.annotate(
            f"5.80 GHz (带内最差):\n"
            f"|S11| = {s11[i0]:.2f} dB ({np.max(s11[m_band]):.2f})\n"
            f"|S22|/|S33| = {s22[i0]:.2f}/{s33[i0]:.2f} ({np.max(s22[m_band]):.2f})\n"
            f"|S23| = {s23[i0]:.2f} dB ({np.max(s23[m_band]):.2f})\n"
            f"|S21|/|S31| = {s21[i0]:.2f}/{s31[i0]:.2f} dB",
            xy=(5.80, float(s11[i0])),
            xytext=(6.12, -16.5),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1f5aa6", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0),
        )
        ax.set_title(title, fontsize=11.5)
        fig.tight_layout()
        fig.savefig(_long_path(out_sp), dpi=220)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Page 2: wk58_allsmooth_r1 (Compact All-Smooth Wilkinson Unit)
    # ------------------------------------------------------------------
    wk_dir = RUNS_DIR / "wk58_allsmooth_r1"
    figs["p2_model"] = trim_whitespace_to_png(
        wk_dir / "figures" / "hfss_isometric.png", FIG_OUT_DIR / "p2_model.png", left_frac=0.14
    )
    figs["p2_jsurf"] = trim_whitespace_to_png(
        wk_dir / "Jsurf.jpg", FIG_OUT_DIR / "p2_jsurf.png"
    )
    figs["p2_sparams"] = FIG_OUT_DIR / "p2_sparams.png"
    _plot_wk3(
        "wk58_allsmooth_r1",
        "5.8 GHz 紧凑全平滑 Wilkinson 单元 HFSS S 参数 (4.00–7.50 GHz)",
        figs["p2_sparams"],
    )

    # ------------------------------------------------------------------
    # Page 3: wk58_wide_r1 (Widened-Arm All-Smooth Wilkinson Unit)
    # ------------------------------------------------------------------
    wkw_dir = RUNS_DIR / "wk58_wide_r1"
    figs["p2w_model"] = trim_whitespace_to_png(
        wkw_dir / "figures" / "hfss_isometric.png", FIG_OUT_DIR / "p2w_model.png", left_frac=0.14
    )
    figs["p2w_jsurf"] = trim_whitespace_to_png(
        wkw_dir / "Jsurf.jpg", FIG_OUT_DIR / "p2w_jsurf.png"
    )
    figs["p2w_sparams"] = FIG_OUT_DIR / "p2w_sparams.png"
    _plot_wk3(
        "wk58_wide_r1",
        "5.8 GHz 宽臂全平滑 Wilkinson 单元 HFSS S 参数 (4.00–7.50 GHz)",
        figs["p2w_sparams"],
    )

    # Helper for 5-port 1-to-4 plots (Pages 3 & 4)
    def _plot_corp5(run_name: str, title: str, out_sp: Path) -> None:
        rdir = RUNS_DIR / run_name
        f5, s5 = parse_touchstone_snp(rdir / "native.s5p", 5)
        i0 = int(np.argmin(np.abs(f5 - 5.80)))
        m_band = (f5 >= 5.70 - 1e-9) & (f5 <= 5.90 + 1e-9)
        s11 = db(s5[:, 0, 0])
        sout = np.max(np.stack([db(s5[:, p, p]) for p in (1, 2, 3, 4)], axis=-1), axis=-1)
        siso = np.maximum(db(s5[:, 1, 2]), db(s5[:, 3, 4]))
        scross = np.max(
            np.stack([db(s5[:, 1, 3]), db(s5[:, 1, 4]), db(s5[:, 2, 3]), db(s5[:, 2, 4])], axis=-1),
            axis=-1,
        )
        s21_all = np.stack([db(s5[:, p, 0]) for p in (1, 2, 3, 4)], axis=-1)
        all_worst = np.maximum.reduce([s11, sout, siso, scross])
        bw_idx = np.where(all_worst <= -20.0)[0]
        bw_lo, bw_hi = float(f5[bw_idx[0]]), float(f5[bw_idx[-1]])

        fig, ax = plt.subplots(figsize=(11.2, 6.7), dpi=220)
        ax.axvspan(bw_lo, bw_hi, color="#e8f3ff", alpha=0.55, label=f"全端口 ≤ -20 dB 带宽 ({bw_lo:.2f}–{bw_hi:.2f} GHz)")
        ax.axvspan(5.70, 5.90, color="#c8ebd1", alpha=0.80, label="目标工作带 (5.70–5.90 GHz)")
        ax.axhline(-20.0, color="#444444", linestyle="--", linewidth=1.1, label="-20 dB 指标线")
        for p, col, ls in ((1, "#117a37", "-"), (2, "#1e8449", "--"), (3, "#27ae60", ":"), (4, "#52be80", "-.")):
            lbl = r"$|S_{21}|\text{–}|S_{51}|$ (四路传输)" if p == 1 else None
            ax.plot(f5, s21_all[:, p - 1], color=col, linestyle=ls, linewidth=1.6, label=lbl)
        ax.plot(f5, s11, color="#1f5aa6", linewidth=2.2, label=r"$|S_{11}|$ (输入回损)")
        ax.plot(f5, sout, color="#d35400", linewidth=2.0, label=r"$\max|S_{22}\text{–}S_{55}|$ (最差输出回损)")
        ax.plot(f5, siso, color="#8e44ad", linewidth=2.0, label=r"$\max(|S_{23}|,|S_{45}|)$ (同组隔离)")
        ax.plot(f5, scross, color="#7f8c8d", linewidth=1.5, linestyle="-.", label=r"跨组隔离 $\max|S_{ij}|$")

        ax.set_xlim(float(f5[0]), float(f5[-1]))
        ax.set_ylim(-48.0, 0.0)
        ax.set_xlabel("频率 (GHz)", fontsize=10.5)
        ax.set_ylabel("S 参数幅度 (dB)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=8.4, ncol=2, framealpha=0.92)
        ax.annotate(
            f"5.70–5.90 GHz 带内最差:\n"
            f"|S11| = {np.max(s11[m_band]):.2f} dB (5.80G: {s11[i0]:.2f})\n"
            f"|S22..S55| = {np.max(sout[m_band]):.2f} dB\n"
            f"|S23/S45| = {np.max(siso[m_band]):.2f} dB\n"
            f"S21..S51 = {np.min(s21_all[m_band]):.2f}..{np.max(s21_all[m_band]):.2f} dB",
            xy=(5.80, float(max(s11[i0], sout[i0], siso[i0]))),
            xytext=(6.22, -16.2),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1f5aa6", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#1f5aa6", lw=1.0),
        )
        ax.set_title(title, fontsize=11.5)
        fig.tight_layout()
        fig.savefig(_long_path(out_sp), dpi=220)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Page 3: corporate58_50mm_r1 (50 x 50 mm 1-to-4)
    # ------------------------------------------------------------------
    c50_dir = RUNS_DIR / "corporate58_50mm_r1"
    figs["p3_model"] = trim_whitespace_to_png(
        c50_dir / "figures" / "hfss_isometric.png", FIG_OUT_DIR / "p3_model.png", left_frac=0.14
    )
    figs["p3_layout"] = trim_whitespace_to_png(
        c50_dir / "figures" / "microstrip_layout_2d.png", FIG_OUT_DIR / "p3_layout.png", left_frac=0.50
    )
    figs["p3_sparams"] = FIG_OUT_DIR / "p3_sparams.png"
    _plot_corp5(
        "corporate58_50mm_r1",
        "5.8 GHz 50 × 50 mm 全平滑一分四馈网 HFSS S 参数 (4.00–7.50 GHz)",
        figs["p3_sparams"],
    )

    # ------------------------------------------------------------------
    # Page 4: corporate58_r8 (13 x 23 mm Compact 1-to-4)
    # ------------------------------------------------------------------
    cr8_dir = RUNS_DIR / "corporate58_r8"
    figs["p4_model"] = trim_whitespace_to_png(
        cr8_dir / "figures" / "hfss_isometric.png", FIG_OUT_DIR / "p4_model.png", left_frac=0.14
    )
    figs["p4_layout"] = trim_whitespace_to_png(
        cr8_dir / "figures" / "microstrip_layout_2d.png", FIG_OUT_DIR / "p4_layout.png", left_frac=0.50
    )
    figs["p4_sparams"] = FIG_OUT_DIR / "p4_sparams.png"
    _plot_corp5(
        "corporate58_r8",
        "5.8 GHz 缩尺寸 (13 × 23 mm) 全平滑一分四馈网 HFSS S 参数 (4.00–7.50 GHz)",
        figs["p4_sparams"],
    )

    return figs


# ----------------------------------------------------------------------
# Word XML builder helpers matching 双频单元设计.docx
# ----------------------------------------------------------------------
def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _wp(tag: str) -> str:
    return f"{{{WP_NS}}}{tag}"


def _a(tag: str) -> str:
    return f"{{{A_NS}}}{tag}"


def _pic(tag: str) -> str:
    return f"{{{PIC_NS}}}{tag}"


def _r(tag: str) -> str:
    return f"{{{R_NS}}}{tag}"


def make_rich_para(
    runs: list[tuple[str, bool]],
    *,
    style: str | None = None,
    jc: str | None = None,
    spacing_after: int | None = None,
) -> ET.Element:
    p = ET.Element(_w("p"))
    if style or jc or spacing_after is not None:
        ppr = ET.SubElement(p, _w("pPr"))
        if style:
            st = ET.SubElement(ppr, _w("pStyle"))
            st.set(_w("val"), style)
        if spacing_after is not None:
            sp = ET.SubElement(ppr, _w("spacing"))
            sp.set(_w("before"), "0")
            sp.set(_w("after"), str(spacing_after))
        if jc:
            al = ET.SubElement(ppr, _w("jc"))
            al.set(_w("val"), jc)
    for text, is_sub in runs:
        r = ET.SubElement(p, _w("r"))
        if is_sub:
            rpr = ET.SubElement(r, _w("rPr"))
            va = ET.SubElement(rpr, _w("vertAlign"))
            va.set(_w("val"), "subscript")
        t = ET.SubElement(r, _w("t"))
        if text.startswith(" ") or text.endswith(" "):
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text
    return p


def make_page_break_para() -> ET.Element:
    p = ET.Element(_w("p"))
    r = ET.SubElement(p, _w("r"))
    br = ET.SubElement(r, _w("br"))
    br.set(_w("type"), "page")
    return p


def fit_emu(img_path: Path, max_cx: int, max_cy: int) -> tuple[int, int]:
    with Image.open(_long_path(img_path)) as im:
        w, h = im.size
    scale = min(max_cx / w, max_cy / h)
    return int(round(w * scale)), int(round(h * scale))


def clone_drawing_para(template_p: ET.Element, rid: str, doc_id: int, img_path: Path, max_cx: int, max_cy: int) -> ET.Element:
    p = copy.deepcopy(template_p)
    cx, cy = fit_emu(img_path, max_cx, max_cy)
    extent = p.find(f".//{_wp('extent')}")
    if extent is not None:
        extent.set("cx", str(cx))
        extent.set("cy", str(cy))
    docpr = p.find(f".//{_wp('docPr')}")
    if docpr is not None:
        docpr.set("id", str(doc_id))
        docpr.set("name", f"Picture {doc_id}")
    cnvpr = p.find(f".//{_pic('cNvPr')}")
    if cnvpr is not None:
        cnvpr.set("id", str(doc_id))
        cnvpr.set("name", f"Picture {doc_id}")
    blip = p.find(f".//{_a('blip')}")
    if blip is not None:
        blip.set(_r("embed"), rid)
    aext = p.find(f".//{_a('xfrm')}/{_a('ext')}")
    if aext is not None:
        aext.set("cx", str(cx))
        aext.set("cy", str(cy))
    return p


def make_two_image_table(
    template_tbl: ET.Element,
    left_spec: tuple[str, int, Path, str],
    right_spec: tuple[str, int, Path, str],
    max_cx: int = 2699385,
    max_cy: int = 1850000,
) -> ET.Element:
    tbl = copy.deepcopy(template_tbl)
    cells = tbl.findall(f"./{_w('tr')}/{_w('tc')}")
    for tc, (rid, doc_id, img_path, cap) in zip(cells, (left_spec, right_spec)):
        paras = tc.findall(f"./{_w('p')}")
        img_p = paras[0]
        cx, cy = fit_emu(img_path, max_cx, max_cy)
        img_p.find(f".//{_wp('extent')}").set("cx", str(cx))
        img_p.find(f".//{_wp('extent')}").set("cy", str(cy))
        img_p.find(f".//{_wp('docPr')}").set("id", str(doc_id))
        img_p.find(f".//{_wp('docPr')}").set("name", f"Picture {doc_id}")
        img_p.find(f".//{_pic('cNvPr')}").set("id", str(doc_id))
        img_p.find(f".//{_pic('cNvPr')}").set("name", f"Picture {doc_id}")
        img_p.find(f".//{_a('blip')}").set(_r("embed"), rid)
        img_p.find(f".//{_a('xfrm')}/{_a('ext')}").set("cx", str(cx))
        img_p.find(f".//{_a('xfrm')}/{_a('ext')}").set("cy", str(cy))

        cap_p = paras[1]
        for child in list(cap_p):
            if child.tag != _w("pPr"):
                cap_p.remove(child)
        r = ET.SubElement(cap_p, _w("r"))
        t = ET.SubElement(r, _w("t"))
        t.text = cap
    return tbl


def build_docx(figs: dict[str, Path]) -> Path:
    if not TEMPLATE_DOCX.is_file():
        raise FileNotFoundError(f"Missing template DOCX: {TEMPLATE_DOCX}")

    # Register common namespaces so XML output remains clean
    for prefix, uri in (
        ("wpc", "http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"),
        ("mc", "http://schemas.openxmlformats.org/markup-compatibility/2006"),
        ("o", "urn:schemas-microsoft-com:office:office"),
        ("r", R_NS),
        ("m", "http://schemas.openxmlformats.org/officeDocument/2006/math"),
        ("v", "urn:schemas-microsoft-com:vml"),
        ("wp14", "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"),
        ("wp", WP_NS),
        ("w", W_NS),
        ("w14", W14_NS),
        ("w10", "urn:schemas-microsoft-com:office:word"),
        ("w15", "http://schemas.microsoft.com/office/word/2012/wordml"),
        ("wpg", "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"),
        ("wpi", "http://schemas.microsoft.com/office/word/2010/wordprocessingInk"),
        ("wne", "http://schemas.microsoft.com/office/word/2006/wordml"),
        ("wps", "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"),
        ("a", A_NS),
        ("pic", PIC_NS),
    ):
        ET.register_namespace(prefix, uri)

    with zipfile.ZipFile(_long_path(TEMPLATE_DOCX), "r") as zin:
        doc_tree = ET.fromstring(zin.read("word/document.xml"))
        rels_tree = ET.fromstring(zin.read("word/_rels/document.xml.rels"))
        template_body = doc_tree.find(_w("body"))
        template_tbl = template_body.find(_w("tbl"))
        template_wide_img_p = [
            el for el in template_body if el.tag == _w("p") and el.find(f".//{_a('blip')}") is not None
        ][0]
        template_sect = copy.deepcopy(template_body.find(_w("sectPr")))

        # Map our 15 PNGs onto rIds rId12..rId23 plus new rId28..rId30
        ordered_keys = [
            ("rId12", 1, "p1_model"),
            ("rId13", 2, "p1_z0"),
            ("rId14", 3, "p1_sparams"),
            ("rId15", 4, "p2_model"),
            ("rId16", 5, "p2_jsurf"),
            ("rId17", 6, "p2_sparams"),
            ("rId28", 7, "p2w_model"),
            ("rId29", 8, "p2w_jsurf"),
            ("rId30", 9, "p2w_sparams"),
            ("rId18", 10, "p3_model"),
            ("rId19", 11, "p3_layout"),
            ("rId20", 12, "p3_sparams"),
            ("rId21", 13, "p4_model"),
            ("rId22", 14, "p4_layout"),
            ("rId23", 15, "p4_sparams"),
        ]
        rid_to_media = {rid: f"media/report_img{idx}.png" for rid, idx, _ in ordered_keys}

        # Update existing rels targets & append rId28..rId30
        seen_rids = set()
        for rel in rels_tree:
            rid = rel.attrib.get("Id")
            seen_rids.add(rid)
            if rid in rid_to_media:
                rel.set("Target", rid_to_media[rid])
        img_rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
        for rid in ("rId28", "rId29", "rId30"):
            if rid not in seen_rids:
                el = ET.SubElement(rels_tree, "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")
                el.set("Id", rid)
                el.set("Type", img_rel_type)
                el.set("Target", rid_to_media[rid])

        # Clear body and populate 4 pages strictly matching template
        for child in list(template_body):
            template_body.remove(child)

        # Page 1: Title + Heading 1 + Shared Stackup + Section 1.1 (Microstrip Thru-Line)
        template_body.append(make_rich_para([("5.8 GHz 功分馈网分阶段设计与 HFSS 结果", False)], style="28"))
        template_body.append(make_rich_para([("5.8 GHz 微带线与 Wilkinson 功分馈网", False)], style="2"))
        template_body.append(
            make_rich_para(
                [
                    ("共用板材与口径：Rogers RO4350B 基板（h = 0.508 mm / 20 mil，ε", False),
                    ("r", True),
                    (" = 3.66，tanδ = 0.0037），双面 35 μm（1 oz）实体铜，50 Ω 集总端口，4.00–7.50 GHz 351 点插值扫频；基准线宽 w", False),
                    ("50", True),
                    (" = 1.1 mm、w", False),
                    ("70", True),
                    (" = 0.6 mm，几何均落于 0.1 mm 栅格。", False),
                ]
            )
        )
        template_body.append(make_rich_para([("5.8 GHz 50 Ω 微带直通线", False)], style="3"))
        template_body.append(
            make_rich_para(
                [
                    ("尺寸：板框 12.0 × 37.0 mm，线宽 w", False),
                    ("50", True),
                    (" = 1.1 mm，直通线长 L = 37.0 mm（约 1.22 λ", False),
                    ("g", True),
                    (" @ 5.80 GHz，已与 L = 10.0 mm 短线交叉验证）。", False),
                ]
            )
        )
        template_body.append(
            make_rich_para(
                [
                    ("HFSS 结果：4.00–7.50 GHz 351 点插值扫频，全频带最差 S", False),
                    ("11", True),
                    (" −29.43 dB，5.70–5.90 GHz 带内最差 S", False),
                    ("11", True),
                    (" −43.43 dB；中心 5.80 GHz：S", False),
                    ("11", True),
                    (" −49.94 dB，S", False),
                    ("21", True),
                    (" −0.180 dB（0.049 dB/cm），ABCD 提取 Z", False),
                    ("0", True),
                    (" = 49.85 Ω（带内 49.66–50.04 Ω），ε", False),
                    ("eff", True),
                    (" = 2.913，λ", False),
                    ("g", True),
                    (" = 30.28 mm。", False),
                ]
            )
        )
        template_body.append(
            make_two_image_table(
                template_tbl,
                ("rId12", 1, figs["p1_model"], "HFSS 模型"),
                ("rId13", 2, figs["p1_z0"], "HFSS 提取特征阻抗 Re(Z₀)"),
                max_cy=1750000,
            )
        )
        template_body.append(
            clone_drawing_para(template_wide_img_p, "rId14", 3, figs["p1_sparams"], 5183505, 2850000)
        )
        template_body.append(make_rich_para([("HFSS S 参数", False)], style="8", jc="center"))
        template_body.append(make_page_break_para())

        # Page 2: Section 1.2 (Compact Unit 5.8 GHz All-Smooth Wilkinson)
        template_body.append(make_rich_para([("5.8 GHz 紧凑全平滑 Wilkinson 功分器单元", False)], style="3"))
        template_body.append(
            make_rich_para(
                [
                    ("尺寸：板框 10.0 × 14.0 mm（140 mm²）；w", False),
                    ("50", True),
                    (" = 1.1 mm，70.7 Ω 支路线宽 w", False),
                    ("70", True),
                    (" = 0.6 mm、臂长 7.0 mm（弧后 7.48 mm）、臂中心距 2.4 mm（半距 1.2 mm），转弯圆角 R = 0.5 mm、内 T 结圆弧 R", False),
                    ("f", True),
                    (" = 0.15 mm、输出渐变 0.6 mm；配 1.5 × 0.8 mm（0603）直接 100 Ω 隔离电阻。", False),
                ]
            )
        )
        template_body.append(
            make_rich_para(
                [
                    ("HFSS 结果：4.00–7.50 GHz 351 点插值扫频，5.70–5.90 GHz 带内最差 S", False),
                    ("11", True),
                    (" −25.77 dB、S", False),
                    ("22", True),
                    (" / S", False),
                    ("33", True),
                    (" −27.09 / −27.11 dB、S", False),
                    ("23", True),
                    (" −31.81 dB；中心 5.80 GHz：S", False),
                    ("11", True),
                    (" −26.20 dB、S", False),
                    ("21", True),
                    (" / S", False),
                    ("31", True),
                    (" −3.12 / −3.12 dB、S", False),
                    ("23", True),
                    (" −35.20 dB，全端口 ≤ −20 dB 带宽 4.88–7.15 GHz（2.27 GHz）。", False),
                ]
            )
        )
        template_body.append(
            make_two_image_table(
                template_tbl,
                ("rId15", 4, figs["p2_model"], "HFSS 模型"),
                ("rId16", 5, figs["p2_jsurf"], "HFSS 表面电流（独立色标）"),
                max_cy=1800000,
            )
        )
        template_body.append(
            clone_drawing_para(template_wide_img_p, "rId17", 6, figs["p2_sparams"], 5183505, 2950000)
        )
        template_body.append(make_rich_para([("HFSS S 参数", False)], style="8", jc="center"))
        template_body.append(make_page_break_para())

        # Page 3: Section 1.3 (Widened-Arm Unit 5.8 GHz All-Smooth Wilkinson)
        template_body.append(make_rich_para([("5.8 GHz 宽臂全平滑 Wilkinson 功分器单元", False)], style="3"))
        template_body.append(
            make_rich_para(
                [
                    ("尺寸：板框 12.0 × 14.0 mm（168 mm²）；两臂中心距拉宽至 4.8 mm（半距 2.4 mm、内铜间隙 4.2 mm，弧长 7.59 mm），底圆角 R = 1.5 mm、S 弯半径 R", False),
                    ("s", True),
                    (" = 1.2 mm、内 T 结圆弧 R", False),
                    ("f", True),
                    (" = 0.20 mm、渐变 0.6 mm；输出间距 2.4 mm 配 1.5 × 0.8 mm（0603）直接 100 Ω 电阻。", False),
                ]
            )
        )
        template_body.append(
            make_rich_para(
                [
                    ("HFSS 结果：4.00–7.50 GHz 351 点插值扫频，5.70–5.90 GHz 带内最差 S", False),
                    ("11", True),
                    (" −21.00 dB、S", False),
                    ("22", True),
                    (" / S", False),
                    ("33", True),
                    (" −25.09 / −25.09 dB、S", False),
                    ("23", True),
                    (" −29.62 dB；中心 5.80 GHz：S", False),
                    ("11", True),
                    (" −21.21 dB、S", False),
                    ("21", True),
                    (" / S", False),
                    ("31", True),
                    (" −3.14 / −3.14 dB、S", False),
                    ("23", True),
                    (" −30.18 dB，全端口 ≤ −20 dB 带宽 5.35–6.98 GHz（1.63 GHz）。", False),
                ]
            )
        )
        template_body.append(
            make_two_image_table(
                template_tbl,
                ("rId28", 7, figs["p2w_model"], "HFSS 模型"),
                ("rId29", 8, figs["p2w_jsurf"], "HFSS 表面电流（独立色标）"),
                max_cy=1800000,
            )
        )
        template_body.append(
            clone_drawing_para(template_wide_img_p, "rId30", 9, figs["p2w_sparams"], 5183505, 2950000)
        )
        template_body.append(make_rich_para([("HFSS S 参数", False)], style="8", jc="center"))
        template_body.append(make_page_break_para())

        # Page 4: Section 1.4 (50x50 mm 1-to-4)
        template_body.append(make_rich_para([("5.8 GHz 50×50 mm 全平滑一分四馈网", False)], style="3"))
        template_body.append(
            make_rich_para(
                [("尺寸：板框 50.0 × 50.0 mm（2500 mm²，兼容阵列探针坐标 ±12.5, −9.1 / +15.9 mm，中心预留 2.4 GHz 避让区）；两级 70.7 Ω 臂长 7.0 mm、半距 1.2 mm、圆角 0.5 mm、渐变 0.6 mm；两级配 1.5 × 0.8 mm（0603）直接桥接 100 Ω 电阻。", False)]
            )
        )
        template_body.append(
            make_rich_para(
                [
                    ("HFSS 结果：4.00–7.50 GHz 351 点插值扫频，5.70–5.90 GHz 最差 S", False),
                    ("11", True),
                    (" −26.77 dB、S", False),
                    ("22", True),
                    ("–S", False),
                    ("55", True),
                    (" −26.47 dB、S", False),
                    ("23", True),
                    (" / S", False),
                    ("45", True),
                    (" −25.73 dB、跨组 ≤ −32.78 dB；中心 5.80 GHz：S", False),
                    ("11", True),
                    (" −28.32 dB，四路插损 −6.39 ~ −6.33 dB，最大幅差 0.068 dB、相差 0.557°，全端口 ≤ −20 dB 带宽 5.21–6.36 GHz（1.15 GHz）。", False),
                ]
            )
        )
        template_body.append(
            make_two_image_table(
                template_tbl,
                ("rId18", 10, figs["p3_model"], "HFSS 模型"),
                ("rId19", 11, figs["p3_layout"], "HFSS 底层馈网版图（50 × 50 mm）"),
                max_cy=1800000,
            )
        )
        template_body.append(
            clone_drawing_para(template_wide_img_p, "rId20", 12, figs["p3_sparams"], 5183505, 2950000)
        )
        template_body.append(make_rich_para([("HFSS S 参数", False)], style="8", jc="center"))
        template_body.append(make_page_break_para())

        # Page 5: Section 1.5 (Compact 13x23 mm 1-to-4)
        template_body.append(make_rich_para([("5.8 GHz 缩尺寸全平滑一分四馈网", False)], style="3"))
        template_body.append(
            make_rich_para(
                [("尺寸：板框压缩至 13.0 × 23.0 mm（299 mm²，较 50 × 50 mm 面积缩减 88.0%）；两级 70.7 Ω 臂长 7.0 mm、半距 1.2 mm、圆角 0.5 mm、渐变 0.6 mm，S 弯半径 1.2 mm，二级中心 x = ±3.2 mm，四输出口 x = ±2.0 / ±4.4 mm；两级配 1.5 × 0.8 mm（0603）直接 100 Ω 电阻。", False)]
            )
        )
        template_body.append(
            make_rich_para(
                [
                    ("HFSS 结果：4.00–7.50 GHz 351 点插值扫频，5.70–5.90 GHz 最差 S", False),
                    ("11", True),
                    (" −31.25 dB、S", False),
                    ("22", True),
                    ("–S", False),
                    ("55", True),
                    (" −24.47 dB、S", False),
                    ("23", True),
                    (" / S", False),
                    ("45", True),
                    (" −27.26 dB、跨组 ≤ −30.53 dB；中心 5.80 GHz：S", False),
                    ("11", True),
                    (" −37.56 dB，四路插损 −6.21 ~ −6.16 dB，最大幅差 0.059 dB、相差 0.274°，全端口 ≤ −20 dB 带宽 5.18–6.36 GHz（1.18 GHz）。", False),
                ]
            )
        )
        template_body.append(
            make_two_image_table(
                template_tbl,
                ("rId21", 13, figs["p4_model"], "HFSS 模型"),
                ("rId22", 14, figs["p4_layout"], "HFSS 缩尺寸馈网版图（13 × 23 mm）"),
                max_cy=1800000,
            )
        )
        template_body.append(
            clone_drawing_para(template_wide_img_p, "rId23", 15, figs["p4_sparams"], 5183505, 2950000)
        )
        template_body.append(make_rich_para([("HFSS S 参数", False)], style="8", jc="center"))
        template_body.append(template_sect)

        mc_attr = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable"
        if mc_attr in doc_tree.attrib:
            doc_tree.set(mc_attr, "w14")
        new_doc_bytes = ET.tostring(doc_tree, encoding="utf-8", xml_declaration=True)
        ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/relationships")
        new_rels_bytes = ET.tostring(rels_tree, encoding="utf-8", xml_declaration=True)

        with zipfile.ZipFile(_long_path(OUT_DOCX), "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename.startswith("word/media/"):
                    continue
                if item.filename == "word/document.xml":
                    zout.writestr(item.filename, new_doc_bytes)
                elif item.filename == "word/_rels/document.xml.rels":
                    zout.writestr(item.filename, new_rels_bytes)
                else:
                    zout.writestr(item, zin.read(item.filename))
            for rid, idx, fig_key in ordered_keys:
                zout.write(_long_path(figs[fig_key]), arcname=f"word/{rid_to_media[rid]}")

    return OUT_DOCX


def export_pdf_via_word(docx_path: Path, pdf_path: Path) -> Path:
    import win32com.client

    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        doc = word.Documents.Open(str(docx_path.resolve()), ReadOnly=True)
        doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
    finally:
        if doc is not None:
            try:
                doc.Close(SaveChanges=0)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit(SaveChanges=0)
            except Exception:
                pass
    return pdf_path


def main() -> None:
    figs = generate_all_figures()
    print(f"Generated {len(figs)} figures in {FIG_OUT_DIR}", flush=True)
    docx_p = build_docx(figs)
    print(f"Built DOCX: {docx_p}", flush=True)
    pdf_p = export_pdf_via_word(docx_p, OUT_PDF)
    print(f"Exported PDF: {pdf_p} ({pdf_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
