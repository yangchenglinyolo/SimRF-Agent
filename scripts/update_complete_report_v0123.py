"""Update RFDesignBench_系统架构_工具体系与5p8GHz功分馈网完整报告.docx & .pdf through v0.12.3."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.evidence_reliability import parse_touchstone

RUNS_5P8 = ROOT / "runs" / "subarray_20261201"
FIG_DIR = RUNS_5P8 / "report_figures_5p8"
DOCX_PATH = RUNS_5P8 / "RFDesignBench_系统架构_工具体系与5p8GHz功分馈网完整报告.docx"
PDF_PATH = RUNS_5P8 / "RFDesignBench_系统架构_工具体系与5p8GHz功分馈网完整报告.pdf"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"

for pfx, uri in (
    ("w", W_NS),
    ("w14", W14_NS),
    ("wp", WP_NS),
    ("a", A_NS),
    ("pic", PIC_NS),
    ("r", R_NS),
    ("mc", MC_NS),
):
    ET.register_namespace(pfx, uri)


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _wp(tag: str) -> str:
    return f"{{{WP_NS}}}{tag}"


def _a(tag: str) -> str:
    return f"{{{A_NS}}}{tag}"


def _r(tag: str) -> str:
    return f"{{{R_NS}}}{tag}"


def _tight_crop(path: Path, pad: int = 8, strip_left_frac: float = 0.14) -> Image.Image:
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


def generate_report_figures() -> tuple[Path, Path]:
    """Generate two publication-grade Chinese figures for the v0.12.3 full report."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
    })

    # 1. Section 2: 2x2 Audited HFSS 3D Builds Showcase
    audit_fig_p = FIG_DIR / "v0123_audit3d_showcase.png"
    specs = [
        (
            ROOT / "runs/rf_agent/verify_v0121_phase_b/siw_bpf_10g_sma/audit3d/siw_bpf_10g_sma_iso.png",
            "(a) siw_bpf_10g_sma（10 GHz 76 过孔 SIW + 双 3D SMA，5 步收敛 PASS）",
        ),
        (
            ROOT / "runs/rf_agent/verify_v0121_phase_b/wilkinson_1to4_sma/audit3d/wilkinson_1to4_sma_iso.png",
            "(b) wilkinson_1to4_sma（3 GHz 五端口一分四 + 5×3D SMA + 3×0603，7 步 PASS）",
        ),
        (
            ROOT / "runs/rf_agent/verify_v0120_phase_a/m2_wr34_tee_25g/m2_r2/audit3d/m2_r2_iso.png",
            "(c) m2_r2 WR-34 H 面波导功分器（CNC 倒角 OCCT STEP，2 步收敛 PASS）",
        ),
        (
            ROOT / "runs/rf_agent/verify_v0122_phase_c/patch_array_2x2_5p8g/audit3d/patch_array_2x2_5p8g_iso.png",
            "(d) patch_array_2x2_5p8g（5.8 GHz H 树 2×2 贴片阵，18 步收敛 PASS）",
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.9), dpi=240, facecolor="white")
    for ax, (img_p, cap) in zip(axes.flat, specs):
        ax.imshow(_tight_crop(img_p, pad=5, strip_left_frac=0.14))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.9)
        ax.set_title(cap, fontsize=8.8, fontweight="bold", color="#0f172a", pad=6)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.03, wspace=0.08, hspace=0.18)
    fig.savefig(audit_fig_p, dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 2. Case 4: Stock DSH Benchmark Progression + Verified Native HFSS Touchstones
    bench_fig_p = FIG_DIR / "v0123_fullstack_benchmark_sparam.png"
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

    s_m2 = parse_touchstone(ROOT / "runs/rf_agent/verify_v0120_phase_a/m2_wr34_tee_25g/m2_r2/native.s6p", n_ports=6)
    f_m2 = np.array(s_m2["freqs_ghz"], dtype=float)
    S_m2 = np.array(s_m2["S"], dtype=complex)
    m2_s11 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 0, 0]), 1e-12))
    m2_s21 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 2, 0]), 1e-12))
    m2_s31 = 20.0 * np.log10(np.maximum(np.abs(S_m2[:, 4, 0]), 1e-12))

    fig = plt.figure(figsize=(12.2, 5.4), dpi=240, facecolor="white")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.25], wspace=0.22)

    ax_a = fig.add_subplot(gs[0, 0])
    cats = [
        "v0.10.2\n平面 DFM\nPass@4",
        "v0.11.0\n2.5D/3D 首轮\n有效几何",
        "v0.11.0\n2.5D/3D\nEM Pass@4",
        "v0.12.0\n2.5D/3D\nEM Pass@4",
    ]
    arm_a_vals = [0.0, 25.0, 0.0, 0.0]
    arm_c_vals = [100.0 * 5 / 6, 75.0, 0.0, 100.0]
    arm_a_lbls = ["0/6\n(0%)", "1/4\n(25%)", "0/4\n(0%)", "0/4*\n(0%)"]
    arm_c_lbls = ["5/6\n(83.3%)", "3/4\n(75.0%)", "0/4\n(0%)", "4/4\n(100%)"]
    x = np.arange(len(cats))
    w = 0.35
    b_a = ax_a.bar(x - w / 2, arm_a_vals, width=w, color="#64748b", edgecolor="#334155", linewidth=0.7, label="对照组 A（原始 JSON）")
    b_c = ax_a.bar(x + w / 2, arm_c_vals, width=w, color="#0d9488", edgecolor="#115e59", linewidth=0.7, label="实验组 C（compile_topology + 物理闭环）")
    for b, t in zip(b_a, arm_a_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, t, ha="center", va="bottom", fontsize=7.6, color="#334155")
    for b, t in zip(b_c, arm_c_lbls):
        ax_a.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, t, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#115e59")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=8.2)
    ax_a.set_ylim(0, 126)
    ax_a.set_ylabel("通过率 / 合格率 (%)", fontsize=9.0)
    ax_a.set_title("(a) Stock DSH 端到端全栈建模与闭环达标跃升", fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.45, linewidth=0.6)
    ax_a.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.text(0.0, -0.16, "*注：v0.12.0 对照组沿用 v0.11.0 同指标口径 Arm A 基线；Arm C 4/4 均为 2 轮达标、0 次几何阻塞。", transform=ax_a.transAxes, fontsize=7.2, color="#475569")

    gs_r = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.44)
    ax_b1 = fig.add_subplot(gs_r[0, 0])
    ax_b2 = fig.add_subplot(gs_r[1, 0])

    ax_b1.axvspan(9.8, 10.2, color="#ccfbf1", alpha=0.75, zorder=0, label="通带 9.8–10.2 GHz")
    ax_b1.plot(f_m1, m1_s21, color="#0f766e", lw=2.0, label="裸片 SIW m1_r2 |S21|")
    ax_b1.plot(f_sma, sma_s21, color="#d97706", lw=1.6, ls="--", label="带双 SMA 夹具 |S21|")
    ax_b1.plot(f_de, de_s21, color="#2563eb", lw=1.7, ls=":", label="工具 21 去嵌 |S21| (RMS 误差 0.371 dB)")
    ax_b1.plot(f_m1, m1_s11, color="#64748b", lw=1.3, ls="-.", label="裸片 m1_r2 |S11|")
    ax_b1.axhline(-14.0, color="#94a3b8", lw=0.8, ls=":")
    ax_b1.set_xlim(7.0, 13.0)
    ax_b1.set_ylim(-58.0, 3.0)
    ax_b1.set_xlabel("频率 (GHz)", labelpad=2)
    ax_b1.set_ylabel("S 参数幅度 (dB)")
    ax_b1.set_title("(b) 10 GHz SIW 滤波器裸片 vs. 3D SMA 去嵌与 25 GHz WR-34 实测曲线", fontweight="bold", pad=7)
    ax_b1.grid(True, linestyle="--", alpha=0.4, linewidth=0.55)
    ax_b1.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.9)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)

    ax_b2.axvspan(24.5, 25.5, color="#fef3c7", alpha=0.75, zorder=0, label="目标频段 24.5–25.5 GHz")
    ax_b2.plot(f_m2, m2_s21, color="#0f766e", lw=2.0, label="WR-34 m2_r2 |S21| (TE10)")
    ax_b2.plot(f_m2, m2_s31, color="#d97706", lw=1.6, ls="--", label="WR-34 m2_r2 |S31| (不平衡 0.020 dB)")
    ax_b2.plot(f_m2, m2_s11, color="#1d4ed8", lw=1.7, ls="-.", label="WR-34 m2_r2 |S11| (全频带 ≤ -21.47 dB)")
    ax_b2.axhline(-20.0, color="#94a3b8", lw=0.8, ls=":")
    ax_b2.set_xlim(22.0, 28.0)
    ax_b2.set_ylim(-44.0, 2.5)
    ax_b2.set_xlabel("频率 (GHz)", labelpad=2)
    ax_b2.set_ylabel("S 参数幅度 (dB)")
    ax_b2.grid(True, linestyle="--", alpha=0.4, linewidth=0.55)
    ax_b2.legend(loc="lower left", ncol=1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=7.0)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(bench_fig_p, dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 3. Chapter 2: Prior-Art Literature & GitHub Open-Source Gallery (2x3)
    prior_fig_p = FIG_DIR / "v0123_prior_art_gallery.png"
    bdir = Path(r"C:\Users\admin\.gemini\antigravity\brain\5e7533b2-fe44-48da-ba29-a5f6c28fa063\browser_evidence")
    prior_specs = [
        (bdir / "9b198f3d-40a9-4a2b-b3df-a7c115e73761" / "final_step_2.png", "(a) LADS / LEAM (EuCAP 2026 · arXiv:2504.18271)"),
        (bdir / "10b82305-f296-43a2-9307-bf2827bc8bd3" / "final_step_2.png", "(b) RFAmpDesigner (ACM TODAES 2026 · arXiv:2605.10093)"),
        (bdir / "d672bde7-1cf7-4940-aa78-76ae642bd358" / "final_step_2.png", "(c) RF-Agent: RFIC (ICLAD 2026 · arXiv:2607.18772)"),
        (bdir / "1dd12a90-3ae3-4fa3-a761-b8443d668963" / "final_step_4.png", "(d) TACS-RF (IEEE RWW/SiRF 2027 · arXiv:2610.31882)"),
        (bdir / "ac571c58-1137-42db-a7cc-45f8897feb68" / "final_step_8.png", "(e) GitHub: ansys/pyaedt-mcp (官方 PyAEDT MCP)"),
        (bdir / "ab127208-4a27-4f50-93eb-d61285ddb557" / "final_step_4.png", "(f) GitHub: NedaEmami123/hfss-mcp (社区天线 MCP)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2), dpi=220, facecolor="white")
    for ax, (img_p, cap) in zip(axes.flat, prior_specs):
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            target_h = int(rgb.width * 640 / 1024)
            if rgb.height > target_h:
                rgb = rgb.crop((0, 0, rgb.width, target_h))
        ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.9)
        ax.set_title(cap, fontsize=8.3, fontweight="bold", color="#0f172a", pad=5)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.93, bottom=0.02, wspace=0.06, hspace=0.18)
    fig.savefig(prior_fig_p, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 4. Chapter 3: Existing Failure Cases Side-by-Side
    prob_fig_p = FIG_DIR / "v0123_existing_problems_cases.png"
    frac_p = Path(r"C:\Users\admin\.gemini\antigravity\brain\5e7533b2-fe44-48da-ba29-a5f6c28fa063\.user_uploaded\media_1797393165560_12cc0a6a.jpg")
    bad_smd_p = ROOT / "runs/rf_agent/bench_v0101_dsh_e2e/trials/B2_wilkinson_2p45g__A__dsf/B2_wilkinson_2p45g__A__dsf_r1/audit3d/top.png"
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 3.4), dpi=240, facecolor="white")
    with Image.open(frac_p) as im_f:
        ax_l.imshow(im_f.convert("RGB"))
    ax_l.set_xticks([])
    ax_l.set_yticks([])
    for sp in ax_l.spines.values():
        sp.set_edgecolor("#dc2626")
        sp.set_linewidth(1.1)
    ax_l.set_title("(a) 无约束建模实拍反例：折线错位、缺角与实体断裂", fontsize=9.0, fontweight="bold", color="#991b1b", pad=6)

    im_b = _tight_crop(bad_smd_p, pad=0, strip_left_frac=0.25)
    bw, bh = im_b.size
    im_b = im_b.crop((0, int(bh * 0.14), int(bw * 0.985), int(bh * 0.84)))
    ax_r.imshow(im_b)
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    for sp in ax_r.spines.values():
        sp.set_edgecolor("#d97706")
        sp.set_linewidth(1.1)
    ax_r.set_title("(b) 脱离加工尺寸反例：5.0×0.6 mm 畸形电阻条（v0.10.2 拦截）", fontsize=9.0, fontweight="bold", color="#92400e", pad=6)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.06)
    fig.savefig(prob_fig_p, dpi=240, bbox_inches="tight")
    plt.close(fig)

    return audit_fig_p, bench_fig_p, prior_fig_p, prob_fig_p


# ---------------------------------------------------------------------------
# OOXML helpers for clean styling aligned with existing DOCX
# ---------------------------------------------------------------------------
def _set_para_runs(p_el: ET.Element, parts: list[tuple[str, bool]]) -> None:
    """Replace all <w:r> in <w:p> while keeping <w:pPr>."""
    ppr = p_el.find(_w("pPr"))
    for child in list(p_el):
        if child is not ppr:
            p_el.remove(child)
    for text, bold in parts:
        r = ET.SubElement(p_el, _w("r"))
        if bold:
            rpr = ET.SubElement(r, _w("rPr"))
            ET.SubElement(rpr, _w("b"))
        t = ET.SubElement(r, _w("t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text


def _make_para(style: str | None, parts: list[tuple[str, bool]], jc: str | None = None, before: str | None = None, after: str | None = None) -> ET.Element:
    p = ET.Element(_w("p"))
    ppr = ET.SubElement(p, _w("pPr"))
    if style:
        ps = ET.SubElement(ppr, _w("pStyle"))
        ps.set(_w("val"), style)
    if before or after:
        sp = ET.SubElement(ppr, _w("spacing"))
        if before:
            sp.set(_w("before"), before)
        if after:
            sp.set(_w("after"), after)
    if jc:
        j = ET.SubElement(ppr, _w("jc"))
        j.set(_w("val"), jc)
    if not list(ppr):
        p.remove(ppr)
    _set_para_runs(p, parts)
    return p


def _set_cell_lines(tc_el: ET.Element, lines: list[tuple[str, bool]], sz_val: str = "16") -> None:
    """Replace paragraphs inside <w:tc> with clean formatted lines while keeping <w:tcPr>."""
    tcpr = tc_el.find(_w("tcPr"))
    for child in list(tc_el):
        if child is not tcpr:
            tc_el.remove(child)
    p = ET.SubElement(tc_el, _w("p"))
    ppr = ET.SubElement(p, _w("pPr"))
    sp = ET.SubElement(ppr, _w("spacing"))
    sp.set(_w("before"), "20")
    sp.set(_w("after"), "20")
    sp.set(_w("line"), "200")
    sp.set(_w("lineRule"), "auto")
    ind = ET.SubElement(ppr, _w("ind"))
    ind.set(_w("left"), "0")
    ind.set(_w("right"), "0")
    ind.set(_w("firstLine"), "0")
    ind.set(_w("firstLineChars"), "0")
    for idx, (text, bold) in enumerate(lines):
        if idx > 0:
            r_br = ET.SubElement(p, _w("r"))
            ET.SubElement(r_br, _w("br"))
        r = ET.SubElement(p, _w("r"))
        rpr = ET.SubElement(r, _w("rPr"))
        if bold:
            ET.SubElement(rpr, _w("b"))
        sz = ET.SubElement(rpr, _w("sz"))
        sz.set(_w("val"), sz_val)
        szc = ET.SubElement(rpr, _w("szCs"))
        szc.set(_w("val"), sz_val)
        t = ET.SubElement(r, _w("t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text


def _build_styled_table(col_widths_dxa: list[int], header: list[str], rows: list[list[list[tuple[str, bool]]]], sz_val: str = "16") -> ET.Element:
    tbl = ET.Element(_w("tbl"))
    tblpr = ET.SubElement(tbl, _w("tblPr"))
    tblw = ET.SubElement(tblpr, _w("tblW"))
    tblw.set(_w("w"), str(sum(col_widths_dxa)))
    tblw.set(_w("type"), "dxa")
    jc = ET.SubElement(tblpr, _w("jc"))
    jc.set(_w("val"), "center")
    lay = ET.SubElement(tblpr, _w("tblLayout"))
    lay.set(_w("type"), "fixed")
    borders = ET.SubElement(tblpr, _w("tblBorders"))
    for side, sz, col in (
        ("top", "6", "CBD5E1"),
        ("left", "4", "CBD5E1"),
        ("bottom", "6", "CBD5E1"),
        ("right", "4", "CBD5E1"),
        ("insideH", "4", "D0D7DE"),
        ("insideV", "4", "D0D7DE"),
    ):
        b = ET.SubElement(borders, _w(side))
        b.set(_w("val"), "single")
        b.set(_w("sz"), sz)
        b.set(_w("space"), "0")
        b.set(_w("color"), col)
    mar = ET.SubElement(tblpr, _w("tblCellMar"))
    for side, mw in (("top", "24"), ("left", "60"), ("bottom", "24"), ("right", "60")):
        m = ET.SubElement(mar, _w(side))
        m.set(_w("w"), mw)
        m.set(_w("type"), "dxa")
    grid = ET.SubElement(tbl, _w("tblGrid"))
    for cw in col_widths_dxa:
        gc = ET.SubElement(grid, _w("gridCol"))
        gc.set(_w("w"), str(cw))

    def _add_tr(cells_lines: list[list[tuple[str, bool]]], is_hdr: bool) -> None:
        tr = ET.SubElement(tbl, _w("tr"))
        trpr = ET.SubElement(tr, _w("trPr"))
        ET.SubElement(trpr, _w("cantSplit"))
        if is_hdr:
            ET.SubElement(trpr, _w("tblHeader"))
        j = ET.SubElement(trpr, _w("jc"))
        j.set(_w("val"), "center")
        for cw, lines in zip(col_widths_dxa, cells_lines):
            tc = ET.SubElement(tr, _w("tc"))
            tcpr = ET.SubElement(tc, _w("tcPr"))
            tcw = ET.SubElement(tcpr, _w("tcW"))
            tcw.set(_w("w"), str(cw))
            tcw.set(_w("type"), "dxa")
            if is_hdr:
                shd = ET.SubElement(tcpr, _w("shd"))
                shd.set(_w("val"), "clear")
                shd.set(_w("color"), "auto")
                shd.set(_w("fill"), "EEF3F8")
            va = ET.SubElement(tcpr, _w("vAlign"))
            va.set(_w("val"), "center")
            _set_cell_lines(tc, lines, sz_val=sz_val)

    _add_tr([[(h, True)] for h in header], is_hdr=True)
    for row in rows:
        _add_tr(row, is_hdr=False)
    return tbl


def _image_emu_dims(img_path: Path, target_width_emu: int = 6200000) -> tuple[int, int]:
    with Image.open(img_path) as im:
        w, h = im.size
    return target_width_emu, int(round(target_width_emu * (h / float(w))))


def _make_image_para(template_img_para: ET.Element, rid: str, doc_pr_id: int, pic_name: str, cx: int, cy: int) -> ET.Element:
    p = copy.deepcopy(template_img_para)
    for ext in p.findall(f".//{_wp('extent')}"):
        ext.set("cx", str(cx))
        ext.set("cy", str(cy))
    for ext in p.findall(f".//{_a('ext')}"):
        ext.set("cx", str(cx))
        ext.set("cy", str(cy))
    for dp in p.findall(f".//{_wp('docPr')}"):
        dp.set("id", str(doc_pr_id))
        dp.set("name", pic_name)
    for cnv in p.findall(f".//{{{PIC_NS}}}cNvPr"):
        cnv.set("id", str(doc_pr_id))
        cnv.set("name", pic_name)
    for blip in p.findall(f".//{_a('blip')}"):
        blip.set(_r("embed"), rid)
    return p


def update_docx_and_pdf(
    audit_fig_p: Path,
    bench_fig_p: Path,
    prior_fig_p: Path,
    prob_fig_p: Path,
    src_docx: Path,
) -> None:
    dual_loop_p = Path(r"C:\Users\admin\.gemini\antigravity\brain\5e7533b2-fe44-48da-ba29-a5f6c28fa063\scratch\ppt_assets\slide7_dual_loop.png")
    rag_layers_p = Path(r"C:\Users\admin\.gemini\antigravity\brain\5e7533b2-fe44-48da-ba29-a5f6c28fa063\scratch\ppt_assets\slide11_rag_layers.png")
    ref9_gallery_p = ROOT / "paper" / "preprint_arxiv" / "figures" / "fig_ref9_gallery.png"
    tier2_evo_p = ROOT / "paper" / "preprint_arxiv" / "figures" / "fig_tier2_evolution.png"

    with zipfile.ZipFile(src_docx, "r") as zin:
        doc_bytes = zin.read("word/document.xml")
        rels_txt = zin.read("word/_rels/document.xml.rels").decode("utf-8")

    root = ET.fromstring(doc_bytes)
    max_rid = max(int(x) for x in re.findall(r'Id="rId(\d+)"', rels_txt))
    max_docpr = max(int(x) for x in re.findall(r'docPr[^>]*id="(\d+)"', doc_bytes.decode("utf-8")))

    extra_media = [
        ("v0123_audit3d_showcase.png", audit_fig_p),
        ("v0123_fullstack_benchmark_sparam.png", bench_fig_p),
        ("v0123_prior_art_gallery.png", prior_fig_p),
        ("v0123_existing_problems_cases.png", prob_fig_p),
        ("v0123_dual_loop.png", dual_loop_p),
        ("v0123_rag_layers.png", rag_layers_p),
        ("v0123_ref9_gallery.png", ref9_gallery_p),
        ("v0123_tier2_evolution.png", tier2_evo_p),
    ]
    rid_map: dict[str, str] = {}
    rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
    new_rels = ""
    for offset, (mname, _) in enumerate(extra_media, start=1):
        rid = f"rId{max_rid + offset}"
        rid_map[mname] = rid
        new_rels += f'<Relationship Id="{rid}" Type="{rel_type}" Target="media/{mname}"/>'
    rels_txt = rels_txt.replace("</Relationships>", new_rels + "</Relationships>")

    body = root.find(_w("body"))
    assert body is not None
    children = list(body)
    tmpl_img_para = copy.deepcopy(children[14])

    # Locate key anchors safely by heading text rather than fragile indices alone
    def _txt(el: ET.Element) -> str:
        return "".join(t.text or "" for t in el.findall(f".//{_w('t')}")).strip()

    def _next_docpr() -> int:
        nonlocal max_docpr
        max_docpr += 1
        return max_docpr

    def _img_para(mname: str, mpath: Path, width_emu: int = 6250000) -> ET.Element:
        cx, cy = _image_emu_dims(mpath, width_emu)
        return _make_image_para(tmpl_img_para, rid_map[mname], _next_docpr(), f"Pic_{mname}", cx, cy)

    # 1. Title & Method Sections (originally Chapters 1-4 -> now Chapters 5-8)
    assert "RFDesignBench" in _txt(children[0])
    _set_para_runs(children[0], [("SimRF-Agent / RFDesignBench：双闭环射频全波仿真智能体完整技术报告 (v0.12.3)", False)])
    _set_para_runs(
        children[2],
        [(
            "承接第 1–4 章确立的应用需求、竞品缺口与五大创新机制，本章阐述 SimRF-Agent / RFDesignBench 的双层闭环软件系统实现（以 Ansys HFSS 2026.1 + PyAEDT 1.9.0 作为唯一电性能物理判据）。"
            "至 v0.12.3 版本，系统已形成左侧“智能体自主决策 + 物理综合/声明式建模（12 模板）+ DXF/STEP/BOM 交付”与右侧"
            "“HFSS 全波求解 + 22 项物理降维/夹具去嵌 + 多视图 3D 视觉审计”构成的双层闭环，全面覆盖 01–06 六大核心模块与 G1–G5 五条刚性治理门禁：",
            False,
        )],
    )
    # Table 1 ([005])
    t1_rows = children[5].findall(_w("tr"))
    _set_cell_lines(t1_rows[3].findall(_w("tc"))[1], [("集成 4 层声明式 IR（compile_topology 12 模板 + f0_ghz 自动综合）、PyEDB 多层过孔围栏、OCCT/STEP 3D 波导与同轴 SMA 自动装配；强校验 0.1 mm 栅格、EIA 0201–1206 封装、SMA 间距 DRC 与 DXF/STEP/BOM 一键制造导出", False)], "17")
    _set_cell_lines(t1_rows[3].findall(_w("tc"))[2], [("rf_agent/modeling/ / unified_planar_builder.py / fab_export.py", False)], "17")
    _set_cell_lines(t1_rows[5].findall(_w("tc"))[1], [("基于原生 .sNp 计算带内/带外裕度；离屏四视图 + Set-of-Mark 高倍 ROI 视觉自检（visual_self_check.py）与无图形 .aedt 物理审计、多模波端口模式识别及 SHA-256 哈希核验", False)], "17")
    _set_cell_lines(t1_rows[5].findall(_w("tc"))[2], [("rf_metrics.py / visual_self_check.py / audit_3d_aedt_v4.py", False)], "17")
    _set_cell_lines(t1_rows[6].findall(_w("tc"))[1], [("留痕结构演进与分阶段台账；支持 2.5D SIW 耦合矩阵 + WR-34 厚膜片物理闭环及工具 1–22（含工具 21 两端口夹具去嵌）；v0.12.3 懒加载冷启动 -71.5%、MCP Schema 精简 35.3%", False)], "17")
    _set_cell_lines(t1_rows[6].findall(_w("tc"))[2], [("capabilities.py / general_rf_tools.py / waveguide_siw_physics.py / physics_reduction.py", False)], "17")

    _set_para_runs(
        children[7],
        [
            ("核心设计原则：", True),
            ("工具层在保持 46 个注册工具数量不变的前提下，坚持“按需自主调用”（不强迫固定链路），配合 v0.12.0–v0.12.3 声明式拓扑编译、第一性原理物理闭环与 G1–G5 刚性门禁，同时守住“高一次建模合格率 + 可制造几何 + HFSS 唯一真值 + 端到端闭环达标”四重底线。", False),
        ],
    )

    # 2. Section 2 (originally 3D 建模审核 -> now Chapter 6)
    _set_para_runs(
        children[10],
        [("系统在建模前、建模中与求解后设置三道硬性 3D 审核防线，确保送入 Ansys HFSS 2026.1（PyAEDT 1.9.0 驱动）的模型物理真实、可加工性（按加工要求来，模型自主联网核查板材与器件规范）且无边界失效：", False)],
    )
    _set_para_runs(
        children[11],
        [
            ("（1）建模前声明式编译与可加工性 DRC", True),
            ("（工具：rf_design_assist(compile_topology / preflight)、rf_validate_geometry、rf_m4_realizability_gate）：支持 12 类常见微波/毫米波拓扑（含 v0.12.2 新增 rat_race / patch_array_2x2 / siw_coupler）按港口自动吸附与 f0_ghz 自动综合，并在进场前硬性核查 0.1 mm 制造栅格、≥0.2 mm 线宽/间距、EIA 0201–1206 贴片封装与边缘距、50 Ω 端口线宽一致性、过孔环宽/SIW 防泄漏条件（p ≤ 2d 且 p ≤ 0.1λg），以及 v0.12.1–v0.12.3 新增的 3D 同轴 SMA 端口间距及薄基板针脚间隙 DRC（check_sma_port_clearance）。", False),
        ],
    )
    _set_para_runs(
        children[12],
        [
            ("（2）建模中 2D/2.5D/3D 实体构造与体积守恒校验", True),
            ("（模块：compiler_2d.py / compiler_3d.py / unified_planar_builder.py / waveguide_3d_builder.py）：2D/2.5D 采用 Shapely set_precision 与空心环拆分保证闭合环内腔不被实心铜填死；多层带状线/SIW 经 PyEDB 展开过孔围栏与反焊盘；3D 波导经 build123d OCCT 水密编译并逐层/逐 Z 切片核查体积守恒（典型误差 ≤ 1.6e-5，波导 0.0）。v0.12.3 修复了空心环铜皮 STEP 丢空漏洞（Face+Wire.make_polygon，rat_race_3p5g 导出 3 个完整实体）以及多层 SMA 基板跨度与空气盒自动扩展。", False),
        ],
    )
    _set_para_runs(
        children[13],
        [
            ("（3）求解后多视图视觉自检、离线 .aedt 与制造包审计", True),
            ("（工具：visual_self_check.py / audit_3d_aedt_v4.py / fab_export.py）：无图形重开已保存 .aedt，核查 mm 单位、铜体 solve_inside=False、边界与多模波端口模式识别（Gamma(f) 解析截止比对），渲染四视图（iso/top/side/front）拼接并叠加 6 类拓扑缺陷 Set-of-Mark 高倍 ROI 视觉自检（v0.9.8 12 用例确定性基准 TPR=6/6, FPR=0/6；v0.12.3 修正 2.5D SIW+SMA 底地 AABB 误报，实现 0 误报 PASS），同步支持 export_fab=True 一键输出 6 层 DXF、OCCT STEP 与 BOM 清单及 SHA-256 哈希核验。", False),
        ],
    )
    # Replace 图 2 ([014] + [015])
    new_fig2_p = _img_para("v0123_audit3d_showcase.png", audit_fig_p, 6250000)
    body.remove(children[14])
    body.insert(14, new_fig2_p)
    _set_para_runs(children[15], [("图 2：HFSS 2026.1 全栈 2D/2.5D/3D 与同轴 SMA 离屏 3D 审核渲染示例（v0.12.0–v0.12.3，均通过 audit3d）", False)])

    # 3. Section 3 (表 2, [018])
    t2_rows = children[18].findall(_w("tr"))
    _set_cell_lines(t2_rows[1].findall(_w("tc"))[0], [("通用闭环主入口", True), ("（v0.12.3）", False)], "16")
    _set_cell_lines(t2_rows[1].findall(_w("tc"))[1], [("12 模板端口吸附编译 + f0_ghz 自动综合 + DXF/STEP/BOM 制造导出；SIW/WR-34/双频物理初值综合（G2）；HFSS 后 3 极 SIW 耦合矩阵 + WR-34 厚膜片 Marcuvitz ABCD + 工具 ㉑ 两端口夹具去嵌 + 空间映射校准（工具 ⑫）", False)], "16")
    _set_cell_lines(t2_rows[1].findall(_w("tc"))[2], [("rf_design_assist（compile_topology / microstrip / preflight / prescreen / diagnose / calibrate，已落地）", False)], "16")
    _set_cell_lines(t2_rows[2].findall(_w("tc"))[1], [("①耗散矩阵 D=I−SHS 本征模（v0.12.3 向量化） ②奇偶模/C4 本征模 ③级联互耦精确推 ④群时延色散 ⑤Bode–Fano 极限（带外护栏） ⑥归一化阻抗与斜率 ⑦TDR 冲击定位 ⑧AR/XPD 上界 ⑨雅可比 SVD（含 symptom_to_action 37%–41% 压缩）", False)], "16")
    _set_cell_lines(t2_rows[5].findall(_w("tc"))[1], [("在已保存 HFSS 工程上按同激励（1 W, 0°）导出并定量对比基线与候选的 E / H / Jsurf 表面电流幅相分布，支持连续 2 轮停滞自动触发，精准定位寄生耦合与回流路径", False)], "16")
    _set_cell_lines(t2_rows[6].findall(_w("tc"))[1], [("⑮CMA 特征模 ⑯矢量拟合（VF） ⑰耦合矩阵（v0.12.3 向量化） ⑱Co-Kriging 代理 ⑲扫描有源反射/TARC ⑳KK 因果性检验 ㉑两端口夹具去嵌（已在 diagnose 闭环实测） ㉒Rollett 稳定因子 K", False)], "16")
    _set_cell_lines(t2_rows[6].findall(_w("tc"))[2], [("rf_m1_physics_reduce / rf_m3_coopt_propose / rf_design_assist(diagnose) / physics_reduction.py（全部已落地并实测验证）", False)], "16")
    _set_para_runs(children[19], [("表 2：M1–M4 物理反馈工具箱与代码注册工具对照清单（常用工具详解见第 8 章，全量来源与说明见第 15 章附录）", False)])

    # 4. Section 4 (高频常用核心工具详解, [022]–[031])
    _set_para_runs(
        children[22],
        [(
            "在全量 22 项物理工具与 46 项 MCP 注册接口中，决定“一次建模成功 + 极少轮次闭环达标 + 可加工交付”的是"
            "“声明式拓扑编译与物理快筛 → HFSS 全波后物理降维诊断与夹具去嵌 → 协同优化与场因果定位”闭环工作流"
            "（在 Tier-2 日志中 prescreen/preflight/microstrip/diagnose 已广泛验证，v0.12.3 进一步将冷启动耗时降低 71.5%、Schema 精简 35.3%）。以下按时序分类说明：",
            False,
        )],
    )
    t3_rows = children[23].findall(_w("tr"))
    _set_cell_lines(t3_rows[1].findall(_w("tc"))[1], [("rf_design_assist: compile_topology / microstrip / preflight / prescreen", False)], "16")
    _set_cell_lines(t3_rows[1].findall(_w("tc"))[2], [("12 模板端口吸附 3D/2.5D 编译与 DXF/STEP/BOM 导出、EIA SMD/SMA DFM 体检、SIW/WR-34/双频第一性原理初值综合（G2）", False)], "16")
    _set_cell_lines(t3_rows[2].findall(_w("tc"))[1], [("rf_design_assist: diagnose / calibrate（工具 ⑫、⑰、㉑）", False)], "16")
    _set_cell_lines(t3_rows[2].findall(_w("tc"))[2], [("读取真实 .sNp 提取阻抗/3 极 SIW 耦合矩阵/WR-34 厚膜片 ABCD 去嵌、工具 ㉑ 剥离 SMA 夹具还原裸片、空间映射定步修参", False)], "16")

    _set_para_runs(children[25], [("设计前声明式编译与可加工性快筛：compile_topology / microstrip / preflight / prescreen", False)])
    _set_para_runs(
        children[28],
        [
            ("（3）compile_topology 与 prescreen（12 模板声明式编译与物理综合）：", True),
            ("compile_topology 按 PlanarGraphIR / Solid3DIR 统一编译 wilkinson、branchline、rat_race、siw_bpf、siw_coupler、wr34_hplane_tee、patch_array_2x2 等 12 类模板，支持 attach_sma_connectors 一键装配 3D 同轴 SMA 接头及 export_fab=True 生成 6 层 DXF / OCCT STEP / BOM；prescreen 除 2.5D 寄生快筛外，新增 dualband / siw_bpf / wr34_hplane_tee 初值综合入口（按规则 G2，所有综合与扫频结果一律显式标注“电路级/解析预测，未经 HFSS 验证”）。", False),
        ],
    )
    _set_para_runs(
        children[30],
        [
            ("（1）diagnose（真实 Touchstone 端口剖析、模态诊断与工具 ㉑ 夹具去嵌）：", True),
            ("直接读取 HFSS 50 Ω 或波端口原生 Touchstone（.sNp），在平面微带上提取 Zin = R + jX 与反号/深谷告警；对 SIW 滤波器抽取 3 极耦合矩阵（f_outer / f_mid / k12 / Qe / Qu）；对 WR-34 波导通过 Marcuvitz 厚膜片 ABCD 去嵌给出极小极大调谐尺寸；当传入 2x-Thru 夹具网络时，直接调用工具 ㉑ 通过 T 矩阵求逆剥离双侧 SMA 夹具寄生，还原被测件（DUT）本征 S 参数（如 X 频段 SIW+SMA 去嵌 S21 RMS 误差仅 0.371 dB）。", False),
        ],
    )

    # 5. Appendix intro & R1, R5, R17, R21 ([210], [211])
    _set_para_runs(
        children[210],
        [(
            "以下按 M1–M4 编号，从“来源 / 理论依据、针对什么情况、做什么、怎么用、什么作用”五个维度简要说明 22 项物理工具"
            "（均已实现并落地；入口简写：m1 = rf_m1_physics_reduce，m2 = rf_m2_diagnose，m3 = rf_m3_coopt_propose，"
            "da = rf_design_assist，其中工具 ㉑ 已于 v0.12.1 正式接入 da: diagnose 并完成 HFSS 实测验证）。",
            False,
        )],
    )
    app_rows = children[211].findall(_w("tr"))
    _set_cell_lines(app_rows[1].findall(_w("tc"))[3], [("计算 D=I−SHS 特征值与本征模（v0.12.3 向量化，含复值特征值保护）", False)], "24")
    _set_cell_lines(app_rows[5].findall(_w("tc"))[3], [("依据谐振负载 Q 值估算理论最大匹配带宽（v0.12.3 增加带外不可用护栏）", False)], "24")
    _set_cell_lines(app_rows[17].findall(_w("tc"))[3], [("提取带内谐振频偏与级间耦合强度摘要（v0.12.3 向量化，已接入 SIW diagnose）", False)], "24")
    _set_cell_lines(app_rows[21].findall(_w("tc"))[0], [("㉑ 两端口夹具去嵌", False), ("da: diagnose / physics_reduction.py", False)], "24")
    _set_cell_lines(app_rows[21].findall(_w("tc"))[4], [("还原被测件（DUT）本征 S 参数，已在 10 GHz SIW+双SMA 实测中验证（RMS 误差 0.371 dB）", False)], "24")

    # =========================================================================
    # Build Insertion Block A: Chapters 1-4 (应用场景、现有方法、核心问题、差异与创新)
    # =========================================================================
    front_nodes: list[ET.Element] = []

    # Chapter 1: 应用场景
    front_nodes.append(_make_para("2", [("研究背景与应用场景（科研探索 × 工业工程落地）", False)]))
    front_nodes.append(_make_para(None, [
        ("射频无源器件、三维波导与相控阵天线系统的设计本质，是一条多约束、强耦合的物理闭环链路：", False),
        ("给定频段与多端口电性能指标 → 寻找可行电磁拓扑/结构 → 物理初值综合 → 规范 3D 全波建模 → 求解收敛与实测级审计 → 定位失配/寄生/互耦根因 → 局部改参或换拓扑 → 接头/封装/DFM 工艺落地。", True),
        ("在传统开发与现有 AI 辅助流程中，科研探索与工业落地长期面临以下两类典型需求与瓶颈：", False),
    ]))
    front_nodes.append(_make_para("3", [("科研探索场景：从「高成本拓扑试错」转向「可证伪物理实验」", False)]))
    front_nodes.append(_make_para(None, [
        ("核心痛点：", True),
        ("学术与前沿探索典型流程为“找新结构 → 建全波模型 → 扫参调谐 → 失利换结构”。然而 3D 全波 HFSS 单次自适应求解动辄耗时数分钟至数小时；在缺乏域物理诊断工具与可证伪因果链时，研究员与 LLM 智能体极易陷入盲目多维扫参，耗时消耗算力却始终找不到带宽受限或阻带塌陷的真实物理病因。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("系统作用：", True),
        ("SimRF-Agent / RFDesignBench 通过 22 项物理降维与反演工具（耗散 SVD、奇偶模/C4、Bode–Fano、TDR、耦合矩阵、CMA 等）配 M2 期望信息增益（EIG）诊断，在每一轮 HFSS 求解后迅速定位“是辐射损耗、介质损耗、某级耦合偏弱还是已逼近带宽物理上限”，从而真正辅助科研人员", False),
        ("“找新思路（Idea）、改物理结构”", True),
        ("，将高维盲试转化为有物理方向的可证伪迭代。", False),
    ]))
    front_nodes.append(_make_para("3", [("工业研发场景：华为式复杂馈网与制程约束并行交付", False)]))
    front_nodes.append(_make_para(None, [
        ("核心痛点：", True),
        ("基站滤波双工器、高集成 5.8 GHz 一分四馈网、毫米波 WR-34 波导及相控阵子阵研发，不仅关注带内多端口幅相平衡与隔离，更受制于多端口互耦、0805/0603 贴片焊盘寄生、边沿 3D SMA 接头参考面偏移、0.1 mm 蚀刻精度以及生产良率约束，容不得脱离工艺的“理想传输线幻觉”。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("系统作用：", True),
        ("在严格遵守 0.1 mm 制造栅格、≥0.2 mm 最小线距、EIA 0201–1206 封装、SMA 间距 DRC 与自底向上分阶段门控（line → unit → device/array）的前提下，高效", False),
        ("“找可行方法”", True),
        ("；并在验证达标后通过 fab_export.py 一键输出 6 层 DXF、OCCT STEP 实体与 BOM 清单，确保“模型建得对、性能真达标、设计可打样”。", False),
    ]))
    front_nodes.append(_build_styled_table(
        [1700, 2600, 2750, 2650],
        ["应用场景", "核心诉求与工作流重心", "传统/纯文本 LLM 主要痛点", "SimRF-Agent 闭环核心价值与交付物"],
        [
            [
                [("前沿科研探索", True), ("（高校 / 实验室）", False)],
                [("探索双频/超宽带/吸收式/多模新拓扑，快速定位新结构物理机制并形成可复现论文数据", False)],
                [("全波耗时高、只能盲扫；1D 公式与 3D 寄生脱节，难以分辨失败源于网格错误还是物理上限", False)],
                [("22 项物理工具精确定位病因；M2 证伪淘汰错误假说；提供零缓存可审计 .aedt/.sNp 与对比图谱", False)],
            ],
            [
                [("工业射频研发", True), ("（基站 / 相控阵）", False)],
                [("高集成馈网、滤波、毫米波波导与贴片阵列工程交付，需严格满足公差、封装与良率", False)],
                [("忽略铜搭接短路、SMA 参考面与 EIA 封装限制；单级看似完美但整机互耦严重超标", False)],
                [("三道 3D 审核防线 + 工具 ㉑ 夹具去嵌 + 自底向上分阶段过门；一键输出 6 层 DXF / OCCT STEP / BOM", False)],
            ],
        ],
        sz_val="16",
    ))
    front_nodes.append(_make_para("8", [("表 1-1：科研探索场景与工业工程研发场景需求、痛点及本系统核心价值对照", False)], jc="center"))

    # Chapter 2: 现有方法调研
    front_nodes.append(_make_para("2", [("现有方法调研（学术论文与开源工程仓库）", False)]))
    front_nodes.append(_make_para(None, [(
        "为准确界定本工作在 RF/EM 智能体领域的技术定位，系统调研了 2025–2027 年代表性射频大模型论文与 GitHub 开源仿真 MCP 仓库：",
        False,
    )]))
    front_nodes.append(_make_para("3", [("代表性学术论文与系统路线梳理", False)]))
    front_nodes.append(_make_para(None, [
        ("（1）LADS / LEAM（EuCAP 2026 · arXiv:2504.18271）：", True),
        ("面向天线设计提出基于图文多模态大模型的自动化天线系统，从学术文献提取几何描述并驱动 HFSS 建模，再接常规数值优化器搜参。其强项在于天线构型文献启发与开环生成，但缺乏多物理域因果诊断工具箱与自底向上分阶段门控。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（2）RFAmpDesigner（ACM TODAES 2026 · arXiv:2605.10093）：", True),
        ("针对 CMOS 射频功放提出“外层 LLM 分配设计空间资源 + 内层数值优化器求解器件尺寸”的双层框架，在 LNA/PA/DA 原理图设计中提升样本效率。然而其主要作用于晶体管级电路原理图，不涉及 3D 全波铜片拓扑、面接触与多模电磁边界审核。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（3）RF-Agent: RFIC（ICLAD 2026 · arXiv:2607.18772）：", True),
        ("从 7 本经典射频教材蒸馏 11,000+ QTSA 问答对并构建知识检索与监督微调评测基准，系统证明了语义 RAG 对射频理论推理的增益；但其重心在理论问答微调，尚未打通 PyAEDT 3D 全波建模闭环与 Touchstone 物理审计。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（4）TACS-RF（IEEE RWW/SiRF 2027 · arXiv:2610.31882）：", True),
        ("以编码智能体（如 Claude Opus 4.5）直接编写脚本调度 Virtuoso / EMX / HFSS 完成 240–251 GHz 发射机半自动设计，展现了强代理编码潜力；但该路线重度依赖大模型现场手写复杂 EDA 脚本，缺乏通用 3D 预检防线与结构化物理工具归因。", False),
    ]))
    front_nodes.append(_make_para("3", [("代表性 GitHub 开源仿真 MCP 仓库实况", False)]))
    front_nodes.append(_make_para(None, [
        ("（1）ansys/pyaedt-mcp（Ansys 官方 PyAEDT MCP Server）：", True),
        ("将 PyAEDT 桌面建模、求解与结果读取 API 封装为标准 MCP 工具，解决了协议接入问题；但定位为纯底层操作透传，不含射频物理诊断工具、不含 0.1 mm 制造栅格/面接触强制预检，也不具备分阶段门控。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（2）NedaEmami123/hfss-mcp（社区天线 MCP Server）：", True),
        ("以轻量 gRPC/PyAEDT MCP 将 Claude 对接至 HFSS 实现自然语言触发贴片天线模板建模；但缺少跨器件统一声明式几何 IR、缺少失败后物理降维反馈及全流程可审计基准。", False),
    ]))
    front_nodes.append(_img_para("v0123_prior_art_gallery.png", prior_fig_p, 6250000))
    front_nodes.append(_make_para("8", [("图 2-1：代表性 RF/EM 智能体学术论文与 GitHub 开源仓库实景调研汇总（a–d 为 arXiv 实拍首页，e–f 为 GitHub 仓库实况）", False)], jc="center"))

    front_nodes.append(_build_styled_table(
        [1850, 1850, 1850, 1950, 2200],
        ["能力维度", "LADS / LEAM\n(天线建模)", "PyAEDT-MCP /\nhfss-mcp", "TACS-RF /\nRFAmpDesigner", "SimRF-Agent\n(本工作 v0.12.3)"],
        [
            [
                [("3D 几何与加工预检\n(0.1 mm / 封装 / 接触)", False)],
                [("仅模板级校核", False)],
                [("无强制预检门控", False)],
                [("LLM 自写脚本（易漏面接触/断裂）", False)],
                [("compile_topology 12 模板 + 三道 3D 审核（阻断 14→0）", True)],
            ],
            [
                [("HFSS 唯一真值防越权\n(G1 / G2 隔离)", False)],
                [("隐式耦合仿真结果", False)],
                [("仅底层 API 透传", False)],
                [("依赖人工划分电路与 EM 阶段", False)],
                [("硬性禁止 1D/2.5D 预测冒充 HFSS；每数字必附 .aedt/.sNp", True)],
            ],
            [
                [("自底向上分阶段推进\n(Line → Unit → Device)", False)],
                [("单阶段直接生成", False)],
                [("无阶段状态机", False)],
                [("人工划分模块化流程", False)],
                [("Stage Gate 强制过门，严禁跳级求解并全程记账", True)],
            ],
            [
                [("RF 物理因果诊断工具与反演链路", False)],
                [("通用黑盒数值优化", False)],
                [("无 RF 物理分析工具", False)],
                [("依赖文本经验推理或回路优化", False)],
                [("1–22 项 M1–M4 物理工具 + 工具 ㉑ 去嵌 + SIW/WR34 闭环", True)],
            ],
            [
                [("3D SMA 封装、视觉自检与制造导出", False)],
                [("未覆盖", False)],
                [("未覆盖", False)],
                [("限于芯片版图/局部无源", False)],
                [("自动 3D 同轴 SMA + SoM ROI 视觉审计 + 一键 DXF/STEP/BOM", True)],
            ],
            [
                [("领域 RAG 记忆与标准零缓存基准", False)],
                [("文献图文抽取", False)],
                [("无知识库与评测基准", False)],
                [("单芯片专案（非公开基准）", False)],
                [("4 层 RAG（465 卡 / 10,056 条）+ RFDesignBench 零缓存考场", True)],
            ],
        ],
        sz_val="15",
    ))
    front_nodes.append(_make_para("8", [("表 2-1：现有代表性 RF/EM 智能体方案与 SimRF-Agent (v0.12.3) 全维度能力对比矩阵", False)], jc="center"))

    # Chapter 3: 已有方法的问题
    front_nodes.append(_make_para("2", [("已有方法的核心问题剖析", False)]))
    front_nodes.append(_make_para(None, [(
        "无论是单闭环纯编码智能体还是仅封装 API 的传统 MCP 工具，在真实射频/微波全波设计中高频失效的根源可归结为“建模失范（缺 Loop A）”与“物理审计失真（缺 Loop B）”两大系统性缺陷：",
        False,
    )]))
    front_nodes.append(_make_para("3", [("痛点一：建模不按规范、脱离实际加工精度且难以修改（缺 Loop A）", False)]))
    front_nodes.append(_make_para(None, [
        ("1. 边界与接触假故障：", True),
        ("大模型直接生成的几何脚本常以棱线接触替代体-面接触，导致集总端口或 lumped RLC 边界失效；同时极易遗漏端口积分线、参考阻抗、空气盒与辐射边界范围，或在 Windows 260 字符/中文路径下因无法落盘网格文件而呈现“求解 8 秒后失败”的假故障。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("2. 脱离建模与加工规范、实体断裂缺角与非参数化：", True),
        ("（1）建模时往往忽略实际 PCB/机加工可制造精度（0.1 mm 栅格、≥0.2 mm 最小线距、EIA 0201–1206 标准贴片封装与 CNC 圆角），极易出现如图 3-1(a) 所示折线错位、缺角、铜皮断裂，或图 3-1(b) 所示 5.0×0.6 mm 畸形悬浮电阻条，模型本身失真直接导致全波结果恶化或失去打样价值；（2）大量手写坐标属于“写死”的非参数化建模，后续调频段或微调尺寸时极不方便，极易改一处断一片。", False),
    ]))
    front_nodes.append(_img_para("v0123_existing_problems_cases.png", prob_fig_p, 6250000))
    front_nodes.append(_make_para("8", [("图 3-1：已有无约束建模方式的两类典型实拍/仿真反例（均被本系统后期 DFM 与视觉审核防线精准拦截）", False)], jc="center"))

    front_nodes.append(_make_para("3", [("痛点二：物理审计不合理、跨保真度越权与无因果盲扫（缺 Loop B）", False)]))
    front_nodes.append(_make_para(None, [
        ("1. 跨保真度越权幻觉：", True),
        ("普通 AI 辅助流程常将 1D ABCD 级联、准静态微带公式或理想传输线预筛结果直接当成最终性能宣称达标，严重低估 T 结阶跃、表面波、高阶模与贴片电阻铜覆盖短路等 3D 寄生效应。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("2. 「SOLVE_VERIFIED ≠ PERFORMANCE_PASS」状态混淆：", True),
        ("部分方法把“HFSS 报错数为 0 并跑出结果”视作成功，忽略带内边缘频点恶化、带外杂散谐波或非因果插值抖动。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("3. 缺乏物理降维工具与低摩擦交互导致的盲扫或拒用：", True),
        ("在 Tier-1/Hard1212 实测中发现两重困境：若缺少耗散 SVD、奇偶模、TDR、耦合矩阵等诊断工具，模型看不懂多端口 S 参数失配根因，只能同时乱调多个尺寸；而若工具目录接口僵硬（如 Hard1212 旧版目录），模型在自由提示词下几乎拒绝调用（仅 1/24 轨迹初轮调用工具；Ablation v2 旧工具组调用率为 0/4）。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("4. 辅助工具隐蔽量纲风险：", True),
        ("若缺乏原生 HFSS 基准交叉核验，理论工具本身隐藏的错误也会误导全盘优化——本工作在 v0.9.1 审计中即揪出 Kirschning–Jansen 色散公式 10× 基板厚度单位误用（把 h[mm] 当作 h[cm] 导致色散虚高 37.7 倍），修复后 2.5D 预测相对 HFSS 的 RMS 误差立降 31.0%–70.4%。", False),
    ]))
    front_nodes.append(_make_para("3", [("工程后果实证：高算力浪费与陷入无效死循环", False)]))
    front_nodes.append(_make_para(None, [(
        "上述两类缺陷叠加造成了严峻的工程后果：在 Tier-2 n=24 配对实验中，无预检与无工具的对照组 A 共发生 14 次建模阻断，通过率仅 29.2% (7/24)；"
        "在更高难的 Hard1212 四任务上，累计消耗 122 次真实 HFSS 求解仍 0/24 过门；"
        "在 v0.10.1 Stock DSH 小模型测试中，无架构约束组不仅触发 18 次几何阻断，其唯一“看似通过”的案例也因使用脱离加工尺寸的 5.0×0.6 mm 电阻条而在 DFM 重审中被判定不可制造（实际可用率为 0/6）。",
        False,
    )]))

    # Chapter 4: 差异与五大创新点
    front_nodes.append(_make_para("2", [("本工作与已有方法的差异及五大核心创新点", False)]))
    front_nodes.append(_make_para(None, [(
        "相比现有“生成几何脚本 → 直接扔进 HFSS 盲跑优化”或“纯公式/纯 API 封装”的方案，SimRF-Agent 的本质差异在于：",
        False,
    )]))
    front_nodes.append(_make_para(None, [(
        "「以 3D 全项审核与参数化 IR 保障每一步先建对不报错，再以 22 项领域物理工具看懂实测 S/场分布数据后对症下药，并通过严格分层门控与真实 HFSS 零缓存基准守住工程科学底线。」以下分五项核心创新点展开（其中创新点 2、3 为本系统最核心的技术攻坚方向）：",
        False,
    )]))

    front_nodes.append(_make_para("3", [("创新点 1：双闭环协作架构（先保不错，再看数据对症下药）", False)]))
    front_nodes.append(_make_para(None, [(
        "通俗来说，把设计过程拆成两个互锁的闭环：外环/前环（Loop A：建模与仿真审核环）只干一件事——先把参数化模型建对、查缺角断裂、检查网格收敛并导出可靠数据（没过体检绝不计入达标）；"
        "内环/后环（Loop B：物理诊断改进环）拿到真数据后，用物理工具拆解耗散、模式和反射位置，每次有依据地只改 1 个关键尺寸或拓扑变量再送回验证，彻底避免“一边模型漏风、一边盲目乱改尺寸”的死循环。",
        False,
    )]))
    front_nodes.append(_img_para("v0123_dual_loop.png", dual_loop_p, 6250000))
    front_nodes.append(_make_para("8", [("图 4-1：SimRF-Agent 双闭环协作架构（Loop A 建模仿真审核环 × Loop B 物理因果改进环）", False)], jc="center"))

    front_nodes.append(_make_para("3", [("核心重点 · 创新点 2：22 项领域物理反馈工具箱与第一性原理闭环", False)]))
    front_nodes.append(_make_para(None, [(
        "针对大模型“看大表数字不理解背后物理机理”的难点，系统深度整合了 22 项基于经典微波电磁理论的降维与反演工具（M1–M4），不让智能体凭直觉猜参数，而是用物理计算直接指明病因：",
        False,
    )]))
    front_nodes.append(_make_para(None, [
        ("（1）无源性、能量损耗去向与模式解耦（工具 ①②⑧⑮⑯⑲㉒）：", True),
        ("通过耗散矩阵 D=I−SHS 特征分解（v0.12.3 已向量化）与奇偶模/C4 本征分解、CMA、矢量拟合与 TARC，快速回答“能量究竟耗散在电阻、介质还是辐射泄漏，是网格未收敛还是奇偶模失衡”。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（2）理论极限、不连续位置、耦合矩阵与工具 ㉑ 夹具去嵌（工具 ⑤⑥⑦⑰㉑）：", True),
        ("用 Bode–Fano 极限判断是否已逼近物理带宽下限（v0.12.3 补齐带外越界护栏）；用归一化阻抗与 TDR 时域冲激定位具体反射距（端口/T 结/焊盘）；针对滤波器自动提取 3 极耦合矩阵并联动 WR-34 厚膜片 Marcuvitz ABCD 去嵌，直接扭转了 v0.11.0 DSH 2.5D/3D 基准 0/4 困局至 v0.12.0 的 4/4 (100%) 2 轮通关；工具 ㉑ 通过 T 矩阵求逆在线剥离 3D SMA 夹具，实现含接头协同验证的 0.371 dB 高精度本征还原。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（3）因果决策压缩、L3 表面电流对比与 G2 严格隔离（工具 ③④⑨⑩⑪⑫⑬⑭⑱⑳）：", True),
        ("v0.9.3 新增 symptom_to_action 压缩将诊断报文精简 37.4%–40.7%，显著降低上下文负担；连续两轮指标停滞自动触发同激励 L3 表面电流 Jsurf 定量对比；而一切代理外推工具（端口级联、空间映射、SRFT、Co-Kriging）一律标注「电路级预测，未经 HFSS 验证」（G2），严禁越权。", False),
    ]))

    front_nodes.append(_make_para("3", [("核心重点 · 创新点 3：声明式参数化建模 × 3D 全项审核与一键制造交付", False)]))
    front_nodes.append(_make_para(None, [(
        "围绕用户明确的工程痛点——“非参数化难改、脱离加工精度、出现断裂缺角与端口接触假故障”，本工作重构了 4 层声明式建模与审核架构（rf_agent/modeling/）：",
        False,
    )]))
    front_nodes.append(_make_para(None, [
        ("（1）零手写坐标漂移的参数化 PCell 图编译（compile_topology）：", True),
        ("以 PlanarGraphIR 与 Solid3DIR 统一 12 类常见微波/毫米波模板，端口按拓扑自动吸附，支持 f0_ghz 一键尺寸综合与参数联动调整，彻底告别“硬编码坐标改一处断一片”。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（2）五重可制造性、边界完整度与多视图视觉自检防线：", True),
        ("强制落 0.1 mm 栅格与 ≥0.2 mm 线距；硬核 EIA 0201–1206 贴片封装、边缘距、50 Ω 端口线宽、Deslandes–Wu SIW 过孔防泄漏与 3D SMA 间距 DRC；PyEDB 多层过孔围栏与 build123d OCCT 水密 STEP 全程检验三维实体体积守恒；求解前后渲染四视图 contact sheet 并叠加 6 类拓扑缺陷 Set-of-Mark 高倍 ROI 视觉自检（12 用例基准实现 TPR=6/6、FPR=0/6，v0.12.3 同步根治空心环 STEP 丢空与 SIW+SMA 底地 AABB 误报）。", False),
    ]))
    front_nodes.append(_make_para(None, [
        ("（3）硬件级 3D SMA 同轴仿真与一键 DXF/STEP/BOM 输出：", True),
        ("内置 PTFE 绝缘介质、中心发射片、法兰及接地爪的真实 3D 边沿 SMA 自动装配，达标后通过 export_fab=True 直接输出含钻孔的 6 层 DXF、水密 OCCT STEP 与 BOM 物料表，无缝衔接 PCB 打样制程。", False),
    ]))

    front_nodes.append(_make_para("3", [("创新点 4：像盖楼一样自底向上分阶段推进与全链路留痕回退", False)]))
    front_nodes.append(_make_para(None, [(
        "复杂电路和阵列最怕“地基没稳就整机瞎算”。系统对无源电路强制按「单根 50 Ω 线过门 → 核心功能单元过门 → 整机联合级联 → 装上贴片电阻与 3D SMA 接头复测」四阶递进，对天线强制按「单体天线 → 单元局部改型 → 多元阵列互耦」推进，严禁跳过前置阶段。"
        "每次几何改动必须登记结构变更与物理依据（DESIGN_CHANGELOG.md），且每次工具代码演进均有 SHA-256 快照与一键回退脚本（agent_version.py，当前已记录至 v0.12.3）。",
        False,
    )]))

    front_nodes.append(_make_para("3", [("创新点 5：4 层离线 RAG 避坑笔记库与 RFDesignBench 零缓存考场", False)]))
    front_nodes.append(_make_para(None, [(
        "通俗讲就是给 AI 配一本“随身带走的老师傅避坑笔记”，再配一套“全真上机考场”。笔记库把电磁基础公式（L1）、成熟综合套路（L2）、465 份真实仿真踩坑/成功经验卡及 10,056 条锁定来源条目（L3）和元器件实测包络（L4）封装进仅约 5.4 MB 的单文件本地 SQLite FTS5 库中（hub/rag/rf_knowledge.sqlite3），毫秒级离线检索且严守“只启迪思路、不代仿真结论”。考场方面（RFDesignBench）涵盖 9 类参考器件（7/9 PVS=1.0000 满分复现）与全流程零缓存实测机制，同行可在开源仓库公平比拼不同大模型与工具链真实实力。",
        False,
    )]))
    front_nodes.append(_img_para("v0123_rag_layers.png", rag_layers_p, 6250000))
    front_nodes.append(_make_para("8", [("图 4-2：四层离线 RAG 实战经验记忆库（465 份经验卡 / 10,056 条项目来源，5.4 MB SQLite FTS5 便携索引）", False)], jc="center"))

    # =========================================================================
    # Build Insertion Block B: Chapter 9 (全量基准实验结果汇总与统计实证)
    # =========================================================================
    results_nodes: list[ET.Element] = []
    results_nodes.append(_make_para("2", [("全量基准实验结果汇总与统计实证（v0.5.0–v0.12.3）", False)]))
    results_nodes.append(_make_para(None, [(
        "遵守规则 G1/G5，本报告汇报的每一项通过率与电性能数值均严格取自 Ansys HFSS 2026.1 零缓存实际求解及导出原生 Touchstone 文件（模型路径与 SHA-256 哈希见各对应章节及开源预印本附录），基础设施阻断、超时与模型自主 HOLD 均单独列账、绝不混淆：",
        False,
    )]))
    results_nodes.append(_make_para("3", [("全阶段真实 HFSS 2026.1 评测体系与核心结论总览", False)]))

    results_nodes.append(_build_styled_table(
        [2050, 1450, 2600, 3600],
        ["评测阶段 / 套件名称", "规模与真值预算", "实验分组 / 对比口径", "HFSS 2026.1 关键定量结果"],
        [
            [
                [("v4 九器件基准参考库\n(dsh_m4_repro)", False)],
                [("9 类器件\n0.92–28.7 GHz", False)],
                [("论文复现与参考门限校验", False)],
                [("7/9 器件满分通过（PVS = 1.0000, 7–13 步收敛）；2 例压力基线部分通过（PVS 0.9144 / 0.7786）", False)],
            ],
            [
                [("20 对盲修基准对照\n(4 模型 × 5 器件)", False)],
                [("4 模型 × 5 器件\n每任务 ≤ 3 轮", False)],
                [("无工具基线 vs. M1–M4 物理工具", True)],
                [("通过率 2/20 → 14/20；平均 PVS 0.410 → 0.949（平均 2.30 次求解），详见表 9-2", True)],
            ],
            [
                [("Hard1212 四大高难被动\n(H01–H04)", False)],
                [("24 轨迹 / 77 模型对\n122 次真实求解", False)],
                [("无自主调用激励（仅 1/24 初轮用工具）", False)],
                [("0/24 过核心单元门；4 次 Opus HOLD、1 次求解器能力缺口（严格按 G5 独立分列，揭示工具摩擦痛点）", False)],
            ],
            [
                [("Tier-1 跨模型零强迫评测\n(v0.8.1)", False)],
                [("N=162（3 模型 ×\n6 任务 × 3 复测）", False)],
                [("旧 9 工具目录 (Arm B) vs.\n融合低摩擦助手 (Arm C)", True)],
                [("自主调用率由 30/54 (55.6%) 跃升至 47/54 (87.0%)（CMH p=0.000242, OR=8.286；稳定模型 97.2%）", True)],
            ],
            [
                [("Tier-2 闭环五臂基准\n(v0.8.1–v0.9.1)", False)],
                [("N=74 轨迹 / 237 次\nHFSS 零缓存求解", False)],
                [("配对 n=24：Arm A (无工具) vs.\nArm D v0.9.1 (2.5D+SM+2 重试)", True)],
                [("Pass@4 由 7/24 (29.2%) 升至 12/24 (50.0%)（配对 6:1, DeepSeek 4:0）；建模阻断 14→0；中位裕度 -0.3083→+0.2013", True)],
            ],
            [
                [("视觉自检 / 双频 T5 / 3D 腔\n(v0.9.3–v0.9.8)", False)],
                [("12 用例视觉 + T5 +\nWR-34 盲测修复", False)],
                [("SoM ROI + 双频综合 + 布尔腔割线", False)],
                [("视觉自检 TPR 6/6, FPR 0/6；T5 首轮 8/8 过门 (t5_synth_r1_cornerfix +0.2298)；case_d 0/5→4/5", False)],
            ],
            [
                [("Stock DSH 声明式与物理闭环\n(v0.10.1–v0.12.0)", False)],
                [("N=24 端到端轨迹\n(dsf + glm)", False)],
                [("Arm A (手写 JSON) vs.\nArm C (compile_topology + 物理闭环)", True)],
                [("平面可制造 Pass@4 0/6→5/6 (83.3%)；2.5D/3D 首轮几何 1/4→3/4；v0.12.0 物理闭环 EM Pass@4 0/4→4/4 (100%)", True)],
            ],
            [
                [("SMA 去嵌、12 模板与加固\n(v0.12.1–v0.12.3)", False)],
                [("7+ 硬件实测算例\n210 项 CI 回归", False)],
                [("v0.12.1–v0.12.2 验证 +\nv0.12.3 双作者深度优化", True)],
                [("工具 ㉑ SIW+SMA 去嵌 S21 RMS 误差 0.371 dB；12 模板 DXF/STEP/BOM 全通；冷启动 -71.5%、Schema -35.3%、CI 全绿", True)],
            ],
        ],
        sz_val="15",
    ))
    results_nodes.append(_make_para("8", [("表 9-1：SimRF-Agent / RFDesignBench 全阶段真实 HFSS 2026.1 基准评测汇总", False)], jc="center"))

    results_nodes.append(_make_para("3", [("四模型 20 对盲修基准对照细目（M1–M4 物理工具 vs. 无工具基线）", False)]))
    results_nodes.append(_build_styled_table(
        [2100, 1600, 1500, 1600, 1500, 1400],
        ["测试模型", "启用 M1–M4 · 通过", "启用工具 · 平均 PVS", "启用工具 · 平均求解", "无工具基线 · 通过", "无工具 · 平均 PVS"],
        [
            [[("claude-opus-5.5", False)], [("5 / 5", True)], [("1.000", True)], [("2.00 轮", False)], [("1 / 5", False)], [("0.596", False)]],
            [[("gpt-6.2-sol", False)], [("4 / 5", True)], [("0.894", False)], [("2.20 轮", False)], [("1 / 5", False)], [("0.391", False)]],
            [[("glm-5.3-flash", False)], [("3 / 5", False)], [("0.988", True)], [("2.40 轮", False)], [("0 / 5", False)], [("0.173", False)]],
            [[("deepseek-v4.1-flash", False)], [("2 / 5", False)], [("0.915", False)], [("2.60 轮", False)], [("0 / 5", False)], [("0.479", False)]],
            [[("合计（20 对盲修）", True)], [("14 / 20 (70.0%)", True)], [("0.949", True)], [("2.30 轮", True)], [("2 / 20 (10.0%)", False)], [("0.410", False)]],
        ],
        sz_val="16",
    ))
    results_nodes.append(_make_para("8", [("表 9-2：四模型五器件 20 对盲修全波对比明细（预算 ≤ 3 次求解，M1–M4 物理工具组大幅胜出）", False)], jc="center"))

    results_nodes.append(_make_para("3", [("核心基准真解 3D 模型图集与 Tier-2 闭环演化图", False)]))
    results_nodes.append(_img_para("v0123_ref9_gallery.png", ref9_gallery_p, 6250000))
    results_nodes.append(_make_para("8", [("图 9-1：RFDesignBench 9 类参考器件 HFSS 2026.1 三维模型与验证得分图集（7/9 满分复现）", False)], jc="center"))
    results_nodes.append(_img_para("v0123_tier2_evolution.png", tier2_evo_p, 6250000))
    results_nodes.append(_make_para("8", [("图 9-2：Tier-2 74 条真实 HFSS 闭环轨迹（237 次收敛求解）与 n=24 配对演化趋势（Pass@4 29.2%→50.0%、阻断 14→0）", False)], jc="center"))

    # =========================================================================
    # Build Insertion Block C: Chapter 13 (实例 4) & Chapter 14 (总结与演进路线)
    # =========================================================================
    tail_nodes: list[ET.Element] = []
    tail_nodes.append(_make_para("2", [("实例 4：v0.9.3–v0.12.3 全栈建模闭环、3D 同轴 SMA 去嵌与双作者工程加固", False)]))
    tail_nodes.append(_make_para(None, [(
        "在完成前述 5.8 GHz 馈网、3.5 GHz 双通带滤波器及极坐标双桥整机的工程闭环验证后，研发重点推进至“从零生成可制造 2.5D/3D 器件 + 同轴 SMA 协同封装 + 一键加工制造包输出 + 代码深度健壮性加固”。"
        "至 v0.12.3，系统累计通过 22 套 CI Pytest（191 passed + 26 subtests）、13 项物理降维核心测试与 6 项 DSH Node 插件测试全绿验收，并在 Ansys HFSS 2026.1 上完成 13 组实测全波验证。",
        False,
    )]))

    tail_nodes.append(_make_para("3", [("全栈版本演进与 Stock DSH 端到端基准跃升（v0.9.3–v0.12.0）", False)]))
    tail_nodes.append(_make_para(None, [(
        "围绕小模型（如 deepseek-v4.1-flash / glm-5.3-flash）在自由手写 JSON 下易出现断线、畸形电阻条与高阶结构调参停滞两大痛点，"
        "系统历经三轮关键演进：v0.9.5–v0.9.8 以双频解析综合与外角补齐一次打通 T5 双频 1:2 功分器（t5_synth_r1_cornerfix 8/8 门限全过，最差裕度 +0.2298）；"
        "v0.10.0–v0.10.2 建立 4 层声明式 IR 与 EIA 0201–1206 DFM 守卫，使 Stock DSH 平面任务可制造 Pass@4 从 0/6 (0.0%) 跃升至 5/6 (83.3%)；"
        "v0.12.0 引入基于第一性原理的 SIW 3 极耦合矩阵提取与 WR-34 厚膜片 Marcuvitz ABCD 去嵌极小极大闭环（预筛预测均按 G2 标明未经 HFSS 验证），"
        "将 M1（X 频段 76 过孔 SIW 滤波器）与 M2（Ka 频段 WR-34 H 面波导功分器）的 Stock DSH 4 轮闭环通过率由 v0.11.0 的 0/4 (0.0%) 一举提升至 4/4 (100.0%)——两模型均在第 2 轮零阻塞一次过门。",
        False,
    )]))
    tail_nodes.append(_build_styled_table(
        [2400, 1700, 1150, 1050, 1100, 1150, 1150],
        ["基准测试阶段 / 套件", "实验分组（模型）", "R1 首轮有效几何", "几何阻塞数", "HFSS 总求解", "原始 Pass@4", "可制造 DFM Pass@4"],
        [
            [[("v0.10.1 平面基准（N=12, B1–B3）", False)], [("Arm A（手写 JSON）", False)], [("1/6 (16.7%)", False)], [("18", False)], [("3", False)], [("1/6 (16.7%)", False)], [("0/6 (0.0%)†", False)]],
            [[("v0.10.1 平面基准（N=12, B1–B3）", False)], [("Arm C（compile_topology）", True)], [("4/6 (66.7%)", True)], [("7", True)], [("8", False)], [("5/6 (83.3%)", True)], [("5/6 (83.3%)", True)]],
            [[("v0.11.0 2.5D SIW+3D WR34（N=8）", False)], [("Arm A（手写 JSON）", False)], [("1/4 (25.0%)", False)], [("8", False)], [("8", False)], [("0/4 (0.0%)", False)], [("0/4 (0.0%)", False)]],
            [[("v0.11.0 2.5D SIW+3D WR34（N=8）", False)], [("Arm C（仅拓扑编译）", False)], [("3/4 (75.0%)", False)], [("5", False)], [("11", False)], [("0/4 (0.0%)", False)], [("0/4 (0.0%)", False)]],
            [[("v0.12.0 2.5D SIW+3D WR34（N=4）", True)], [("Arm C（+ 物理闭环）", True)], [("4/4 (100.0%)", True)], [("0", True)], [("8 (每项2轮)", True)], [("4/4 (100.0%)", True)], [("4/4 (100.0%)", True)]],
        ],
        sz_val="16",
    ))
    tail_nodes.append(_make_para("8", [("表 13-1：Stock DSH（dsf + glm）端到端跨版本基准演进统计（†注：v0.10.2 审计剔除 Arm A 5.0×0.6 mm 畸形电阻伪通过）", False)], jc="center"))
    tail_nodes.append(_img_para("v0123_fullstack_benchmark_sparam.png", bench_fig_p, 6250000))
    tail_nodes.append(_make_para("8", [("图 13-1：Stock DSH 2.5D/3D 闭环达标率跃升（v0.10.2–v0.12.0）及 10 GHz SIW+SMA 去嵌 / 25 GHz WR-34 HFSS 原生 S 参数", False)], jc="center"))

    tail_nodes.append(_make_para("3", [("3D 同轴 SMA 协同仿真、工具 ㉑ 夹具去嵌与 12 模板全波验证（v0.12.1–v0.12.2）", False)]))
    tail_nodes.append(_make_para(None, [(
        "v0.12.1–v0.12.2 面向“仿真即打样”补齐了三维同轴边沿 SMA 协同仿真与制造交付能力：（1）在 siw_bpf 与微带功分模板中支持 attach_sma_connectors 联动 SMA 端口间距 DRC（check_sma_port_clearance）"
        "与 5 端口等长扇出；（2）将工具 ㉑（两端口 T 矩阵夹具去嵌）正式接入 diagnose 主流程，先求解 sma_2x_thru 标定单端 SMA 夹具，再对含双侧 3D SMA 的 siw_bpf_10g_sma 原生 .s2p 执行在线去嵌，"
        "在 9.8–10.2 GHz 通带内将 |S21| 还原至距裸片 m1_r2 仅 0.371 dB RMS 误差；（3）compile_topology 扩充至 12 类标准微波模板（新增 rat_race 180° 环形电桥、patch_array_2x2 H 树贴片阵与 siw_coupler Riblet 短缝电桥）并支持 f0_ghz 自动综合，"
        "全部算例同步通过 audit3d 并通过 fab_export.py 输出 6 层 DXF、OCCT STEP 与 BOM 物料表（所有电性能数字均取自 HFSS 2026.1 收敛工程及原生 Touchstone，详路径见下表）。",
        False,
    )]))
    tail_nodes.append(_build_styled_table(
        [1850, 1200, 1150, 3200, 2300],
        ["工程案例 / 版本", "网格与 ΔS", "3D 审计 / 制造包", "HFSS 2026.1 实测 Touchstone 关键指标", "模型与 Touchstone 路径"],
        [
            [[("m1_r2 (v0.12.0)", True), ("10 GHz SIW 滤波器", False)], [("6 步 / 29,802", False), ("ΔS=0.00542", False)], [("audit3d PASS", False), ("76 镀孔", False)], [("9.8–10.2 GHz: S11 ≤ −16.21 dB, S21 ≥ −2.018 dB（10 GHz −1.583 dB）, 阻带 −41.22 / −24.55 dB（裕度 +0.482）", False)], [("verify_v0120_phase_a/m1_siw_bpf_10g/m1_r2/m1_r2.aedt + native.s2p", False)]],
            [[("m2_r2 (v0.12.0)", True), ("25 GHz WR-34 Tee", False)], [("2 步 / 3,222", False), ("ΔS=0.00912", False)], [("audit3d PASS", False), ("OCCT STEP", False)], [("24.5–25.5 GHz: S11 ≤ −21.473 dB（25 GHz −30.513 dB）, S21/S31 ≥ −3.051/−3.031 dB, 幅度不平衡 0.0202 dB", False)], [("verify_v0120_phase_a/m2_wr34_tee_25g/m2_r2/m2_r2.aedt + native.s6p", False)]],
            [[("siw_bpf_10g_sma", True), ("(v0.12.1 / v0.12.3)", False)], [("5 步 / 38,795", False), ("ΔS=0.00341", False)], [("audit3d PASS", False), ("DXF/STEP/BOM", False)], [("含 SMA 实测 S11 ≤ −14.55 dB, S21 ≥ −2.246 dB；经工具 ㉑ sma_2x_thru 去嵌后 S21 与裸片 m1_r2 RMS 误差 0.371 dB", False)], [("verify_v0121_phase_b/siw_bpf_10g_sma/siw_bpf_10g_sma.aedt + native.s2p", False)]],
            [[("wilkinson_1to4_sma", True), ("(v0.12.1 5 端口)", False)], [("7 步 / 26,063", False), ("ΔS=0.00981", False)], [("audit3d PASS", False), ("5×SMA+3×0603+Fab", False)], [("2.8–3.2 GHz: S11 ≤ −14.906 dB（3 GHz −18.612 dB）, 四路传输 [−6.303, −6.237] dB（最大不平衡 0.091 dB）", False)], [("verify_v0121_phase_b/wilkinson_1to4_sma/wilkinson_1to4_sma.aedt + native.s5p", False)]],
            [[("rat_race_3p5g", True), ("(v0.12.2 / v0.12.3)", False)], [("8 步 / 15,033", False), ("ΔS=0.01125", False)], [("audit3d PASS", False), ("3 STEP 实体+Fab", False)], [("3.5 GHz: S11 = −21.687 dB, S21 = −3.108 dB, S41 = −3.234 dB, 隔离 S31 = −40.546 dB, 差端口相差 −167.84°", False)], [("verify_v0122_phase_c/rat_race_3p5g/rat_race_3p5g.aedt + native.s4p", False)]],
            [[("patch_array_2x2_5p8g", True), ("(v0.12.2 贴片阵)", False)], [("18 步 / 115,892", False), ("ΔS=0.01693", False)], [("audit3d PASS", False), ("DXF/STEP/BOM", False)], [("5.8 GHz H 树功分激励 2×2 贴片阵：谐振 f_res = 5.75 GHz（min S11 = −23.471 dB），5.8 GHz S11 = −12.817 dB", False)], [("verify_v0122_phase_c/patch_array_2x2_5p8g/patch_array_2x2_5p8g.aedt + native.s1p", False)]],
            [[("siw_coupler_10g", True), ("(v0.12.3 调谐重算)", False)], [("6 步 / 25,523", False), ("ΔS=0.00748", False)], [("audit3d PASS", False), ("64 过孔+Fab", False)], [("最佳功率平衡由 11.5 GHz 回拉至 10.5 GHz：S11 = −16.22 dB, S21/S31 = −3.805/−3.989 dB, S41 = −17.15 dB, 正交 −89.39°", False)], [("verify_v0122_phase_c/siw_coupler_10g/siw_coupler_10g.aedt + native.s4p", False)]],
        ],
        sz_val="15",
    ))
    tail_nodes.append(_make_para("8", [("表 13-2：v0.12.0–v0.12.3 全栈建模、同轴 SMA 去嵌与 12 模板代表算例 HFSS 2026.1 实测结果与文件索引", False)], jc="center"))

    tail_nodes.append(_make_para("3", [("v0.12.3 双作者深度审查与工程优化加固", False)]))
    tail_nodes.append(_make_para(None, [(
        "在冻结新增功能的前提下，系统由独立 Claude Opus 5.5 审计与交叉作者联合复核建模几何、物理计算与 MCP/DSH 工具链三层代码，"
        "逐项消除了隐性边界缺陷与序列化瓶颈（详见 AGENT_CHANGELOG.md v0.12.3 台账），并经 GitHub Actions（Run 50216158572, windows-latest）与本地 HFSS 复算全量验证：",
        False,
    )]))
    tail_nodes.append(_build_styled_table(
        [2350, 3250, 4100],
        ["审查模块与问题定位", "v0.12.2 遗留隐患", "v0.12.3 优化修复与实测验证收益"],
        [
            [[("fab_export.py 空心环铜皮 STEP 丢空", False)], [("build123d Polygon 不支持 holes= 参数，rat_race 等闭环结构顶层铜皮在 STEP 中被静默丢弃（仅 2 实体）", False)], [("改用 OCCT Face(Wire.make_polygon(...), inner_ws) 精确打孔拉伸；实测 rat_race_3p5g.step 恢复为完整 3 个 MANIFOLD_SOLID_BREP 实体", False)]],
            [[("visual_self_check.py / sma_launch.py / 多层", False)], [("2.5D SIW+SMA 因过孔并入 Ground AABB 上升触发引脚短地误报；薄板针脚缺失硬检查；多层空气盒边界偏紧", False)], [("底地包围盒严格限定于 sub_zmin 并补齐薄板 DRC 与 h_tot_ml 空气盒扩展；siw_bpf_10g_sma 3D 审计由误报转为 checks_passed=True（0 缺陷）", False)]],
            [[("waveguide_siw_physics.py / physics_reduction.py", False)], [("3 极耦合矩阵、耗散本征模循环偏慢；-3 dB 边界寻优与 Bode–Fano 带外边界缺少越界护栏；Riblet 中心偏高", False)], [("向量化耦合矩阵与 eigh 求解，补齐边界护栏与数值稳定；HFSS 实测 siw_coupler_10g 最佳平衡由 11.5 GHz 回拉至 10.5 GHz（正交 −89.39°）", False)]],
            [[("capabilities.py / jobs.py / DSH 插件 / 打包", False)], [("全量导入耗时 1.088 s；MCP Schema 冗余达 73,474 字符；jobs.py 轮询耗 CPU 且含桌面硬编码路径", False)], [("全面懒加载与 Schema 校验缓存使冷启动降至 0.310 s（-71.5%）、Schema 缩至 47,547 字符（-35.3%）；事件驱动队列与打包修复；全套 210 项测试 0 失败", False)]],
        ],
        sz_val="16",
    ))
    tail_nodes.append(_make_para("8", [("表 13-3：v0.12.3 双作者协同优化加固前后实测对比清单", False)], jc="center"))

    # Chapter 14: 总结、客观边界与工程演进路线
    tail_nodes.append(_make_para("2", [("总结、客观边界与工程演进路线", False)]))
    tail_nodes.append(_make_para("3", [("核心技术底座与工程闭环总结", False)]))
    tail_nodes.append(_make_para(None, [
        ("一、参数化声明式建模 × 3D 全项审核（解决“模型建不对、易断裂、难修改”）：", True),
        ("通过 PlanarGraphIR / Solid3DIR 12 模板端口吸附编译、0.1 mm 栅格与 EIA SMD/SIW/SMA DFM 门控、体积守恒与 Set-of-Mark 高倍 ROI 四视图视觉自检，彻底消除了无约束脚本常见假故障，将 Tier-2 建模阻断由 14 次清零，并实现一键 6 层 DXF / OCCT STEP / BOM 制造包交付。", False),
    ]))
    tail_nodes.append(_make_para(None, [
        ("二、22 项领域物理工具 × 第一性原理因果闭环（解决“看不懂数据、找不到调参方向”）：", True),
        ("借助耗散 SVD、奇偶模/C4、Bode–Fano、TDR、3 极 SIW 耦合矩阵、WR-34 厚膜片 ABCD、M2 EIG 与工具 ㉑ 夹具去嵌，AI 实现了从“盲猜乱调”向“物理定因再单变量精调”的跨越（20 对盲修 2/20→14/20；Tier-2 n=24 29.2%→50.0%；v0.12.0 2.5D/3D Stock DSH 0/4→4/4），并严守规则 G1/G2 绝不以估算替代全波实测。", False),
    ]))
    tail_nodes.append(_make_para("3", [("客观边界声明与下一步演进规划", False)]))
    tail_nodes.append(_make_para(None, [
        ("客观边界：", True),
        ("（1）当前全波自动化主要在 Windows + Ansys HFSS 2026.1（PyAEDT 1.9.0）环境下实测通过；（2）所有电性能结论均源自自适应收敛的全波仿真（ΔS ≤ 0.02 / 0.01），导出 DXF/STEP 样板的实物加工与 VNA 实测标定尚待下一阶段联调；（3）盲测高难 WR-34 多螺钉案例 case_d 已恢复至 4/5 过门（上边带 -7.58 dB 回损待继续压低），同时 2×2 贴片阵（patch_array_2x2_5p8g）已完成单次全波验证，基于远场方向图/副瓣增益指标的自主多轮闭环优化列为后续重点扩展。", False),
    ]))
    tail_nodes.append(_make_para(None, [
        ("演进路线：", True),
        ("持续深化与物理器件库（L4 VNA 实测 S1P/包络、高阶非线性与有源链路稳定性工具链）结合，借助有源反射 S/TARC 与 CMA 特征模分析将全波闭环智能体由无源馈网与小型子阵进一步扩展至大规模相控阵与毫米波前端系统。", False),
    ]))

    # Insert in reverse document order using exact heading anchors
    def _find_idx(substr: str) -> int:
        for i, el in enumerate(list(body)):
            if substr in _txt(el):
                return i
        raise RuntimeError(f"Anchor not found: {substr}")

    idx_app = _find_idx("附录：物理反馈工具")
    for off, node in enumerate(tail_nodes):
        body.insert(idx_app + off, node)

    idx_case1 = _find_idx("实例1：5.8 GHz 微带线与 Wilkinson 功分馈网")
    for off, node in enumerate(results_nodes):
        body.insert(idx_case1 + off, node)

    idx_arch = _find_idx("系统整体架构（双层闭环框架）")
    for off, node in enumerate(front_nodes):
        body.insert(idx_arch + off, node)

    mc_attr = f"{{{MC_NS}}}Ignorable"
    if mc_attr in root.attrib:
        root.set(mc_attr, "w14")

    new_doc_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    new_rels_bytes = rels_txt.encode("utf-8")

    with zipfile.ZipFile(src_docx, "r") as zin, zipfile.ZipFile(DOCX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "word/document.xml":
                zout.writestr(item.filename, new_doc_bytes)
            elif item.filename == "word/_rels/document.xml.rels":
                zout.writestr(item.filename, new_rels_bytes)
            else:
                zout.writestr(item, zin.read(item.filename))
        for mname, mpath in extra_media:
            zout.write(mpath, arcname=f"word/media/{mname}")

    print(f"WROTE DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size} bytes)")


def export_pdf_via_word() -> None:
    import win32com.client  # type: ignore

    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        doc = word.Documents.Open(str(DOCX_PATH.resolve()), ReadOnly=True)
        doc.SaveAs(str(PDF_PATH.resolve()), FileFormat=17)
        print(f"WROTE PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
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


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else DOCX_PATH
    audit_fig_p, bench_fig_p, prior_fig_p, prob_fig_p = generate_report_figures()
    print("Generated figures:", audit_fig_p, bench_fig_p, prior_fig_p, prob_fig_p)
    if "--figures-only" in sys.argv:
        return
    update_docx_and_pdf(audit_fig_p, bench_fig_p, prior_fig_p, prob_fig_p, src_docx=src)
    export_pdf_via_word()


if __name__ == "__main__":
    main()
