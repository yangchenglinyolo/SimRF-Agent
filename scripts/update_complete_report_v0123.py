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
    return audit_fig_p, bench_fig_p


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


def update_docx_and_pdf(audit_fig_p: Path, bench_fig_p: Path, src_docx: Path) -> None:
    with zipfile.ZipFile(src_docx, "r") as zin:
        doc_bytes = zin.read("word/document.xml")
        rels_txt = zin.read("word/_rels/document.xml.rels").decode("utf-8")

    root = ET.fromstring(doc_bytes)
    max_rid = max(int(x) for x in re.findall(r'Id="rId(\d+)"', rels_txt))
    max_docpr = max(int(x) for x in re.findall(r'docPr[^>]*id="(\d+)"', doc_bytes.decode("utf-8")))

    rid_audit = f"rId{max_rid + 1}"
    rid_bench = f"rId{max_rid + 2}"
    rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
    new_rels = (
        f'<Relationship Id="{rid_audit}" Type="{rel_type}" Target="media/v0123_audit3d_showcase.png"/>'
        f'<Relationship Id="{rid_bench}" Type="{rel_type}" Target="media/v0123_fullstack_benchmark_sparam.png"/>'
    )
    rels_txt = rels_txt.replace("</Relationships>", new_rels + "</Relationships>")

    body = root.find(_w("body"))
    assert body is not None
    children = list(body)

    # Locate key anchors safely by heading text rather than fragile indices alone
    def _txt(el: ET.Element) -> str:
        return "".join(t.text or "" for t in el.findall(f".//{_w('t')}")).strip()

    # 1. Title & Section 1 (整体架构)
    assert "RFDesignBench" in _txt(children[0])
    _set_para_runs(children[0], [("RFDesignBench：系统架构、工具体系与全栈实例完整报告 (v0.12.3)", False)])
    _set_para_runs(
        children[2],
        [(
            "RFDesignBench 是面向射频无源器件、三维波导与天线阵列的仿真锚定智能体框架，以 Ansys HFSS 2026.1（PyAEDT 1.9.0）作为唯一电性能物理判据。"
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

    # 2. Section 2 (3D 建模审核三道防线)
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
    cx_a, cy_a = _image_emu_dims(audit_fig_p, 6250000)
    new_fig2_p = _make_image_para(children[14], rid_audit, max_docpr + 1, "PictureAudit0123", cx_a, cy_a)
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

    # 6. Insert NEW Case 4 chapter right before Appendix ([209])!
    insert_idx = None
    for idx, ch in enumerate(list(body)):
        if "附录：物理反馈工具" in _txt(ch):
            insert_idx = idx
            break
    assert insert_idx is not None, "Could not locate Appendix heading"

    new_nodes: list[ET.Element] = []
    new_nodes.append(_make_para("2", [("实例 4：v0.9.3–v0.12.3 全栈建模闭环、3D 同轴 SMA 去嵌与双作者工程加固", False)]))
    new_nodes.append(_make_para(None, [(
        "在完成前述 5.8 GHz 馈网、3.5 GHz 双通带滤波器及极坐标双桥整机的工程闭环验证后，研发重点推进至“从零生成可制造 2.5D/3D 器件 + 同轴 SMA 协同封装 + 一键加工制造包输出 + 代码深度健壮性加固”。"
        "至 v0.12.3，系统累计通过 22 套 CI Pytest（191 passed + 26 subtests）、13 项物理降维核心测试与 6 项 DSH Node 插件测试全绿验收，并在 Ansys HFSS 2026.1 上完成 13 组实测全波验证。",
        False,
    )]))

    # 4.1
    new_nodes.append(_make_para("3", [("全栈版本演进与 Stock DSH 端到端基准跃升（v0.9.3–v0.12.0）", False)]))
    new_nodes.append(_make_para(None, [(
        "围绕小模型（如 deepseek-v4.1-flash / glm-5.3-flash）在自由手写 JSON 下易出现断线、畸形电阻条与高阶结构调参停滞两大痛点，"
        "系统历经三轮关键演进：v0.9.5–v0.9.8 以双频解析综合与外角补齐一次打通 T5 双频 1:2 功分器（t5_synth_r1_cornerfix 8/8 门限全过，最差裕度 +0.2298）；"
        "v0.10.0–v0.10.2 建立 4 层声明式 IR 与 EIA 0201–1206 DFM 守卫，使 Stock DSH 平面任务可制造 Pass@4 从 0/6 (0.0%) 跃升至 5/6 (83.3%)；"
        "v0.12.0 引入基于第一性原理的 SIW 3 极耦合矩阵提取与 WR-34 厚膜片 Marcuvitz ABCD 去嵌极小极大闭环（预筛预测均按 G2 标明未经 HFSS 验证），"
        "将 M1（X 频段 76 过孔 SIW 滤波器）与 M2（Ka 频段 WR-34 H 面波导功分器）的 Stock DSH 4 轮闭环通过率由 v0.11.0 的 0/4 (0.0%) 一举提升至 4/4 (100.0%)——两模型均在第 2 轮零阻塞一次过门。",
        False,
    )]))

    tbl_dsh = _build_styled_table(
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
    )
    new_nodes.append(tbl_dsh)
    new_nodes.append(_make_para("8", [("表 22：Stock DSH（dsf + glm）端到端跨版本基准演进统计（†注：v0.10.2 审计剔除 Arm A 5.0×0.6 mm 畸形电阻伪通过）", False)], jc="center"))

    cx_b, cy_b = _image_emu_dims(bench_fig_p, 6250000)
    new_nodes.append(_make_image_para(children[14], rid_bench, max_docpr + 2, "PictureBench0123", cx_b, cy_b))
    new_nodes.append(_make_para("8", [("图 39：Stock DSH 2.5D/3D 闭环达标率跃升（v0.10.2–v0.12.0）及 10 GHz SIW+SMA 去嵌 / 25 GHz WR-34 HFSS 原生 S 参数", False)], jc="center"))

    # 4.2
    new_nodes.append(_make_para("3", [("3D 同轴 SMA 协同仿真、工具 ㉑ 夹具去嵌与 12 模板全波验证（v0.12.1–v0.12.2）", False)]))
    new_nodes.append(_make_para(None, [(
        "v0.12.1–v0.12.2 面向“仿真即打样”补齐了三维同轴边沿 SMA 协同仿真与制造交付能力：（1）在 siw_bpf 与微带功分模板中支持 attach_sma_connectors 联动 SMA 端口间距 DRC（check_sma_port_clearance）"
        "与 5 端口等长扇出；（2）将工具 ㉑（两端口 T 矩阵夹具去嵌）正式接入 diagnose 主流程，先求解 sma_2x_thru 标定单端 SMA 夹具，再对含双侧 3D SMA 的 siw_bpf_10g_sma 原生 .s2p 执行在线去嵌，"
        "在 9.8–10.2 GHz 通带内将 |S21| 还原至距裸片 m1_r2 仅 0.371 dB RMS 误差；（3）compile_topology 扩充至 12 类标准微波模板（新增 rat_race 180° 环形电桥、patch_array_2x2 H 树贴片阵与 siw_coupler Riblet 短缝电桥）并支持 f0_ghz 自动综合，"
        "全部算例同步通过 audit3d 并通过 fab_export.py 输出 6 层 DXF、OCCT STEP 与 BOM 物料表（所有电性能数字均取自 HFSS 2026.1 收敛工程及原生 Touchstone，详路径见下表）。",
        False,
    )]))

    tbl_hfss = _build_styled_table(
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
    )
    new_nodes.append(tbl_hfss)
    new_nodes.append(_make_para("8", [("表 23：v0.12.0–v0.12.3 全栈建模、同轴 SMA 去嵌与 12 模板代表算例 HFSS 2026.1 实测结果与文件索引", False)], jc="center"))

    # 4.3
    new_nodes.append(_make_para("3", [("v0.12.3 双作者深度审查与工程优化加固", False)]))
    new_nodes.append(_make_para(None, [(
        "在冻结新增功能的前提下，系统由独立 Claude Opus 5.5 审计与交叉作者联合复核建模几何、物理计算与 MCP/DSH 工具链三层代码，"
        "逐项消除了隐性边界缺陷与序列化瓶颈（详见 AGENT_CHANGELOG.md v0.12.3 台账），并经 GitHub Actions（Run 50216158572, windows-latest）与本地 HFSS 复算全量验证：",
        False,
    )]))

    tbl_opt = _build_styled_table(
        [2350, 3250, 4100],
        ["审查模块与问题定位", "v0.12.2 遗留隐患", "v0.12.3 优化修复与实测验证收益"],
        [
            [[("fab_export.py 空心环铜皮 STEP 丢空", False)], [("build123d Polygon 不支持 holes= 参数，rat_race 等闭环结构顶层铜皮在 STEP 中被静默丢弃（仅 2 实体）", False)], [("改用 OCCT Face(Wire.make_polygon(...), inner_ws) 精确打孔拉伸；实测 rat_race_3p5g.step 恢复为完整 3 个 MANIFOLD_SOLID_BREP 实体", False)]],
            [[("visual_self_check.py / sma_launch.py / 多层", False)], [("2.5D SIW+SMA 因过孔并入 Ground AABB 上升触发引脚短地误报；薄板针脚缺失硬检查；多层空气盒边界偏紧", False)], [("底地包围盒严格限定于 sub_zmin 并补齐薄板 DRC 与 h_tot_ml 空气盒扩展；siw_bpf_10g_sma 3D 审计由误报转为 checks_passed=True（0 缺陷）", False)]],
            [[("waveguide_siw_physics.py / physics_reduction.py", False)], [("3 极耦合矩阵、耗散本征模循环偏慢；-3 dB 边界寻优与 Bode–Fano 带外边界缺少越界护栏；Riblet 中心偏高", False)], [("向量化耦合矩阵与 eigh 求解，补齐边界护栏与数值稳定；HFSS 实测 siw_coupler_10g 最佳平衡由 11.5 GHz 回拉至 10.5 GHz（正交 −89.39°）", False)]],
            [[("capabilities.py / jobs.py / DSH 插件 / 打包", False)], [("全量导入耗时 1.088 s；MCP Schema 冗余达 73,474 字符；jobs.py 轮询耗 CPU 且含桌面硬编码路径", False)], [("全面懒加载与 Schema 校验缓存使冷启动降至 0.310 s（-71.5%）、Schema 缩至 47,547 字符（-35.3%）；事件驱动队列与打包修复；全套 210 项测试 0 失败", False)]],
        ],
        sz_val="16",
    )
    new_nodes.append(tbl_opt)
    new_nodes.append(_make_para("8", [("表 24：v0.12.3 双作者协同优化加固前后实测对比清单", False)], jc="center"))

    for offset, node in enumerate(new_nodes):
        body.insert(insert_idx + offset, node)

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
        zout.write(audit_fig_p, arcname="word/media/v0123_audit3d_showcase.png")
        zout.write(bench_fig_p, arcname="word/media/v0123_fullstack_benchmark_sparam.png")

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
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCX_PATH
    audit_fig_p, bench_fig_p = generate_report_figures()
    print("Generated figures:", audit_fig_p, bench_fig_p)
    if "--figures-only" in sys.argv:
        return
    update_docx_and_pdf(audit_fig_p, bench_fig_p, src_docx=src)
    export_pdf_via_word()


if __name__ == "__main__":
    main()
