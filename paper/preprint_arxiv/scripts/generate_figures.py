"""Publication-grade figures for RFDesignBench.

Generate seven figures in vector PDF and 300-dpi PNG formats.

Dependencies
------------
Python >= 3.10
numpy, matplotlib, shapely

Run from any working directory:
    python paper/preprint_arxiv/scripts/generate_figures.py

Data provenance
---------------
All electrical curves originate exclusively from persisted HFSS Touchstone
exports. Experiment accounting and iteration histories come from
preprint_facts_full.json. The H06 layout comes from its round-4 input JSON.

No circuit-level predictions are plotted on HFSS axes.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Rectangle,
)
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox

from shapely.geometry import LineString
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from PIL import Image


# ============================================================================
# Paths and output names
# ============================================================================

ROOT = pathlib.Path(__file__).resolve().parents[3]

FACTS_PATH = (
    ROOT / "runs" / "rf_agent" / "paper_draft"
    / "preprint_facts_full.json"
)

CANDIDATES = ROOT / "runs" / "rf_agent" / "planar_candidates"

H06_LAYOUT_PATH = (
    ROOT / "runs" / "rf_agent" / "hard_h05_h06"
    / "h06_opus_b_unit01_input4.json"
)

OUT_DIR = ROOT / "paper" / "preprint_arxiv" / "figures"

FIGURE_NAMES = (
    "fig_architecture",
    "fig_ref9_overview",
    "fig_ref9_gallery",
    "fig_hard1212_matrix",
    "fig_ablation_stage1",
    "fig_h06_evolution",
    "fig_h06_showcase",
    "fig_h05_diagnosis",
)

H06_FILES = {
    2: CANDIDATES / "h06_opus_b_unit01_02" / "native.s4p",
    3: CANDIDATES / "h06_opus_b_unit01_03" / "native.s4p",
    4: CANDIDATES / "h06_opus_b_unit01_04" / "native.s4p",
}

H05_FILES = {
    1: CANDIDATES / "h05_opus_b_unit01" / "native.s3p",
    3: CANDIDATES / "h05_opus_b_unit01_03" / "native.s3p",
}


# ============================================================================
# Visual system
# ============================================================================

INK = "#1E293B"
OXFORD = "#1D4E89"
TEAL = "#0F766E"
TERRACOTTA = "#C2410C"
CRIMSON = "#B91C1C"
OCHRE = "#B45309"
SLATE = "#64748B"

COOL = "#F8FAFC"
PASS_TINT = "#ECFDF5"
FAIL_TINT = "#FEF2F2"

SUBSTRATE = "#F5F2EB"
COPPER = "#C87D32"
COPPER_EDGE = "#7C4718"

WHITE = "#FFFFFF"
GRID = "#94A3B8"
BORDER = "#CBD5E1"
SOFT_BORDER = "#E2E8F0"

BLUE_TINT = "#EFF5FB"
TEAL_TINT = "#EDF8F6"
AMBER_TINT = "#FFF7ED"

LIGHT_BLUE = "#648AB1"
LIGHT_TEAL = "#66A99D"
LIGHT_SLATE = "#A1B1C3"
DARK_TEAL = "#115E59"

FONT_TITLE = 10.2
FONT_LABEL = 9.2
FONT_TICK = 8.2
FONT_LEGEND = 8.0
FONT_NOTE = 7.8

LINE_MAIN = 1.85
LINE_SECONDARY = 1.45
LINE_LIMIT = 1.0

DASH = (0, (4.0, 2.6))
DASH_FINE = (0, (2.5, 2.2))
DASH_DOT = (0, (5.0, 2.2, 1.2, 2.2))

# Mathtext-compatible inequality macros.
LE = r"\leq"
GE = r"\geq"


def set_style() -> None:
    """Use a single typography and rendering system throughout the paper."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "font.weight": "normal",

        "mathtext.fontset": "stixsans",
        "mathtext.default": "it",
        "text.usetex": False,
        "text.color": INK,

        "figure.facecolor": WHITE,
        "figure.edgecolor": WHITE,
        "figure.dpi": 120,

        "axes.facecolor": WHITE,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "axes.labelsize": FONT_LABEL,
        "axes.labelpad": 5.0,
        "axes.titlesize": FONT_TITLE,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,

        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_TICK,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.28,
        "grid.linestyle": "-",

        "lines.linewidth": LINE_MAIN,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.dash_joinstyle": "round",
        "lines.markersize": 5.0,

        "legend.frameon": False,
        "legend.fontsize": FONT_LEGEND,
        "legend.labelcolor": INK,
        "legend.handlelength": 2.1,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 1.25,
        "legend.borderaxespad": 0.0,
        "legend.labelspacing": 0.48,

        # Embed TrueType fonts in vector PDF output.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,

        "savefig.dpi": 300,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE,
        "savefig.transparent": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,

        "path.simplify": False,
    })


def style_ax(
    ax: Axes,
    *,
    grid: str | None = "both",
    grid_style: str | tuple = "-",
) -> None:
    """Apply restrained IEEE-style axes."""
    ax.set_axisbelow(True)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.7)

    ax.tick_params(
        axis="both",
        which="major",
        length=3.0,
        width=0.7,
        pad=3.5,
        colors=SLATE,
    )

    ax.grid(False)

    if grid is not None:
        ax.grid(
            True,
            axis=grid,
            which="major",
            color=GRID,
            linewidth=0.45,
            alpha=0.28,
            linestyle=grid_style,
        )


def panel_title(
    ax: Axes,
    tag: str,
    title: str,
    *,
    y: float = 1.055,
    size: float = FONT_TITLE,
) -> None:
    """Left-aligned panel tag and title, independent of tick geometry."""
    ax.text(
        0.0,
        y,
        f"({tag})  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=size,
        fontweight="bold",
        color=INK,
        clip_on=False,
        zorder=30,
    )


def subheading(
    ax: Axes,
    text: str,
    *,
    x: float = 0.0,
    y: float = 1.03,
    color: str = SLATE,
    size: float = 8.2,
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=color,
        fontsize=size,
        clip_on=False,
        zorder=20,
    )


def export_figure(fig: Figure, name: str) -> None:
    """Write matching vector and raster versions without rasterizing artists."""
    assert name in FIGURE_NAMES

    fig.canvas.draw()

    fig.savefig(
        OUT_DIR / f"{name}.pdf",
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor=WHITE,
        metadata={
            "Title": name.replace("_", " "),
            "Creator": "RFDesignBench figure generator",
        },
    )

    fig.savefig(
        OUT_DIR / f"{name}.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor=WHITE,
    )

    plt.close(fig)


def line_key(
    text: str,
    color: str,
    *,
    ls: str | tuple = "-",
    lw: float = 1.8,
    marker: str | None = None,
    hollow: bool = False,
) -> Line2D:
    return Line2D(
        [],
        [],
        label=text,
        color=color,
        linestyle=ls,
        linewidth=lw,
        marker=marker,
        markersize=5.1,
        markerfacecolor=WHITE if hollow else color,
        markeredgecolor=color,
        markeredgewidth=1.0,
    )


def dot_key(
    text: str,
    color: str,
    marker: str = "o",
) -> Line2D:
    return Line2D(
        [],
        [],
        label=text,
        linestyle="none",
        marker=marker,
        markersize=6.0,
        markerfacecolor=color,
        markeredgecolor=WHITE,
        markeredgewidth=0.65,
    )


def patch_key(text: str, color: str) -> mpatches.Patch:
    return mpatches.Patch(
        facecolor=color,
        edgecolor="none",
        label=text,
    )


def pill(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    fc: str = COOL,
    color: str = INK,
    ec: str = "none",
    size: float = FONT_NOTE,
    bold: bool = True,
    transform=None,
    ha: str = "center",
    pad: float = 0.28,
    zorder: float = 15,
):
    """Small text badge with a restrained, rounded background."""
    if transform is None:
        transform = ax.transData

    return ax.text(
        x,
        y,
        text,
        transform=transform,
        ha=ha,
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color,
        linespacing=1.25,
        clip_on=False,
        zorder=zorder,
        bbox={
            "boxstyle": f"round,pad={pad},rounding_size=0.28",
            "facecolor": fc,
            "edgecolor": ec,
            "linewidth": 0.6,
        },
    )


def zebra(
    ax: Axes,
    rows: np.ndarray | list[float],
    *,
    half_height: float = 0.48,
) -> None:
    for index, yi in enumerate(rows):
        if index % 2 == 0:
            ax.axhspan(
                yi - half_height,
                yi + half_height,
                facecolor=COOL,
                edgecolor="none",
                zorder=0,
            )


def threshold(
    ax: Axes,
    value: float,
    *,
    color: str = CRIMSON,
    ls: str | tuple = DASH,
    lw: float = LINE_LIMIT,
    zorder: float = 2.5,
) -> None:
    ax.axhline(
        value,
        color=color,
        linestyle=ls,
        linewidth=lw,
        zorder=zorder,
    )


def pass_below(
    ax: Axes,
    value: float,
    *,
    alpha: float = 0.88,
) -> None:
    lower, _ = ax.get_ylim()

    ax.axhspan(
        lower,
        value,
        facecolor=PASS_TINT,
        edgecolor="none",
        alpha=alpha,
        zorder=0,
    )


def minus(value: float, digits: int = 3) -> str:
    """Use a typographic minus sign in visible text."""
    return f"{value:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def contrast_text(color, *, threshold_ratio: float = 4.5) -> str:
    """Choose a readable ink or white cell label using relative luminance."""
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)

    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )

    lum = float(np.dot(linear, [0.2126, 0.7152, 0.0722]))

    white_ratio = 1.05 / (lum + 0.05)

    ink_rgb = np.asarray(mcolors.to_rgb(INK), dtype=float)
    ink_lin = np.where(
        ink_rgb <= 0.04045,
        ink_rgb / 12.92,
        ((ink_rgb + 0.055) / 1.055) ** 2.4,
    )
    ink_lum = float(np.dot(ink_lin, [0.2126, 0.7152, 0.0722]))
    ink_ratio = (lum + 0.05) / (ink_lum + 0.05)

    if white_ratio >= threshold_ratio and white_ratio >= ink_ratio:
        return WHITE

    return INK if ink_ratio >= white_ratio else WHITE


def rounded_barh(
    ax: Axes,
    y: float,
    value: float,
    *,
    color: str,
    linewidth: float = 5.2,
    start: float = 0.0,
    zorder: float = 3.0,
) -> None:
    if value > start:
        ax.plot(
            [start, value],
            [y, y],
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )


def nice_upper(value: float, step: float = 1.0) -> float:
    return float(np.ceil(value / step) * step)


# ============================================================================
# HFSS Touchstone ingestion and measurements
# ============================================================================

@dataclass(frozen=True)
class Touchstone:
    path: pathlib.Path
    frequency: np.ndarray
    s: np.ndarray

    def band(self, low: float, high: float) -> np.ndarray:
        # Protect inclusive endpoints against binary floating-point roundoff.
        eps = 1.0e-9
        return (
            (self.frequency >= low - eps)
            & (self.frequency <= high + eps)
        )

    def db(self, i: int, j: int) -> np.ndarray:
        """Return an S-parameter in dB using conventional one-based indices."""
        magnitude = np.abs(self.s[:, i - 1, j - 1])
        return 20.0 * np.log10(
            np.maximum(magnitude, np.finfo(float).tiny)
        )


def load_snp(path: pathlib.Path, nports: int) -> Touchstone:
    """Parse a native HFSS Touchstone 1.x S-parameter export.

    Supports MA, DB and RI encodings, GHz/MHz/kHz/Hz units, continuation
    records and inline comments. Three-port and four-port data use the
    conventional row-major Touchstone ordering.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing HFSS Touchstone export: {path}")

    options = None
    values: list[float] = []

    for raw in path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    ).splitlines():
        line = raw.split("!", 1)[0].strip()

        if not line:
            continue

        if line.startswith("#"):
            options = line[1:].upper().split()
            continue

        if line.startswith("["):
            raise ValueError(
                f"Expected native Touchstone 1.x data in {path}"
            )

        if options is None:
            raise ValueError(f"Missing Touchstone option line in {path}")

        values.extend(
            float(token.replace("D", "E").replace("d", "e"))
            for token in line.split()
        )

    if not options or len(options) < 3:
        raise ValueError(f"Invalid Touchstone header: {path}")

    unit, parameter, encoding = options[:3]

    factors = {
        "HZ": 1.0e-9,
        "KHZ": 1.0e-6,
        "MHZ": 1.0e-3,
        "GHZ": 1.0,
    }

    if unit not in factors or parameter != "S":
        raise ValueError(
            f"Unsupported Touchstone options {options} in {path}"
        )

    if encoding not in {"MA", "DB", "RI"}:
        raise ValueError(f"Unsupported encoding {encoding} in {path}")

    if "R" in options:
        idx = options.index("R")
        if idx + 1 >= len(options):
            raise ValueError(f"Missing reference impedance in {path}")

        reference = float(options[idx + 1])

        if not np.isclose(reference, 50.0):
            raise ValueError(
                f"Expected 50-ohm HFSS export, got {reference}: {path}"
            )

    stride = 1 + 2 * nports * nports

    if not values or len(values) % stride:
        raise ValueError(
            f"Incomplete Touchstone records in {path}: "
            f"{len(values)} numeric fields, stride {stride}"
        )

    arr = np.asarray(values, dtype=float).reshape(-1, stride)

    frequency = arr[:, 0] * factors[unit]

    first = arr[:, 1::2].reshape(-1, nports, nports)
    second = arr[:, 2::2].reshape(-1, nports, nports)

    if encoding == "MA":
        s = first * np.exp(1j * np.deg2rad(second))
    elif encoding == "DB":
        s = 10.0 ** (first / 20.0) * np.exp(
            1j * np.deg2rad(second)
        )
    else:
        s = first + 1j * second

    if nports == 2:
        s = s.transpose(0, 2, 1)

    assert np.all(np.isfinite(frequency)), path
    assert np.all(np.isfinite(s)), path
    assert np.all(np.diff(frequency) > 0.0), path

    return Touchstone(path=path, frequency=frequency, s=s)


def h06_metrics(ts: Touchstone) -> dict:
    """Derive every H06 showcase quantity from the same HFSS export."""
    pb = ts.band(3.40, 3.60)
    sb = ts.band(4.80, 5.20)

    assert np.any(pb), f"No passband samples in {ts.path}"

    s21 = ts.s[:, 1, 0]
    s31 = ts.s[:, 2, 0]

    s11_db = ts.db(1, 1)
    s21_db = ts.db(2, 1)
    s31_db = ts.db(3, 1)
    s41_db = ts.db(4, 1)

    imbalance = np.abs(s21_db - s31_db)

    power = np.abs(s21) ** 2 + np.abs(s31) ** 2

    excess_loss = -10.0 * np.log10(
        np.maximum(power, np.finfo(float).tiny)
    )

    # Equivalent to arg(S31/S21), avoiding division at deep transmission nulls.
    phase = np.rad2deg(np.angle(s31 * np.conj(s21)))

    # Circular angular distance from the quadrature target.
    phase_error = np.abs((phase - 90.0 + 180.0) % 360.0 - 180.0)

    return {
        "pb": pb,
        "sb": sb,
        "s11": s11_db,
        "s21": s21_db,
        "s31": s31_db,
        "s41": s41_db,
        "imbalance": imbalance,
        "excess_loss": excess_loss,
        "phase": phase,
        "phase_error": phase_error,

        "s11_max": float(np.max(s11_db[pb])),
        "s41_max": float(np.max(s41_db[pb])),
        "imbalance_max": float(np.max(imbalance[pb])),
        "excess_loss_max": float(np.max(excess_loss[pb])),
        "phase_error_max": float(np.max(phase_error[pb])),
        "phase_min": float(np.min(phase[pb])),
        "phase_max": float(np.max(phase[pb])),

        "s21_stop_max": (
            float(np.max(s21_db[sb])) if np.any(sb) else None
        ),
        "s31_stop_max": (
            float(np.max(s31_db[sb])) if np.any(sb) else None
        ),
    }


def h05_metrics(ts: Touchstone) -> dict:
    """Worst-port reflection and output isolation from HFSS only."""
    lo = ts.band(2.40, 2.50)
    hi = ts.band(5.15, 5.35)

    assert np.any(lo) and np.any(hi), ts.path

    worst_rl = np.max(
        np.column_stack([
            ts.db(1, 1),
            ts.db(2, 2),
            ts.db(3, 3),
        ]),
        axis=1,
    )

    s32 = ts.db(3, 2)

    return {
        "lo": lo,
        "hi": hi,
        "worst_rl": worst_rl,
        "s32": s32,
        "lo_rl_max": float(np.max(worst_rl[lo])),
        "hi_rl_max": float(np.max(worst_rl[hi])),
        "hi_s32_max": float(np.max(s32[hi])),
    }


def iteration_groups(facts: dict, case: str) -> tuple[list, list]:
    rounds = facts["base_v2"][f"{case}_closed_loop_hfss"]["rounds"]

    return tuple(
        sorted(
            [r for r in rounds if r["group"] == arm],
            key=lambda r: r["round"],
        )
        for arm in ("A", "B")
    )


def ablation_counts(facts: dict) -> tuple[list, list, list]:
    records = facts["ablation_v2_all_12"]

    tools = []
    executable = []
    calls = []

    for group in ("A", "B", "C"):
        sub = [r for r in records if r["group"] == group]

        assert len(sub) == 4, (group, len(sub))

        tools.append(sum(r["call_count"] > 0 for r in sub))
        executable.append(sum(r["parse_err"] is None for r in sub))
        calls.append(sum(int(r["call_count"]) for r in sub))

    return tools, executable, calls


def disposition_counts(facts: dict) -> tuple[int, int, int, int]:
    dispositions = [
        r["disposition"] for r in facts["hard1212_all_24"]
    ]

    fail = sum(d.startswith("HFSS failed") for d in dispositions)

    post = sum(
        d.startswith("Autonomous HOLD (")
        and "before solve" not in d
        for d in dispositions
    )

    pre = sum("before solve" in d for d in dispositions)

    blocked = sum(
        "Solver capability" in d for d in dispositions
    )

    return fail, post, pre, blocked


# ============================================================================
# Figure 1 — Architecture
# ============================================================================

def rounded_elbow_path(
    points: list[tuple[float, float]],
    radius: float = 0.7,
) -> MplPath:
    """Construct a continuous orthogonal polyline with quadratic corners."""
    pts = [np.asarray(p, dtype=float) for p in points]

    vertices = [tuple(pts[0])]
    codes = [MplPath.MOVETO]

    for i in range(1, len(pts) - 1):
        previous = pts[i - 1]
        corner = pts[i]
        following = pts[i + 1]

        incoming = corner - previous
        outgoing = following - corner

        n_in = float(np.linalg.norm(incoming))
        n_out = float(np.linalg.norm(outgoing))

        if n_in < 1.0e-9 or n_out < 1.0e-9:
            continue

        r = min(radius, 0.45 * n_in, 0.45 * n_out)

        p_before = corner - r * incoming / n_in
        p_after = corner + r * outgoing / n_out

        vertices.extend([
            tuple(p_before),
            tuple(corner),
            tuple(p_after),
        ])

        codes.extend([
            MplPath.LINETO,
            MplPath.CURVE3,
            MplPath.CURVE3,
        ])

    vertices.append(tuple(pts[-1]))
    codes.append(MplPath.LINETO)

    return MplPath(vertices, codes)


def bus(
    ax: Axes,
    points: list[tuple[float, float]],
    *,
    color: str = OXFORD,
    dashed: bool = False,
    linewidth: float = 1.15,
    radius: float = 0.8,
) -> None:
    """Route a connector entirely through reserved whitespace."""
    path = rounded_elbow_path(points, radius=radius)

    arrow = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=9.0,
        linewidth=linewidth,
        linestyle=DASH if dashed else "-",
        facecolor=color,
        edgecolor=color,
        capstyle="round",
        joinstyle="round",
        zorder=4,
        clip_on=False,
    )
    ax.add_patch(arrow)


def architecture_card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    number: str,
    title: str,
    lines: list[str],
    accent: str = OXFORD,
    face: str = WHITE,
    rule: str | None = None,
) -> None:
    """A light card with a small accent and restrained typographic hierarchy."""
    shadow = FancyBboxPatch(
        (x + 0.17, y - 0.24),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.72",
        facecolor=INK,
        edgecolor="none",
        alpha=0.055,
        zorder=1.4,
    )
    ax.add_patch(shadow)

    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.72",
        facecolor=face,
        edgecolor=SOFT_BORDER,
        linewidth=0.75,
        zorder=2,
    )
    ax.add_patch(card)

    ax.plot(
        [x + 0.38, x + 0.38],
        [y + 0.95, y + h - 0.95],
        color=accent,
        linewidth=2.15,
        solid_capstyle="round",
        zorder=3,
    )

    ax.text(
        x + 1.42,
        y + h - 1.40,
        number,
        fontsize=7.7,
        color=accent,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    if rule:
        pill(
            ax,
            x + w - 1.18,
            y + h - 1.40,
            rule,
            fc=TEAL_TINT if accent == TEAL else BLUE_TINT,
            color=accent,
            size=7.0,
            ha="right",
            pad=0.22,
        )

    ax.text(
        x + 1.42,
        y + h - 3.35,
        title,
        fontsize=9.1,
        color=INK,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=5,
    )

    body_top = y + h - 5.55
    body_bottom = y + 1.55

    yy = np.linspace(body_top, body_bottom, len(lines))

    for yy_i, text in zip(yy, lines):
        ax.text(
            x + 1.42,
            yy_i,
            text,
            fontsize=7.65,
            color=SLATE,
            ha="left",
            va="center",
            zorder=5,
        )


def _arch_box(ax, x, y, w, h, fc=WHITE, ec=BORDER, lw=0.75, r=3.0,
              *, z=2, ls="solid"):
    if r > 0:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw,
            linestyle=ls, joinstyle="round", zorder=z,
        )
    else:
        patch = Rectangle(
            (x, y), w, h, facecolor=fc, edgecolor=ec,
            linewidth=lw, linestyle=ls, zorder=z,
        )
    ax.add_patch(patch)
    return patch


def _arch_text(ax, x, y, text, size=7.4, color=INK, *,
               bold=False, ha="center", va="center", z=12, **kwargs):
    return ax.text(
        x, y, text,
        fontsize=size, fontfamily="Arial",
        fontweight="bold" if bold else "normal",
        color=color, ha=ha, va=va,
        zorder=z, clip_on=False, **kwargs,
    )


def _arch_line(ax, points, color=SLATE, lw=0.85, *,
               ls="solid", z=6, alpha=1.0):
    xy = np.asarray(points, dtype=float)
    return ax.plot(
        xy[:, 0], xy[:, 1], color=color, linewidth=lw,
        linestyle=ls, solid_capstyle="round",
        solid_joinstyle="round", dash_capstyle="round",
        alpha=alpha, zorder=z,
    )[0]


def _arch_poly(ax, vertices, fc, ec="none", lw=0.65, *, z=5, alpha=1.0):
    from matplotlib.patches import Polygon

    patch = Polygon(
        np.asarray(vertices, dtype=float), closed=True,
        facecolor=fc, edgecolor=ec, linewidth=lw,
        joinstyle="round", alpha=alpha, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _arch_dot(ax, x, y, radius=1.5, fc=TEAL, ec="none", lw=0.6, *, z=9):
    from matplotlib.patches import Circle

    patch = Circle(
        (x, y), radius=radius, facecolor=fc,
        edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _arch_check(ax, x, y, scale=1.0, color=TEAL, *, z=14):
    _arch_line(
        ax,
        [(x - 3.1 * scale, y + 0.1 * scale),
         (x - 0.8 * scale, y - 2.2 * scale),
         (x + 3.7 * scale, y + 2.9 * scale)],
        color, 1.35 * scale, z=z,
    )


def _arch_arrow(ax, a, b, color=OXFORD, lw=0.95, *,
                dashed=False, scale=7.0, z=9):
    patch = FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=scale,
        shrinkA=0, shrinkB=0, linewidth=lw,
        linestyle=DASH_FINE if dashed else "solid",
        edgecolor=color, facecolor=color,
        capstyle="round", joinstyle="round", zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _arch_rule(ax, x, y, text, color=OXFORD, *, w=22.0):
    _arch_box(ax, x - w / 2, y - 6.0, w, 12.0,
              color, "none", 0, 3.0, z=10)
    _arch_text(ax, x, y, text, 7.1, WHITE, bold=True, z=13)


def _arch_card(ax, x, y, w, h, number, title, accent,
               *, rule=None, title_size=9.5):
    top = y + h
    tint = BLUE_TINT if accent == OXFORD else TEAL_TINT
    edge = "#B9CDE1" if accent == OXFORD else "#A9CEC8"

    _arch_box(ax, x, y, w, h, WHITE, edge, 0.85, 4.2, z=2)
    _arch_box(ax, x + 0.75, top - 21.0, w - 1.5, 20.25,
              tint, "none", 0, 3.5, z=3)
    _arch_box(ax, x + 0.75, top - 21.0, w - 1.5, 5.0,
              tint, "none", 0, 0, z=3)
    _arch_line(ax, [(x + 1.0, top - 21.0),
                    (x + w - 1.0, top - 21.0)], edge, 0.65, z=4)

    _arch_box(ax, x + 6.0, top - 17.5, 19.0, 14.0,
              accent, "none", 0, 3.0, z=5)
    _arch_text(ax, x + 15.5, top - 10.5, number,
               8.2, WHITE, bold=True)
    _arch_text(ax, x + 31.0, top - 10.5, title,
               title_size, accent, bold=True, ha="left")

    if rule is not None:
        _arch_rule(ax, x + w - 17.5, top - 10.5, rule, accent)


def _arch_stackup(ax, x, y, w):
    """Exploded three-layer microstrip stackup in physical point coordinates."""
    left = x + 4.0
    right = x + w - 12.0
    dx, dy = 7.0, 5.0
    width = right - left

    _arch_text(ax, x + w / 2, y + 91.0, "PCB stackup",
               7.6, OXFORD, bold=True)

    # Ground conductor with visible front and side faces.
    _arch_poly(
        ax,
        [(left, y + 22), (right, y + 22),
         (right + dx, y + 22 + dy), (left + dx, y + 22 + dy)],
        "#E3A364", COPPER_EDGE, 0.65,
    )
    _arch_box(ax, left, y + 18.5, width, 3.5,
              COPPER, COPPER_EDGE, 0.55, 0, z=6)
    _arch_poly(
        ax,
        [(right, y + 18.5), (right + dx, y + 18.5 + dy),
         (right + dx, y + 22 + dy), (right, y + 22)],
        "#A45C24", COPPER_EDGE, 0.55, z=6,
    )

    # RO4350B laminate.
    _arch_box(ax, left, y + 29, width, 27,
              SUBSTRATE, "#B9AA8F", 0.65, 0, z=5)
    _arch_poly(
        ax,
        [(left, y + 56), (right, y + 56),
         (right + dx, y + 56 + dy), (left + dx, y + 56 + dy)],
        "#FBF9F3", "#B9AA8F", 0.65, z=5,
    )
    _arch_poly(
        ax,
        [(right, y + 29), (right + dx, y + 29 + dy),
         (right + dx, y + 56 + dy), (right, y + 56)],
        "#DDD4C1", "#B9AA8F", 0.65, z=5,
    )

    # Fine laminate texture, kept clear of the material labels.
    for i in range(7):
        xx = left + 4.0 + i * (width - 8.0) / 6.0
        _arch_line(ax, [(xx, y + 31), (xx + 1.4, y + 33)],
                   "#D4C9B3", 0.45, z=6)
        _arch_line(ax, [(xx, y + 52), (xx + 1.4, y + 54)],
                   "#D4C9B3", 0.45, z=6)

    _arch_text(ax, (left + right) / 2, y + 47.5,
               "RO4350B", 7.5, INK, bold=True)
    _arch_text(ax, (left + right) / 2, y + 38.0,
               r"0.762 mm $\cdot$ $\varepsilon_r=3.66$",
               6.5, INK)

    # Raised top copper trace.
    a = left + width * 0.18
    b = right - width * 0.18
    _arch_poly(
        ax,
        [(a, y + 66), (b, y + 66),
         (b + dx, y + 66 + dy), (a + dx, y + 66 + dy)],
        "#E8AA6C", COPPER_EDGE, 0.65, z=7,
    )
    _arch_box(ax, a, y + 62.5, b - a, 3.5,
              COPPER, COPPER_EDGE, 0.55, 0, z=7)
    _arch_poly(
        ax,
        [(b, y + 62.5), (b + dx, y + 62.5 + dy),
         (b + dx, y + 66 + dy), (b, y + 66)],
        "#A45C24", COPPER_EDGE, 0.55, z=7,
    )

    for xx in (left + 1.0, right - 1.0):
        _arch_line(ax, [(xx, y + 23), (xx, y + 28)],
                   GRID, 0.55, ls=DASH_FINE, z=4)
    for xx in (a, b):
        _arch_line(ax, [(xx, y + 57), (xx, y + 62)],
                   GRID, 0.55, ls=DASH_FINE, z=4)

    _arch_text(ax, x + w / 2, y + 78.0,
               r"Cu 35 $\mu$m", 7.1, COPPER_EDGE, bold=True)
    _arch_text(ax, x + w / 2, y + 9.5,
               "GND Cu", 7.0, COPPER_EDGE, bold=True)


def _arch_gate_ladder(ax, x, y, w):
    _arch_text(ax, x + w / 2, y + 91.0,
               "S-param gates", 7.4, OXFORD, bold=True)

    centers = (y + 19.0, y + 46.0, y + 73.0)
    labels = ("line50", "unit", "device")
    cx = x + 9.0

    for i in range(2):
        _arch_arrow(ax, (cx, centers[i] + 6.5),
                    (cx, centers[i + 1] - 6.5),
                    OXFORD, 0.9, scale=6.5)

    for i, (cy, label) in enumerate(zip(centers, labels)):
        passed = i < 2
        fc = PASS_TINT if passed else BLUE_TINT
        accent = TEAL if passed else OXFORD
        edge = "#ADD9C8" if passed else "#B3CBE3"

        _arch_box(ax, x + 17.0, cy - 8.0, w - 18.0, 16.0,
                  fc, edge, 0.6, 2.8, z=5)
        _arch_dot(ax, cx, cy, 5.5, accent, WHITE, 0.7)

        if passed:
            _arch_check(ax, cx, cy, 0.8, WHITE)
        else:
            _arch_dot(ax, cx, cy, 1.8, WHITE)

        _arch_text(ax, x + 17.0 + (w - 18.0) / 2,
                   cy, label, 7.4, accent, bold=True)

    _arch_line(ax, [(x + 1.0, y + 4.0),
                    (x + w - 1.0, y + 4.0)],
               SOFT_BORDER, 0.65)


def _arch_agent(ax, x, y, w):
    """Two model lanes and a compact closed proposal/evaluation cycle."""
    mid = x + w / 2

    _arch_box(ax, x, y + 57.0, w, 40.0,
              COOL, "#C9D8E8", 0.7, 3.0, z=4)
    _arch_line(ax, [(mid, y + 61), (mid, y + 93)],
               "#C6D6E6", 0.75, z=6)

    models = (
        (x + w * 0.25, "Claude", "Opus 5.5", OXFORD),
        (x + w * 0.75, "GPT", "6.2-Sol", DARK_TEAL),
    )

    for j, (cx, family, model, color) in enumerate(models):
        # Small vector glyphs distinguish the two model lanes.
        gx = cx - 27.0
        gy = y + 77.0
        if j == 0:
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                d = np.array([np.cos(angle), np.sin(angle)])
                _arch_line(
                    ax,
                    [np.array([gx, gy]) + 2.4 * d,
                     np.array([gx, gy]) + 7.4 * d],
                    color, 1.05, z=8,
                )
            _arch_dot(ax, gx, gy, 1.55, color)
        else:
            for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                p = np.array([gx, gy]) + 4.6 * np.array(
                    [np.cos(angle), np.sin(angle)]
                )
                _arch_dot(ax, p[0], p[1], 3.1, "none", color, 0.9)
            _arch_dot(ax, gx, gy, 1.4, color)

        _arch_text(ax, cx + 8.0, y + 83.0,
                   family, 8.2, color, bold=True)
        _arch_text(ax, cx + 8.0, y + 71.0,
                   model, 7.6, INK, bold=True)

    # The proposal is the only outbound design artifact.
    gap = 10.0
    bw = (w - 2 * gap) / 3.0
    positions = [x + i * (bw + gap) for i in range(3)]
    states = (
        ("Propose", "JSON", BLUE_TINT, OXFORD),
        ("HFSS", "Eval", TEAL_TINT, TEAL),
        ("Revise", "/ HOLD", AMBER_TINT, TERRACOTTA),
    )

    for i, (first, second, fc, color) in enumerate(states):
        xx = positions[i]
        _arch_box(ax, xx, y + 18.0, bw, 26.0,
                  fc, "none", 0, 3.0, z=5)
        _arch_line(ax, [(xx + 3.0, y + 43.0),
                        (xx + bw - 3.0, y + 43.0)],
                   color, 1.25, z=7)
        _arch_text(ax, xx + bw / 2, y + 34.5,
                   first, 7.1, color, bold=True)
        _arch_text(ax, xx + bw / 2, y + 24.5,
                   second, 7.0, color, bold=True)

        if i < 2:
            _arch_arrow(
                ax, (xx + bw + 1.0, y + 31.0),
                (positions[i + 1] - 1.0, y + 31.0),
                OXFORD, 0.85, scale=6.0,
            )

    _arch_arrow(ax, (mid, y + 56.0), (mid, y + 45.0),
                OXFORD, 0.85, scale=6.0)

    first_c = positions[0] + bw / 2
    last_c = positions[2] + bw / 2
    _arch_line(ax, [(last_c, y + 17.0), (last_c, y + 7.0),
                    (first_c, y + 7.0), (first_c, y + 12.0)],
               OXFORD, 0.85, z=7)
    _arch_arrow(ax, (first_c, y + 11.0), (first_c, y + 17.0),
                OXFORD, 0.85, scale=6.0)
    _arch_box(ax, mid - 19.5, y + 2.0, 39.0, 10.0,
              WHITE, "none", 0, 1.0, z=9)
    _arch_text(ax, mid, y + 7.0, "iterate",
               6.8, OXFORD, bold=True)


def _arch_microstrip(ax, x, y, w):
    cx = x + w / 2
    left, right = x + 12.0, x + w - 12.0
    gnd = y + 15.5
    surface = y + 37.5
    a, b = cx - 13.5, cx + 13.5

    _arch_box(ax, left, gnd, right - left, surface - gnd,
              SUBSTRATE, "#CDBFA5", 0.6, 0, z=5)
    _arch_box(ax, left, gnd - 3.0, right - left, 3.0,
              COPPER, COPPER_EDGE, 0.55, 0, z=7)
    _arch_box(ax, a, surface, b - a, 3.8,
              COPPER, COPPER_EDGE, 0.6, 0, z=8)

    # Fringing field lines terminate on the ground plane.
    for side in (-1, 1):
        for i, offset in enumerate((4.0, 11.0, 19.0, 27.0)):
            start = cx + side * (10.5 + 0.9 * i)
            end = cx + side * (13.5 + offset)
            vertices = [
                (start, surface + 1.5),
                (start + side * (5.0 + offset * 0.6),
                 surface + 8.0 + i * 1.8),
                (end, surface - 2.0),
                (end, gnd + 0.4),
            ]
            path = MplPath(
                vertices,
                [MplPath.MOVETO, MplPath.CURVE4,
                 MplPath.CURVE4, MplPath.CURVE4],
            )
            ax.add_patch(PathPatch(
                path, fill=False, edgecolor=LIGHT_BLUE,
                linewidth=0.7, alpha=0.95, zorder=6,
            ))

    for xx in (cx - 7.5, cx, cx + 7.5):
        _arch_arrow(ax, (xx, surface - 0.5), (xx, gnd + 0.8),
                    LIGHT_BLUE, 0.65, scale=4.2, z=6)

    _arch_line(ax, [(a, surface + 5.0), (a, surface + 11.0)],
               SLATE, 0.55)
    _arch_line(ax, [(b, surface + 5.0), (b, surface + 11.0)],
               SLATE, 0.55)
    _arch_line(ax, [(a, surface + 9.0), (b, surface + 9.0)],
               SLATE, 0.6)
    _arch_text(ax, cx, surface + 13.0, r"$W$",
               7.0, INK, bold=True)

    hx = right + 4.0
    _arch_line(ax, [(hx, gnd), (hx, surface)], SLATE, 0.6)
    for yy in (gnd, surface):
        _arch_line(ax, [(hx - 2.0, yy), (hx + 2.0, yy)],
                   SLATE, 0.6)
    _arch_text(ax, hx + 3.4, (surface + gnd) / 2, r"$h$",
               6.8, INK, ha="left")

    _arch_text(ax, cx, y + 5.8,
               r"$W,\ Z_0,\ \varepsilon_{\mathrm{eff}}$",
               7.6, COPPER_EDGE, bold=True)


def _arch_snapgrid(ax, x, y, w):
    left = x + 12.0
    bottom = y + 13.0
    step = 6.0
    nx = int((w - 24.0) // step)
    ny = 6
    right = left + nx * step
    top = bottom + ny * step

    _arch_box(ax, left, bottom, right - left, top - bottom,
              "#FBFCFE", "#D1DBE5", 0.6, 0, z=4)

    for i in range(nx + 1):
        xx = left + i * step
        _arch_line(ax, [(xx, bottom), (xx, top)],
                   "#C4D0DC", 0.45, ls=(0, (1.0, 2.0)), z=5)
    for j in range(ny + 1):
        yy = bottom + j * step
        _arch_line(ax, [(left, yy), (right, yy)],
                   "#C4D0DC", 0.45, ls=(0, (1.0, 2.0)), z=5)

    gx, gy = np.meshgrid(
        left + np.arange(nx + 1) * step,
        bottom + np.arange(ny + 1) * step,
    )
    ax.scatter(gx.ravel(), gy.ravel(), s=0.8, color=GRID,
               linewidths=0, alpha=0.85, zorder=6)

    corner = left + 8 * step
    _arch_poly(
        ax,
        [(left, bottom + step), (corner + step, bottom + step),
         (corner + step, top), (corner - step, top),
         (corner - step, bottom + 3 * step),
         (left, bottom + 3 * step)],
        COPPER, COPPER_EDGE, 0.75, z=7,
    )
    _arch_line(
        ax,
        [(left, bottom + 2 * step), (corner, bottom + 2 * step),
         (corner, top)],
        "#F5C897", 0.65, ls=DASH_FINE, z=8,
    )

    # The port face is flush with the left board edge.
    _arch_box(ax, left - 2.0, bottom + step, 4.0, 2 * step,
              FAIL_TINT, CRIMSON, 0.85, 0, z=9)
    _arch_dot(ax, corner, bottom + 2 * step,
              2.0, WHITE, COPPER_EDGE, 0.7, z=9)

    _arch_dot(ax, right - 11.0, top - 11.0,
              7.0, TEAL, WHITE, 0.9, z=10)
    _arch_check(ax, right - 11.0, top - 11.0, 1.15, WHITE)

    _arch_text(ax, x + w / 2, y + 5.8,
               "0.1 mm grid", 7.1, COPPER_EDGE, bold=True)


def _arch_prescreen(ax, x, y, w):
    left, right = x + 11.5, x + w - 11.5
    cy = y + 41.0
    cx = x + w / 2
    node = cx + 15.0

    _arch_line(ax, [(left, cy), (cx - 30, cy)], INK, 1.05)
    _arch_box(ax, cx - 30, cy - 6.0, 34.0, 12.0,
              BLUE_TINT, OXFORD, 0.85, 1.3, z=6)
    _arch_text(ax, cx - 13, cy, r"TL  $Z_0,\theta$",
               6.8, OXFORD, bold=True)
    _arch_line(ax, [(cx + 4, cy), (right, cy)], INK, 1.05)

    for xx in (left, right):
        _arch_dot(ax, xx, cy, 2.3, WHITE, INK, 0.95)
    _arch_dot(ax, node, cy, 1.85, INK)

    _arch_line(ax, [(node, cy), (node, cy - 5.0)], INK, 0.95)
    _arch_line(
        ax,
        [(node, cy - 5.0), (node - 3, cy - 7.0),
         (node + 3, cy - 10.0), (node - 3, cy - 13.0),
         (node + 3, cy - 16.0), (node, cy - 18.0),
         (node, cy - 21.0)],
        INK, 0.95,
    )
    for j, half in enumerate((5.0, 3.3, 1.6)):
        yy = cy - 21.0 - j * 2
        _arch_line(ax, [(node - half, yy), (node + half, yy)],
                   INK, 0.85)

    _arch_text(ax, node + 8.0, cy - 11.0,
               r"$R$", 7.0, INK, ha="left")
    _arch_text(ax, cx - 15.0, y + 23.0,
               "circuit model", 6.5, SLATE)

    _arch_box(ax, cx - 39.0, y + 0.7, 78.0, 10.5,
              "#FCE4D6", "none", 0, 2.4, z=7)
    _arch_text(ax, cx, y + 5.95,
               "1D · Unverified", 7.0, TERRACOTTA, bold=True)


def _arch_advisory(ax, x, y, w, h):
    top = y + h
    _arch_box(ax, x, y, w, h, "#FFFAF5", TERRACOTTA,
              1.0, 4.5, z=2, ls=DASH)

    _arch_text(ax, x + 9.0, top - 10.5,
               "Optional design assistance", 9.1,
               TERRACOTTA, bold=True, ha="left")
    _arch_text(ax, x + w - 37.0, top - 10.5,
               "rf_design_assist v0.7.4+", 7.5,
               COPPER_EDGE, bold=True, ha="right")
    _arch_rule(ax, x + w - 17.0, top - 10.5,
               "G2", TERRACOTTA)

    pad, gap = 7.0, 5.0
    sw = (w - 2 * pad - 2 * gap) / 3
    sy = y + 23.5
    sh = h - 44.5

    sections = (
        ("microstrip", _arch_microstrip),
        ("preflight", _arch_snapgrid),
        ("prescreen", _arch_prescreen),
    )

    for i, (title, draw) in enumerate(sections):
        sx = x + pad + i * (sw + gap)
        _arch_box(ax, sx, sy, sw, sh,
                  WHITE, "#E8CDBB", 0.65, 3.0, z=3)
        _arch_box(ax, sx + 0.7, sy + sh - 15.0,
                  sw - 1.4, 14.3, AMBER_TINT,
                  "none", 0, 2.3, z=4)
        _arch_text(ax, sx + sw / 2, sy + sh - 7.5,
                   title, 8.0, COPPER_EDGE, bold=True)
        _arch_line(ax, [(sx + 5, sy + sh - 15.0),
                        (sx + sw - 5, sy + sh - 15.0)],
                   "#F0D7C5", 0.55, z=5)
        draw(ax, sx, sy + 3.0, sw)

    _arch_box(ax, x + 6.0, y + 4.0, w - 12.0, 15.0,
              "#FCE8DA", "none", 0, 2.5, z=5)
    _arch_poly(
        ax,
        [(x + 11.0, y + 7.0), (x + 16.0, y + 16.0),
         (x + 21.0, y + 7.0)],
        TERRACOTTA, "none", z=7,
    )
    _arch_text(ax, x + 16.0, y + 10.5,
               "!", 6.5, WHITE, bold=True)
    _arch_text(
        ax, x + w / 2 + 7.0, y + 11.5,
        "Advisory only: circuit predictions are unverified by HFSS "
        "and barred from HFSS result tables.",
        6.85, TERRACOTTA, bold=True,
    )


def _arch_port_centres(geometry, bounds):
    """Recover physical edge contacts without inventing interior port faces."""
    from shapely.geometry import LineString

    xmin, ymin, xmax, ymax = bounds
    edges = (
        ("left", (xmin, ymin), (xmin, ymax)),
        ("right", (xmax, ymin), (xmax, ymax)),
        ("bottom", (xmin, ymin), (xmax, ymin)),
        ("top", (xmin, ymax), (xmax, ymax)),
    )
    contacts = []

    def line_parts(g):
        if g.is_empty:
            return
        if g.geom_type in ("LineString", "LinearRing"):
            if g.length > 1.0e-6:
                yield g
        elif hasattr(g, "geoms"):
            for child in g.geoms:
                yield from line_parts(child)

    for side, p0, p1 in edges:
        intersection = geometry.intersection(LineString([p0, p1]))
        for part in line_parts(intersection):
            point = part.interpolate(0.5, normalized=True)
            contacts.append((side, point.x, point.y, part.length))

    # Clockwise perimeter order, starting at the upper left.
    def perimeter_key(item):
        side, xx, yy, _ = item
        if side == "top":
            return xx - xmin
        if side == "right":
            return (xmax - xmin) + ymax - yy
        if side == "bottom":
            return (xmax - xmin) + (ymax - ymin) + xmax - xx
        return 2 * (xmax - xmin) + (ymax - ymin) + yy - ymin

    if len(contacts) > 4:
        contacts = sorted(contacts, key=lambda c: c[3], reverse=True)[:4]

    contacts.sort(key=perimeter_key)

    if len(contacts) == 4:
        upper_left = min(
            range(4),
            key=lambda i: (
                (contacts[i][1] - xmin) ** 2
                + (contacts[i][2] - ymax) ** 2
            ),
        )
        contacts = contacts[upper_left:] + contacts[:upper_left]

    return contacts


def _arch_board(ax, layout, x, y, w=96.0):
    from matplotlib.transforms import Affine2D

    geometry = copper_geometry(layout)
    if geometry.is_empty:
        raise ValueError("H06 round-4 copper geometry is empty.")

    board_w, board_h = 60.0, 50.0
    h = w * board_h / board_w
    gx0, gy0, gx1, gy1 = geometry.bounds
    tol = 1.0e-5

    # Support both lower-left and board-centred CAD coordinates.
    def board_origin(lo, hi, extent):
        if lo >= -tol and hi <= extent + tol:
            return 0.0
        if lo >= -extent / 2 - tol and hi <= extent / 2 + tol:
            return -extent / 2
        if hi - lo <= extent + tol:
            return (lo + hi - extent) / 2
        raise ValueError("Copper geometry exceeds the 60 × 50 mm board.")

    bx = board_origin(gx0, gx1, board_w)
    by = board_origin(gy0, gy1, board_h)
    bounds = (bx, by, bx + board_w, by + board_h)
    scale = w / board_w

    _arch_box(ax, x - 1.6, y - 1.6, w + 3.2, h + 3.2,
              WHITE, "#B9CFCB", 0.65, 1.5, z=4)
    board = _arch_box(ax, x, y, w, h,
                      SUBSTRATE, "#AFA58F", 0.75, 0, z=5)

    transform = (
        Affine2D().translate(-bx, -by).scale(scale).translate(x, y)
        + ax.transData
    )

    def polygons(g):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            yield g
        elif hasattr(g, "geoms"):
            for child in g.geoms:
                yield from polygons(child)

    for polygon in polygons(geometry):
        patch = PathPatch(
            shapely_polygon_path(polygon),
            transform=transform, facecolor=COPPER,
            edgecolor=COPPER_EDGE, linewidth=0.42,
            joinstyle="round", zorder=7,
        )
        patch.set_clip_path(board)
        ax.add_patch(patch)

    contacts = _arch_port_centres(geometry, bounds)

    # Prefer explicit port identities when they are available in the layout.
    port_items = layout.get("ports", [])
    if isinstance(port_items, dict):
        port_items = [
            dict(value, name=key)
            for key, value in port_items.items()
            if isinstance(value, dict)
        ]

    explicit = []
    if isinstance(port_items, (list, tuple)):
        for index, port in enumerate(port_items):
            if not isinstance(port, dict):
                continue
            name = str(port.get("name", port.get("id", index + 1)))
            if name.isdigit():
                name = "P" + name
            if name.upper() not in ("P1", "P2", "P3", "P4"):
                continue
            xy = port.get("center", port.get("xy"))
            if isinstance(xy, dict):
                xy = (xy.get("x"), xy.get("y"))
            if xy is None:
                xy = (port.get("x_mm", port.get("x")),
                      port.get("y_mm", port.get("y")))
            try:
                xx, yy = float(xy[0]), float(xy[1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            explicit.append((name.upper(), xx, yy))

    names = [None] * len(contacts)
    if len(explicit) == 4 and len(contacts) == 4:
        remaining = set(range(4))
        for name, px, py in explicit:
            k = min(
                remaining,
                key=lambda j: (
                    (contacts[j][1] - px) ** 2
                    + (contacts[j][2] - py) ** 2
                ),
            )
            names[k] = name
            remaining.remove(k)

    # When metadata does not give terminal order, mark the physical contacts
    # collectively as P1–P4 rather than assigning an unverified permutation.
    for k, (side, px, py, _) in enumerate(contacts):
        xx = x + (px - bx) * scale
        yy = y + (py - by) * scale
        dx, dy = {
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
            "top": (0.0, 1.0),
            "bottom": (0.0, -1.0),
        }[side]

        _arch_line(
            ax,
            [(xx - 1.8 * dx, yy - 1.8 * dy),
             (xx + 3.2 * dx, yy + 3.2 * dy)],
            CRIMSON, 1.5, z=10,
        )
        _arch_dot(ax, xx, yy, 1.2, WHITE, CRIMSON, 0.75, z=11)

        if names[k] is not None:
            # Inward label offsets reserve the exterior dimension lines.
            tx = np.clip(xx - 7.5 * dx, x + 7.0, x + w - 7.0)
            ty = np.clip(yy - 6.0 * dy, y + 5.0, y + h - 5.0)
            _arch_box(ax, tx - 5.4, ty - 3.8, 10.8, 7.6,
                      WHITE, "none", 0, 1.2, z=11)
            _arch_text(ax, tx, ty, names[k], 5.9,
                       CRIMSON, bold=True, z=13)

    return h


def _arch_builder(ax, layout):
    _arch_text(ax, 537.0, 258.5,
               "unified_planar_builder.py", 7.8,
               DARK_TEAL, bold=True)

    _arch_board(ax, layout, 440.0, 166.5, 96.0)

    _arch_text(ax, 488.0, 159.8,
               "H06 r4 · 60 × 50 mm", 6.6, COPPER_EDGE, bold=True)

    _arch_line(ax, [(545.0, 163.0), (545.0, 248.0)],
               "#D2E6E2", 0.7)

    _arch_text(ax, 592.0, 243.0,
               "Hard constraints", 7.6, DARK_TEAL, bold=True)

    constraints = (
        (226.0, "0.1 mm grid"),
        (210.0, r"gap $\geq$ 0.2 mm"),
        (194.0, "face contact"),
        (178.0, "edge-flush ports"),
    )

    for yy, label in constraints:
        _arch_dot(ax, 555.0, yy, 4.0, TEAL_TINT, TEAL, 0.65)
        _arch_check(ax, 555.0, yy, 0.67, TEAL)
        _arch_text(ax, 563.0, yy, label, 7.15, INK, ha="left")

    _arch_line(ax, [(552.0, 165.0), (559.0, 165.0)],
               CRIMSON, 1.4)
    _arch_text(ax, 563.0, 165.0,
               "P1–P4", 6.7, CRIMSON, bold=True, ha="left")


def _arch_airbox(ax, x, y, w, h):
    """Isometric finite-element airbox with a deterministic tetrahedral mesh."""
    origin = np.array([x + 0.06 * w, y + 0.23 * h])
    u = np.array([0.57 * w, -0.21 * h])
    v = np.array([0.35 * w, 0.23 * h])
    z = np.array([0.0, 0.52 * h])

    def p(a, b, c):
        return origin + a * u + b * v + c * z

    # Transparent rear enclosure.
    _arch_poly(ax, [p(0, 1, 0), p(1, 1, 0),
                    p(1, 1, 1), p(0, 1, 1)],
               "#EDF6FA", LIGHT_BLUE, 0.55, z=4, alpha=0.8)
    _arch_poly(ax, [p(0, 0, 0), p(0, 1, 0),
                    p(0, 1, 1), p(0, 0, 1)],
               "#F1F7FA", LIGHT_BLUE, 0.55, z=4, alpha=0.8)

    for a, b in ((0, 1), (1, 1)):
        _arch_line(ax, [p(a, b, 0), p(a, b, 1)],
                   LIGHT_BLUE, 0.65, ls=DASH_FINE, z=5)

    # Dielectric board and copper strips embedded in the solution volume.
    _arch_poly(
        ax,
        [p(0.07, 0.08, 0.22), p(0.93, 0.08, 0.22),
         p(0.93, 0.92, 0.22), p(0.07, 0.92, 0.22)],
        SUBSTRATE, "#AE9F83", 0.65, z=6,
    )
    for a0, a1 in ((0.24, 0.33), (0.67, 0.76)):
        _arch_poly(
            ax,
            [p(a0, 0.08, 0.24), p(a1, 0.08, 0.24),
             p(a1, 0.92, 0.24), p(a0, 0.92, 0.24)],
            COPPER, COPPER_EDGE, 0.35, z=7,
        )
    for b0, b1 in ((0.25, 0.32), (0.68, 0.75)):
        _arch_poly(
            ax,
            [p(0.24, b0, 0.245), p(0.76, b0, 0.245),
             p(0.76, b1, 0.245), p(0.24, b1, 0.245)],
            COPPER, COPPER_EDGE, 0.35, z=7,
        )

    def mesh_face(project, nu, nv, tint):
        points = {}
        for i in range(nu + 1):
            for j in range(nv + 1):
                a, b = i / nu, j / nv
                if 0 < i < nu and 0 < j < nv:
                    a += 0.055 * np.sin(i * 2.4 + j * 1.2)
                    b += 0.055 * np.cos(j * 2.0 - i * 0.9)
                points[i, j] = project(a, b)

        for i in range(nu):
            for j in range(nv):
                a, b = points[i, j], points[i + 1, j]
                c, d = points[i + 1, j + 1], points[i, j + 1]
                tris = (
                    ((a, b, c), (a, c, d))
                    if (i + j) % 2 == 0
                    else ((a, b, d), (b, c, d))
                )
                for k, tri in enumerate(tris):
                    _arch_poly(
                        ax, tri, tint if (i + j + k) % 3 == 0 else WHITE,
                        "none", z=8, alpha=0.17,
                    )
                    _arch_line(
                        ax, [*tri, tri[0]], LIGHT_TEAL,
                        0.38, z=9, alpha=0.8,
                    )

    mesh_face(lambda a, b: p(a, b, 1), 5, 4, "#A1D5CD")
    mesh_face(lambda a, b: p(a, 0, b), 5, 3, "#B8DFD8")
    mesh_face(lambda a, b: p(1, a, b), 3, 3, "#91CBBE")

    for c in (0, 1):
        _arch_line(ax, [p(0, 0, c), p(1, 0, c),
                        p(1, 1, c), p(0, 1, c), p(0, 0, c)],
                   DARK_TEAL, 0.7, z=10)
    for a, b in ((0, 0), (1, 0), (1, 1)):
        _arch_line(ax, [p(a, b, 0), p(a, b, 1)],
                   DARK_TEAL, 0.7, z=10)

    # Interior tetrahedron edges show volumetric discretization.
    apex = p(0.53, 0.48, 0.69)
    for endpoint in (p(0.2, 0.2, 0.25), p(0.8, 0.2, 0.25),
                     p(0.5, 0.8, 0.25), p(0.6, 0.5, 1.0)):
        _arch_line(ax, [apex, endpoint], TEAL, 0.5,
                   ls=DASH_FINE, z=10, alpha=0.85)
    _arch_dot(ax, apex[0], apex[1], 1.15, TEAL, z=11)


def _arch_h06_data(ts4, layout):
    """Read native HFSS traces and any explicitly supplied H06 band limits."""
    frequency = np.asarray(ts4.frequency, dtype=float).reshape(-1)
    traces = {
        "21": np.asarray(ts4.db(2, 1), dtype=float).reshape(-1),
        "31": np.asarray(ts4.db(3, 1), dtype=float).reshape(-1),
        "11": np.asarray(ts4.db(1, 1), dtype=float).reshape(-1),
        "41": np.asarray(ts4.db(4, 1), dtype=float).reshape(-1),
    }

    if any(v.size != frequency.size for v in traces.values()):
        raise ValueError("Touchstone frequency and S-parameter lengths differ.")
    if frequency.size < 2 or np.any(np.diff(frequency) <= 0):
        raise ValueError("H06 requires increasing native frequency samples.")

    visible = (
        np.isfinite(frequency)
        & (frequency >= 3.40 - 1.0e-9)
        & (frequency <= 5.20 + 1.0e-9)
    )
    if np.count_nonzero(visible) < 2:
        raise ValueError("No native H06 samples in the 3.40–5.20 GHz window.")

    frequency = frequency[visible]
    traces = {key: values[visible] for key, values in traces.items()}

    def parse_range(value):
        if isinstance(value, dict):
            low = value.get("low_ghz", value.get("low", value.get("min")))
            high = value.get("high_ghz", value.get("high", value.get("max")))
        elif isinstance(value, (tuple, list, np.ndarray)) and len(value) == 2:
            low, high = value
        else:
            return None
        try:
            low, high = float(low), float(high)
        except (TypeError, ValueError):
            return None
        if np.isfinite(low) and np.isfinite(high) and 3.4 <= low < high <= 5.2:
            return low, high
        return None

    def lookup_band(keys):
        sources = [layout]
        for key in ("spec", "specification", "bands", "requirements", "h06"):
            value = layout.get(key)
            if isinstance(value, dict):
                sources.append(value)
                if isinstance(value.get("bands"), dict):
                    sources.append(value["bands"])
        for source in sources:
            for key in keys:
                band = parse_range(source.get(key))
                if band is not None:
                    return band
        return None

    passband = lookup_band(
        ("passband_ghz", "pass_band_ghz", "passband", "pass_band")
    ) or (3.40, 3.60)
    stopband = lookup_band(
        ("stopband_ghz", "stop_band_ghz", "stopband", "stop_band")
    ) or (4.80, 5.20)

    # When the layout is geometry-only, display measured gate-qualified
    # intervals. These are explicitly distinguished from prescribed bands.
    def contiguous_intervals(mask):
        changes = np.diff(
            np.r_[False, np.asarray(mask, dtype=bool), False].astype(int)
        )
        starts = np.flatnonzero(changes == 1)
        stops = np.flatnonzero(changes == -1)
        intervals = []
        for start, stop in zip(starts, stops):
            if stop - start < 2:
                continue
            lo = (
                frequency[start] if start == 0
                else 0.5 * (frequency[start - 1] + frequency[start])
            )
            hi = (
                frequency[stop - 1] if stop == frequency.size
                else 0.5 * (frequency[stop - 1] + frequency[stop])
            )
            intervals.append((float(lo), float(hi)))
        return intervals

    finite = np.logical_and.reduce(
        [np.isfinite(values) for values in traces.values()]
    )
    imbalance = np.abs(traces["21"] - traces["31"])
    pass_mask = (
        finite
        & (traces["11"] <= -16.0)
        & (traces["41"] <= -18.0)
        & (imbalance <= 0.5)
    )
    stop_mask = (
        finite
        & (np.maximum(traces["21"], traces["31"]) <= -20.0)
    )

    pass_spans = (
        [passband] if passband is not None
        else contiguous_intervals(pass_mask & ~stop_mask)
    )
    stop_spans = (
        [stopband] if stopband is not None
        else contiguous_intervals(stop_mask)
    )

    return frequency, traces, pass_spans, stop_spans, passband, stopband


def _arch_sparameter_plot(fig, ax, data, canvas_w, canvas_h):
    frequency, traces, pass_spans, stop_spans, passband, stopband = data

    px, py, pw, ph = 767.0, 182.5, 118.0, 60.5
    inset = fig.add_axes(
        [px / canvas_w, py / canvas_h, pw / canvas_w, ph / canvas_h],
        facecolor=WHITE, zorder=20,
    )

    for lo, hi in pass_spans:
        inset.axvspan(lo, hi, color="#D9F0E9", alpha=0.9,
                      linewidth=0, zorder=0)
    for lo, hi in stop_spans:
        inset.axvspan(lo, hi, color="#FBE6D7", alpha=0.85,
                      linewidth=0, zorder=0)

    styles = (
        ("21", OXFORD, "solid", 1.15),
        ("31", TEAL, (0, (3.0, 1.6)), 1.10),
        ("11", TERRACOTTA, "solid", 0.95),
        ("41", "#79509B", (0, (2.3, 1.3)), 0.95),
    )

    native_values = np.concatenate(
        [v[np.isfinite(v)] for v in traces.values()]
    )
    if native_values.size == 0:
        raise ValueError("H06 native Touchstone contains no finite dB samples.")

    ymin = min(-40.0, 10.0 * np.floor(native_values.min() / 10.0))
    ymax = max(0.0, 10.0 * np.ceil(native_values.max() / 10.0))

    for key, color, ls, lw in styles:
        inset.plot(
            frequency, traces[key], color=color, linewidth=lw,
            linestyle=ls, solid_capstyle="round",
            solid_joinstyle="round", zorder=3,
            clip_on=True,
        )

    inset.set_xlim(3.40, 5.20)
    inset.set_ylim(ymin, ymax + 1.5)
    inset.set_xticks([3.4, 4.0, 4.6, 5.2])
    inset.set_xticklabels(["3.4", "4.0", "4.6", "5.2"])

    step = 20.0 if ymax - ymin <= 80.0 else 30.0
    yticks = np.arange(0.0, ymin - 0.1, -step)
    inset.set_yticks(yticks)
    inset.set_yticklabels([f"{v:.0f}" for v in yticks])

    inset.tick_params(
        axis="both", which="major", direction="out",
        length=2.0, width=0.55, pad=1.4,
        labelsize=6.1, color=SLATE, labelcolor=INK,
    )
    inset.grid(axis="y", color=GRID, linewidth=0.45,
               alpha=0.6, linestyle=DASH_FINE, zorder=1)

    for spine in inset.spines.values():
        spine.set_color("#9CB3BD")
        spine.set_linewidth(0.6)

    for label in inset.get_xticklabels() + inset.get_yticklabels():
        label.set_fontfamily("Arial")
        label.set_fontweight("normal")

    # Legend occupies a dedicated row above the plot.
    for i, (key, color, ls, lw) in enumerate(styles):
        xx = 754.5 + 33.5 * i
        _arch_line(ax, [(xx, 251.0), (xx + 8.5, 251.0)],
                   color, lw, ls=ls, z=12)
        _arch_text(ax, xx + 10.7, 251.0,
                   rf"$|S_{{{key}}}|$", 6.9, INK, ha="left")

    _arch_text(ax, 751.5, 239.0, "dB",
               6.1, SLATE, bold=True, ha="right")
    _arch_text(ax, 825.0, 165.5,
               "Frequency (GHz)", 6.6, INK)

    if passband is not None and stopband is not None:
        pass_label, stop_label = "Passband", "Stopband"
    else:
        pass_label = "Pass gates" if passband is None else "Passband"
        stop_label = "SB gate" if stopband is None else "Stopband"

    _arch_box(ax, 753.0, 157.5, 7.0, 5.5,
              "#D9F0E9", LIGHT_TEAL, 0.4, 0.7, z=9)
    _arch_text(ax, 763.0, 160.25, pass_label,
               6.0, DARK_TEAL, ha="left")
    _arch_box(ax, 820.0, 157.5, 7.0, 5.5,
              "#FBE6D7", "#DDA57E", 0.4, 0.7, z=9)
    _arch_text(ax, 830.0, 160.25, stop_label,
               6.0, COPPER_EDGE, ha="left")


def _arch_solver(fig, ax, data, canvas_w, canvas_h):
    _arch_text(ax, 710.0, 258.5,
               "PyAEDT 1.9.0", 7.2, DARK_TEAL, bold=True)
    _arch_text(ax, 822.0, 261.0,
               "native.s4p", 7.2, DARK_TEAL, bold=True)

    _arch_line(ax, [(744.5, 162.0), (744.5, 261.0)],
               "#D2E6E2", 0.7)

    _arch_airbox(ax, 680.5, 196.0, 60.0, 56.0)

    _arch_text(ax, 710.0, 189.0,
               "3D FEM", 7.2, DARK_TEAL, bold=True)
    _arch_box(ax, 682.5, 172.5, 55.0, 12.5,
              TEAL_TINT, "none", 0, 2.0, z=6)
    _arch_text(ax, 710.0, 178.75,
               r"$\Delta S\leq 0.02$", 7.4, DARK_TEAL, bold=True)
    _arch_text(ax, 710.0, 163.5,
               "native .sNp", 6.8, INK, bold=True)

    _arch_sparameter_plot(fig, ax, data, canvas_w, canvas_h)


def _arch_audit(ax, data):
    frequency, traces, _, _, passband, stopband = data

    # Supplied H06 round-4 reference metrics are used when the geometry
    # dictionary does not also carry the original H06 specification bands.
    values = [-25.4, -18.3, 0.37, -31.9]

    if passband is not None:
        mask = (
            (frequency >= passband[0] - 1.0e-9)
            & (frequency <= passband[1] + 1.0e-9)
        )
        if np.any(mask):
            values[0] = float(np.nanmax(traces["11"][mask]))
            values[1] = float(np.nanmax(traces["41"][mask]))
            values[2] = float(np.nanmax(
                np.abs(traces["21"][mask] - traces["31"][mask])
            ))

    if stopband is not None:
        mask = (
            (frequency >= stopband[0] - 1.0e-9)
            & (frequency <= stopband[1] + 1.0e-9)
        )
        if np.any(mask):
            values[3] = float(np.nanmax(np.maximum(
                traces["21"][mask], traces["31"][mask]
            )))

    if not np.all(np.isfinite(values)):
        raise ValueError("The H06 audit metrics must be finite.")

    rows = (
        ("RL", values[0], -16.0, 1, 16.0),
        ("Iso", values[1], -18.0, 1, 18.0),
        ("Imb", values[2], 0.5, 2, 0.5),
        ("SB", values[3], -20.0, 1, 20.0),
    )

    _arch_text(ax, 685.0, 99.0,
               "H06 r4", 6.8, DARK_TEAL, bold=True, ha="left")
    _arch_text(ax, 754.0, 99.0,
               "Gate (dB)", 6.6, SLATE, bold=True)
    _arch_text(ax, 843.5, 99.0,
               "Margin to limit", 6.6, SLATE, bold=True)

    bx, bw = 800.0, 81.5
    threshold = bx + 0.42 * bw

    for i, (label, value, limit, digits, norm) in enumerate(rows):
        cy = 87.5 - 12.0 * i
        passed = value <= limit + 1.0e-12
        accent = TEAL if passed else CRIMSON
        margin = (limit - value) / norm

        # A shared normalized scale places every specification at zero.
        # Positive headroom extends to the right of the dark threshold tick.
        endpoint = np.clip(
            threshold + margin * (bw * 0.78),
            bx + 1.0, bx + bw - 1.0,
        )

        _arch_text(ax, 685.0, cy, label,
                   7.3, INK, bold=True, ha="left")
        value_text = f"{value:.{digits}f}"
        limit_text = f"{limit:g}"
        relation = r"\leq" if passed else ">"
        _arch_text(
            ax, 753.0, cy,
            rf"${value_text}\ {relation}\ {limit_text}$",
            7.65, INK, bold=True,
        )

        _arch_box(ax, bx, cy - 3.1, bw, 6.2,
                  "#E8EEF1", "none", 0, 1.6, z=5)
        _arch_box(ax, bx, cy - 3.1, endpoint - bx, 6.2,
                  "#5BAF9D" if passed else "#DE837B",
                  "none", 0, 1.5, z=6)
        _arch_line(ax, [(threshold, cy - 4.4),
                        (threshold, cy + 4.4)],
                   INK, 0.85, z=8)
        _arch_dot(ax, endpoint, cy, 1.5,
                  accent, WHITE, 0.5, z=9)

        if passed:
            _arch_check(ax, 888.0, cy, 0.7, TEAL)
        else:
            _arch_line(ax, [(886.0, cy - 2.0),
                            (890.0, cy + 2.0)], CRIMSON, 1.0)
            _arch_line(ax, [(886.0, cy + 2.0),
                            (890.0, cy - 2.0)], CRIMSON, 1.0)

    _arch_line(ax, [(683.0, 43.5), (889.0, 43.5)],
               "#CDE3DF", 0.65)
    _arch_box(ax, 683.0, 28.0, 87.0, 12.0,
              TEAL_TINT, "none", 0, 2.2, z=5)
    _arch_check(ax, 691.0, 34.0, 0.8, TEAL)
    _arch_text(ax, 699.0, 34.0,
               "3D mesh audit", 7.0,
               DARK_TEAL, bold=True, ha="left")
    _arch_text(ax, 887.5, 34.0,
               "SHA-256: 416f65fc…", 7.0,
               SLATE, bold=True, ha="right")


def _arch_ledger_strip(ax, x, y, w, n, categories, *, legend_offsets):
    total = sum(item[1] for item in categories)
    if total != n:
        raise ValueError("Rule G5 ledger counts do not sum to the stated N.")

    _arch_text(ax, x, y + 4.5, f"N={n}",
               7.6, DARK_TEAL, bold=True, ha="left")
    bx = x + 31.0
    bw = w - 31.0
    cursor = bx

    for i, (name, count, color) in enumerate(categories):
        segment = bw * count / n
        _arch_box(ax, cursor, y, segment, 9.0,
                  color, WHITE, 0.45, 0, z=6)

        if segment >= 21.0:
            _arch_text(ax, cursor + segment / 2, y + 4.5,
                       str(count), 6.7, WHITE, bold=True)
        cursor += segment

    _arch_box(ax, bx, y, bw, 9.0,
              "none", "#9AB5B1", 0.45, 0, z=8)

    for offset, (name, count, color) in zip(legend_offsets, categories):
        xx = x + offset
        _arch_box(ax, xx, y - 11.5, 5.4, 5.4,
                  color, "none", 0, 0.7, z=7)
        _arch_text(ax, xx + 8.0, y - 8.8,
                   f"{count} {name}", 6.65, INK, ha="left")


def _arch_ledger(ax):
    _arch_text(ax, 436.0, 99.0,
               "Non-exclusive reporting axes", 7.0,
               DARK_TEAL, bold=True, ha="left")

    _arch_ledger_strip(
        ax, 436.0, 82.0, 202.0, 24,
        (
            ("Fail", 19, "#B94C46"),
            ("HOLD", 4, "#B96A1D"),
            ("Block", 1, SLATE),
        ),
        legend_offsets=(7.0, 79.0, 148.0),
    )

    _arch_line(ax, [(436.0, 65.0), (638.0, 65.0)],
               "#D3E5E2", 0.65)

    _arch_ledger_strip(
        ax, 436.0, 50.0, 202.0, 122,
        (
            ("Pri", 58, OXFORD),
            ("Diag", 5, "#79629B"),
            ("Feed", 54, TEAL),
            ("Cal", 5, "#A06D36"),
        ),
        legend_offsets=(2.0, 52.0, 101.0, 158.0),
    )

    _arch_text(ax, 537.0, 30.5,
               "Separate denominators · no pooled rate",
               6.5, SLATE)


def _arch_connectors(ax):
    """Route every inter-card connection through a reserved exterior gutter."""
    # Stage 01 → 02.
    bus(ax, [(189.5, 240.0), (204.5, 240.0)],
        color=OXFORD, linewidth=1.1, radius=0.8)

    # Advisory access and return use independent, oppositely directed lanes.
    bus(ax, [(275.0, 173.5), (275.0, 151.5)],
        color=TERRACOTTA, dashed=True, linewidth=0.95, radius=0.8)
    bus(ax, [(327.0, 151.5), (327.0, 173.5)],
        color=TERRACOTTA, dashed=True, linewidth=0.95, radius=0.8)
    _arch_text(ax, 301.0, 162.5, "optional",
               6.6, TERRACOTTA, bold=True)

    # Stage 02 → 03.
    bus(ax, [(396.5, 241.0), (427.5, 241.0)],
        color=OXFORD, linewidth=1.1, radius=0.8)
    _arch_text(ax, 411.5, 250.0, "JSON",
               6.6, OXFORD, bold=True)

    # Stage 03 → 04.
    bus(ax, [(646.5, 219.0), (675.5, 219.0)],
        color=TEAL, linewidth=1.1, radius=0.8)
    _arch_text(ax, 661.0, 228.0, "build",
               6.6, DARK_TEAL, bold=True)

    # Stage 04 → 05.
    bus(ax, [(787.0, 155.5), (787.0, 128.5)],
        color=TEAL, linewidth=1.1, radius=0.8)
    _arch_text(ax, 796.0, 142.0, ".sNp",
               6.9, DARK_TEAL, bold=True, ha="left")

    # Stage 05 → 06.
    bus(ax, [(675.5, 76.0), (646.5, 76.0)],
        color=TEAL, linewidth=1.1, radius=0.8)
    _arch_text(ax, 661.0, 85.0, "audit",
               6.5, DARK_TEAL, bold=True)

    # Dedicated bottom feedback track. The vertical return occupies only
    # x=409, outside the advisory frame and the ground-truth boundary.
    bus(
        ax,
        [(537.0, 23.5), (537.0, 8.5),
         (409.0, 8.5), (409.0, 189.5), (396.5, 189.5)],
        color=OXFORD, linewidth=1.0, radius=3.2,
    )
    _arch_box(ax, 435.5, 3.0, 75.0, 11.0,
              WHITE, "none", 0, 1.5, z=11)
    _arch_text(ax, 473.0, 8.5, "Audit feedback",
               6.9, OXFORD, bold=True, z=13)


def make_fig_architecture(ts4: Touchstone, layout: dict) -> None:
    """
    Render the H06 simulation-grounded design and audit architecture.

    The master coordinate system uses typographic points. At 12.6 × 4.35 in,
    the canvas is exactly 907.2 × 313.2 pt, so line widths, text sizes,
    connector gutters and engineering insets share a physical scale.
    """
    canvas_w, canvas_h = 12.6 * 72.0, 4.35 * 72.0
    data = _arch_h06_data(ts4, layout)

    with plt.rc_context({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.weight": "normal",
        "mathtext.fontset": "stixsans",
        "mathtext.default": "it",
        "axes.unicode_minus": True,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        fig = plt.figure(figsize=(12.6, 4.35), facecolor=WHITE)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, canvas_w)
        ax.set_ylim(0.0, canvas_h)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

        # Preserve the source association without fabricating an AEDT path.
        source_path = str(ts4.path)
        model_path = None
        for key in ("aedt_path", "project_path", "model_path"):
            candidate = layout.get(key)
            if isinstance(candidate, (str, pathlib.Path)):
                if str(candidate).lower().endswith(".aedt"):
                    model_path = str(candidate)
                    break

        fig.set_label(
            "H06 round 4 | "
            + (f"Model: {model_path} | " if model_path else "")
            + f"Native Touchstone: {source_path}"
        )

        # Ground-truth and audit enclosure.
        _arch_box(ax, 420.5, 17.5, 482.5, 292.5,
                  "#F2F9F8", "#9DC8C0", 0.85, 5.5, z=0)
        _arch_box(ax, 427.5, 292.5, 6.0, 11.0,
                  TEAL, "none", 0, 1.4, z=3)
        _arch_text(ax, 439.0, 298.0,
                   "HFSS ground truth & audit boundary",
                   9.6, DARK_TEAL, bold=True, ha="left")
        _arch_text(ax, 895.0, 298.0,
                   "G1  ·  G3  ·  G5",
                   7.4, TEAL, bold=True, ha="right")

        # Upper-left pair.
        _arch_card(ax, 4.0, 174.0, 185.0, 135.0,
                   "01", "RF specification", OXFORD,
                   rule="G4", title_size=9.4)
        _arch_line(ax, [(103.5, 182.0), (103.5, 281.0)],
                   "#D7E2ED", 0.7)
        _arch_stackup(ax, 9.0, 180.0, 91.0)
        _arch_gate_ladder(ax, 108.0, 180.0, 74.5)

        _arch_card(ax, 205.0, 174.0, 191.0, 135.0,
                   "02", "Language agent", OXFORD,
                   title_size=9.6)
        _arch_agent(ax, 212.0, 180.0, 177.0)

        # The three advisory schematics have a separate G2 boundary.
        _arch_advisory(ax, 4.0, 23.0, 392.0, 128.0)

        # Upper-right pair.
        _arch_card(ax, 428.0, 156.0, 218.0, 133.0,
                   "03", "Preflight & builder", TEAL,
                   rule="G3", title_size=9.4)
        _arch_builder(ax, layout)

        _arch_card(ax, 676.0, 156.0, 220.0, 133.0,
                   "04", "Ansys HFSS 2026.1", TEAL,
                   rule="G1", title_size=9.4)
        _arch_solver(fig, ax, data, canvas_w, canvas_h)

        # The lower row follows the physical return direction, 05 → 06.
        _arch_card(ax, 676.0, 24.0, 220.0, 104.0,
                   "05", "Evaluation & 3D audit", TEAL,
                   title_size=9.4)
        _arch_audit(ax, data)

        _arch_card(ax, 428.0, 24.0, 218.0, 104.0,
                   "06", "Outcome ledger", TEAL,
                   rule="G5", title_size=9.4)
        _arch_ledger(ax)

        _arch_connectors(ax)

        # Compact source footer in the otherwise unused bottom-left track.
        # Full paths remain available as embedded PDF link targets.
        source_name = pathlib.Path(ts4.path).name
        if len(source_name) > 38:
            source_name = source_name[:17] + "…" + source_name[-19:]

        _arch_text(ax, 5.0, 9.0, "H06 · round 4",
                   6.6, OXFORD, bold=True, ha="left")
        _arch_line(ax, [(57.0, 5.0), (57.0, 13.0)],
                   BORDER, 0.65)
        native_label = _arch_text(
            ax, 63.0, 9.0, f"HFSS  /  {source_name}",
            6.4, SLATE, ha="left",
        )
        try:
            native_label.set_url(pathlib.Path(ts4.path).resolve().as_uri())
        except (ValueError, OSError):
            pass

        if model_path is not None:
            model_name = pathlib.Path(model_path).name
            if len(model_name) > 35:
                model_name = model_name[:15] + "…" + model_name[-18:]
            model_label = _arch_text(
                ax, 394.0, 9.0, model_name,
                6.4, SLATE, ha="right",
            )
            try:
                model_label.set_url(pathlib.Path(model_path).resolve().as_uri())
            except (ValueError, OSError):
                pass

        _, _, _, _, passband, stopband = data
        if passband is None or stopband is None:
            _arch_text(
                ax, 899.0, 8.5,
                "Shading without supplied band limits shows "
                "native HFSS gate-qualified intervals.",
                6.25, SLATE, ha="right",
            )

        export_figure(fig, "fig_architecture")


# ============================================================================
# Figure 2 — Reference-device validation
# ============================================================================

REFERENCE_LABELS = {
    "wilkinson_1to4_wideband_v4": (
        "Wilkinson 1:4",
        "2.8–4.2 GHz",
        "Wilkinson",
    ),
    "mmw_28g_siw_bpf_v4": (
        "28 GHz SIW BPF",
        "27.3–28.7 GHz",
        "SIW BPF",
    ),
    "mmw_28g_siw_coupler_v4": (
        "28 GHz SIW coupler",
        "27.3–28.7 GHz",
        "SIW coupler",
    ),
    "paper_p04_zhu_mwcl2005_uwb_mmr_v4": (
        "UWB MMR (Zhu)",
        "3.1–10.6 GHz",
        "UWB MMR",
    ),
    "paper_p02_zhang_mwcl2007_dualband_blc_v4": (
        "Dual-band BLC (Zhang)",
        "0.92–2.03 GHz",
        "Dual BLC",
    ),
    "paper_muntoni_access2024_cp_stacked_v4": (
        "Stacked CP antenna",
        "2.15–3.03 GHz",
        "CP antenna",
    ),
    "butler_matrix_4x4_v4": (
        r"$4\times4$ Butler matrix",
        "3.4–3.6 GHz",
        "Butler",
    ),
    "paper_alazemi_jmw2025_triband_blc_v4": (
        "Tri-band BLC",
        "1.5–4.2 GHz",
        "Tri-band BLC",
    ),
    "paper_yang_tmtt2025_wr34_fdc_5_4_v4": (
        "WR-34 FDC",
        "24.85–25.15 GHz",
        "WR-34",
    ),
}


def format_pvs(raw: str) -> tuple[float, str]:
    tokens = str(raw).strip().split(maxsplit=1)
    score = float(tokens[0])

    if len(tokens) == 1:
        return score, f"{score:.4f}"

    fraction = re.search(r"(\d+)\s*/\s*(\d+)", tokens[1])

    if fraction:
        label = f"{score:.4f} ({fraction[1]}/{fraction[2]})"
    else:
        label = f"{score:.4f} {tokens[1]}"

    return score, label


def place_scatter_labels(
    fig: Figure,
    ax: Axes,
    points: list[tuple[float, float, str, str]],
) -> None:
    """Place short labels via deterministic display-space collision checks."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    axes_box = ax.get_window_extent(renderer)
    bounds = Bbox.from_extents(
        axes_box.x0 + 3,
        axes_box.y0 + 3,
        axes_box.x1 - 3,
        axes_box.y1 - 3,
    )

    display_points = [
        ax.transData.transform((x, y))
        for x, y, _, _ in points
    ]

    marker_boxes = [
        Bbox.from_bounds(px - 6, py - 6, 12, 12)
        for px, py in display_points
    ]

    occupied: list[Bbox] = []
    scale = fig.dpi / 72.0

    # Most crowded points receive placement priority.
    distances = []
    for i, pt in enumerate(display_points):
        nearest = min(
            (
                np.linalg.norm(np.asarray(pt) - np.asarray(other))
                for j, other in enumerate(display_points)
                if i != j
            ),
            default=1.0e6,
        )
        distances.append(nearest)

    order = np.argsort(distances, kind="stable")

    for index in order:
        x, y, label, color = points[index]

        temporary = ax.text(
            0,
            0,
            label,
            fontsize=7.6,
            color=INK,
            alpha=0.0,
        )

        extent = temporary.get_window_extent(renderer)
        temporary.remove()

        width = extent.width
        height = extent.height

        px, py = display_points[index]

        candidates = []

        for radius in (7, 12, 18, 25, 34, 45, 58, 72):
            for dx, dy in (
                (radius, 3),
                (radius, -3),
                (-radius, 3),
                (-radius, -3),
                (radius, radius),
                (-radius, radius),
                (radius, -radius),
                (-radius, -radius),
                (0, radius),
                (0, -radius),
            ):
                ha = "left" if dx > 0 else "right" if dx < 0 else "center"

                tx = px + dx * scale
                ty = py + dy * scale

                left = (
                    tx if ha == "left"
                    else tx - width if ha == "right"
                    else tx - width / 2
                )

                box = Bbox.from_bounds(
                    left - 2.5,
                    ty - height / 2 - 1.8,
                    width + 5.0,
                    height + 3.6,
                )

                if (
                    box.x0 < bounds.x0
                    or box.y0 < bounds.y0
                    or box.x1 > bounds.x1
                    or box.y1 > bounds.y1
                ):
                    continue

                overlaps = sum(box.overlaps(b) for b in occupied)
                markers = sum(box.overlaps(b) for b in marker_boxes)

                score = (
                    overlaps * 100000
                    + markers * 10000
                    + float(np.hypot(dx, dy))
                )

                candidates.append((score, dx, dy, ha, box))

        if not candidates:
            raise RuntimeError(f"Unable to place reference label {label}")

        _, dx, dy, ha, box = min(candidates, key=lambda c: c[0])
        occupied.append(box)

        leader = None

        if np.hypot(dx, dy) > 15:
            leader = {
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.55,
                "alpha": 0.72,
                "shrinkA": 2.0,
                "shrinkB": 4.0,
                "connectionstyle": "arc3,rad=0.05",
            }

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.6,
            color=INK,
            annotation_clip=False,
            arrowprops=leader,
            bbox={
                "boxstyle": "round,pad=0.10",
                "facecolor": WHITE,
                "edgecolor": "none",
                "alpha": 0.84,
            },
            zorder=8,
        )


def make_fig_ref9(facts: dict) -> None:
    devices = facts["reference_v4_devices_9"]

    with plt.rc_context({
        "font.family": "Arial",
        "font.weight": "normal",
        "mathtext.fontset": "stixsans",
    }):
        fig = plt.figure(figsize=(12.6, 4.85))

        ax1 = fig.add_axes([0.167, 0.175, 0.370, 0.665])
        ax2 = fig.add_axes([0.630, 0.175, 0.350, 0.665])

        # ------------------------------------------------------------------
        # (a) Reference-device validation
        # ------------------------------------------------------------------
        y = np.arange(len(devices))[::-1]

        scores = []
        value_labels = []
        labels = []
        points = []

        n_pass = 0
        n_fail = 0

        style_ax(ax1, grid="x")
        zebra(ax1, y)

        for yi, row in zip(y, devices):
            name, band, short = REFERENCE_LABELS[row["device_id"]]

            pv, value = format_pvs(row["pvs"])
            valid = row["audit"].startswith("VALID_PASS")

            color = TEAL if valid else TERRACOTTA
            marker = "o" if valid else "D"

            n_pass += int(valid)
            n_fail += int(not valid)

            scores.append(pv)
            value_labels.append(value)
            labels.append(f"{name}\n{band}")

            rounded_barh(
                ax1,
                yi,
                pv,
                color=color,
                linewidth=3.4,
            )

            ax1.scatter(
                [pv],
                [yi],
                s=42,
                marker=marker,
                color=color,
                edgecolor=WHITE,
                linewidth=0.85,
                zorder=5,
            )

            points.append((
                float(row["passes"]),
                float(row["delta_s"]),
                short,
                color,
            ))

        value_x = max(1.035, max(scores) + 0.045)

        for yi, label in zip(y, value_labels):
            ax1.text(
                value_x,
                yi,
                label,
                ha="left",
                va="center",
                fontsize=8.1,
                fontweight="bold",
                color=INK,
                zorder=6,
            )

        ax1.axvline(
            1.0,
            color=SLATE,
            linewidth=0.85,
            linestyle=DASH_FINE,
            alpha=0.85,
        )

        ax1.set_xlim(-0.012, value_x + 0.315)
        ax1.set_ylim(-0.55, len(devices) - 0.45)
        ax1.set_xticks(np.arange(0.0, 1.01, 0.2))
        ax1.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.1f")
        )

        ax1.set_yticks(y)
        ax1.set_yticklabels(
            labels,
            fontsize=7.65,
            linespacing=1.22,
        )
        ax1.tick_params(
            axis="y",
            length=0,
            pad=7.0,
            colors=INK,
        )
        ax1.spines["left"].set_visible(False)

        ax1.set_xlabel("Performance verification score (PVS)")

        panel_title(
            ax1,
            "a",
            "Reference-device validation",
            y=1.145,
        )

        ax1.legend(
            handles=[
                dot_key(
                    f"VALID_PASS / PASS  ({n_pass}/{len(devices)})",
                    TEAL,
                ),
                dot_key(
                    f"VALID_FAIL / PASS  ({n_fail}/{len(devices)})",
                    TERRACOTTA,
                    "D",
                ),
            ],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.035),
            ncol=2,
            fontsize=7.6,
            handlelength=1.0,
            handletextpad=0.55,
            columnspacing=1.45,
            frameon=False,
        )

        # ------------------------------------------------------------------
        # (b) Mesh convergence
        # ------------------------------------------------------------------
        style_ax(ax2, grid="both")

        passes = np.asarray([p[0] for p in points], dtype=float)
        deltas = np.asarray([p[1] for p in points], dtype=float)

        median_passes = float(np.median(passes))
        median_delta = float(np.median(deltas))

        convergence_limit = 0.020
        ymax = max(0.0225, float(deltas.max()) * 1.16)

        ax2.set_xlim(5.5, 21.5)
        ax2.set_ylim(0.0, ymax)

        pass_below(ax2, convergence_limit, alpha=0.75)
        threshold(ax2, convergence_limit, color=TEAL)

        for x, ds, _, color in points:
            valid = color == TEAL

            ax2.scatter(
                [x],
                [ds],
                s=58 if valid else 52,
                marker="o" if valid else "D",
                facecolor=color,
                edgecolor=WHITE,
                linewidth=0.95,
                zorder=5,
            )

        ax2.xaxis.set_major_locator(mticker.MultipleLocator(2))
        ax2.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%d")
        )
        ax2.yaxis.set_major_locator(
            mticker.MultipleLocator(0.005)
        )
        ax2.yaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.3f")
        )

        ax2.set_xlabel("HFSS adaptive passes")
        ax2.set_ylabel(r"Final adaptive $\Delta S$")

        panel_title(
            ax2,
            "b",
            "Mesh convergence",
            y=1.145,
        )

        # Repeat the audit marker semantics in the legend so that the
        # convergence scatter remains independently interpretable.
        ax2.legend(
            handles=[
                line_key(
                    r"Target  $\Delta S \leq 0.02$",
                    TEAL,
                    ls=DASH,
                    lw=1.0,
                ),
                dot_key("VALID_PASS", TEAL),
                dot_key("VALID_FAIL", TERRACOTTA, "D"),
            ],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.035),
            ncol=3,
            fontsize=7.45,
            handlelength=1.45,
            handletextpad=0.50,
            columnspacing=1.20,
            borderaxespad=0.35,
            frameon=False,
        )

        place_scatter_labels(fig, ax2, points)

        # Anchor the summary to the upper-right convergence region.
        # A blended transform keeps the vertical clearance tied to ΔS.
        summary = (
            f"Median: {median_passes:g} passes"
            rf"  ·  $\Delta S$ = {median_delta:.4f}"
        )

        ax2.text(
            0.972,
            convergence_limit - 0.00165,
            summary,
            transform=ax2.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.65,
            fontweight="bold",
            color=DARK_TEAL,
            bbox={
                "boxstyle": "round,pad=0.36,rounding_size=0.65",
                "facecolor": TEAL_TINT,
                "edgecolor": "#AED5CC",
                "linewidth": 0.65,
                "alpha": 0.98,
            },
            zorder=10,
        )

        export_figure(fig, "fig_ref9_overview")


# ============================================================================
# Figure 2b — Nine-device HFSS 3D model gallery
# ============================================================================

def _gal_reference_items() -> list:
    """Return the persisted HFSS 2026.1 reference gallery in publication order."""
    records = [
        (
            "wilkinson_1to4_wideband_v4",
            "Wilkinson 1:4 divider",
            "2.8–4.2",
            "Microstrip",
            1.0000, 7, 7,
            "VALID_PASS / PASS",
        ),
        (
            "mmw_28g_siw_bpf_v4",
            "28 GHz SIW BPF",
            "27.3–28.7",
            "SIW",
            1.0000, 6, 6,
            "VALID_PASS / PASS",
        ),
        (
            "mmw_28g_siw_coupler_v4",
            "28 GHz SIW coupler",
            "27.3–28.7",
            "SIW",
            1.0000, 4, 4,
            "VALID_PASS / PASS",
        ),
        (
            "paper_p04_zhu_mwcl2005_uwb_mmr_v4",
            "UWB MMR (Zhu)",
            "3.1–10.6",
            "Microstrip",
            1.0000, 7, 7,
            "VALID_PASS / PASS",
        ),
        (
            "paper_p02_zhang_mwcl2007_dualband_blc_v4",
            "Dual-band BLC (Zhang)",
            "0.92–2.03",
            "Microstrip",
            1.0000, 10, 10,
            "VALID_PASS / PASS",
        ),
        (
            "paper_muntoni_access2024_cp_stacked_v4",
            "Stacked CP antenna",
            "2.15–3.03",
            "3D antenna",
            1.0000, 5, 5,
            "VALID_PASS / PASS",
        ),
        (
            "butler_matrix_4x4_v4",
            r"$4\times 4$ Butler matrix",
            "3.4–3.6",
            "Microstrip",
            1.0000, 6, 6,
            "VALID_PASS / PASS",
        ),
        (
            "paper_alazemi_jmw2025_triband_blc_v4",
            "Tri-band BLC",
            "1.5–4.2",
            "Microstrip",
            0.9144, 9, 12,
            "VALID_FAIL / PASS",
        ),
        (
            "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
            "WR-34 FDC",
            "24.85–25.15",
            "Waveguide",
            0.7786, 4, 5,
            "VALID_FAIL / PASS",
        ),
    ]

    items = []
    for device_id, name, band, kind, pvs, passed, total, audit in records:
        filename = (
            "iso.png"
            if device_id in {
                "paper_alazemi_jmw2025_triband_blc_v4",
                "paper_yang_tmtt2025_wr34_fdc_5_4_v4",
            }
            else f"{device_id}_iso.png"
        )
        items.append({
            "device_id": device_id,
            "name": name,
            "band_ghz": band,
            "kind": kind,
            "pvs": pvs,
            "passed": passed,
            "total": total,
            "audit": audit,
            "iso_relpath": (
                f"runs/rf_agent/dsh_m4_repro/{device_id}/audit_3d/{filename}"
            ),
        })

    return items


def _gal_crop_iso(path, margin: float = 0.035) -> np.ndarray:
    """Remove the HFSS legend and XYZ triad while preserving native resolution."""
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB")).copy()

    height, width = arr.shape[:2]

    # Exclude the two annotation regions from foreground detection.
    legend_x = int(0.115 * width)
    triad_x = int(0.19 * width)
    triad_y = int(0.76 * height)

    mask = arr.min(axis=2) < 245
    mask[:, :legend_x] = False
    mask[triad_y:, :triad_x] = False

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))

    if rows.size == 0 or cols.size == 0:
        return arr

    # Use exclusive upper bounds so the outermost foreground pixels survive.
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1

    pad_y = max(1, int(np.ceil(margin * (y1 - y0))))
    pad_x = max(1, int(np.ceil(margin * (x1 - x0))))

    y0 = max(0, y0 - pad_y)
    y1 = min(height, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(width, x1 + pad_x)

    # Keep annotations from reappearing when the expanded bounding box
    # overlaps either excluded region, especially for diagonal geometries.
    arr[:, :legend_x] = 255
    arr[triad_y:, :triad_x] = 255

    return np.ascontiguousarray(arr[y0:y1, x0:x1])


def _gal_roundrect(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    radius: float,
    facecolor,
    edgecolor="none",
    linewidth: float = 0.0,
    zorder: float = 1,
):
    """Draw a rounded rectangle in physical typographic-point coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        antialiased=True,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _gal_text(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 9.0,
    color=None,
    weight: str = "normal",
    ha: str = "left",
    zorder: float = 5,
):
    """Apply the paper's typography consistently across gallery elements."""
    return ax.text(
        x,
        y,
        text,
        fontfamily="Arial",
        fontsize=size,
        fontweight=weight,
        color=INK if color is None else color,
        ha=ha,
        va="center",
        clip_on=False,
        zorder=zorder,
    )


def _gal_header(ax, page_width: float, page_height: float, items: list) -> None:
    """Draw the shared title, audit legend, and fine horizontal rule."""
    left = 13.0
    right = page_width - 13.0
    center_y = page_height - 19.0

    n_pass = sum(item["audit"] == "VALID_PASS / PASS" for item in items)
    n_fail = sum(item["audit"] == "VALID_FAIL / PASS" for item in items)
    total = len(items)

    _gal_text(
        ax,
        left,
        center_y,
        "HFSS 2026.1 3D reference library (nine non-array passive models)",
        size=13.0,
        weight="bold",
        color=OXFORD,
    )

    legend_entries = [
        (
            right - 270.0,
            TEAL,
            f"VALID_PASS / PASS ({n_pass}/{total})",
        ),
        (
            right - 131.0,
            TERRACOTTA,
            f"VALID_FAIL / PASS ({n_fail}/{total})",
        ),
    ]

    for x, accent, label in legend_entries:
        _gal_roundrect(
            ax,
            x,
            center_y - 3.4,
            6.8,
            6.8,
            radius=2.0,
            facecolor=accent,
            zorder=3,
        )
        _gal_text(
            ax,
            x + 11.0,
            center_y,
            label,
            size=8.5,
            weight="bold",
            color=accent,
        )

    ax.plot(
        [left, right],
        [page_height - 35.5, page_height - 35.5],
        color=BORDER,
        linewidth=0.75,
        solid_capstyle="round",
        clip_on=False,
        zorder=2,
    )


def _gal_model_image(
    fig,
    image: np.ndarray,
    x: float,
    y: float,
    width: float,
    height: float,
    page_width: float,
    page_height: float,
) -> None:
    """Fit a native-resolution model centrally within its image well."""
    image_height, image_width = image.shape[:2]

    # Fit in physical coordinates to preserve the source aspect ratio.
    # This accommodates both compact antennas and the diagonal WR-34 model.
    scale = min(width / image_width, height / image_height)
    draw_width = image_width * scale
    draw_height = image_height * scale

    draw_x = x + 0.5 * (width - draw_width)
    draw_y = y + 0.5 * (height - draw_height)

    ax_img = fig.add_axes(
        [
            draw_x / page_width,
            draw_y / page_height,
            draw_width / page_width,
            draw_height / page_height,
        ],
        facecolor=WHITE,
        zorder=2,
    )
    ax_img.set_axis_off()
    ax_img.set_anchor("C")
    ax_img.imshow(
        image,
        aspect="equal",
        origin="upper",
        interpolation="antialiased",
        resample=True,
    )
    ax_img.set_xlim(-0.5, image_width - 0.5)
    ax_img.set_ylim(image_height - 0.5, -0.5)


def _gal_card(
    fig,
    ax,
    item: dict,
    index: int,
    x: float,
    y: float,
    width: float,
    height: float,
    page_width: float,
    page_height: float,
) -> None:
    """Compose one reference card with vector labels and a raster HFSS model."""
    is_pass = item["audit"] == "VALID_PASS / PASS"
    accent = TEAL if is_pass else TERRACOTTA
    badge_fill = TEAL_TINT if is_pass else AMBER_TINT
    badge_ink = DARK_TEAL if is_pass else TERRACOTTA

    top = y + height
    right = x + width
    header_y = top - 14.0
    footer_y = y + 11.0
    footer_height = 22.0

    # White card with a fine vector outline.
    _gal_roundrect(
        ax,
        x,
        y,
        width,
        height,
        radius=7.0,
        facecolor=WHITE,
        edgecolor=SOFT_BORDER,
        linewidth=0.8,
        zorder=1,
    )

    # Compact status accent beside the title.
    _gal_roundrect(
        ax,
        x + 8.5,
        header_y - 6.5,
        2.8,
        13.0,
        radius=1.4,
        facecolor=accent,
        zorder=3,
    )

    # Panel letters provide unambiguous manuscript cross-references.
    _gal_text(
        ax,
        x + 15.5,
        header_y,
        f"({chr(ord('a') + index)})",
        size=9.0,
        weight="bold",
        color=SLATE,
    )

    _gal_text(
        ax,
        x + 32.0,
        header_y,
        item["name"],
        size=10.4,
        weight="bold",
        color=OXFORD,
    )

    # Fixed badge geometry keeps all nine score columns aligned.
    badge_width = 69.0
    badge_height = 16.5
    badge_x = right - badge_width - 8.5

    _gal_roundrect(
        ax,
        badge_x,
        header_y - badge_height / 2,
        badge_width,
        badge_height,
        radius=badge_height / 2,
        facecolor=badge_fill,
        zorder=3,
    )

    _gal_text(
        ax,
        badge_x + badge_width / 2,
        header_y,
        f"{item['pvs']:.3f} ({item['passed']}/{item['total']})",
        size=8.7,
        weight="bold",
        color=badge_ink,
        ha="center",
    )

    # Preserve the white HFSS background for a seamless image well.
    image = _gal_crop_iso(ROOT / item["iso_relpath"])
    image_bottom = y + footer_height + 2.0
    image_top = top - 26.0

    _gal_model_image(
        fig,
        image,
        x=x + 7.0,
        y=image_bottom,
        width=width - 14.0,
        height=image_top - image_bottom,
        page_width=page_width,
        page_height=page_height,
    )

    # A quiet footer separates operating band from implementation type.
    ax.plot(
        [x + 9.0, right - 9.0],
        [y + footer_height, y + footer_height],
        color=SOFT_BORDER,
        linewidth=0.6,
        solid_capstyle="round",
        clip_on=False,
        zorder=3,
    )

    _gal_text(
        ax,
        x + 11.0,
        footer_y,
        f"{item['band_ghz']} GHz",
        size=9.0,
        weight="bold",
        color=INK,
    )

    type_width = {
        "Microstrip": 55.0,
        "SIW": 31.0,
        "3D antenna": 61.0,
        "Waveguide": 59.0,
    }.get(item["kind"], 64.0)

    type_height = 13.5
    type_x = right - type_width - 9.0

    _gal_roundrect(
        ax,
        type_x,
        footer_y - type_height / 2,
        type_width,
        type_height,
        radius=4.0,
        facecolor=COOL,
        zorder=3,
    )

    _gal_text(
        ax,
        type_x + type_width / 2,
        footer_y,
        item["kind"],
        size=8.3,
        weight="normal",
        color=SLATE,
        ha="center",
    )


def make_fig_ref9_gallery(facts: dict) -> None:
    """Export the nine persisted non-array HFSS 2026.1 reference models.

    The gallery uses the supplied audit snapshot and original isometric
    renders. All typography, card outlines, badges, and rules remain vector
    elements in the PDF. Model images retain their original aspect ratios.

    Outputs
    -------
    fig_ref9_gallery.pdf
    fig_ref9_gallery.png
    """
    # Retain the shared figure-generator signature. The reference snapshot
    # is fixed independently of aggregate benchmark statistics.
    items = _gal_reference_items()

    missing = [
        ROOT / item["iso_relpath"]
        for item in items
        if not (ROOT / item["iso_relpath"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing persisted HFSS gallery renders:\n"
            + "\n".join(f"  {path}" for path in missing)
        )

    figsize = (12.6, 8.2)
    page_width = figsize[0] * 72.0
    page_height = figsize[1] * 72.0

    # Specify all geometry in typographic points so that padding, rounded
    # corners, and line weights remain consistent across export formats.
    margin_x = 13.0
    margin_bottom = 11.0
    grid_top = page_height - 44.0
    gap_x = 9.0
    gap_y = 8.5

    card_width = (page_width - 2 * margin_x - 2 * gap_x) / 3
    card_height = (grid_top - margin_bottom - 2 * gap_y) / 3

    with plt.rc_context({
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.weight": "normal",
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
        "text.usetex": False,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.transparent": False,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "image.composite_image": False,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        fig = plt.figure(
            figsize=figsize,
            dpi=160,
            facecolor=WHITE,
        )

        # A single full-page drawing surface keeps all vector elements aligned.
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
        ax.set_xlim(0.0, page_width)
        ax.set_ylim(0.0, page_height)
        ax.set_axis_off()

        _gal_header(ax, page_width, page_height, items)

        for index, item in enumerate(items):
            row, col = divmod(index, 3)
            x = margin_x + col * (card_width + gap_x)
            y = grid_top - (row + 1) * card_height - row * gap_y

            _gal_card(
                fig=fig,
                ax=ax,
                item=item,
                index=index,
                x=x,
                y=y,
                width=card_width,
                height=card_height,
                page_width=page_width,
                page_height=page_height,
            )

        export_figure(fig, "fig_ref9_gallery")


# ============================================================================
# Figure 3 — Hard1212 trajectories and solve accounting
# ============================================================================

HARD_ROWS = [
    ("claude-opus-5.5", "a", "Opus  A"),
    ("claude-opus-5.5", "b", "Opus  B"),
    ("claude-opus-5.5", "c", "Opus  C"),
    ("auto/gpt-6.2-sol", "a", "Sol  A"),
    ("auto/gpt-6.2-sol", "b", "Sol  B"),
    ("auto/gpt-6.2-sol", "c", "Sol  C"),
]


def trajectory_tag(row: dict) -> str:
    disposition = row["disposition"]
    initial_calls = row["initial_calls"]
    diagnostics = row["diagnostic_only"]

    # Preserve both contributions when a tool-started trajectory
    # also contains diagnostic-only solves.
    if initial_calls and diagnostics:
        return f"[TOOL · +{len(diagnostics)}d]"

    if (
        "before solve" in disposition
        or disposition.startswith("Autonomous HOLD (")
    ):
        return "[HOLD]"

    if "Solver capability" in disposition:
        return "[BLK]"

    if initial_calls:
        return "[TOOL]"

    if diagnostics:
        return f"+{len(diagnostics)}d"

    return ""


def stack_with_callouts(
    ax: Axes,
    *,
    y: float,
    counts: list[int],
    colors: list[str],
    names: list[str],
    positions: list[tuple[float, float]],
    height: float = 0.40,
) -> None:
    """Draw a 100% stack and distribute labels across independent rails."""
    total = sum(counts)
    left = 0.0

    for count, color, name, (tx, ty) in zip(
        counts, colors, names, positions
    ):
        width = 100.0 * count / total
        center = left + width / 2.0

        ax.barh(
            y,
            width,
            left=left,
            height=height,
            color=color,
            edgecolor=WHITE,
            linewidth=1.1,
            zorder=3,
        )

        if width >= 11.0:
            ax.text(
                center,
                y,
                str(count),
                fontsize=9.3,
                fontweight="bold",
                color=contrast_text(color),
                ha="center",
                va="center",
                zorder=5,
            )

        side = 1.0 if ty > y else -1.0
        start_y = y + side * (height / 2.0 + 0.025)
        elbow_y = y + side * (height / 2.0 + 0.12)
        end_y = ty - side * 0.105

        ax.plot(
            [center, center, tx, tx],
            [start_y, elbow_y, elbow_y, end_y],
            color=color,
            linewidth=0.75,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4,
            clip_on=False,
        )

        ax.scatter(
            [center],
            [start_y],
            s=7.0,
            facecolor=color,
            edgecolor="none",
            clip_on=False,
            zorder=5,
        )

        ax.text(
            tx,
            ty,
            f"{name}  ({count})",
            ha="center",
            va="center",
            fontsize=7.65,
            color=INK,
            fontweight="medium",
            clip_on=False,
            zorder=6,
        )

        left += width

    assert np.isclose(left, 100.0)


def make_fig_hard1212(facts: dict) -> None:
    rows = facts["hard1212_all_24"]
    acc = facts["base_v2"]["hard1212_accounting_verified"]

    by_key = {
        (r["model"], r["variant"], r["case"]): r
        for r in rows
    }

    cases = ["H01", "H02", "H03", "H04"]

    matrix = np.zeros((6, 4), dtype=int)
    records = []

    for i, (model, variant, _) in enumerate(HARD_ROWS):
        row_records = []

        for j, case in enumerate(cases):
            record = by_key[(model, variant, case)]
            matrix[i, j] = int(record["charged"])
            row_records.append(record)

        records.append(row_records)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rfbench_charged",
        [
            (0.00, "#F3F6FA"),
            (0.18, "#DDE9F3"),
            (0.38, "#ABC8DE"),
            (0.58, "#739CC1"),
            (0.78, "#3E719F"),
            (1.00, OXFORD),
        ],
        N=256,
    )

    vmax = max(10, int(matrix.max()))
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    fig = plt.figure(figsize=(12.7, 5.15))

    ax1 = fig.add_axes([0.084, 0.185, 0.340, 0.650])
    cax = fig.add_axes([0.440, 0.205, 0.010, 0.610])
    ax2 = fig.add_axes([0.535, 0.185, 0.445, 0.650])

    # pcolormesh keeps the heatmap fully vectorized in the PDF.
    mesh = ax1.pcolormesh(
        np.arange(5),
        np.arange(7),
        matrix,
        cmap=cmap,
        norm=norm,
        edgecolors=WHITE,
        linewidth=1.8,
        shading="flat",
        antialiased=True,
        rasterized=False,
    )

    ax1.set_xlim(0, 4)
    ax1.set_ylim(6, 0)

    ax1.set_xticks(np.arange(4) + 0.5)
    ax1.set_xticklabels(cases, fontsize=8.6, fontweight="bold")

    ax1.set_yticks(np.arange(6) + 0.5)
    ax1.set_yticklabels(
        [r[2] for r in HARD_ROWS],
        fontsize=8.5,
        fontweight="medium",
    )

    ax1.tick_params(axis="both", length=0, pad=6, colors=INK)

    for spine in ax1.spines.values():
        spine.set_visible(False)

    ax1.axhline(3, color=WHITE, linewidth=3.5, zorder=3)

    for i in range(6):
        for j in range(4):
            record = records[i][j]
            tag = trajectory_tag(record)

            fill = cmap(norm(matrix[i, j]))
            tc = contrast_text(fill)

            ax1.text(
                j + 0.5,
                i + (0.365 if tag else 0.5),
                f"{record['units']}/{record['charged']}",
                fontsize=9.5,
                fontweight="bold",
                color=tc,
                ha="center",
                va="center",
                zorder=5,
            )

            if tag:
                ax1.text(
                    j + 0.5,
                    i + 0.705,
                    tag,
                    ha="center",
                    va="center",
                    fontsize=6.65,
                    fontweight="bold",
                    color=tc,
                    bbox={
                        "boxstyle": "round,pad=0.16,rounding_size=0.22",
                        "facecolor": (
                            (1, 1, 1, 0.14)
                            if tc == WHITE
                            else (1, 1, 1, 0.55)
                        ),
                        "edgecolor": "none",
                    },
                    zorder=6,
                )

    cb = fig.colorbar(mesh, cax=cax)

    cb.set_ticks(np.linspace(0, vmax, 6))
    cb.ax.yaxis.set_major_formatter(
        mticker.StrMethodFormatter("{x:g}")
    )
    cb.ax.tick_params(labelsize=7.4, length=2.5, width=0.6)
    cb.outline.set_visible(False)
    cb.set_label("Charged solves", fontsize=8.1, labelpad=5)

    panel_title(ax1, "a", "Core-unit trajectories", y=1.135)

    subheading(
        ax1,
        "Unit solves / charged solves    ·    Budget cap 15",
        y=1.035,
    )

    ax1.text(
        0.0,
        -0.155,
        "HOLD = agent stop     BLK = solver block",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        color=SLATE,
        fontsize=7.3,
    )

    ax1.text(
        0.0,
        -0.222,
        "TOOL = initial tool call     +d = diagnostic solves",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        color=SLATE,
        fontsize=7.3,
    )

    # Independent label rails keep the two small categories readable.
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.12, 4.05)

    style_ax(ax2, grid="x")

    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(100))
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)

    ax2.set_xlabel("Share of category total")

    panel_title(ax2, "b", "Outcomes and solve accounting", y=1.135)

    pill(
        ax2,
        0.0,
        1.053,
        "0 of 24 trajectories passed a core-unit gate",
        transform=ax2.transAxes,
        ha="left",
        fc=FAIL_TINT,
        color=CRIMSON,
        size=8.1,
        pad=0.30,
    )

    ax2.text(
        0, 3.88,
        "Trajectory disposition",
        fontsize=9.0,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
    )

    ax2.text(
        100, 3.88,
        r"$n=24$",
        fontsize=8.7,
        color=SLATE,
        ha="right",
        va="center",
    )

    stack_with_callouts(
        ax2,
        y=3.02,
        counts=list(disposition_counts(facts)),
        colors=[CRIMSON, OCHRE, TERRACOTTA, SLATE],
        names=[
            "HFSS failure",
            "Post-solve HOLD",
            "Pre-solve HOLD",
            "Solver block",
        ],
        positions=[
            (31.0, 3.55),
            (76.0, 3.55),
            (65.0, 2.47),
            (90.5, 2.47),
        ],
    )

    ax2.axhline(
        2.10,
        color=SOFT_BORDER,
        linewidth=0.8,
        zorder=0,
    )

    ax2.text(
        0, 1.88,
        "Charged solve budget",
        fontsize=9.0,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
    )

    ax2.text(
        100, 1.88,
        r"$n=122$",
        fontsize=8.7,
        color=SLATE,
        ha="right",
        va="center",
    )

    stack_with_callouts(
        ax2,
        y=1.02,
        counts=[
            acc["unit_solves_primary"],
            acc["diagnostic_only_unit_solves"],
            acc["shared_feed_solves"],
            acc["extra_calibration_solves"],
        ],
        colors=[OXFORD, TEAL, LIGHT_BLUE, LIGHT_SLATE],
        names=[
            "Primary units",
            "Diagnostics",
            "Shared feeds",
            "Calibration",
        ],
        positions=[
            (23.5, 1.55),
            (46.0, 0.46),
            (73.0, 1.55),
            (88.0, 0.46),
        ],
    )

    export_figure(fig, "fig_hard1212_matrix")


# ============================================================================
# Figure 4 — Ablation and deterministic preflight
# ============================================================================

def stage_category(record: dict) -> tuple[str, str]:
    """Return the Stage-1 preflight failure category and its display color."""
    if record["preflight_passed"]:
        return "Pass", TEAL

    key = record["key"]

    if key in ("H06_sol_A", "H06_sol_B"):
        return "Port only", OCHRE

    if key in ("H05_sol_A", "H05_sol_B"):
        return "Port + trace/RLC", TERRACOTTA

    return "Trace/RLC", CRIMSON


def _f4_outcome(record: dict) -> str:
    """Classify empty responses separately from geometry parsing failures."""
    if int(record["answer_len"]) == 0:
        return "empty"

    if record["parse_err"]:
        return "parse"

    return "pass" if record["preflight_passed"] else "executable"


def _f4_ablation_panel(ax: Axes, facts: dict) -> None:
    """Draw aligned run-outcome and tool-adoption tiers."""
    from matplotlib.patches import Rectangle

    records = facts["ablation_v2_all_12"]
    groups = ("A", "B", "C")

    grouped = {
        group: [r for r in records if r["group"] == group]
        for group in groups
    }

    if any(not grouped[group] for group in groups):
        raise ValueError("Figure 4 requires ablation groups A, B and C.")

    group_names = {
        "A": "No tools",
        "B": "Legacy 9",
        "C": "+3 tools",
    }

    outcome_colors = {
        "empty": "#CBD5E1",
        "parse": "#E8A89C",
        "executable": OXFORD,
        "pass": TEAL,
    }

    outcome_labels = {
        "empty": "Empty G5",
        "parse": "Schema parse error",
        "executable": "Executable JSON (preflight fail)",
        "pass": "Preflight pass",
    }

    outcome_ink = {
        "empty": INK,
        "parse": "#652F29",
        "executable": WHITE,
        "pass": WHITE,
    }

    outcomes = ("empty", "parse", "executable", "pass")

    counts = {
        group: {
            outcome: sum(
                _f4_outcome(record) == outcome
                for record in grouped[group]
            )
            for outcome in outcomes
        }
        for group in groups
    }

    tool_runs = {
        group: sum(
            int(record["call_count"]) > 0
            for record in grouped[group]
        )
        for group in groups
    }

    calls = {
        group: sum(
            int(record["call_count"])
            for record in grouped[group]
        )
        for group in groups
    }

    n_pass = sum(bool(r["preflight_passed"]) for r in records)
    total_calls = sum(calls.values())
    sample_sizes = {len(grouped[group]) for group in groups}

    active_outcomes = [
        outcome
        for outcome in outcomes
        if any(counts[group][outcome] for group in groups)
    ]

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()

    panel_title(
        ax,
        "a",
        "Unforced tool adoption",
        y=1.075,
    )

    if len(sample_sizes) == 1:
        sample_note = f"n = {next(iter(sample_sizes))} runs per group"
    else:
        sample_note = f"n = {len(records)} runs"

    ax.text(
        0.0,
        0.992,
        "Run outcomes",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=INK,
    )

    ax.text(
        0.998,
        0.992,
        sample_note,
        ha="right",
        va="center",
        fontsize=7.9,
        color=SLATE,
    )

    ax.legend(
        handles=[
            patch_key(outcome_labels[key], outcome_colors[key])
            for key in active_outcomes
        ],
        loc="center left",
        bbox_to_anchor=(0.0, 0.913),
        bbox_transform=ax.transAxes,
        ncol=3 if len(active_outcomes) <= 3 else 2,
        frameon=False,
        borderaxespad=0.0,
        borderpad=0.0,
        handlelength=1.15,
        handleheight=0.85,
        handletextpad=0.47,
        columnspacing=1.15,
        labelspacing=0.55,
        fontsize=7.45,
    )

    # Upper tier. Every record occupies an equal-width portion of its row.
    # White hairlines retain the four-run structure inside aggregate blocks.
    bar_left = 0.245
    bar_right = 0.998
    bar_width = bar_right - bar_left
    bar_height = 0.091

    upper_y = (0.801, 0.681, 0.561)

    for group, y in zip(groups, upper_y):
        group_records = grouped[group]
        n_runs = len(group_records)
        unit_width = bar_width / n_runs

        ax.text(
            0.0,
            y + 0.0175,
            f"Group {group}",
            ha="left",
            va="center",
            fontsize=8.65,
            fontweight="bold",
            color=INK,
        )

        ax.text(
            0.0,
            y - 0.022,
            group_names[group],
            ha="left",
            va="center",
            fontsize=7.55,
            color=SLATE,
        )

        left = bar_left

        for outcome in outcomes:
            count = counts[group][outcome]

            if count == 0:
                continue

            width = unit_width * count
            center = left + width / 2.0

            ax.add_patch(
                Rectangle(
                    (left, y - bar_height / 2.0),
                    width,
                    bar_height,
                    facecolor=outcome_colors[outcome],
                    edgecolor=WHITE,
                    linewidth=1.15,
                    zorder=2,
                )
            )

            for j in range(1, count):
                x_separator = left + j * unit_width

                ax.plot(
                    [x_separator, x_separator],
                    [
                        y - bar_height / 2.0 + 0.003,
                        y + bar_height / 2.0 - 0.003,
                    ],
                    color=WHITE,
                    alpha=0.46,
                    linewidth=0.8,
                    solid_capstyle="butt",
                    zorder=3,
                )

            if outcome == "empty" and count == 1:
                empty_record = next(
                    record
                    for record in group_records
                    if _f4_outcome(record) == "empty"
                )

                response_id = (
                    f"{empty_record['case']}/"
                    f"{empty_record['model_key']}/"
                    f"{empty_record['group']}"
                )

                ax.text(
                    center,
                    y + 0.016,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=9.3,
                    fontweight="bold",
                    color=outcome_ink[outcome],
                    zorder=5,
                )

                ax.text(
                    center,
                    y - 0.021,
                    response_id,
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color=outcome_ink[outcome],
                    zorder=5,
                )

            else:
                ax.text(
                    center,
                    y,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=10.0,
                    fontweight="bold",
                    color=outcome_ink[outcome],
                    bbox={
                        "boxstyle": "square,pad=0.10",
                        "facecolor": outcome_colors[outcome],
                        "edgecolor": "none",
                    },
                    zorder=5,
                )

            left += width

    # A single rule separates the two aligned summaries.
    ax.plot(
        [0.0, 1.0],
        [0.478, 0.478],
        color=BORDER,
        linewidth=0.85,
        solid_capstyle="butt",
        zorder=2,
    )

    # Lower tier. Empty tracks display zero adoption explicitly, while the
    # separate calls column distinguishes run adoption from call volume.
    ax.text(
        0.0,
        0.425,
        r"Runs with $\geq 1$ tool call",
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=INK,
    )

    ax.text(
        0.998,
        0.425,
        "Total calls",
        ha="right",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=SLATE,
    )

    track_left = bar_left
    track_right = 0.710
    track_width = track_right - track_left
    track_height = 0.039

    lower_y = (0.344, 0.257, 0.170)

    for group, y in zip(groups, lower_y):
        n_runs = len(grouped[group])
        adopted = tool_runs[group]
        n_calls = calls[group]
        fraction = adopted / n_runs

        ax.text(
            0.0,
            y,
            f"Group {group}",
            ha="left",
            va="center",
            fontsize=8.35,
            fontweight="bold",
            color=INK,
        )

        ax.add_patch(
            Rectangle(
                (track_left, y - track_height / 2.0),
                track_width,
                track_height,
                facecolor=COOL,
                edgecolor=SOFT_BORDER,
                linewidth=0.65,
                zorder=1,
            )
        )

        if adopted:
            ax.add_patch(
                Rectangle(
                    (track_left, y - track_height / 2.0),
                    track_width * fraction,
                    track_height,
                    facecolor=TEAL,
                    edgecolor="none",
                    zorder=2,
                )
            )
        else:
            ax.plot(
                [track_left, track_left],
                [y - track_height / 2.0, y + track_height / 2.0],
                color=TEAL,
                linewidth=1.65,
                solid_capstyle="butt",
                zorder=3,
            )

        for j in range(1, n_runs):
            xx = track_left + track_width * j / n_runs

            ax.plot(
                [xx, xx],
                [y - track_height / 2.0, y + track_height / 2.0],
                color=WHITE,
                linewidth=1.0,
                alpha=0.95,
                solid_capstyle="butt",
                zorder=4,
            )

        ax.text(
            0.779,
            y,
            f"{adopted}/{n_runs}",
            ha="center",
            va="center",
            fontsize=8.65,
            fontweight="bold",
            color=DARK_TEAL if adopted else SLATE,
        )

        ax.text(
            0.998,
            y,
            f"Calls: {n_calls}",
            ha="right",
            va="center",
            fontsize=8.45,
            fontweight="bold",
            color=DARK_TEAL if n_calls else SLATE,
        )

    # The supplied ablation audit identifies the composition of these 16
    # calls. Aggregate call_count alone cannot recover individual tool types.
    if (
        len(records) == 12
        and tuple(calls[g] for g in groups) == (0, 0, 16)
        and tuple(tool_runs[g] for g in groups) == (0, 0, 4)
    ):
        call_note = "15 microstrip + 1 preflight"
    else:
        call_note = f"{total_calls} tool calls"

    ax.add_patch(
        Rectangle(
            (0.0, 0.010),
            1.0,
            0.092,
            facecolor=TEAL_TINT,
            edgecolor="none",
            zorder=0,
        )
    )

    ax.text(
        0.020,
        0.056,
        call_note,
        ha="left",
        va="center",
        fontsize=7.85,
        fontweight="bold",
        color=DARK_TEAL,
    )

    ax.text(
        0.980,
        0.056,
        f"{n_pass}/{len(records)} passed preflight",
        ha="right",
        va="center",
        fontsize=7.85,
        fontweight="bold",
        color=CRIMSON if n_pass == 0 else DARK_TEAL,
    )


def _f4_stage_panel(ax: Axes, facts: dict) -> None:
    """Draw grouped issue bars with a dedicated tool-use column."""
    from matplotlib.patches import Rectangle

    order = {
        key: i
        for i, key in enumerate(
            (
                "H05_opus_A",
                "H05_opus_B",
                "H05_sol_A",
                "H05_sol_B",
                "H06_opus_A",
                "H06_opus_B",
                "H06_sol_A",
                "H06_sol_B",
            )
        )
    }

    stage = sorted(
        facts["stage1_h05_h06_all_8"],
        key=lambda record: order.get(record["key"], len(order)),
    )

    if not stage:
        raise ValueError("Figure 4 requires Stage-1 preflight records.")

    issues = np.asarray(
        [len(record["preflight_issues"]) for record in stage],
        dtype=int,
    )

    maximum = max(1, int(issues.max()))
    tick_step = 1.0 if maximum <= 5 else 2.0
    scale_max = max(
        4.0,
        float(nice_upper(maximum + 0.5, tick_step)),
    )

    style_ax(ax, grid="x")

    n_rows = len(stage)
    yy = np.arange(n_rows, dtype=float)[::-1]

    ax.set_xlim(-0.02 * scale_max, 1.285 * scale_max)
    ax.set_ylim(-0.55, n_rows - 0.45)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax.spines["bottom"].set_color(BORDER)
    ax.spines["bottom"].set_linewidth(0.75)

    ax.set_axisbelow(True)
    ax.grid(
        axis="x",
        color=GRID,
        linewidth=0.65,
        linestyle="-",
        zorder=0,
    )
    ax.grid(axis="y", visible=False)

    # The left rail extends through the model labels and category bands.
    row_transform = ax.get_yaxis_transform()

    for i, yi in enumerate(yy):
        if i % 2 == 1:
            ax.add_patch(
                Rectangle(
                    (-0.158, yi - 0.48),
                    1.158,
                    0.96,
                    transform=row_transform,
                    facecolor=COOL,
                    edgecolor="none",
                    alpha=0.68,
                    clip_on=False,
                    zorder=0,
                )
            )

    group_styles = {
        "H05": ("H05", "1:2 Divider", BLUE_TINT, OXFORD),
        "H06": ("H06", "90° Coupler", TEAL_TINT, DARK_TEAL),
    }

    for case, (case_label, device, tint, ink) in group_styles.items():
        group_y = [
            yi
            for yi, record in zip(yy, stage)
            if record["key"].split("_", 1)[0] == case
        ]

        if not group_y:
            continue

        bottom = min(group_y) - 0.475
        top = max(group_y) + 0.475
        middle = (bottom + top) / 2.0

        ax.add_patch(
            Rectangle(
                (-0.286, bottom),
                0.112,
                top - bottom,
                transform=row_transform,
                facecolor=tint,
                edgecolor="none",
                clip_on=False,
                zorder=1,
            )
        )

        ax.plot(
            [-0.286, -0.286],
            [bottom, top],
            transform=row_transform,
            color=ink,
            linewidth=2.0,
            solid_capstyle="butt",
            clip_on=False,
            zorder=3,
        )

        ax.text(
            -0.232,
            middle,
            f"{case_label} ({device})",
            transform=row_transform,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=ink,
            clip_on=False,
            zorder=5,
        )

    for i in range(1, n_rows):
        previous_case = stage[i - 1]["key"].split("_", 1)[0]
        current_case = stage[i]["key"].split("_", 1)[0]

        if previous_case != current_case:
            divider = (yy[i - 1] + yy[i]) / 2.0

            ax.plot(
                [-0.286, 1.0],
                [divider, divider],
                transform=row_transform,
                color=SLATE,
                linewidth=1.05,
                alpha=0.78,
                solid_capstyle="butt",
                clip_on=False,
                zorder=5,
            )

    # Keep the badge column visually independent of the quantitative scale.
    badge_divider = 0.836

    ax.plot(
        [badge_divider, badge_divider],
        [-0.48, n_rows - 0.52],
        transform=row_transform,
        color=SOFT_BORDER,
        linewidth=0.85,
        solid_capstyle="butt",
        zorder=2,
    )

    ax.axvline(
        0.0,
        color=BORDER,
        linewidth=0.8,
        zorder=2,
    )

    for yi, issue, record in zip(yy, issues, stage):
        _, color = stage_category(record)

        if record["preflight_passed"]:
            ax.scatter(
                [0.0],
                [yi],
                s=40,
                marker="o",
                facecolor=TEAL,
                edgecolor=WHITE,
                linewidth=0.95,
                clip_on=False,
                zorder=5,
            )

            ax.text(
                0.047 * scale_max,
                yi,
                "PASS",
                ha="left",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=DARK_TEAL,
                zorder=6,
            )

        else:
            if issue > 0:
                rounded_barh(
                    ax,
                    yi,
                    float(issue),
                    color=color,
                    linewidth=6.2,
                )

            ax.text(
                float(issue) + 0.035 * scale_max,
                yi,
                str(int(issue)),
                ha="left",
                va="center",
                fontsize=8.45,
                fontweight="bold",
                color=INK,
                zorder=6,
            )

        n_calls = int(record["rf_call_count"])
        active = n_calls > 0

        pill(
            ax,
            0.921,
            yi,
            f"tools: {n_calls}",
            transform=row_transform,
            fc=TEAL_TINT if active else COOL,
            ec="#82BDB1" if active else SOFT_BORDER,
            color=DARK_TEAL if active else SLATE,
            size=7.65,
            bold=active,
            ha="center",
            pad=0.29,
        )

    row_labels = []

    for record in stage:
        _, model, arm = record["key"].split("_", 2)
        model_label = {"opus": "Opus", "sol": "Sol"}.get(
            model, model.capitalize()
        )
        row_labels.append(f"{model_label}  {arm}")

    ax.set_yticks(yy)
    ax.set_yticklabels(row_labels, fontsize=8.15)

    ax.tick_params(
        axis="y",
        length=0,
        pad=7,
        colors=INK,
    )

    ax.set_xticks(
        np.arange(0.0, scale_max + 0.01, tick_step)
    )

    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))

    ax.tick_params(
        axis="x",
        length=3,
        pad=4,
        colors=SLATE,
        labelsize=7.8,
    )

    ax.set_xlabel(
        "Deterministic preflight issues",
        fontsize=8.6,
        labelpad=6,
    )

    ax.xaxis.set_label_coords(0.402, -0.125)

    panel_title(
        ax,
        "b",
        "Stage-1 geometry proposals",
        y=1.238,
    )

    ax.text(
        0.0,
        1.125,
        f"{n_rows} runs across H05 and H06",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.0,
        color=SLATE,
    )

    ax.text(
        0.921,
        1.055,
        "RF calls",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.65,
        fontweight="bold",
        color=SLATE,
    )

    ax.legend(
        handles=[
            dot_key("Pass", TEAL),
            dot_key("Port only", OCHRE),
            dot_key("Port + trace/RLC", TERRACOTTA),
            dot_key("Trace/RLC", CRIMSON),
        ],
        loc="upper center",
        bbox_to_anchor=(0.385, -0.196),
        ncol=4,
        frameon=False,
        borderaxespad=0.0,
        handlelength=0.95,
        handletextpad=0.42,
        columnspacing=1.15,
        fontsize=7.45,
    )


def make_fig_ablation_stage1(facts: dict) -> None:
    """Figure 4. Separate response outcomes, tool adoption and preflight."""
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "stixsans",
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.unicode_minus": True,
        }
    ):
        fig = plt.figure(figsize=(12.8, 5.35))

        ax_outcomes = fig.add_axes([0.043, 0.098, 0.433, 0.770])
        ax_stage = fig.add_axes([0.628, 0.222, 0.352, 0.569])

        _f4_ablation_panel(ax_outcomes, facts)
        _f4_stage_panel(ax_stage, facts)

        export_figure(fig, "fig_ablation_stage1")


def plot_arms(
    ax: Axes,
    rounds: np.ndarray,
    arm_a: np.ndarray,
    arm_b: np.ndarray,
) -> None:
    ax.plot(
        rounds,
        arm_a,
        color=SLATE,
        linestyle=DASH,
        linewidth=1.55,
        marker="o",
        markersize=5.1,
        markerfacecolor=WHITE,
        markeredgecolor=SLATE,
        markeredgewidth=1.2,
        zorder=4,
    )

    ax.plot(
        rounds,
        arm_b,
        color=TEAL,
        linestyle="-",
        linewidth=1.95,
        marker="s",
        markersize=5.1,
        markerfacecolor=TEAL,
        markeredgecolor=WHITE,
        markeredgewidth=0.75,
        zorder=5,
    )


def arm_legend(case: str) -> list[Line2D]:
    return [
        line_key(
            f"{case}_opus_A  ·  No tools",
            SLATE,
            ls=DASH,
            marker="o",
            hollow=True,
        ),
        line_key(
            f"{case}_opus_B  ·  Assisted",
            TEAL,
            marker="s",
        ),
    ]


def highlight_endpoint(
    ax: Axes,
    x: float,
    y: float,
    *,
    color: str = TEAL,
) -> None:
    ax.scatter(
        [x],
        [y],
        s=150,
        facecolor=color,
        edgecolor="none",
        alpha=0.13,
        zorder=6,
    )

    ax.scatter(
        [x],
        [y],
        s=58,
        facecolor=color,
        edgecolor=WHITE,
        linewidth=1.15,
        zorder=7,
    )


# ============================================================================
# Figure 5 — H06 closed-loop evolution
# ============================================================================

def make_fig_h06_evolution(
    facts: dict,
    h06: dict[int, Touchstone],
    metrics: dict[int, dict],
) -> None:
    group_a, group_b = iteration_groups(facts, "h06")

    rounds = np.arange(1, 5, dtype=float)

    a_imb = np.asarray(
        [r["imbalance_max_db"][0] for r in group_a],
        dtype=float,
    )
    b_imb = np.asarray(
        [r["imbalance_max_db"][0] for r in group_b],
        dtype=float,
    )

    a_iso = np.asarray(
        [r["S41_max_db"][0] for r in group_a],
        dtype=float,
    )
    b_iso = np.asarray(
        [r["S41_max_db"][0] for r in group_b],
        dtype=float,
    )

    imbalance_limit = 0.5
    isolation_limit = -18.0
    final_round = float(rounds[-1])

    with plt.rc_context({
        "font.family": "Arial",
        "font.weight": "normal",
        "mathtext.fontset": "stixsans",
    }):
        fig = plt.figure(figsize=(12.7, 5.25))

        ax_imb = fig.add_axes([0.077, 0.565, 0.350, 0.255])
        ax_iso = fig.add_axes([0.077, 0.178, 0.350, 0.275])
        ax_spec = fig.add_axes([0.533, 0.178, 0.445, 0.642])

        for ax in (ax_imb, ax_iso):
            style_ax(ax, grid="both")
            ax.set_xlim(0.84, 4.46)
            ax.set_xticks(rounds)
            ax.set_xticklabels([f"r{int(r)}" for r in rounds])

        # ------------------------------------------------------------------
        # (a) Closed-loop convergence — amplitude imbalance
        # ------------------------------------------------------------------
        ax_imb.set_ylim(
            0.0,
            max(
                2.0,
                nice_upper(
                    max(a_imb.max(), b_imb.max()) + 0.15,
                    0.25,
                ),
            ),
        )

        ax_imb.yaxis.set_major_locator(
            mticker.MultipleLocator(0.5)
        )
        ax_imb.yaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.1f")
        )

        pass_below(ax_imb, imbalance_limit)
        threshold(ax_imb, imbalance_limit)

        plot_arms(ax_imb, rounds, a_imb, b_imb)
        highlight_endpoint(ax_imb, final_round, b_imb[-1])

        ax_imb.set_ylabel("Max. imbalance (dB)")
        ax_imb.tick_params(
            axis="x",
            labelbottom=False,
            length=0,
        )

        panel_title(
            ax_imb,
            "a",
            "Closed-loop convergence",
            y=1.46,
        )

        ax_imb.legend(
            handles=arm_legend("H06"),
            loc="lower left",
            bbox_to_anchor=(0.0, 1.135),
            ncol=2,
            fontsize=7.45,
            columnspacing=1.0,
            handlelength=1.7,
            frameon=False,
        )

        # Keep the threshold label clear of the final-round marker.
        ax_imb.text(
            0.985,
            imbalance_limit,
            rf"$\leq {imbalance_limit:.1f}$ dB",
            transform=ax_imb.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=7.2,
            fontweight="normal",
            color=CRIMSON,
            bbox={
                "facecolor": WHITE,
                "edgecolor": "none",
                "pad": 1.1,
                "alpha": 0.95,
            },
            zorder=10,
        )

        # Align both outcome badges with the r4 data coordinate.
        # The short vertical leader explicitly links the imbalance badge
        # to its measured endpoint without covering either trajectory.
        ax_imb.annotate(
            f"r{int(final_round)} · {b_imb[-1]:.3f} dB",
            xy=(final_round, b_imb[-1]),
            xycoords="data",
            xytext=(final_round, -0.115),
            textcoords=ax_imb.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=7.65,
            fontweight="bold",
            color=DARK_TEAL,
            annotation_clip=False,
            clip_on=False,
            arrowprops={
                "arrowstyle": "-",
                "color": TEAL,
                "linewidth": 0.80,
                "shrinkA": 3.0,
                "shrinkB": 5.0,
                "connectionstyle": "arc3,rad=0",
            },
            bbox={
                "boxstyle": "round,pad=0.30,rounding_size=0.55",
                "facecolor": TEAL_TINT,
                "edgecolor": "#AED5CC",
                "linewidth": 0.65,
                "alpha": 1.0,
            },
            zorder=12,
        )

        # ------------------------------------------------------------------
        # (a) Closed-loop convergence — isolation
        # ------------------------------------------------------------------
        iso_min = min(float(a_iso.min()), float(b_iso.min()))
        iso_max = max(float(a_iso.max()), float(b_iso.max()))

        ax_iso.set_ylim(
            min(-20.0, float(np.floor(iso_min - 0.75))),
            max(-14.0, float(np.ceil(iso_max + 0.65))),
        )

        ax_iso.yaxis.set_major_locator(
            mticker.MultipleLocator(2.0)
        )

        pass_below(ax_iso, isolation_limit)
        threshold(ax_iso, isolation_limit)

        plot_arms(ax_iso, rounds, a_iso, b_iso)
        highlight_endpoint(ax_iso, final_round, b_iso[-1])

        ax_iso.set_ylabel(r"Max. $|S_{41}|$ (dB)")
        ax_iso.set_xlabel("Closed-loop HFSS round")

        ax_iso.text(
            0.985,
            isolation_limit,
            rf"$\leq {isolation_limit:.0f}$ dB",
            transform=ax_iso.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=7.2,
            fontweight="normal",
            color=CRIMSON,
            bbox={
                "facecolor": WHITE,
                "edgecolor": "none",
                "pad": 1.1,
                "alpha": 0.95,
            },
            zorder=10,
        )

        # Share the exact r4 horizontal anchor with the imbalance badge.
        pill(
            ax_iso,
            final_round,
            1.105,
            f"r{int(final_round)} · 7/7 PASS",
            transform=ax_iso.get_xaxis_transform(),
            fc=PASS_TINT,
            color=DARK_TEAL,
            ha="center",
            size=7.8,
        )

        # ------------------------------------------------------------------
        # (b) H06 assisted-arm isolation — measured HFSS spectra
        # ------------------------------------------------------------------
        style_ax(ax_spec, grid="both")

        curve_styles = {
            2: (SLATE, DASH, 1.55),
            3: (TERRACOTTA, DASH_DOT, 1.65),
            4: (TEAL, "-", 2.15),
        }

        ax_spec.set_xlim(3.396, 3.604)
        ax_spec.set_ylim(-27.4, -15.8)

        pass_below(ax_spec, isolation_limit, alpha=0.85)
        threshold(ax_spec, isolation_limit, lw=1.1)

        extrema = {}
        spectra = {}

        for r in (2, 3, 4):
            ts = h06[r]
            m = metrics[r]
            pb = m["pb"]

            fp = np.asarray(ts.frequency[pb], dtype=float)
            values = np.asarray(m["s41"][pb], dtype=float)

            spectra[r] = (fp, values)

            color, ls, lw = curve_styles[r]

            ax_spec.plot(
                fp,
                values,
                color=color,
                linestyle=ls,
                linewidth=lw,
                solid_capstyle="round",
                dash_capstyle="round",
                zorder=3 + r * 0.2,
            )

            idx = int(np.argmax(values))
            extrema[r] = (float(fp[idx]), float(values[idx]))

            ax_spec.scatter(
                [fp[idx]],
                [values[idx]],
                s=35 if r != 4 else 46,
                marker="o",
                facecolor=color,
                edgecolor=WHITE,
                linewidth=0.90,
                zorder=8,
            )

        ax_spec.set_xticks([3.40, 3.45, 3.50, 3.55, 3.60])
        ax_spec.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.2f")
        )
        ax_spec.yaxis.set_major_locator(
            mticker.MultipleLocator(2.0)
        )

        ax_spec.set_xlabel("Frequency (GHz)")
        ax_spec.set_ylabel(r"HFSS $|S_{41}|$ (dB)")

        panel_title(
            ax_spec,
            "b",
            "H06 assisted-arm isolation",
            y=1.185,
        )

        ax_spec.legend(
            handles=[
                line_key("r2  ·  6/7", SLATE, ls=DASH),
                line_key("r3  ·  6/7", TERRACOTTA, ls=DASH_DOT),
                line_key("r4  ·  7/7", TEAL, lw=2.15),
                line_key(
                    rf"${isolation_limit:.1f}$ dB limit",
                    CRIMSON,
                    ls=DASH,
                    lw=1.0,
                ),
            ],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.055),
            ncol=4,
            fontsize=7.45,
            columnspacing=1.05,
            handlelength=1.8,
            handletextpad=0.55,
            frameon=False,
        )

        r3x, r3y = extrema[3]
        r4x, r4y = extrema[4]
        margin = isolation_limit - r4y

        # Keep the r3 callout inside the tightened upper boundary.
        # Select the side opposite the measured maximum.
        xmid = 0.5 * sum(ax_spec.get_xlim())
        r3_on_right = r3x >= xmid

        ax_spec.annotate(
            f"r3: {minus(r3y)} dB",
            xy=(r3x, r3y),
            xycoords="data",
            xytext=(
                3.432 if r3_on_right else 3.568,
                -16.42,
            ),
            textcoords="data",
            ha="left" if r3_on_right else "right",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=TERRACOTTA,
            arrowprops={
                "arrowstyle": "-|>",
                "color": TERRACOTTA,
                "linewidth": 0.90,
                "mutation_scale": 8.0,
                "shrinkA": 3.0,
                "shrinkB": 4.5,
                "connectionstyle": (
                    "arc3,rad=0.08"
                    if r3_on_right
                    else "arc3,rad=-0.08"
                ),
            },
            bbox={
                "boxstyle": "round,pad=0.26,rounding_size=0.25",
                "facecolor": WHITE,
                "edgecolor": "none",
                "alpha": 0.97,
            },
            zorder=12,
        )

        # Find a clear interval below the measured spectra for the r4
        # callout. Account for the smaller vertical extent of this panel.
        ymin, _ = ax_spec.get_ylim()

        candidates = []

        for x0, x1, tx, align in (
            (3.403, 3.472, 3.408, "left"),
            (3.466, 3.534, 3.500, "center"),
            (3.528, 3.597, 3.592, "right"),
        ):
            local_values = []

            for fp, values in spectra.values():
                mask = (fp >= x0) & (fp <= x1)

                if np.any(mask):
                    local_values.append(float(np.min(values[mask])))

            if not local_values:
                continue

            local_min = min(local_values)

            # Reserve the bottom-right strip for the provenance label.
            lower_bound = ymin + (2.25 if align == "right" else 1.45)
            upper_bound = min(local_min - 1.15, isolation_limit - 2.0)

            clearance = upper_bound - lower_bound
            ty = max(lower_bound, min(-23.65, upper_bound))

            # Prefer a clear left-hand callout and a short leader.
            score = (
                clearance
                - 3.0 * abs(tx - r4x)
                + (0.30 if align == "left" else 0.0)
            )

            candidates.append((score, tx, ty, align))

        if candidates:
            _, callout_x, callout_y, callout_ha = max(
                candidates,
                key=lambda item: item[0],
            )
        else:
            callout_x = 3.408
            callout_y = ymin + 1.65
            callout_ha = "left"

        # Associate the geometry change directly with the measured r4
        # endpoint and its signed margin to the isolation requirement.
        ax_spec.annotate(
            f"r4: {minus(r4y)} dB\n"
            f"Margin  {margin:.3f} dB\n"
            r"$+0.1$ mm shunt_R",
            xy=(r4x, r4y),
            xycoords="data",
            xytext=(callout_x, callout_y),
            textcoords="data",
            ha=callout_ha,
            va="center",
            fontsize=7.85,
            fontweight="bold",
            linespacing=1.32,
            color=DARK_TEAL,
            arrowprops={
                "arrowstyle": "-|>",
                "color": TEAL,
                "linewidth": 0.95,
                "mutation_scale": 8.0,
                "shrinkA": 3.0,
                "shrinkB": 5.0,
                "connectionstyle": (
                    "arc3,rad=-0.16"
                    if callout_x <= r4x
                    else "arc3,rad=0.16"
                ),
            },
            bbox={
                "boxstyle": "round,pad=0.34,rounding_size=0.30",
                "facecolor": WHITE,
                "edgecolor": "#A8D5C9",
                "linewidth": 0.75,
                "alpha": 0.98,
            },
            zorder=12,
        )

        ax_spec.text(
            0.985,
            0.025,
            "HFSS native.s4p    ·    3.40–3.60 GHz",
            transform=ax_spec.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            fontweight="normal",
            color=SLATE,
            bbox={
                "facecolor": WHITE,
                "edgecolor": "none",
                "alpha": 0.92,
                "pad": 1.5,
            },
            zorder=9,
        )

        export_figure(fig, "fig_h06_evolution")


# ============================================================================
# Figure 6 — Flagship H06 round-4 showcase
# ============================================================================

def copper_geometry(layout: dict):
    """Construct the exact union of the supplied planar copper traces."""
    strips = []

    for trace in layout["traces"]:
        width = float(trace["width_mm"])

        if width <= 0.0:
            raise ValueError(f"Invalid width in {trace['name']}")

        poly = LineString(trace["points"]).buffer(
            width / 2.0,
            cap_style=2,
            join_style=2,
        )

        strips.append(poly)

    copper = unary_union(strips)

    assert not copper.is_empty
    assert copper.is_valid

    return copper


def shapely_polygon_path(polygon) -> MplPath:
    """Preserve interior rings when converting a copper polygon to PDF paths."""
    polygon = orient(polygon, sign=1.0)

    vertices = []
    codes = []

    for ring in [polygon.exterior, *polygon.interiors]:
        coordinates = np.asarray(ring.coords, dtype=float)

        vertices.extend(coordinates.tolist())

        codes.extend(
            [MplPath.MOVETO]
            + [MplPath.LINETO] * (len(coordinates) - 2)
            + [MplPath.CLOSEPOLY]
        )

    return MplPath(
        np.asarray(vertices, dtype=float),
        np.asarray(codes, dtype=np.uint8),
    )


def _iso_project(xy, z=0.0):
    """Orthographic isometric projection of PCB coordinates in millimetres."""
    xy = np.asarray(xy, dtype=float)
    x = xy[..., 0]
    y = xy[..., 1]

    return np.stack(
        (
            np.sqrt(3.0) * 0.5 * (x + y),
            0.5 * (y - x) + np.asarray(z, dtype=float),
        ),
        axis=-1,
    )


def _iso_face(
    ax,
    vertices,
    facecolor,
    edgecolor="none",
    linewidth=0.0,
    zorder=1.0,
    alpha=1.0,
):
    """Add a closed, fully vector-rendered projected face."""
    patch = mpatches.Polygon(
        np.asarray(vertices, dtype=float),
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        joinstyle="miter",
        antialiased=True,
        rasterized=False,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _iso_path(polygon, z):
    """Project a compound Shapely path while preserving interior winding."""
    polygon = orient(polygon, sign=1.0)
    path = shapely_polygon_path(polygon)

    return MplPath(
        _iso_project(path.vertices, z),
        path.codes,
    )


def _iso_walls(
    ax,
    polygons,
    z_bottom,
    z_top,
    light_color,
    dark_color,
    edgecolor,
    zorder,
    linewidth=0.18,
):
    """
    Render visible vertical walls in back-to-front order.

    The exterior is counterclockwise and all holes are clockwise. The same
    outward-normal test therefore handles exterior and interior walls.
    """
    walls = []

    for polygon in polygons:
        polygon = orient(polygon, sign=1.0)

        for ring in (polygon.exterior, *polygon.interiors):
            coords = np.asarray(ring.coords, dtype=float)[:, :2]

            for a, b in zip(coords[:-1], coords[1:]):
                delta = b - a
                length = float(np.linalg.norm(delta))

                if length < 1.0e-10:
                    continue

                dx, dy = delta

                # The camera looks from positive x and negative y.
                # For a consistently oriented ring, n_out = (dy, -dx).
                visibility = (dy + dx) / length

                if visibility <= 1.0e-10:
                    continue

                normal_x = dy / length
                normal_y = -dx / length

                color = (
                    dark_color
                    if normal_x > -normal_y
                    else light_color
                )

                vertices = np.vstack(
                    (
                        _iso_project(a, z_bottom),
                        _iso_project(b, z_bottom),
                        _iso_project(b, z_top),
                        _iso_project(a, z_top),
                    )
                )

                midpoint = 0.5 * (a + b)
                depth = float(midpoint[0] - midpoint[1])

                walls.append((depth, vertices, color))

    walls.sort(key=lambda item: item[0])

    count = max(len(walls), 1)

    for index, (_, vertices, color) in enumerate(walls):
        _iso_face(
            ax,
            vertices,
            facecolor=color,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder + 0.20 * index / count,
        )


def _iso_dimension(
    ax,
    start,
    end,
    offset,
    label,
    z,
    fontsize=7.0,
):
    """Draw a projected dimension with extension lines and filled arrowheads."""
    p = _iso_project(start, z)
    q = _iso_project(end, z)

    direction = q - p
    length = float(np.linalg.norm(direction))

    if length < 1.0e-10:
        return

    direction /= length

    normal = np.array(
        [-direction[1], direction[0]],
        dtype=float,
    )

    normal *= np.sign(offset)
    distance = abs(offset)

    a = p + normal * distance
    b = q + normal * distance

    for source, target in ((p, a), (q, b)):
        points = np.vstack(
            (
                source + 0.65 * normal,
                target + 0.75 * normal,
            )
        )

        ax.plot(
            points[:, 0],
            points[:, 1],
            color="#A3ADB3",
            linewidth=0.52,
            solid_capstyle="butt",
            zorder=11,
        )

    ax.add_patch(
        FancyArrowPatch(
            posA=a,
            posB=b,
            arrowstyle="<|-|>",
            mutation_scale=5.6,
            linewidth=0.68,
            color=SLATE,
            shrinkA=0.0,
            shrinkB=0.0,
            joinstyle="miter",
            capstyle="butt",
            rasterized=False,
            zorder=12,
        )
    )

    angle = float(
        np.degrees(np.arctan2(direction[1], direction[0]))
    )

    if angle > 90.0:
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0

    midpoint = 0.5 * (a + b)

    ax.text(
        midpoint[0],
        midpoint[1],
        label,
        ha="center",
        va="center",
        rotation=angle,
        rotation_mode="anchor",
        fontsize=fontsize,
        fontweight="normal",
        color=INK,
        bbox={
            "boxstyle": "square,pad=0.16",
            "facecolor": WHITE,
            "edgecolor": "none",
        },
        zorder=13,
    )


def _iso_leader(
    ax,
    anchor,
    elbow,
    end,
    color=SLATE,
    dotcolor=None,
    zorder=16,
):
    """Draw a fine two-segment leader with a small registration dot."""
    points = np.asarray([anchor, elbow, end], dtype=float)

    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        linewidth=0.62,
        solid_capstyle="round",
        solid_joinstyle="round",
        rasterized=False,
        zorder=zorder,
    )

    ax.plot(
        anchor[0],
        anchor[1],
        marker="o",
        markersize=2.8,
        markerfacecolor=dotcolor if dotcolor is not None else color,
        markeredgecolor=WHITE,
        markeredgewidth=0.42,
        linestyle="none",
        rasterized=False,
        zorder=zorder + 0.1,
    )


def _iso_stub_anchor(copper, board, stub_width):
    """
    Locate a real copper point on the upper output-arm stub region.

    Probe the exact copper union away from the branch-line loop and feed
    edges. Every returned anchor is taken from a copper intersection.
    """
    x0, y0, x1, y1 = np.asarray(board, dtype=float)
    width = x1 - x0
    height = y1 - y0

    candidates = []

    for x in np.linspace(x0 + 0.42 * width, x0 + 0.90 * width, 121):
        probe = LineString(
            [
                (x, y0 + 0.52 * height),
                (x, y1),
            ]
        )

        intersection = copper.intersection(probe)

        if intersection.is_empty:
            continue

        pieces = (
            list(intersection.geoms)
            if hasattr(intersection, "geoms")
            else [intersection]
        )

        for piece in pieces:
            if piece.geom_type != "LineString" or piece.is_empty:
                continue

            if piece.length < 0.35 * stub_width:
                continue

            coordinates = np.asarray(piece.coords, dtype=float)
            lower = float(coordinates[:, 1].min())
            upper = float(coordinates[:, 1].max())

            y = upper - min(
                0.45 * stub_width,
                0.5 * (upper - lower),
            )

            score = (
                upper
                - 0.035 * abs(x - (x0 + 0.67 * width))
            )

            candidates.append((score, x, y))

    if candidates:
        _, x, y = max(candidates, key=lambda item: item[0])
        return np.array([x, y], dtype=float)

    representative = copper.representative_point()

    return np.array(
        [representative.x, representative.y],
        dtype=float,
    )


def _iso_port(
    ax,
    port,
    board,
    z_bottom,
    z_top,
):
    """
    Draw an edge-launch marker using the exact port centre and aperture.

    The small outward extrusion is a graphical port marker. It does not
    modify the physical copper union or the reference-plane coordinates.
    """
    from shapely.geometry import Polygon

    x0, y0, x1, y1 = np.asarray(board, dtype=float)

    x = float(port["x"])
    y = float(port["y"])
    width = float(port["width"])

    centre = np.array([x, y], dtype=float)

    if port["axis"].upper() == "X":
        tangent = np.array([0.0, 1.0])
        outward = np.array(
            [-1.0 if x < 0.5 * (x0 + x1) else 1.0, 0.0]
        )
    else:
        tangent = np.array([1.0, 0.0])
        outward = np.array(
            [0.0, -1.0 if y < 0.5 * (y0 + y1) else 1.0]
        )

    aperture_a = centre - 0.5 * width * tangent
    aperture_b = centre + 0.5 * width * tangent

    launch_depth = 1.15

    footprint = orient(
        Polygon(
            [
                aperture_a,
                aperture_b,
                aperture_b + launch_depth * outward,
                aperture_a + launch_depth * outward,
            ]
        ),
        sign=1.0,
    )

    _iso_walls(
        ax,
        [footprint],
        z_bottom,
        z_top,
        light_color="#AA3041",
        dark_color="#802333",
        edgecolor="#792032",
        linewidth=0.30,
        zorder=9.0,
    )

    ax.add_patch(
        PathPatch(
            _iso_path(footprint, z_top),
            facecolor=CRIMSON,
            edgecolor="#8B2738",
            linewidth=0.52,
            joinstyle="miter",
            antialiased=True,
            rasterized=False,
            zorder=9.5,
        )
    )

    # The bright line marks the exact electromagnetic reference plane.
    aperture = _iso_project(
        np.vstack((aperture_a, aperture_b)),
        z_top,
    )

    ax.plot(
        aperture[:, 0],
        aperture[:, 1],
        color="#F4A4A9",
        linewidth=0.75,
        solid_capstyle="butt",
        zorder=9.7,
    )

    projected_centre = _iso_project(
        centre + launch_depth * outward,
        z_top,
    )

    projected_outward = (
        _iso_project(centre + outward, z_top)
        - _iso_project(centre, z_top)
    )

    projected_outward /= np.linalg.norm(projected_outward)

    text_position = projected_centre + 1.65 * projected_outward

    ax.text(
        text_position[0],
        text_position[1],
        port["name"],
        ha="left" if projected_outward[0] > 0 else "right",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=CRIMSON,
        bbox={
            "boxstyle": "square,pad=0.08",
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.94,
        },
        zorder=18,
    )


def draw_layout(
    ax: Axes,
    layout: dict,
) -> None:
    """
    Vector isometric rendering of the H06_opus_B round-4 fabrication layout.

    All in-plane copper geometry comes directly from copper_geometry(layout).
    Only the vertical stack is visually exaggerated for publication clarity.
    """
    from shapely.geometry import Polygon

    board = np.asarray(layout["board_mm"], dtype=float)
    x0, y0, x1, y1 = board

    board_width = x1 - x0
    board_height = y1 - y0

    copper = copper_geometry(layout)

    if copper.geom_type == "Polygon":
        polygons = [orient(copper, sign=1.0)]
    elif copper.geom_type == "MultiPolygon":
        polygons = [
            orient(polygon, sign=1.0)
            for polygon in copper.geoms
        ]
    else:
        raise ValueError(
            f"Unexpected copper geometry type: {copper.geom_type}"
        )

    traces = {trace["name"]: trace for trace in layout["traces"]}
    ports = {port["name"]: port for port in layout["ports"]}

    series_width = float(traces["series_top"]["width_mm"])
    shunt_width = float(traces["shunt_R"]["width_mm"])

    stubs = [
        trace
        for trace in layout["traces"]
        if trace["name"].startswith("stub")
    ]

    if not stubs:
        raise ValueError("The H06 round-4 layout contains no stub traces.")

    stub_width = float(stubs[0]["width_mm"])

    # Display elevations in projected drawing units.
    # The dielectric's physical thickness is 0.762 mm.
    z_ground_bottom = -0.05
    z_ground_top = 0.0
    z_dielectric = 2.80
    z_copper = z_dielectric + 0.56
    z_port = z_copper + 0.40

    corners = np.array(
        [
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
        ],
        dtype=float,
    )

    substrate = orient(Polygon(corners), sign=1.0)

    top = _iso_project(corners, z_dielectric)
    bottom = _iso_project(corners, z_ground_bottom)

    u_min = float(top[:, 0].min())
    u_max = float(top[:, 0].max())
    v_min = float(bottom[:, 1].min())
    v_max = float(top[:, 1].max())

    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("C")
    ax.set_xlim(u_min - 6.6, u_max + 6.6)
    ax.set_ylim(v_min - 8.0, v_max + 7.5)
    ax.axis("off")

    # ------------------------------------------------------------------
    # 1. Restrained contact shadow, entirely vector based
    # ------------------------------------------------------------------

    silhouette = np.vstack(
        (
            top[0],
            top[3],
            top[2],
            bottom[2],
            bottom[1],
            bottom[0],
        )
    )

    for displacement, color, opacity in (
        ((0.85, -1.10), "#A4A09A", 0.095),
        ((0.48, -0.68), "#918B82", 0.110),
        ((0.20, -0.32), "#827C71", 0.105),
    ):
        _iso_face(
            ax,
            silhouette + np.asarray(displacement),
            facecolor=color,
            alpha=opacity,
            zorder=0.2,
        )

    # ------------------------------------------------------------------
    # 2. Continuous bottom ground plane
    # ------------------------------------------------------------------

    _iso_face(
        ax,
        _iso_project(corners, z_ground_bottom),
        facecolor="#8B5A2B",
        edgecolor="#6E441E",
        linewidth=0.55,
        zorder=1.0,
    )

    _iso_walls(
        ax,
        [substrate],
        z_ground_bottom,
        z_ground_top,
        light_color="#8B5A2B",
        dark_color="#6E441E",
        edgecolor="#6E441E",
        linewidth=0.68,
        zorder=1.2,
    )

    # ------------------------------------------------------------------
    # 3. RO4350B dielectric body and precision-cut perimeter
    # ------------------------------------------------------------------

    _iso_walls(
        ax,
        [substrate],
        z_ground_top,
        z_dielectric,
        light_color="#DFD9CC",
        dark_color="#CCC4B4",
        edgecolor="#AFA694",
        linewidth=0.48,
        zorder=2.0,
    )

    # A fine copper edge remains visible along the two front faces.
    for start, end in (
        (corners[0], corners[1]),
        (corners[1], corners[2]),
    ):
        ground_edge = _iso_project(
            np.vstack((start, end)),
            z_ground_bottom,
        )

        ax.plot(
            ground_edge[:, 0],
            ground_edge[:, 1],
            color="#80502A",
            linewidth=0.78,
            solid_capstyle="butt",
            zorder=2.4,
        )

    _iso_face(
        ax,
        top,
        facecolor=SUBSTRATE,
        edgecolor="#B6AE9F",
        linewidth=0.68,
        zorder=3.0,
    )

    # The 10 mm grid is constructed in physical board coordinates.
    for x in np.arange(x0 + 10.0, x1 - 1.0e-8, 10.0):
        segment = _iso_project(
            np.array([[x, y0], [x, y1]]),
            z_dielectric,
        )

        ax.plot(
            segment[:, 0],
            segment[:, 1],
            color="#D8D2C6",
            linewidth=0.38,
            alpha=0.76,
            solid_capstyle="butt",
            zorder=3.2,
        )

    for y in np.arange(y0 + 10.0, y1 - 1.0e-8, 10.0):
        segment = _iso_project(
            np.array([[x0, y], [x1, y]]),
            z_dielectric,
        )

        ax.plot(
            segment[:, 0],
            segment[:, 1],
            color="#D8D2C6",
            linewidth=0.38,
            alpha=0.76,
            solid_capstyle="butt",
            zorder=3.2,
        )

    # Fine front-edge highlights distinguish the laminate from the ground.
    for start, end in (
        (corners[0], corners[1]),
        (corners[1], corners[2]),
    ):
        rim = _iso_project(
            np.vstack((start, end)),
            z_dielectric,
        )

        ax.plot(
            rim[:, 0],
            rim[:, 1],
            color="#FFFDF8",
            linewidth=0.68,
            solid_capstyle="butt",
            zorder=3.4,
        )

    # ------------------------------------------------------------------
    # 4. Exact copper union, including every interior loop and void
    # ------------------------------------------------------------------

    for polygon in polygons:
        ax.add_patch(
            PathPatch(
                _iso_path(polygon, z_dielectric + 0.015),
                facecolor="#79512D",
                edgecolor="none",
                alpha=0.16,
                antialiased=True,
                rasterized=False,
                zorder=4.0,
            )
        )

    _iso_walls(
        ax,
        polygons,
        z_dielectric,
        z_copper,
        light_color="#9A5D20",
        dark_color="#7C4718",
        edgecolor="#754317",
        linewidth=0.22,
        zorder=5.0,
    )

    for polygon in polygons:
        copper_path = _iso_path(polygon, z_copper)

        copper_patch = PathPatch(
            copper_path,
            facecolor=COPPER,
            edgecolor="none",
            linewidth=0.0,
            joinstyle="miter",
            capstyle="butt",
            antialiased=True,
            rasterized=False,
            zorder=6.0,
        )

        ax.add_patch(copper_patch)

        # A restrained directional metallic sheen is clipped to the exact
        # compound path. No image, triangulation or raster gradient is used.
        vertices = copper_path.vertices
        left = float(vertices[:, 0].min())
        right = float(vertices[:, 0].max())
        low = float(vertices[:, 1].min())
        high = float(vertices[:, 1].max())

        span = max(right - left, 1.0)
        height = max(high - low, 1.0)

        bands = 36
        slope = 0.24

        for index in range(bands):
            t0 = index / bands
            t1 = (index + 1) / bands
            t = 0.5 * (t0 + t1)

            band_left = left - slope * height + t0 * (
                span + 2.0 * slope * height
            )
            band_right = left - slope * height + t1 * (
                span + 2.0 * slope * height
            )

            intensity = (
                0.025
                + 0.105 * np.exp(-((t - 0.34) / 0.21) ** 2)
                + 0.035 * np.exp(-((t - 0.79) / 0.15) ** 2)
            )

            band = _iso_face(
                ax,
                [
                    [band_left, low - 0.1],
                    [band_right, low - 0.1],
                    [band_right + slope * height, high + 0.1],
                    [band_left + slope * height, high + 0.1],
                ],
                facecolor="#FFE2AB",
                alpha=float(intensity),
                zorder=6.2,
            )

            band.set_clip_path(copper_patch)

        # A single compound outline retains exact ring boundaries in PDF.
        ax.add_patch(
            PathPatch(
                copper_path,
                facecolor="none",
                edgecolor="#6E3E14",
                linewidth=0.58,
                joinstyle="miter",
                capstyle="butt",
                antialiased=True,
                rasterized=False,
                zorder=6.6,
            )
        )

        # Directional edge glints are drawn only on the illuminated edges.
        for ring in (polygon.exterior, *polygon.interiors):
            coords = np.asarray(ring.coords, dtype=float)[:, :2]

            for a, b in zip(coords[:-1], coords[1:]):
                delta = b - a
                length = float(np.linalg.norm(delta))

                if length < 0.30:
                    continue

                dx, dy = delta

                if (dx + dy) / length >= -0.30:
                    continue

                inward = np.array([-dy, dx]) / length
                inset = 0.085 * inward

                highlight = _iso_project(
                    np.vstack((a + inset, b + inset)),
                    z_copper,
                )

                line, = ax.plot(
                    highlight[:, 0],
                    highlight[:, 1],
                    color="#F5C27E",
                    linewidth=0.40,
                    alpha=0.88,
                    solid_capstyle="butt",
                    zorder=6.8,
                )

                line.set_clip_path(copper_patch)

    # ------------------------------------------------------------------
    # 5. Exact-width edge-launch reference planes
    # ------------------------------------------------------------------

    for name in ("P1", "P2", "P3", "P4"):
        _iso_port(
            ax,
            ports[name],
            board,
            z_bottom=z_dielectric,
            z_top=z_port,
        )

    # ------------------------------------------------------------------
    # 6. Projected physical dimensions, parallel to the corresponding edges
    # ------------------------------------------------------------------

    _iso_dimension(
        ax,
        start=(x0, y0),
        end=(x1, y0),
        offset=-4.15,
        label=f"{board_width:g} mm",
        z=z_ground_bottom,
    )

    _iso_dimension(
        ax,
        start=(x1, y0),
        end=(x1, y1),
        offset=-4.15,
        label=f"{board_height:g} mm",
        z=z_ground_bottom,
    )

    # ------------------------------------------------------------------
    # 7. Structural callouts in the unoccupied isometric margins
    # ------------------------------------------------------------------

    series_anchor = _iso_project(
        (10.8, 33.10),
        z_copper,
    )

    shunt_anchor = _iso_project(
        (18.25, 25.0),
        z_copper,
    )

    stub_anchor = _iso_project(
        _iso_stub_anchor(copper, board, stub_width),
        z_copper,
    )

    # Upper-left rail for the series branch.
    series_rail_y = v_max + 1.45
    series_text_x = u_min + 0.10

    _iso_leader(
        ax,
        anchor=series_anchor,
        elbow=(series_anchor[0] - 4.0, series_rail_y),
        end=(series_text_x, series_rail_y),
        color=SLATE,
        dotcolor="#754317",
    )

    ax.text(
        series_text_x,
        series_rail_y + 1.15,
        f"Series {series_width:.1f} mm",
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="normal",
        color=INK,
        zorder=17,
    )

    # Lower-left rail for the right-hand shunt branch.
    shunt_text_x = u_min - 2.3
    shunt_rail_y = v_min + 9.0

    _iso_leader(
        ax,
        anchor=shunt_anchor,
        elbow=(u_min + 15.0, shunt_rail_y),
        end=(shunt_text_x, shunt_rail_y),
        color=SLATE,
        dotcolor="#754317",
    )

    ax.text(
        shunt_text_x,
        shunt_rail_y - 1.0,
        f"Shunt {shunt_width:.1f} mm",
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="normal",
        color=INK,
        zorder=17,
    )

    # Upper-right rail for the output-arm open-stub design targets.
    stub_text_x = u_max + 3.4
    stub_rail_y = v_max - 5.5

    _iso_leader(
        ax,
        anchor=stub_anchor,
        elbow=(
            max(stub_anchor[0] + 3.5, u_max - 23.0),
            stub_rail_y,
        ),
        end=(stub_text_x, stub_rail_y),
        color=SLATE,
        dotcolor="#754317",
    )

    ax.text(
        stub_text_x,
        stub_rail_y + 5.15,
        f"Open stubs  ·  W = {stub_width:.1f} mm",
        ha="right",
        va="bottom",
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        zorder=17,
    )

    ax.text(
        stub_text_x,
        stub_rail_y + 1.05,
        "Targets  4.85 / 5.00 / 5.15 GHz",
        ha="right",
        va="bottom",
        fontsize=6.85,
        fontweight="normal",
        color=SLATE,
        zorder=17,
    )


def make_fig_h06_showcase(
    ts4: Touchstone,
    r4: dict,
    layout: dict,
) -> None:
    """
    Figure 6 — HFSS verification and fabrication geometry of H06_opus_B r4.

    Model: h06_opus_b_unit01_04.aedt
    Touchstone: native.s4p

    The supplied round-4 Touchstone data and metrics are used unchanged.
    """
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "bold",
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig = plt.figure(figsize=(13.6, 4.15), facecolor=WHITE)

        plot_bottom = 0.183
        plot_height = 0.592
        title_offset = 1.285
        title_y = plot_bottom + plot_height * title_offset

        ax1 = fig.add_axes([0.050, plot_bottom, 0.261, plot_height])
        ax2 = fig.add_axes([0.377, plot_bottom, 0.235, plot_height])
        ax3 = fig.add_axes([0.674, 0.067, 0.321, 0.755])

        f = np.asarray(ts4.frequency, dtype=float)
        pb = r4["pb"]
        fp = f[pb]

        # --------------------------------------------------------------
        # (a) Full-band HFSS response
        # --------------------------------------------------------------

        style_ax(ax1, grid="both")

        ax1.set_xlim(3.40, 5.20)

        full_values = np.concatenate(
            [
                np.asarray(r4["s21"], dtype=float),
                np.asarray(r4["s31"], dtype=float),
                np.asarray(r4["s11"], dtype=float),
                np.asarray(r4["s41"], dtype=float),
            ]
        )

        finite_values = full_values[np.isfinite(full_values)]

        if finite_values.size == 0:
            raise ValueError("The round-4 HFSS response has no finite samples.")

        ymin = min(
            -45.0,
            float(
                5.0 * np.floor((finite_values.min() - 1.0) / 5.0)
            ),
        )

        ax1.set_ylim(ymin, 1.0)

        ax1.axvspan(
            3.40,
            3.60,
            facecolor=PASS_TINT,
            edgecolor="none",
            zorder=0,
        )

        ax1.axvspan(
            4.80,
            5.20,
            facecolor=BLUE_TINT,
            edgecolor="none",
            zorder=0,
        )

        for low, high, value, color in (
            (3.40, 3.60, -16.0, OCHRE),
            (3.40, 3.60, -18.0, CRIMSON),
            (4.80, 5.20, -20.0, CRIMSON),
        ):
            ax1.plot(
                [low, high],
                [value, value],
                color=color,
                linestyle=DASH_FINE,
                linewidth=1.05,
                solid_capstyle="butt",
                dash_capstyle="butt",
                zorder=2,
            )

        curves = [
            ("s21", r"$|S_{21}|$", OXFORD, "-", 1.85),
            ("s31", r"$|S_{31}|$", TEAL, DASH, 1.75),
            ("s11", r"$|S_{11}|$", OCHRE, DASH_DOT, 1.30),
            ("s41", r"$|S_{41}|$", SLATE, (0, (1.3, 2.1)), 1.55),
        ]

        handles = []

        for key, label, color, linestyle, linewidth in curves:
            ax1.plot(
                f,
                r4[key],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=4,
            )

            handles.append(
                line_key(
                    label,
                    color,
                    ls=linestyle,
                    lw=linewidth,
                )
            )

        ax1.set_xticks([3.4, 3.8, 4.2, 4.6, 5.0, 5.2])

        ax1.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.1f")
        )

        ax1.yaxis.set_major_locator(
            mticker.MaxNLocator(
                nbins=6,
                steps=[1, 2, 5, 10],
            )
        )

        ax1.set_xlabel("Frequency (GHz)", labelpad=3.0)
        ax1.set_ylabel("Magnitude (dB)", labelpad=4.0)

        panel_title(
            ax1,
            "a",
            "Full-band HFSS response",
            y=title_offset,
            size=9.7,
        )

        ax1.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.125),
            borderaxespad=0.0,
            borderpad=0.0,
            frameon=False,
            ncol=4,
            fontsize=7.8,
            handlelength=1.65,
            columnspacing=1.0,
            handletextpad=0.35,
        )

        ax1.text(
            0.0,
            1.027,
            "Pass  3.40–3.60",
            transform=ax1.transAxes,
            fontsize=7.1,
            fontweight="normal",
            color=TEAL,
            ha="left",
            va="bottom",
        )

        ax1.text(
            1.0,
            1.027,
            r"Stop  4.80–5.20 GHz  ($\leq -20$ dB)",
            transform=ax1.transAxes,
            fontsize=7.1,
            fontweight="normal",
            color=OXFORD,
            ha="right",
            va="bottom",
        )

        ax1.text(
            0.5,
            -0.253,
            r"Passband limits   $|S_{11}|\leq -16$ dB"
            r"    $|S_{41}|\leq -18$ dB",
            transform=ax1.transAxes,
            ha="center",
            va="top",
            fontsize=7.25,
            fontweight="normal",
            color=SLATE,
        )

        # --------------------------------------------------------------
        # (b) Passband balance, excess loss and quadrature phase
        # --------------------------------------------------------------

        style_ax(ax2, grid="both")

        ax2.set_xlim(3.40, 3.60)
        ax2.set_ylim(0.0, 1.0)

        ax2.set_xticks([3.40, 3.45, 3.50, 3.55, 3.60])

        ax2.xaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.2f")
        )

        ax2.yaxis.set_major_locator(
            mticker.MultipleLocator(0.2)
        )

        ax2.yaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.1f")
        )

        ax_phase = ax2.twinx()

        # The asymmetric phase range separates the 90-degree measurement
        # from the 0.5 dB limit and the 95-degree boundary from 0.8 dB.
        phase_min = 81.0
        phase_max = 96.0

        ax_phase.set_ylim(phase_min, phase_max)
        ax_phase.set_yticks([81, 85, 90, 95])

        for spine in ("top", "left", "bottom"):
            ax_phase.spines[spine].set_visible(False)

        ax_phase.spines["right"].set_visible(True)
        ax_phase.spines["right"].set_linewidth(0.72)
        ax_phase.spines["right"].set_color("#C8A47C")

        ax_phase.tick_params(
            axis="y",
            colors=OCHRE,
            labelsize=7.7,
            width=0.65,
            length=2.7,
            pad=3.0,
        )

        ax_phase.grid(False)
        ax_phase.patch.set_visible(False)

        # Keep every tolerance fill and limit beneath the HFSS curves.
        phase_lower = (85.0 - phase_min) / (phase_max - phase_min)
        phase_upper = (95.0 - phase_min) / (phase_max - phase_min)

        ax2.axhspan(
            phase_lower,
            phase_upper,
            facecolor="#FCF7EF",
            edgecolor="none",
            alpha=0.78,
            zorder=0,
        )

        for phase_limit in (85.0, 95.0):
            mapped_limit = (
                (phase_limit - phase_min)
                / (phase_max - phase_min)
            )

            ax2.axhline(
                mapped_limit,
                color=OCHRE,
                linestyle=(0, (2.5, 2.5)),
                linewidth=0.93,
                dash_capstyle="butt",
                alpha=0.85,
                zorder=2.0,
            )

        # Both magnitude limits use their corresponding measurement color.
        # The short, regular dashes distinguish limits from measured curves.
        for value, color in (
            (0.5, OXFORD),
            (0.8, TEAL),
        ):
            ax2.axhline(
                value,
                color=color,
                linestyle=(0, (4.2, 2.6)),
                linewidth=1.12,
                dash_capstyle="butt",
                alpha=0.92,
                zorder=2.5,
            )

        # Direct labels sit just above their associated specification lines.
        for value, label, color in (
            (0.5, r"Imbalance $\leq 0.5$ dB", OXFORD),
            (0.8, r"Excess loss $\leq 0.8$ dB", TEAL),
        ):
            ax2.annotate(
                label,
                xy=(3.596, value),
                xytext=(0.0, 2.4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=7.0,
                fontweight="normal",
                color=color,
                bbox={
                    "boxstyle": "square,pad=0.09",
                    "facecolor": "#FCF7EF",
                    "edgecolor": "none",
                    "alpha": 0.96,
                },
                zorder=4.0,
            )

        ax2.plot(
            fp,
            np.asarray(r4["imbalance"])[pb],
            color=OXFORD,
            linewidth=1.85,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5,
        )

        ax2.plot(
            fp,
            np.asarray(r4["excess_loss"])[pb],
            color=TEAL,
            linestyle=DASH,
            linewidth=1.90,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5,
        )

        ax_phase.plot(
            fp,
            np.asarray(r4["phase"])[pb],
            color=OCHRE,
            linewidth=1.65,
            linestyle=DASH_DOT,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=6,
        )

        ax2.set_xlabel("Frequency (GHz)", labelpad=3.0)
        ax2.set_ylabel("Imbalance and loss (dB)", labelpad=4.0)

        ax_phase.set_ylabel(
            r"$\arg(S_{31}/S_{21})$ (deg)",
            color=OCHRE,
            fontsize=8.5,
            fontweight="normal",
            labelpad=4.0,
        )

        panel_title(
            ax2,
            "b",
            "Passband balance and phase",
            y=title_offset,
            size=9.7,
        )

        ax2.legend(
            handles=[
                line_key("Imbalance", OXFORD, lw=1.85),
                line_key("Excess loss", TEAL, ls=DASH, lw=1.90),
                line_key("Phase", OCHRE, ls=DASH_DOT, lw=1.65),
            ],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.125),
            borderaxespad=0.0,
            borderpad=0.0,
            frameon=False,
            ncol=3,
            fontsize=7.45,
            columnspacing=0.80,
            handlelength=1.50,
            handletextpad=0.35,
        )

        ax2.text(
            0.0,
            1.027,
            r"Quadrature target  $90^\circ\pm5^\circ$",
            transform=ax2.transAxes,
            ha="left",
            va="bottom",
            color=OCHRE,
            fontsize=7.2,
            fontweight="normal",
        )

        ax2.text(
            1.0,
            1.027,
            "Dashed lines = limits",
            transform=ax2.transAxes,
            ha="right",
            va="bottom",
            color=SLATE,
            fontsize=6.95,
            fontweight="normal",
        )

        # Preserve the measured round-4 maxima without rounding the source
        # data or replacing the results with the specification thresholds.
        ax2.text(
            0.5,
            -0.253,
            f"Maxima   {r4['imbalance_max']:.3f} dB"
            f"   /   {r4['excess_loss_max']:.3f} dB"
            f"   /   {r4['phase_error_max']:.3f}°",
            transform=ax2.transAxes,
            ha="center",
            va="top",
            fontsize=7.25,
            fontweight="normal",
            color=SLATE,
        )

        # --------------------------------------------------------------
        # (c) Isometric vector rendering of the round-4 PCB
        # --------------------------------------------------------------

        draw_layout(ax3, layout)

        fig.text(
            0.682,
            title_y,
            "(c)  Fabrication layout",
            ha="left",
            va="bottom",
            fontsize=9.7,
            fontweight="bold",
            color=INK,
        )

        fig.text(
            0.987,
            title_y + 0.001,
            "r4  ·  7/7 PASS",
            ha="right",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=DARK_TEAL,
            bbox={
                "boxstyle": "round,pad=0.30,rounding_size=0.24",
                "facecolor": PASS_TINT,
                "edgecolor": "#B8DCD3",
                "linewidth": 0.48,
            },
        )

        x0, y0, x1, y1 = np.asarray(
            layout["board_mm"],
            dtype=float,
        )

        fig.text(
            0.682,
            0.862,
            f"RO4350B  ·  {x1 - x0:g} × {y1 - y0:g} mm"
            "  ·  h = 0.762 mm",
            ha="left",
            va="center",
            fontsize=7.85,
            fontweight="normal",
            color=SLATE,
        )

        # A compact provenance rail ties the rendered PCB to the HFSS run.
        fig.text(
            0.835,
            0.046,
            "H06_opus_B  ·  h06_opus_b_unit01_04.aedt  ·  native.s4p",
            ha="center",
            va="center",
            fontsize=6.55,
            fontweight="normal",
            color=SLATE,
        )

        fig.text(
            0.835,
            0.020,
            "Vertical dimensions exaggerated for clarity",
            ha="center",
            va="center",
            fontsize=6.3,
            fontweight="normal",
            style="italic",
            color=SLATE,
        )

        export_figure(fig, "fig_h06_showcase")


# ============================================================================
# Figure 7 — H05 dual-band diagnosis
# ============================================================================

def measured_lower_bound(
    values: list[np.ndarray],
    *,
    default: float,
    step: float = 2.0,
) -> float:
    """Return a finite, outward-rounded lower bound for measured HFSS data."""
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("The lower-bound rounding step must be positive.")

    minima = []

    for values_i in values:
        array = np.asarray(values_i, dtype=float)
        finite = array[np.isfinite(array)]

        if finite.size:
            minima.append(float(finite.min()))

    if not minima:
        return float(default)

    padding = min(0.5, max(0.12, 0.65 * step))
    measured = step * np.floor((min(minima) - padding) / step)

    return min(float(default), float(measured))


def _f7_upper_bound(
    values: list[np.ndarray],
    *,
    default: float,
    step: float = 0.2,
    padding: float = 0.55,
) -> float:
    """Reserve a small amount of space above the highest HFSS sample."""
    maxima = []

    for values_i in values:
        array = np.asarray(values_i, dtype=float)
        finite = array[np.isfinite(array)]

        if finite.size:
            maxima.append(float(finite.max()))

    if not maxima:
        return float(default)

    measured = step * np.ceil((max(maxima) + padding) / step)

    return max(float(default), float(measured))


def _f7_band_samples(
    ts: Touchstone,
    metrics: dict,
    band: str,
    quantity: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the specified native HFSS samples without interpolation."""
    selection = metrics[band]

    frequency = np.asarray(ts.frequency, dtype=float)[selection]
    level = np.asarray(metrics[quantity], dtype=float)[selection]

    if frequency.shape != level.shape:
        raise ValueError(
            f"Inconsistent HFSS frequency and {quantity} arrays in {band}."
        )

    valid = np.isfinite(frequency) & np.isfinite(level)

    if not np.any(valid):
        raise ValueError(
            f"No finite HFSS samples for {quantity} in the {band} band."
        )

    # Preserve gaps in the exported sweep rather than joining across NaNs.
    frequency = np.where(valid, frequency, np.nan)
    level = np.where(valid, level, np.nan)

    return frequency, level


def _f7_limit_label(
    ax: Axes,
    level: float,
    label: str,
    color: str,
) -> None:
    """Attach a threshold label to the right-hand endpoint of its line."""
    ax.plot(
        [1.0, 1.020],
        [level, level],
        transform=ax.get_yaxis_transform(),
        color=color,
        linewidth=0.95,
        solid_capstyle="butt",
        clip_on=False,
        zorder=7,
    )

    ax.text(
        1.031,
        level,
        label,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=7.35,
        fontweight="bold",
        color=color,
        clip_on=False,
        zorder=8,
    )


def _f7_peak_label(
    ax: Axes,
    frequency: np.ndarray,
    level: np.ndarray,
    *,
    color: str,
    round_id: int,
    vertical_offset: float,
    horizontal_offset: float = 18.0,
) -> None:
    """Connect a direct annotation to an actual worst-band HFSS sample."""
    valid = np.isfinite(frequency) & np.isfinite(level)

    if not np.any(valid):
        return

    finite_indices = np.flatnonzero(valid)
    index = int(finite_indices[np.argmax(level[valid])])

    x = float(frequency[index])
    y = float(level[index])

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    x_fraction = (x - xmin) / (xmax - xmin)
    y_fraction = (y - ymin) / (ymax - ymin)

    direction = -1.0 if x_fraction >= 0.5 else 1.0
    dx = direction * horizontal_offset
    dy = vertical_offset

    if y_fraction > 0.83 and dy > 0.0:
        dy = -abs(dy)
    elif y_fraction < 0.17 and dy < 0.0:
        dy = abs(dy)

    ax.scatter(
        [x],
        [y],
        s=35,
        marker="o",
        facecolor=color,
        edgecolor=WHITE,
        linewidth=0.95,
        clip_on=False,
        zorder=8,
    )

    ax.annotate(
        f"r{round_id}  {minus(y, 2)} dB",
        xy=(x, y),
        xycoords="data",
        xytext=(dx, dy),
        textcoords="offset points",
        ha="right" if direction < 0 else "left",
        va="center",
        fontsize=7.65,
        fontweight="bold",
        color=color,
        annotation_clip=False,
        bbox={
            "boxstyle": "round,pad=0.18,rounding_size=0.15",
            "facecolor": WHITE,
            "edgecolor": "none",
            "alpha": 0.94,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "linewidth": 0.85,
            "shrinkA": 2.0,
            "shrinkB": 3.0,
            "connectionstyle": "arc3,rad=0.0",
        },
        zorder=10,
    )


def _f7_response_panels(
    ax_lo: Axes,
    ax_hi: Axes,
    h05: dict[int, Touchstone],
    m05: dict[int, dict],
) -> None:
    """Draw only the low- and high-band native HFSS Touchstone sweeps."""
    rounds = (1, 3)

    lo_rl = {
        r: _f7_band_samples(h05[r], m05[r], "lo", "worst_rl")
        for r in rounds
    }

    hi_rl = {
        r: _f7_band_samples(h05[r], m05[r], "hi", "worst_rl")
        for r in rounds
    }

    hi_s32 = {
        r: _f7_band_samples(h05[r], m05[r], "hi", "s32")
        for r in rounds
    }

    lo_curves = [lo_rl[r][1] for r in rounds]

    hi_curves = [
        curves[r][1]
        for curves in (hi_rl, hi_s32)
        for r in rounds
    ]

    for ax in (ax_lo, ax_hi):
        style_ax(ax, grid="both")

        ax.set_axisbelow(True)

        ax.grid(
            axis="both",
            color=GRID,
            linewidth=0.60,
            linestyle="-",
            zorder=1,
        )

        ax.tick_params(
            axis="both",
            labelsize=7.75,
            colors=SLATE,
            length=3.0,
            pad=4.0,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # These reference bounds retain the entire acceptance region near the
    # limits. More extreme measured samples expand the axes automatically.
    ax_lo.set_xlim(2.40, 2.50)
    ax_lo.set_ylim(
        measured_lower_bound(
            lo_curves,
            default=-15.8,
            step=0.2,
        ),
        _f7_upper_bound(
            lo_curves,
            default=-10.0,
            step=0.2,
            padding=0.50,
        ),
    )

    ax_hi.set_xlim(5.15, 5.35)
    ax_hi.set_ylim(
        measured_lower_bound(
            hi_curves,
            default=-20.2,
            step=0.2,
        ),
        _f7_upper_bound(
            hi_curves,
            default=-10.8,
            step=0.2,
            padding=0.65,
        ),
    )

    # Low-band acceptance region.
    ax_lo.axhspan(
        ax_lo.get_ylim()[0],
        -15.0,
        facecolor=PASS_TINT,
        edgecolor="none",
        zorder=0,
    )

    threshold(ax_lo, -15.0, color=SLATE, lw=1.0)

    # High-band acceptance regions are metric-specific. The lower zone
    # satisfies both amplitude ceilings, and the middle zone satisfies RL.
    ax_hi.axhspan(
        ax_hi.get_ylim()[0],
        -18.0,
        facecolor=PASS_TINT,
        edgecolor="none",
        zorder=0,
    )

    ax_hi.axhspan(
        -18.0,
        -15.0,
        facecolor="#F1F5F9",
        edgecolor="none",
        zorder=0,
    )

    threshold(ax_hi, -15.0, color=SLATE, lw=1.0)
    threshold(ax_hi, -18.0, color=CRIMSON, lw=1.05)

    # The label gutter lies outside the measurement domain so that labels
    # cannot obscure the sweep endpoints or imply an extended frequency span.
    _f7_limit_label(
        ax_lo,
        -15.0,
        rf"RL $\leq$ {minus(-15.0, 0)} dB",
        SLATE,
    )

    _f7_limit_label(
        ax_hi,
        -15.0,
        rf"RL $\leq$ {minus(-15.0, 0)} dB",
        SLATE,
    )

    _f7_limit_label(
        ax_hi,
        -18.0,
        rf"$|S_{{32}}| \leq$ {minus(-18.0, 0)} dB",
        CRIMSON,
    )

    rl_styles = {
        1: (TEAL, "-"),
        3: (TERRACOTTA, DASH),
    }

    s32_styles = {
        1: (OXFORD, "-"),
        3: (CRIMSON, DASH_DOT),
    }

    for r in rounds:
        color, linestyle = rl_styles[r]

        for ax, curves in ((ax_lo, lo_rl), (ax_hi, hi_rl)):
            frequency, level = curves[r]

            ax.plot(
                frequency,
                level,
                color=color,
                linestyle=linestyle,
                linewidth=1.90 if ax is ax_lo else 1.75,
                solid_capstyle="round",
                dash_capstyle="round",
                zorder=4,
            )

    for r in rounds:
        color, linestyle = s32_styles[r]
        frequency, level = hi_s32[r]

        ax_hi.plot(
            frequency,
            level,
            color=color,
            linestyle=linestyle,
            linewidth=1.85,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=5,
        )

    # Peaks are selected from native samples, including interior maxima.
    # Stagger the labels toward the interior of their respective bands.
    _f7_peak_label(
        ax_lo,
        *lo_rl[1],
        color=TEAL,
        round_id=1,
        vertical_offset=-15.0,
        horizontal_offset=22.0,
    )

    _f7_peak_label(
        ax_lo,
        *lo_rl[3],
        color=TERRACOTTA,
        round_id=3,
        vertical_offset=-11.0,
        horizontal_offset=17.0,
    )

    _f7_peak_label(
        ax_hi,
        *hi_s32[3],
        color=CRIMSON,
        round_id=3,
        vertical_offset=-14.0,
        horizontal_offset=20.0,
    )

    ax_lo.set_xticks([2.40, 2.425, 2.45, 2.475, 2.50])

    ax_lo.xaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda x, _: (
                f"{x:.2f}"
                if np.isclose(x * 100.0, round(x * 100.0))
                else f"{x:.3f}"
            )
        )
    )

    ax_hi.set_xticks([5.15, 5.20, 5.25, 5.30, 5.35])

    ax_hi.xaxis.set_major_formatter(
        mticker.FormatStrFormatter("%.2f")
    )

    lo_range = float(np.ptp(ax_lo.get_ylim()))
    hi_range = float(np.ptp(ax_hi.get_ylim()))

    ax_lo.yaxis.set_major_locator(
        mticker.MultipleLocator(1.0 if lo_range <= 7.0 else 2.0)
    )

    ax_hi.yaxis.set_major_locator(
        mticker.MultipleLocator(2.0 if hi_range <= 12.0 else 3.0)
    )

    for ax in (ax_lo, ax_hi):
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda value, _: minus(value, 0))
        )

    ax_lo.set_ylabel(
        "Worst-port RL (dB)",
        fontsize=8.6,
        labelpad=7,
    )

    ax_hi.set_ylabel(
        "High-band level (dB)",
        fontsize=8.6,
        labelpad=7,
    )

    ax_hi.set_xlabel(
        "Frequency (GHz)",
        fontsize=8.6,
        labelpad=6,
    )

    panel_title(
        ax_lo,
        "a",
        "H05 assisted-arm HFSS response",
        y=1.465,
    )

    ax_lo.legend(
        handles=[
            line_key("r1  RL", TEAL, lw=1.85),
            line_key("r3  RL", TERRACOTTA, ls=DASH, lw=1.85),
            line_key(r"r1  $|S_{32}|$", OXFORD, lw=1.85),
            line_key(
                r"r3  $|S_{32}|$",
                CRIMSON,
                ls=DASH_DOT,
                lw=1.85,
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.190),
        ncol=4,
        frameon=False,
        borderaxespad=0.0,
        borderpad=0.0,
        fontsize=7.65,
        handlelength=1.8,
        handletextpad=0.52,
        columnspacing=1.20,
    )

    subheading(
        ax_lo,
        "Low band  2.40–2.50 GHz",
        y=1.045,
        size=7.95,
    )

    subheading(
        ax_hi,
        "High band  5.15–5.35 GHz",
        y=1.060,
        size=7.95,
    )

    ax_hi.text(
        0.0,
        -0.365,
        "HFSS native.s3p exports  ·  Assisted arm  ·  Rounds 1 and 3",
        transform=ax_hi.transAxes,
        ha="left",
        va="center",
        fontsize=7.55,
        color=SLATE,
        clip_on=False,
    )


def _f7_hfss_groups(
    facts: dict,
) -> tuple[list[dict], list[dict]]:
    """Select and validate the six closed-loop HFSS round records."""
    records = facts["base_v2"]["h05_closed_loop_hfss"]["rounds"]

    checks = (
        "low_rl",
        "low_s32",
        "low_ratio",
        "low_ex",
        "high_rl",
        "high_s32",
        "high_ratio",
        "high_ex",
    )

    arms = {"A": [], "B": []}

    for record in records:
        group = str(record["group"]).strip()
        arm = group.rsplit("_", 1)[-1].upper()

        if arm not in arms:
            raise ValueError(f"Unrecognized H05 HFSS group {group!r}.")

        for check in checks:
            result = record[check]

            if len(result) != 2:
                raise ValueError(
                    f"Expected [value, pass_bool] for {group}, "
                    f"round {record['round']}, check {check}."
                )

            if not isinstance(result[1], (bool, np.bool_)):
                raise ValueError(
                    f"Invalid HFSS pass flag for {group}, "
                    f"round {record['round']}, check {check}."
                )

        observed_passes = sum(
            bool(record[check][1]) for check in checks
        )

        if observed_passes != int(record["passed_count"]):
            raise ValueError(
                f"Inconsistent HFSS passed_count for {group}, "
                f"round {record['round']}."
            )

        arms[arm].append(record)

    for arm, group in arms.items():
        group.sort(key=lambda record: int(record["round"]))

        if [int(record["round"]) for record in group] != [1, 2, 3]:
            raise ValueError(
                f"H05 arm {arm} requires exactly HFSS rounds 1, 2 and 3."
            )

    return arms["A"], arms["B"]


def _f7_progression_panel(
    ax: Axes,
    group_a: list[dict],
    group_b: list[dict],
) -> None:
    """Draw paired HFSS trajectories and expose exact ties at shared rounds."""
    rounds = np.asarray(
        [int(record["round"]) for record in group_a],
        dtype=float,
    )

    a_pass = np.asarray(
        [int(record["passed_count"]) for record in group_a],
        dtype=float,
    )

    b_pass = np.asarray(
        [int(record["passed_count"]) for record in group_b],
        dtype=float,
    )

    style_ax(ax, grid="y")

    ax.set_xlim(0.75, 3.27)
    ax.set_ylim(
        min(3.3, float(min(a_pass.min(), b_pass.min())) - 0.7),
        8.55,
    )

    ax.set_xticks(rounds)
    ax.set_xticklabels(
        [f"r{int(r)}" for r in rounds],
        fontsize=8.35,
        fontweight="bold",
    )

    first_tick = int(np.ceil(ax.get_ylim()[0]))
    ax.set_yticks(np.arange(first_tick, 9, dtype=int))

    ax.tick_params(
        axis="x",
        length=0,
        pad=5,
        colors=INK,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=5,
        colors=SLATE,
        labelsize=7.75,
    )

    ax.set_ylabel(
        "Passed checks (out of 8)",
        fontsize=8.6,
        labelpad=7,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.65,
        zorder=0,
    )

    ax.grid(axis="x", visible=False)

    panel_title(
        ax,
        "b",
        "Dual-arm progression and HFSS checks",
        y=1.465,
    )

    ax.legend(
        handles=arm_legend("H05"),
        loc="lower left",
        bbox_to_anchor=(0.0, 1.190),
        ncol=2,
        frameon=False,
        borderaxespad=0.0,
        borderpad=0.0,
        handlelength=2.0,
        handletextpad=0.55,
        columnspacing=1.25,
        fontsize=7.55,
    )

    subheading(
        ax,
        "Closed-loop HFSS iterations",
        y=1.045,
        size=7.95,
    )

    ax.axhspan(
        8.0,
        ax.get_ylim()[1],
        facecolor=PASS_TINT,
        edgecolor="none",
        zorder=0,
    )

    threshold(ax, 8.0, color=TEAL, lw=1.05)

    ax.text(
        0.982,
        8.22,
        "Full spec  8/8",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=7.65,
        fontweight="bold",
        color=DARK_TEAL,
        bbox={
            "boxstyle": "square,pad=0.12",
            "facecolor": PASS_TINT,
            "edgecolor": "none",
        },
        zorder=6,
    )

    # Plot the exact shared trajectory first. A wider dashed underlay keeps
    # the no-tools arm visible where both arms trace the same segment.
    for i in range(len(rounds) - 1):
        if (
            np.isclose(a_pass[i], b_pass[i])
            and np.isclose(a_pass[i + 1], b_pass[i + 1])
        ):
            ax.plot(
                rounds[i:i + 2],
                a_pass[i:i + 2],
                color=SLATE,
                linestyle=DASH,
                linewidth=3.6,
                alpha=0.82,
                zorder=3,
            )

    plot_arms(ax, rounds, a_pass, b_pass)

    for x, va, vb in zip(rounds, a_pass, b_pass):
        if np.isclose(va, vb):
            ax.scatter(
                [x],
                [va],
                s=94,
                marker="o",
                facecolor=WHITE,
                edgecolor=SLATE,
                linewidth=1.25,
                zorder=6,
            )

            ax.scatter(
                [x],
                [vb],
                s=30,
                marker="s",
                facecolor=TEAL,
                edgecolor=WHITE,
                linewidth=0.65,
                zorder=7,
            )

            ax.annotate(
                f"A = B  {int(va)}/8",
                xy=(x, va),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.7,
                fontweight="bold",
                color=INK,
                bbox={
                    "boxstyle": "round,pad=0.18,rounding_size=0.15",
                    "facecolor": WHITE,
                    "edgecolor": SOFT_BORDER,
                    "linewidth": 0.6,
                },
                zorder=9,
            )

        else:
            for arm, value, color, above in (
                ("A", va, SLATE, va > vb),
                ("B", vb, DARK_TEAL, vb > va),
            ):
                ax.annotate(
                    f"{arm}  {int(value)}/8",
                    xy=(x, value),
                    xytext=(0, 8 if above else -8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if above else "top",
                    fontsize=7.85,
                    fontweight="bold",
                    color=color,
                    bbox={
                        "boxstyle": "square,pad=0.12",
                        "facecolor": WHITE,
                        "edgecolor": "none",
                        "alpha": 0.94,
                    },
                    zorder=9,
                )


def _f7_checkmark(
    ax: Axes,
    x: float,
    y: float,
    *,
    color: str = DARK_TEAL,
) -> None:
    """Draw a vector checkmark independently of installed font glyphs."""
    ax.plot(
        [x - 0.105, x - 0.025, x + 0.125],
        [y + 0.005, y - 0.125, y + 0.145],
        color=color,
        linewidth=1.20,
        solid_joinstyle="round",
        solid_capstyle="round",
        zorder=5,
    )


def _f7_violation_text(value: float) -> str:
    """Format the reported HFSS check value with a typographic minus."""
    numeric = float(value)

    if not np.isfinite(numeric):
        raise ValueError("A failed HFSS check has no finite measured value.")

    return minus(numeric, 2)


def _f7_check_matrix(
    ax: Axes,
    group_a: list[dict],
    group_b: list[dict],
) -> None:
    """Draw six HFSS rounds against the eight recorded specification flags."""
    from matplotlib.patches import Rectangle

    columns = (
        ("low_rl", "RL"),
        ("low_s32", r"$|S_{32}|$"),
        ("low_ratio", r"$\Delta$Rat"),
        ("low_ex", "Ex"),
        ("high_rl", "RL"),
        ("high_s32", r"$|S_{32}|$"),
        ("high_ratio", r"$\Delta$Rat"),
        ("high_ex", "Ex"),
    )

    rows = [
        (arm, record)
        for arm, group in (("A", group_a), ("B", group_b))
        for record in group
    ]

    # All matrix elements use one coordinate system. The row-label margin,
    # physical band headers and inter-arm separator share the same grid.
    ax.set_xlim(-1.54, 8.0)
    ax.set_ylim(-0.12, 8.10)
    ax.set_axis_off()

    ax.text(
        -1.54,
        7.87,
        "Per-check HFSS results",
        ha="left",
        va="center",
        fontsize=8.85,
        fontweight="bold",
        color=INK,
    )

    # Compact legend uses the same mark and fill as the matrix cells.
    ax.add_patch(
        Rectangle(
            (4.16, 7.68),
            0.43,
            0.38,
            facecolor=TEAL_TINT,
            edgecolor="none",
            zorder=1,
        )
    )

    _f7_checkmark(ax, 4.375, 7.87)

    ax.text(
        4.70,
        7.87,
        "Pass",
        ha="left",
        va="center",
        fontsize=7.35,
        color=DARK_TEAL,
    )

    ax.add_patch(
        Rectangle(
            (5.72, 7.68),
            0.43,
            0.38,
            facecolor=FAIL_TINT,
            edgecolor="none",
            zorder=1,
        )
    )

    ax.text(
        6.25,
        7.87,
        "Fail (value)",
        ha="left",
        va="center",
        fontsize=7.35,
        color=CRIMSON,
    )

    for left, title, tint, ink in (
        (0.0, "Low band", BLUE_TINT, OXFORD),
        (4.0, "High band", COOL, INK),
    ):
        ax.add_patch(
            Rectangle(
                (left + 0.025, 6.935),
                3.950,
                0.575,
                facecolor=tint,
                edgecolor="none",
                zorder=1,
            )
        )

        ax.text(
            left + 2.0,
            7.2225,
            title,
            ha="center",
            va="center",
            fontsize=7.85,
            fontweight="bold",
            color=ink,
            zorder=3,
        )

    for col, (_, label) in enumerate(columns):
        ax.text(
            col + 0.5,
            6.555,
            label,
            ha="center",
            va="center",
            fontsize=7.65,
            fontweight="bold",
            color=INK,
            zorder=3,
        )

    ax.text(
        -1.50,
        6.555,
        "Arm / round",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=SLATE,
    )

    row_centers = (5.72, 4.72, 3.72, 2.50, 1.50, 0.50)
    tile_width = 0.950
    tile_height = 0.905

    for row_index, ((arm, record), y) in enumerate(
        zip(rows, row_centers)
    ):
        arm_color = SLATE if arm == "A" else DARK_TEAL
        arm_tint = COOL if arm == "A" else TEAL_TINT

        ax.add_patch(
            Rectangle(
                (-1.53, y - tile_height / 2.0),
                1.45,
                tile_height,
                facecolor=arm_tint,
                edgecolor="none",
                zorder=1,
            )
        )

        ax.text(
            -1.405,
            y,
            f"Arm {arm}",
            ha="left",
            va="center",
            fontsize=7.55,
            fontweight="bold",
            color=arm_color,
            zorder=3,
        )

        ax.text(
            -0.195,
            y,
            f"r{int(record['round'])}",
            ha="right",
            va="center",
            fontsize=7.55,
            color=arm_color,
            zorder=3,
        )

        for col, (key, _) in enumerate(columns):
            value, passed = record[key]
            x = col + 0.5

            facecolor = (
                (TEAL_TINT if row_index % 2 == 0 else PASS_TINT)
                if passed
                else FAIL_TINT
            )

            ax.add_patch(
                Rectangle(
                    (x - tile_width / 2.0, y - tile_height / 2.0),
                    tile_width,
                    tile_height,
                    facecolor=facecolor,
                    edgecolor="none",
                    zorder=1,
                )
            )

            if passed:
                _f7_checkmark(ax, x, y)

            else:
                ax.text(
                    x,
                    y,
                    _f7_violation_text(value),
                    ha="center",
                    va="center",
                    fontsize=7.55,
                    fontweight="bold",
                    color=CRIMSON,
                    zorder=5,
                )

    # Band and arm boundaries remain visible in grayscale reproduction.
    ax.plot(
        [4.0, 4.0],
        [0.035, 7.510],
        color=BORDER,
        linewidth=0.95,
        solid_capstyle="butt",
        zorder=6,
    )

    ax.plot(
        [-1.53, 8.0],
        [3.11, 3.11],
        color=SLATE,
        linewidth=0.85,
        alpha=0.80,
        solid_capstyle="butt",
        zorder=6,
    )

    ax.plot(
        [-1.53, 8.0],
        [6.235, 6.235],
        color=BORDER,
        linewidth=0.65,
        solid_capstyle="butt",
        zorder=6,
    )

    ax.text(
        0.0,
        -0.064,
        r"RL, $|S_{32}|$, $\Delta$Rat and Ex in dB"
        "  ·  Failed cells show measured values",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.15,
        color=SLATE,
        clip_on=False,
    )

    pill(
        ax,
        0.5,
        -0.186,
        "1D prescreen excluded per Rule G2",
        transform=ax.transAxes,
        fc=COOL,
        ec=SOFT_BORDER,
        color=SLATE,
        size=7.55,
        bold=False,
        pad=0.32,
    )


def make_fig_h05_diagnosis(
    facts: dict,
    h05: dict[int, Touchstone],
    m05: dict[int, dict],
) -> None:
    """Figure 7. Native HFSS responses, progression and check-level failures."""
    group_a, group_b = _f7_hfss_groups(facts)

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "stixsans",
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.unicode_minus": True,
        }
    ):
        fig = plt.figure(figsize=(13.2, 6.15))

        # The left-column gutter accommodates threshold labels outside the
        # RF axes. Both response plots retain their actual sweep domains.
        ax_lo = fig.add_axes([0.068, 0.566, 0.352, 0.267])
        ax_hi = fig.add_axes([0.068, 0.170, 0.352, 0.273])

        # The trajectory and matrix share a column and occupy complementary
        # vertical regions without detached endpoint summary cards.
        ax_round = fig.add_axes([0.574, 0.566, 0.405, 0.267])
        ax_matrix = fig.add_axes([0.535, 0.119, 0.444, 0.371])

        _f7_response_panels(ax_lo, ax_hi, h05, m05)
        _f7_progression_panel(ax_round, group_a, group_b)
        _f7_check_matrix(ax_matrix, group_a, group_b)

        export_figure(fig, "fig_h05_diagnosis")


# ============================================================================
# Mandatory verification and entry point
# ============================================================================

def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not FACTS_PATH.is_file():
        raise FileNotFoundError(FACTS_PATH)

    if not H06_LAYOUT_PATH.is_file():
        raise FileNotFoundError(H06_LAYOUT_PATH)

    facts = json.loads(
        FACTS_PATH.read_text(encoding="utf-8-sig")
    )

    raw_in4 = json.loads(
        H06_LAYOUT_PATH.read_text(encoding="utf-8-sig")
    )
    layout = raw_in4.get("layout", raw_in4)

    # ------------------------------------------------------------------
    # 1. Experiment accounting
    # ------------------------------------------------------------------

    acc = facts["base_v2"]["hard1212_accounting_verified"]
    hard_rows = facts["hard1212_all_24"]

    assert len(hard_rows) == 24

    assert acc["unit_solves_total"] == 63
    assert acc["unit_solves_primary"] == 58
    assert acc["diagnostic_only_unit_solves"] == 5
    assert acc["shared_feed_solves"] == 54
    assert acc["extra_calibration_solves"] == 5
    assert acc["charged_total"] == 122

    assert (
        acc["unit_solves_primary"]
        + acc["diagnostic_only_unit_solves"]
        == acc["unit_solves_total"]
        == 63
    )

    assert (
        acc["unit_solves_primary"]
        + acc["diagnostic_only_unit_solves"]
        + acc["shared_feed_solves"]
        + acc["extra_calibration_solves"]
        == acc["charged_total"]
        == 122
    )

    assert sum(int(r["charged"]) for r in hard_rows) == 122

    assert all(
        0 <= int(r["charged"]) <= 15
        for r in hard_rows
    )

    assert len({
        (r["model"], r["variant"], r["case"])
        for r in hard_rows
    }) == 24

    n_fail, n_post, n_pre, n_block = disposition_counts(facts)

    assert (n_fail, n_post, n_pre, n_block) == (19, 3, 1, 1)

    assert n_fail + n_post + n_pre + n_block == 24

    # ------------------------------------------------------------------
    # 2. Reference devices, ablation and deterministic preflight
    # ------------------------------------------------------------------

    reference = facts["reference_v4_devices_9"]

    assert len(reference) == 9

    assert sum(
        r["audit"].startswith("VALID_PASS") for r in reference
    ) == 7

    assert sum(
        r["audit"].startswith("VALID_FAIL") for r in reference
    ) == 2

    assert {
        r["device_id"] for r in reference
    } == set(REFERENCE_LABELS)

    assert len(facts["ablation_v2_all_12"]) == 12

    tool_runs, executable, total_calls = ablation_counts(facts)

    assert tool_runs == [0, 0, 4], tool_runs
    assert executable == [0, 0, 2], executable
    assert total_calls == [0, 0, 16], total_calls

    stage = facts["stage1_h05_h06_all_8"]

    assert len(stage) == 8
    assert len({r["key"] for r in stage}) == 8

    # ------------------------------------------------------------------
    # 3. Closed-loop iteration records
    # ------------------------------------------------------------------

    h06_a, h06_b = iteration_groups(facts, "h06")
    h05_a, h05_b = iteration_groups(facts, "h05")

    assert [int(r["round"]) for r in h06_a] == [1, 2, 3, 4]
    assert [int(r["round"]) for r in h06_b] == [1, 2, 3, 4]

    assert [int(r["round"]) for r in h05_a] == [1, 2, 3]
    assert [int(r["round"]) for r in h05_b] == [1, 2, 3]

    assert int(h05_a[0]["passed_count"]) == 5
    assert int(h05_a[-1]["passed_count"]) == 4

    assert int(h05_b[0]["passed_count"]) == 6
    assert int(h05_b[-1]["passed_count"]) == 4

    # ------------------------------------------------------------------
    # 4. Load the persisted native HFSS exports exactly once
    # ------------------------------------------------------------------

    h06 = {
        r: load_snp(path, 4)
        for r, path in H06_FILES.items()
    }

    h05 = {
        r: load_snp(path, 3)
        for r, path in H05_FILES.items()
    }

    m06 = {r: h06_metrics(ts) for r, ts in h06.items()}
    m05 = {r: h05_metrics(ts) for r, ts in h05.items()}

    # ------------------------------------------------------------------
    # 5. H06 isolation evolution
    # ------------------------------------------------------------------

    tolerance = 0.002

    expected_h06_isolation = {
        2: -18.651,
        3: -17.549,
        4: -18.340,
    }

    for r, expected in expected_h06_isolation.items():
        actual = m06[r]["s41_max"]

        assert abs(actual - expected) < tolerance, (
            f"H06 r{r} passband S41 mismatch: "
            f"got {actual:.8f}, expected {expected:.3f}, "
            f"source {h06[r].path}"
        )

        recorded = float(h06_b[r - 1]["S41_max_db"][0])

        assert abs(recorded - actual) < tolerance, (
            f"H06 r{r} JSON/Touchstone S41 mismatch: "
            f"{recorded:.8f} vs {actual:.8f}"
        )

    # ------------------------------------------------------------------
    # 6. H06 round-4 showcase measurements
    # ------------------------------------------------------------------

    ts4 = h06[4]
    r4 = m06[4]

    assert len(ts4.frequency) == 1801, len(ts4.frequency)

    assert np.isclose(ts4.frequency[0], 3.40, atol=1.0e-9)
    assert np.isclose(ts4.frequency[-1], 5.20, atol=1.0e-9)

    assert int(np.count_nonzero(r4["pb"])) == 201
    assert int(np.count_nonzero(r4["sb"])) == 401

    assert abs(r4["s11_max"] - (-25.389)) < tolerance, (
        "H06 r4 S11", r4["s11_max"], ts4.path
    )

    assert abs(r4["s41_max"] - (-18.340)) < tolerance, (
        "H06 r4 S41", r4["s41_max"], ts4.path
    )

    assert abs(r4["imbalance_max"] - 0.373) < tolerance, (
        "H06 r4 imbalance", r4["imbalance_max"], ts4.path
    )

    assert abs(r4["excess_loss_max"] - 0.440) < tolerance, (
        "H06 r4 excess loss", r4["excess_loss_max"], ts4.path
    )

    assert abs(r4["phase_error_max"] - 0.881) < tolerance, (
        "H06 r4 phase error", r4["phase_error_max"], ts4.path
    )

    assert abs(r4["phase_min"] - 89.119) < tolerance, (
        "H06 r4 minimum phase", r4["phase_min"], ts4.path
    )

    assert abs(r4["phase_max"] - 90.583) < tolerance, (
        "H06 r4 maximum phase", r4["phase_max"], ts4.path
    )

    # The supplied stopband references in the ledger are rounded to two decimal places
    # (half-ULP = 0.005 dB); verify exact 2-decimal rounding and < 0.0051 dB tolerance.
    assert round(r4["s21_stop_max"], 2) == -31.88 and abs(r4["s21_stop_max"] - (-31.88)) < 0.0051, (
        "H06 r4 stopband S21", r4["s21_stop_max"], ts4.path
    )

    assert round(r4["s31_stop_max"], 2) == -32.83 and abs(r4["s31_stop_max"] - (-32.83)) < 0.0051, (
        "H06 r4 stopband S31", r4["s31_stop_max"], ts4.path
    )

    assert abs(
        float(h06_b[-1]["imbalance_max_db"][0])
        - r4["imbalance_max"]
    ) < tolerance

    # Verify all seven specifications independently of the display label.
    h06_checks = {
        "passband_s11": r4["s11_max"] <= -16.0,
        "passband_s41": r4["s41_max"] <= -18.0,
        "imbalance": r4["imbalance_max"] <= 0.5,
        "excess_loss": r4["excess_loss_max"] <= 0.8,
        "phase_error": r4["phase_error_max"] <= 5.0,
        "stopband_s21": r4["s21_stop_max"] <= -20.0,
        "stopband_s31": r4["s31_stop_max"] <= -20.0,
    }

    assert sum(h06_checks.values()) == 7, h06_checks

    # ------------------------------------------------------------------
    # 7. H05 dual-band measurements
    # ------------------------------------------------------------------

    assert abs(m05[1]["lo_rl_max"] - (-12.381)) < tolerance, (
        "H05 r1 low-band RL",
        m05[1]["lo_rl_max"],
        h05[1].path,
    )

    assert abs(m05[3]["lo_rl_max"] - (-10.633)) < tolerance, (
        "H05 r3 low-band RL",
        m05[3]["lo_rl_max"],
        h05[3].path,
    )

    assert abs(m05[1]["hi_s32_max"] - (-15.573)) < tolerance, (
        "H05 r1 high-band S32",
        m05[1]["hi_s32_max"],
        h05[1].path,
    )

    assert abs(m05[3]["hi_s32_max"] - (-11.589)) < tolerance, (
        "H05 r3 high-band S32",
        m05[3]["hi_s32_max"],
        h05[3].path,
    )

    assert abs(
        float(h05_b[-1]["high_s32"][0])
        - m05[3]["hi_s32_max"]
    ) < tolerance

    # ------------------------------------------------------------------
    # 8. H06 physical layout integrity
    # ------------------------------------------------------------------

    assert np.allclose(
        layout["board_mm"],
        [0.0, 0.0, 60.0, 50.0],
        atol=1.0e-9,
    )

    assert len(layout["traces"]) == 14
    assert len(layout["ports"]) == 4

    ports = {p["name"]: p for p in layout["ports"]}

    expected_ports = {
        "P1": (0.0, 31.8),
        "P2": (60.0, 18.2),
        "P3": (60.0, 31.8),
        "P4": (0.0, 18.2),
    }

    assert set(ports) == set(expected_ports)

    for name, (x, y) in expected_ports.items():
        p = ports[name]

        assert np.allclose(
            [p["x"], p["y"]],
            [x, y],
            atol=1.0e-9,
        ), (name, p)

        assert p["axis"].upper() == "X"
        assert np.isclose(float(p["width"]), 1.7)

    traces = {
        trace["name"]: trace
        for trace in layout["traces"]
    }

    assert np.isclose(float(traces["series_top"]["width_mm"]), 2.6)
    assert np.isclose(float(traces["series_bot"]["width_mm"]), 2.6)
    assert np.isclose(float(traces["shunt_L"]["width_mm"]), 1.5)
    assert np.isclose(float(traces["shunt_R"]["width_mm"]), 1.5)

    stubs = [
        trace for trace in layout["traces"]
        if trace["name"].startswith("stub")
    ]

    assert len(stubs) == 6
    assert all(np.isclose(float(t["width_mm"]), 1.7) for t in stubs)

    for trace in layout["traces"]:
        assert trace["layer"] == "top"

        coordinates = np.asarray(trace["points"], dtype=float)

        assert np.allclose(
            coordinates * 10.0,
            np.rint(coordinates * 10.0),
            atol=1.0e-8,
        ), trace["name"]

        width = float(trace["width_mm"])

        assert np.isclose(
            width * 10.0,
            round(width * 10.0),
            atol=1.0e-8,
        ), trace["name"]

    copper = copper_geometry(layout)

    xmin, ymin, xmax, ymax = copper.bounds

    assert xmin >= -1.0e-8
    assert ymin >= -1.0e-8
    assert xmax <= 60.0 + 1.0e-8
    assert ymax <= 50.0 + 1.0e-8

    # ------------------------------------------------------------------
    # 9. Generate the publication figures
    # ------------------------------------------------------------------

    print("Experiment accounting and HFSS assertions passed.")
    print(f"Output directory: {OUT_DIR}")

    make_fig_architecture(ts4, layout)
    make_fig_ref9(facts)
    make_fig_ref9_gallery(facts)
    make_fig_hard1212(facts)
    make_fig_ablation_stage1(facts)
    make_fig_h06_evolution(facts, h06, m06)
    make_fig_h06_showcase(ts4, r4, layout)
    make_fig_h05_diagnosis(facts, h05, m05)

    # ------------------------------------------------------------------
    # 10. Verify every vector and raster deliverable
    # ------------------------------------------------------------------

    output_count = 0

    for name in FIGURE_NAMES:
        for suffix in ("pdf", "png"):
            path = OUT_DIR / f"{name}.{suffix}"

            assert path.is_file(), f"Missing figure: {path}"
            assert path.stat().st_size > 0, f"Empty figure: {path}"

            with path.open("rb") as stream:
                signature = stream.read(8)

            if suffix == "pdf":
                assert signature.startswith(b"%PDF-"), (
                    f"Invalid PDF signature: {path}"
                )
            else:
                assert signature == b"\x89PNG\r\n\x1a\n", (
                    f"Invalid PNG signature: {path}"
                )

            output_count += 1

            print(
                f"Generated {path.name:<34}"
                f"{path.stat().st_size:>12,} bytes"
            )

    assert output_count == 16
    assert not plt.get_fignums(), "Unclosed Matplotlib figures"

    print("Completed 8 vector PDFs and 8 PNG previews.")


if __name__ == "__main__":
    main()
