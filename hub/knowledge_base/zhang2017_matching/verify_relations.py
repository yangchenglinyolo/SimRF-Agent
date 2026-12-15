"""Independent ideal-network checks and original Smith-chart illustration.

Run with Python; use --plot to additionally require numpy/matplotlib.
This is a knowledge verification example, not an SMA parameter extractor.
"""
import argparse
import cmath
import json
import math
from pathlib import Path


def gamma(z):
    return (z - 1) / (z + 1)


def synthesize(z, frequency_hz, z0=50.0):
    """Enumerate ideal L networks, operations ordered LOAD -> SOURCE.

    Requires passive finite load with strictly positive real resistance,
    positive real reference impedance and positive frequency.
    x is normalized added series reactance, b added shunt susceptance.
    Zero-valued operations are omitted; coincident solutions deduplicated.
    """
    z = complex(z)
    if not (all(math.isfinite(v) for v in (z.real, z.imag, frequency_hz, z0))
            and z.real > 0 and frequency_hz > 0 and z0 > 0):
        raise ValueError("finite passive load and positive frequency/Z0 required")
    omega = 2 * math.pi * frequency_hz
    solutions = []
    for order, initial in (("series_then_shunt", z), ("shunt_then_series", 1 / z)):
        a, d = initial.real, initial.imag
        if a > 1 + 1e-12:
            continue
        root = math.sqrt(max(0, a * (1 - a)))
        for v in sorted({root, -root}):
            if order == "series_then_shunt":
                x, b = v - d, v / a
                operations = [("series", x), ("shunt", b)]
            else:
                b, x = v - d, v / a
                operations = [("shunt", b), ("series", x)]
            current = z
            components = []
            for topology, value in operations:
                if abs(value) < 1e-12:
                    continue
                if topology == "series":
                    current += 1j * value
                    kind = "L" if value > 0 else "C"
                    si = value * z0 / omega if kind == "L" else -1 / (omega * value * z0)
                else:
                    current = 1 / (1 / current + 1j * value)
                    kind = "C" if value > 0 else "L"
                    si = value / (z0 * omega) if kind == "C" else -z0 / (omega * value)
                components.append({"connection": topology, "kind": kind,
                                   "value_si": si, "normalized_delta": value})
            assert abs(current - 1) < 1e-9
            signature = [(c["connection"], c["kind"], round(c["normalized_delta"], 10))
                         for c in components]
            if not any(s["signature"] == signature for s in solutions):
                solutions.append({"order": order, "components": components,
                                  "residual_abs_gamma": abs(gamma(current)), "signature": signature})
    return solutions


def line(zl, zc, theta):
    return zc * (zl + 1j * zc * math.tan(theta)) / (zc + 1j * zl * math.tan(theta))


def verify():
    checks = 0
    for load in (0.2 - .64j, .5 + .8j, 2 + 1j, 1 + 0j, .1 + 0j, 5 - 3j):
        solutions = synthesize(load, 9.5e9)
        assert solutions
        for solution in solutions:
            # Independently reconstruct physical impedances from SI L/C values.
            impedance = load * 50
            for c in solution["components"]:
                omega = 2 * math.pi * 9.5e9
                branch_z = 1j * omega * c["value_si"] if c["kind"] == "L" else 1 / (1j * omega * c["value_si"])
                impedance = impedance + branch_z if c["connection"] == "series" else 1 / (1 / impedance + 1 / branch_z)
            assert abs(impedance - 50) < 1e-8
            checks += 1
        for theta in (0, .1, .7, 1.9, math.pi):
            transformed = line(load, 1, theta)
            assert abs(gamma(transformed) - gamma(load) * cmath.exp(-2j * theta)) < 1e-10
            assert abs(line(transformed, 1, -theta) - load) < 1e-10
            checks += 2
    assert len(synthesize(.2 - .64j, 9.5e9)) == 4
    assert len(synthesize(1, 9.5e9)) == 1
    for bad in (0j, -1 + .5j, complex(float("nan"), 1)):
        try:
            synthesize(bad, 9.5e9)
        except ValueError:
            checks += 1
        else:
            raise AssertionError("invalid load accepted")
    # Same resonance does not imply same susceptance slope.
    omega = 2 * math.pi * 9.5e9
    capacitance = .5e-12
    inductance = 1 / (omega ** 2 * capacitance)
    assert abs(omega * capacitance - 1 / (omega * inductance)) < 1e-12
    return checks + 1


def plot(directory):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor="white")
    for ax in axes:
        t = np.linspace(0, 2 * np.pi, 700)
        ax.plot(np.cos(t), np.sin(t), color="#475569", lw=1)
        for r in (.2, .5, 1, 2, 5):
            xx = np.linspace(-40, 40, 1800)
            g = gamma(r + 1j * xx)
            ax.plot(g.real, g.imag, color="#cbd5e1", lw=.65)
        for x in (-2, -1, -.5, .5, 1, 2):
            g = gamma(np.linspace(0, 70, 1200) + 1j * x)
            ax.plot(g.real, g.imag, color="#e2e8f0", lw=.65)
        ax.axhline(0, color="#cbd5e1", lw=.6)
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_xlabel("Re(reflection coefficient)")
        ax.set_ylabel("Im(reflection coefficient)")
        ax.spines[["top", "right"]].set_visible(False)
    z = .2 - .64j
    solution = next(s for s in synthesize(z, 9.5e9)
                    if [c["kind"] for c in s["components"]] == ["L", "C"])
    ax = axes[0]
    current = z
    for c, color, label in zip(solution["components"], ("#dc2626", "#0284c7"),
                               ("Series L: constant R, X increases", "Shunt C: constant G, B increases")):
        v = np.linspace(0, c["normalized_delta"], 160)
        zs = current + 1j * v if c["connection"] == "series" else 1 / (1 / current + 1j * v)
        gs = gamma(zs)
        ax.plot(gs.real, gs.imag, color=color, lw=2.7, label=label)
        ax.annotate("", xy=(gs[100].real, gs[100].imag), xytext=(gs[85].real, gs[85].imag),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 2})
        current = zs[-1]
    start = gamma(z)
    ax.scatter([start.real, 0], [start.imag, 0], color="#0f172a", s=24, zorder=5)
    ax.annotate("load", (start.real, start.imag), xytext=(-15, -18), textcoords="offset points")
    ax.annotate("50 ohm", (0, 0), xytext=(8, -16), textcoords="offset points")
    ax.set_title("A. Load -> source: one valid L/C sequence")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=9, frameon=False)
    ax = axes[1]
    theta = np.linspace(0, np.pi, 500)
    gs = gamma(z) * np.exp(-2j * theta)
    ax.plot(gs.real, gs.imag, color="#7c3aed", lw=2.4, label="Matched lossless feed: constant |reflection|")
    ax.scatter([start.real], [start.imag], color="#0f172a", s=24, zorder=5)
    ax.annotate("", xy=(gs[95].real, gs[95].imag), xytext=(gs[78].real, gs[78].imag),
                arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 2})
    ax.set_title("B. Feed phase: half guided wavelength = full turn")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=9, frameon=False)
    fig.suptitle("Synthetic example: Zload = 10 - j32 ohm, Zref = 50 ohm, f = 9.5 GHz", fontsize=14)
    fig.text(.5, .015, "Ideal circuit illustration; not extracted SMA data and not a full-wave simulation.", ha="center", fontsize=10, color="#475569")
    fig.subplots_adjust(bottom=.22, top=.85, wspace=.25)
    fig.savefig(directory / "smith_trajectories.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    result = {"checks_passed": verify(), "example_kind": "synthetic_not_measured",
              "frequency_hz": 9.5e9, "z0_ohm": 50,
              "load_ohm": {"real": 10, "imag": -32},
              "solutions_load_to_source": synthesize(.2 - .64j, 9.5e9)}
    (directory / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot(directory)
    print(json.dumps(result, ensure_ascii=True, indent=2))
