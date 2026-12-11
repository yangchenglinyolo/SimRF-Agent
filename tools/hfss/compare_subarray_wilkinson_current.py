"""Compare native HFSS copper-top currents at equal input power and color scale."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "designs/20261108_array2x2_cp_d42p8"))
from srf4_surface_current_map import read_surface, region_samples, weighted_percentile


def compare(root, center):
    cells = []
    for variant in ("package", "smooth"):
        directory = root / f"wk_{center:.1f}_{variant}"
        design = json.loads((directory / "design_variables.json").read_text(encoding="utf8"))
        geometry = design["geometry"]
        out = geometry["params"]["out_end_x_mm"]
        native = directory / "Jsurf.aedtplt"
        with native.open(encoding="utf-8-sig") as mesh:
            surface = read_surface(mesh, design["substrate"]["copper_thickness_mm"], (0, out))
        cells.append((directory, geometry, out, surface))

    vmax = max(weighted_percentile(item[3].values, item[3].areas, 99.5) for item in cells)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), layout="constrained")
    result = {}
    for ax, (directory, geometry, out, surface), label in zip(axes, cells, ("0402 footprint", "0402 + tapered transitions")):
        collection = PolyCollection(surface.triangles, array=surface.values, cmap="viridis",
                                    clim=(0, vmax), edgecolors="none")
        ax.add_collection(collection)
        ax.set(xlim=(-0.5, out+0.5), ylim=(-2.1, 2.1), aspect="equal",
               title=label, xlabel="x (mm)", ylabel="y (mm)")
        tee = geometry["params"]["input_len_mm"]
        arm = geometry["params"]["arm_end_x_mm"]
        pad = geometry["resistor"]
        regions = {
            "input_tee": (tee-0.8, -1.5, tee+0.6, 1.5),
            "arm_output_transition": (arm-0.3, -1.9, arm+1.1, 1.9),
            "isolation_pads": (pad["x0"], -0.7, pad["x1"], 0.7),
        }
        stats = {}
        for name, box in regions.items():
            values, areas = region_samples(surface, box)
            stats[name] = weighted_percentile(values, areas, 95)
        result[directory.name] = stats
    fig.colorbar(collection, ax=axes, label="Surface current magnitude |J| (A/m)")
    fig.suptitle(f"HFSS at {center:.1f} GHz | P1 1 W, P2/P3 matched")
    fig.savefig(root / f"wk_{center:.1f}_current_comparison.png", dpi=160)
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("center", type=float, choices=(2.4, 5.8))
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.center), indent=2))
