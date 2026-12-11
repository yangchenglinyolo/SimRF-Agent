"""Run standalone inset-fed patch baselines on the subarray radiating laminate."""
import argparse
import math
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rf_agent.devices_v3.batch3_filters_siw_patch import PATCH_VAR_META, patch_antenna_v3_layout
from rf_agent.devices_v3.parametric_hfss import build_and_solve_parametric
from src.emdesignarena.predesign.transmission_line import microstrip, width_for_impedance


def build(center, revision, length_adjust, inset_adjust, width_mm=None):
    height, er = 1.524, 3.66
    wavelength = 299.792458 / center
    nominal_width = round(wavelength / math.sqrt(2 * (er + 1)), 1)
    patch_width = nominal_width if width_mm is None else width_mm
    effective_er = microstrip(nominal_width, height, er)["effective_er"]
    width_ratio = nominal_width / height
    fringe = 0.412 * height * (effective_er + 0.3) * (width_ratio + 0.264) / (
        (effective_er - 0.258) * (width_ratio + 0.8)
    )
    patch_length = round(wavelength / (2 * math.sqrt(effective_er)) - 2 * fringe + length_adjust, 1)
    board_size = 50 if center == 2.4 else 25

    def layout(params):
        geometry = patch_antenna_v3_layout(params)
        geometry["board_mm"] = [0.0, -board_size / 2, float(board_size), board_size / 2]
        return geometry

    params = {
        "patch_len_mm": patch_length, "patch_width_mm": patch_width,
        "inset_depth_mm": round(patch_length * 0.33 + inset_adjust, 1),
        "inset_gap_mm": 0.8, "feed_len_mm": 8.0 if center == 2.4 else 5.0,
        "w50_mm": width_for_impedance(50, height, er)["width_mm"],
    }
    case = f"ant_{center:.1f}".replace(".", "p") + f"_r{revision}"
    variables = {
        **PATCH_VAR_META,
        "patch_len_mm": {**PATCH_VAR_META["patch_len_mm"], "controls": "TM10 resonance"},
    }
    clearance = math.ceil(wavelength / 4)
    meta = {
        "case_id": case, "design_name": case, "family_id": "patch_antenna",
        "topology": "standalone_inset_microstrip_patch",
        "center_ghz": center, "start_ghz": round(center * 0.9, 3),
        "stop_ghz": round(center * 1.1, 3), "points": 201, "board_height_mm": height,
        "airbox_margin_xy_mm": clearance, "airbox_margin_z_mm": clearance,
    }
    return build_and_solve_parametric(
        layout, params, variables, meta, solve_farfield=True,
        work_root=Path(mkdtemp(prefix="rfant_")), archive_root=ROOT / "runs/subarray_20261201",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("center", type=float, choices=(2.4, 5.8))
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--length-adjust", type=float, default=0)
    parser.add_argument("--inset-adjust", type=float, default=0)
    parser.add_argument("--width-mm", type=float)
    args = parser.parse_args()
    print(build(args.center, args.revision, args.length_adjust, args.inset_adjust, args.width_mm))
