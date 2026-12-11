"""Analytical two-port open shunt stub matched to a real, unequal load."""
import math
from decimal import Decimal

from . import builder
from src.emdesignarena.predesign.transmission_line import positive

TOPOLOGY = "single_open_shunt_microstrip_stub"
PARAMETERS = ("feed_width_mm", "stub_width_mm", "load_distance_mm", "stub_length_mm", "input_length_mm")


def validate_ir(ir):
    if not isinstance(ir, dict) or set(ir) != {"design_id", "revision", "topology", "units", "parameters"}:
        raise ValueError("Invalid single-stub Geometry IR")
    if not isinstance(ir["design_id"], str) or not builder.SAFE_NAME.fullmatch(ir["design_id"]):
        raise ValueError("Invalid design identity")
    if type(ir["revision"]) is not int or ir["revision"] < 1 or ir["topology"] != TOPOLOGY or ir["units"] != "mm":
        raise ValueError("Invalid single-stub topology, units or revision")
    p = ir["parameters"]
    if not isinstance(p, dict) or p.keys() != set(PARAMETERS):
        raise ValueError("Expected five single-stub geometry dimensions")
    for name, value in p.items():
        if type(value) not in (int, float) or not 0 < value <= 45 or Decimal(str(value)) % Decimal('.1'):
            raise ValueError(f"{name} must be on the 0.1 mm grid in (0, 45] mm")
    if p["stub_length_mm"] <= p["feed_width_mm"] / 2:
        raise ValueError("The open stub must project beyond the main-line edge")
    if min(p["input_length_mm"], p["load_distance_mm"]) <= p["stub_width_mm"] / 2:
        raise ValueError("Both reference planes must clear the tee")
    return ir


def dimensions(f0_ghz, reference_ohm, load_ohm, feed):
    positive(load_ohm=load_ohm)
    ratio = load_ohm / reference_ohm
    if ratio == 1:
        raise ValueError("Source and load already match; no single stub is required")
    root = math.sqrt(ratio)
    distance_angle = math.atan(root)
    susceptance = (ratio - 1) / root
    stub_angle = math.atan(-susceptance) % math.pi
    scale = 299.792458 / (2 * math.pi * f0_ghz * math.sqrt(feed["effective_er"]))
    width = feed["width_mm"]
    ir = {"design_id": "RF_AGENT_SINGLE_STUB", "revision": 1, "topology": TOPOLOGY, "units": "mm",
          "parameters": {"feed_width_mm": width, "stub_width_mm": width,
                         "load_distance_mm": round(distance_angle * scale, 1),
                         "stub_length_mm": round(stub_angle * scale, 1),
                         "input_length_mm": width}}
    return {"geometry_ir": validate_ir(ir), "load_ohm": load_ohm, "termination": "open", "feed": feed,
            "distance_electrical_deg": math.degrees(distance_angle), "stub_electrical_deg": math.degrees(stub_angle),
            "reference_planes": "P1 to tee: input_length_mm. Tee to P2 load: load_distance_mm. Stub length is from tee center to open end.",
            "model_assumptions": "Equal characteristic impedances, real load, lossless lines, first positive tee distance. Grid rounding, tee and open-end effects require EM verification."}


def baseline_ir():
    from .device_families import size_device
    return size_device("single_stub", f0_ghz=2.4, load_ohm=100)["geometry_ir"]
