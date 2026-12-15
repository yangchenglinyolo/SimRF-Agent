"""Regressions for native corporate divider synthesis and feedback."""

from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from rf_agent import wilkinson_1to4 as divider


@pytest.mark.parametrize("frequency", (1.5, 2.45, 4.0))
def test_two_stage_footprint_inside_board_with_separate_resistor_lands(frequency):
    ir = divider.dimensioned_ir(frequency)
    divider.validate_ir(ir)
    p = ir["parameters"]
    layout = divider._layout(p)
    copper = unary_union([Polygon(points) for points in layout.paths.values()])
    assert copper.geom_type == "Polygon"
    assert box(*layout.board).covers(copper)
    assert list(layout.ports) == ["P1", "P2", "P3", "P4", "P5"]
    assert [y for x, y in layout.ports.values()] == [0, 13, 7, -7, -13]
    half = divider.TERMINAL_OFFSET - p["feed_width_mm"] / 2 + divider.LANDING
    width = divider.RESISTOR_WIDTH
    assert len(layout.resistors) == 3
    for x, y in layout.resistors.values():
        contacts = copper.intersection(box(x - width / 2, y - half, x + width / 2, y + half))
        assert contacts.geom_type == "MultiPolygon"
        assert [region.area for region in contacts.geoms] == pytest.approx([width * divider.LANDING] * 2)


def test_five_port_evaluation_uses_all_output_pairs_and_wrapped_phase():
    # Numerical fixture only. It does not go through the HFSS evidence evaluator.
    data = np.zeros((1, 5, 5), dtype=complex)
    data[:, 1:, 0] = .5 * np.exp(1j * np.radians([179, -179, 180, -179]))
    data[:, 1, 4] = .2
    data[:, 4, 4] = .4
    metrics = divider._metrics(np.array([2.45]), data, divider.PROTOCOL)
    assert metrics["phase_error_deg"]["value"] == pytest.approx(2)
    assert metrics["excess_loss_db"]["value"] == pytest.approx(0, abs=1e-9)
    assert metrics["reflection_db"]["channel"] == "S55"
    assert metrics["isolation_db"]["channel"] == "S25"
    assert metrics["reflection_db"]["passed"] is False
    assert metrics["isolation_db"]["passed"] is False


def test_feedback_retains_baseline_if_a_previously_passing_metric_fails():
    ir = divider.baseline_ir()
    protocol = divider.protocol_for(2.45)

    def make_run(geometry, run, isolation, reflection, passed):
        return {
            "run_id": run, "model_path": "fixture.aedt", "touchstone_path": "fixture.s5p",
            "model_sha256": "fixture", "touchstone_sha256": "fixture",
            "geometry_ir": geometry, "evaluation": protocol, "passed": passed,
            "metrics": {
                name: {"value": value, "limit": protocol["limits"][name], "passed": value <= protocol["limits"][name],
                       "frequency_ghz": 2.4, "channel": channel}
                for name, value, channel in (("isolation_db", isolation, "S23"), ("reflection_db", reflection, "S11"))
            },
        }

    solved = iter(((-16, -9.9, False), (-16, -12, True)))
    seen = []

    def fake_solve(candidate, run):
        edits = [key for key in candidate["parameters"] if candidate["parameters"][key] != ir["parameters"][key]]
        assert len(edits) == 1
        seen.append(edits[0])
        return make_run(candidate, run, *next(solved))

    with TemporaryDirectory() as folder, (
        patch.object(divider, "inspect_run", return_value=make_run(ir, "seed", -13, -12, False))
    ), patch.object(divider, "build_and_solve", side_effect=fake_solve):
        trace = divider.run_design("job", 2, folder, baseline_run_id="seed")
    assert trace["repair_solves"] == 2
    assert [row["decision"] for row in trace["decisions"]] == ["rollback", "accept"]
    assert [row["parent_run"] for row in trace["decisions"]] == ["seed", "seed"]
    assert seen == ["stage2_arm_length_mm"] * 2
    assert trace["all_constraints_passed"] is True
