"""Turn 3: combined-mode (-0.5, +0.5) stub edge tuning on the fixed enlarged board of c3_v4_boardctrl."""
import json
from pathlib import Path

import hfss_c3_v4_ds13 as protocol
import hfss_core3 as core
import core3_layout as layout

CASE = "c3_v4_edge_upper_ctrl"
BASE = core.OUT_BASE / "hfss_c3_v4"
OUTER = core.OUT_BASE / "hfss_c3_v4_dStub13"
BOARDCTRL = core.OUT_BASE / "hfss_c3_v4_boardctrl"

def read_board(directory):
    return json.loads((directory / "preflight.json").read_text(encoding="utf-8-sig"))["board_mm"]

def main():
    original_layout = layout.build_layout
    fixed_board = read_board(OUTER)
    assert fixed_board == [0.0, -35.6, 78.0, 18.2], fixed_board
    assert read_board(BOARDCTRL) == fixed_board
    assert original_layout(layout.C3_V4, core.ORIENT)["board_mm"] == read_board(BASE)
    assert original_layout(layout.C3_V4_DSTUB13, core.ORIENT)["board_mm"] == fixed_board

    params = dict(layout.C3_V4)
    assert (params["len_stub_mm"], params["len_stub2_mm"], params["ra_ohm"]) == (14.7, 14.0, 139.0), params
    params["len_stub_mm"] = 14.2
    params["len_stub2_mm"] = 14.5
    own_board = original_layout(params, core.ORIENT)["board_mm"]
    assert own_board[3] <= fixed_board[3], (own_board, fixed_board)

    def board_control(parameters, orientation, *args, **kwargs):
        geometry = original_layout(parameters, orientation, *args, **kwargs)
        geometry["board_mm"] = fixed_board.copy()
        return geometry

    layout.build_layout = board_control
    layout.CASES[CASE] = params
    core.CASE_ADAPT[CASE] = list(protocol.FREQS)
    core.CASE_PASSES[CASE] = 24
    core.set_case(CASE)
    core.SETUP_NAME = protocol.SETUP
    if core.ARCH.exists():
        raise FileExistsError(core.ARCH)
    core.pv4.hf.configure_setup = protocol.configure_setup_multi
    core.pv4.hf.solve_and_export = protocol.solve_export
    print(f"[EDGE] own board {own_board} -> fixed {fixed_board}; params len_stub={params['len_stub_mm']} len_stub2={params['len_stub2_mm']}", flush=True)
    core.solve()
    core.audit()
    core.report()

if __name__ == "__main__":
    main()

