"""Unified engineering-grade v2 HFSS benchmarks and verified passive RF devices."""

from .hfss_planar_v2 import (
    ARCHIVE_V2,
    BOARD_COPPER_MM,
    BOARD_ER,
    BOARD_HEIGHT_MM,
    BOARD_TAND,
    SMD_0805,
    VIA_DIAMETER_MM,
    WORK_V2,
    build_and_solve_planar,
    validate_grid_ir,
)

__all__ = [
    "ARCHIVE_V2",
    "BOARD_COPPER_MM",
    "BOARD_ER",
    "BOARD_HEIGHT_MM",
    "BOARD_TAND",
    "SMD_0805",
    "VIA_DIAMETER_MM",
    "WORK_V2",
    "build_and_solve_planar",
    "validate_grid_ir",
]
