"""v4 Advanced Native-Parametric HFSS 2026.1 Portfolio (Complex, mmWave 28GHz, IEEE Papers)."""

from .parametric_hfss_v4 import (
    ARCHIVE_V4,
    WORK_V4,
    SUBSTRATE_PRESETS,
    SubstrateSpec,
    build_and_solve_parametric_v4,
    fillet_path,
    trace_polygon,
    validate_grid_params,
)

__all__ = [
    "ARCHIVE_V4",
    "WORK_V4",
    "SUBSTRATE_PRESETS",
    "SubstrateSpec",
    "build_and_solve_parametric_v4",
    "fillet_path",
    "trace_polygon",
    "validate_grid_params",
]
