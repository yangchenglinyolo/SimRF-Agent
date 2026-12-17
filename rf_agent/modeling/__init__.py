"""Unified declarative RF/EM modeling package (Single Source of Truth IR, PCells, 2D/3D compilers & backends)."""
from .backends import export_compiled_to_edb, import_step_and_solve_hfss, solve_edb_via_hfss
from .compiler_2d import (
    assemble_planar_copper_geoms,
    auto_fill_orthogonal_corners,
    compile_legacy_planar_layout,
    compile_planar_graph,
    extract_planar_polygons,
)
from .fab_export import export_manufacturing_package
try:
    from .compiler_3d import (
        build_waveguide_iris_filter_ir,
        build_wr34_hplane_tee_ir,
        compile_solid_3d,
        waveguide_spec_to_solid3d_ir,
    )
except ImportError:  # build123d is an optional [modeling3d] dependency on CI runners
    build_waveguide_iris_filter_ir = None  # type: ignore[assignment]
    build_wr34_hplane_tee_ir = None  # type: ignore[assignment]
    compile_solid_3d = None  # type: ignore[assignment]
    waveguide_spec_to_solid3d_ir = None  # type: ignore[assignment]
from .ir import (
    CompiledModel,
    ComponentInstanceIR,
    ConnectionIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    PortAnchor,
    ResistorBindIR,
    SMD_PACKAGES,
    Solid3DIR,
    Solid3DOpIR,
    SubstrateSpecIR,
    coerce_board_mm,
    snap_grid,
    validate_smd_footprint,
)
from .pcells import (
    PCELL_REGISTRY,
    build_branchline_graph,
    build_coupled_line_bpf_graph,
    build_hairpin_bpf_graph,
    build_patch_array_2x2_graph,
    build_pcell,
    build_rat_race_graph,
    build_siw_bpf_graph,
    build_siw_coupler_graph,
    build_unequal_wilkinson_graph,
    build_wilkinson_1to4_graph,
    build_wilkinson_graph,
)
from .sma_launch import (
    SMA_EDGE_LAUNCH_SPEC,
    build_sma_edge_launch_hfss,
    check_sma_port_clearance,
    coax_z0_ohm,
    sma_airbox_expansion,
)

__all__ = [
    "PCELL_REGISTRY",
    "CompiledModel",
    "ComponentInstanceIR",
    "ConnectionIR",
    "ExternalPortBindIR",
    "PlanarGraphIR",
    "PortAnchor",
    "ResistorBindIR",
    "SMA_EDGE_LAUNCH_SPEC",
    "SMD_PACKAGES",
    "Solid3DIR",
    "Solid3DOpIR",
    "SubstrateSpecIR",
    "assemble_planar_copper_geoms",
    "auto_fill_orthogonal_corners",
    "build_branchline_graph",
    "build_coupled_line_bpf_graph",
    "build_hairpin_bpf_graph",
    "build_patch_array_2x2_graph",
    "build_pcell",
    "build_rat_race_graph",
    "build_siw_bpf_graph",
    "build_siw_coupler_graph",
    "build_sma_edge_launch_hfss",
    "build_unequal_wilkinson_graph",
    "build_waveguide_iris_filter_ir",
    "build_wilkinson_1to4_graph",
    "build_wilkinson_graph",
    "build_wr34_hplane_tee_ir",
    "check_sma_port_clearance",
    "coax_z0_ohm",
    "coerce_board_mm",
    "compile_legacy_planar_layout",
    "compile_planar_graph",
    "compile_solid_3d",
    "export_compiled_to_edb",
    "export_manufacturing_package",
    "extract_planar_polygons",
    "import_step_and_solve_hfss",
    "sma_airbox_expansion",
    "snap_grid",
    "solve_edb_via_hfss",
    "validate_smd_footprint",
    "waveguide_spec_to_solid3d_ir",
]
