"""Strongly typed Pydantic v2 Intermediate Representations (IR) for planar, multilayer & 3D RF geometry."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SMD_PACKAGES: dict[str, dict[str, float]] = {
    "0201": {"length_mm": 0.6, "width_mm": 0.3, "gap_min_mm": 0.2, "gap_max_mm": 0.5, "default_gap_mm": 0.4},
    "0402": {"length_mm": 1.0, "width_mm": 0.5, "gap_min_mm": 0.3, "gap_max_mm": 0.9, "default_gap_mm": 0.7},
    "0603": {"length_mm": 1.6, "width_mm": 0.8, "gap_min_mm": 0.5, "gap_max_mm": 1.4, "default_gap_mm": 1.3},
    "0805": {"length_mm": 2.0, "width_mm": 1.25, "gap_min_mm": 0.7, "gap_max_mm": 2.0, "default_gap_mm": 1.6},
    "1206": {"length_mm": 3.2, "width_mm": 1.6, "gap_min_mm": 1.6, "gap_max_mm": 2.8, "default_gap_mm": 2.6},
}


def validate_smd_footprint(
    body_len_mm: float,
    body_w_mm: float,
    clear_gap_mm: float,
    *,
    smd_package: str | None = None,
) -> tuple[bool, list[str], str | None]:
    """Validate lumped SMD body/gap dimensions against standard EIA chip footprints (0201..1206)."""
    reasons: list[str] = []
    if smd_package is not None:
        key = str(smd_package).strip().upper()
        pkg = SMD_PACKAGES.get(key)
        if pkg is None:
            return False, [f"unknown smd_package {smd_package!r}; expected one of {list(SMD_PACKAGES)}"], None
        L_nom, W_nom = pkg["length_mm"], pkg["width_mm"]
        if not (0.75 * L_nom - 1e-4 <= body_len_mm <= 1.35 * L_nom + 1e-4):
            reasons.append(f"length {body_len_mm:.2f} mm outside {key} range [{0.75 * L_nom:.2f}, {1.35 * L_nom:.2f}] mm")
        if not (0.70 * W_nom - 1e-4 <= body_w_mm <= 1.35 * W_nom + 1e-4):
            reasons.append(f"width {body_w_mm:.2f} mm outside {key} range [{0.70 * W_nom:.2f}, {1.35 * W_nom:.2f}] mm")
        if not (pkg["gap_min_mm"] - 1e-4 <= clear_gap_mm <= pkg["gap_max_mm"] + 1e-4):
            reasons.append(f"clear gap {clear_gap_mm:.2f} mm outside {key} range [{pkg['gap_min_mm']:.2f}, {pkg['gap_max_mm']:.2f}] mm")
        label = f"{key} ({L_nom:g}x{W_nom:g}mm)"
        return len(reasons) == 0, reasons, label

    if clear_gap_mm > 2.8 + 1e-4 or body_len_mm > 3.8 + 1e-4:
        reasons.append(
            f"body {body_len_mm:.2f}x{body_w_mm:.2f} mm / clear_gap {clear_gap_mm:.2f} mm exceeds max standard RF SMD package 1206 (3.2x1.6 mm, max clear gap <= 2.8 mm)"
        )
    if body_len_mm < 0.4 - 1e-4 or body_w_mm < 0.25 - 1e-4 or body_w_mm > 2.6 + 1e-4:
        reasons.append(
            f"body {body_len_mm:.2f}x{body_w_mm:.2f} mm is outside standard SMD dimensions 0201..1206"
        )
    if clear_gap_mm / max(body_w_mm, 1e-6) > 5.5 + 1e-4:
        reasons.append(
            f"clear_gap/width aspect ratio {clear_gap_mm / max(body_w_mm, 1e-6):.2f} (>5.5) is an unrealistic slender aspect ratio for a physical SMD chip"
        )

    best_key, best_spec = min(
        SMD_PACKAGES.items(),
        key=lambda kv: (
            abs(kv[1]["length_mm"] - body_len_mm) / kv[1]["length_mm"]
            + abs(kv[1]["width_mm"] - body_w_mm) / kv[1]["width_mm"]
            + abs(kv[1]["default_gap_mm"] - clear_gap_mm) / max(kv[1]["default_gap_mm"], 0.2)
        ),
    )
    matched = f"{best_key} ({best_spec['length_mm']:g}x{best_spec['width_mm']:g}mm)"
    return len(reasons) == 0, reasons, matched


def snap_grid(value: float, grid_mm: float = 0.1) -> float:
    """Quantize a coordinate cleanly to grid_mm if grid_mm > 0."""
    v = float(value)
    if grid_mm <= 0.0:
        return round(v, 6)
    return round(round(v / grid_mm) * grid_mm, 6)


def coerce_board_mm(raw: Any, what: str = "board_mm") -> list[float]:
    """Normalize [w, h] or [xmin, ymin, xmax, ymax] into strictly positive 4-float bounds."""
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and not any(isinstance(x, (list, tuple)) for x in raw):
        r = [0.0, 0.0, float(raw[0]), float(raw[1])]
    elif isinstance(raw, (list, tuple)) and len(raw) == 4 and not any(isinstance(x, (list, tuple)) for x in raw):
        r = [float(x) for x in raw]
    else:
        raise ValueError(f"{what} must be [xmin, ymin, xmax, ymax] or [w, h], got {raw!r}")
    if not (r[2] > r[0] and r[3] > r[1]):
        raise ValueError(f"{what} needs xmax > xmin and ymax > ymin, got {r}")
    return r


class PortAnchor(BaseModel):
    """Named geometric port or semantic excitation anchor."""

    model_config = ConfigDict(extra="allow")

    name: str
    x: float
    y: float
    z: float = 0.0
    angle_deg: float = 0.0  # Outward normal angle in XY degrees (0=+X, 90=+Y, 180=-X, 270=-Y)
    width_mm: float = 1.6
    layer: str = "SignalCopper"
    port_type: Literal["internal", "lumped", "wave"] = "internal"
    modes: int = 1
    impedance_ohm: float = 50.0


class SubstrateSpecIR(BaseModel):
    """Single-substrate dielectric + copper defaults."""

    model_config = ConfigDict(extra="allow")

    name: str = "RO4350B"
    er: float = 3.66
    tand: float = 0.0037
    height_mm: float = 0.762
    copper_thickness_mm: float = 0.035


class ComponentInstanceIR(BaseModel):
    """One declarative RF PCell instance inside a PlanarGraphIR."""

    model_config = ConfigDict(extra="allow")

    id: str
    pcell: str
    params: dict[str, Any] = Field(default_factory=dict)
    layer: str = "SignalCopper"
    anchor: dict[str, float] | None = None

    @model_validator(mode="after")
    def _check_ascii(self) -> "ComponentInstanceIR":
        if not self.id.isascii():
            raise ValueError(f"Component id {self.id!r} must be ASCII")
        return self


class ConnectionIR(BaseModel):
    """Port-to-port snap edge joining two PCell instances."""

    model_config = ConfigDict(extra="forbid")

    src: str  # "<comp_id>.<port>"
    dst: str  # "<comp_id>.<port>"
    offset_mm: tuple[float, float] = (0.0, 0.0)


class ExternalPortBindIR(BaseModel):
    """Bind an HFSS lumped/wave port to an exposed PCell port (optionally extending flush to board edge)."""

    model_config = ConfigDict(extra="allow")

    name: str
    target: str  # "<comp_id>.<port>"
    port_type: Literal["lumped", "wave", "sma"] = "lumped"
    extend_to_board_edge: bool = True
    modes: int = 1
    impedance_ohm: float = 50.0
    wave_width_mm: float | None = None

    @model_validator(mode="after")
    def _check_ascii(self) -> "ExternalPortBindIR":
        if not self.name.isascii():
            raise ValueError(f"Port name {self.name!r} must be ASCII")
        return self


class ResistorBindIR(BaseModel):
    """Semantic resistor sheet bound cleanly across two component ports with controlled overlap."""

    model_config = ConfigDict(extra="allow")

    name: str = "R1"
    p1: str  # "<comp_id>.<port>"
    p2: str  # "<comp_id>.<port>"
    resistance_ohm: float = 100.0
    width_mm: float = 0.8
    overlap_mm: float = 0.2
    smd_package: str | None = None

    @model_validator(mode="after")
    def _check_ascii(self) -> "ResistorBindIR":
        if not self.name.isascii():
            raise ValueError(f"Resistor name {self.name!r} must be ASCII")
        return self


class PlanarGraphIR(BaseModel):
    """Declarative port-snapping planar or multilayer RF circuit/antenna topology IR."""

    model_config = ConfigDict(extra="allow")

    board_mm: list[float] | None = None
    board_margin_mm: float = 6.0
    grid_mm: float = 0.1
    auto_fill_corners: bool = True
    allow_em_coupling: bool = False
    attach_sma_connectors: bool = False
    substrate: SubstrateSpecIR = Field(default_factory=SubstrateSpecIR)
    stackup: dict[str, Any] | None = None
    components: list[ComponentInstanceIR]
    connections: list[ConnectionIR] = Field(default_factory=list)
    ports: list[ExternalPortBindIR] = Field(default_factory=list)
    resistors: list[ResistorBindIR] = Field(default_factory=list)
    vias: list[dict[str, Any]] = Field(default_factory=list)
    via_fences: list[dict[str, Any]] = Field(default_factory=list)
    ground_windows_mm: list[list[float]] = Field(default_factory=list)


class Solid3DOpIR(BaseModel):
    """Single constructive 3D feature or Boolean subtraction op in local/global coordinates."""

    model_config = ConfigDict(extra="allow")

    name: str
    op: Literal["union", "subtract"] = "union"
    shape: Literal["box", "cylinder", "loft_rect"] = "box"
    origin_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    size_mm: list[float] | None = None
    radius_mm: float | None = None
    height_mm: float | None = None
    axis: Literal["X", "Y", "Z"] = "Z"
    profile_start_mm: list[float] | None = None  # [w, h] for loft_rect
    profile_end_mm: list[float] | None = None    # [w, h] for loft_rect
    length_mm: float | None = None
    fillet_mm: float = 0.0
    role: str = "cavity"

    @model_validator(mode="after")
    def _check_ascii(self) -> "Solid3DOpIR":
        if not self.name.isascii():
            raise ValueError(f"3D op name {self.name!r} must be ASCII")
        return self


class Solid3DIR(BaseModel):
    """Declarative CSG/B-Rep 3D IR for waveguide cavities, horns, screws, and milled housings."""

    model_config = ConfigDict(extra="allow")

    name: str = "RF_Solid3D"
    material: str = "vacuum"
    er: float = 1.0
    tand: float = 0.0
    fillet_edges_mm: float = 0.0
    ops: list[Solid3DOpIR]
    ports: list[dict[str, Any]] = Field(default_factory=list)


class CompiledModel(BaseModel):
    """Single-Source-of-Truth compiled artifact consumed by preflight, visual audit, PyEDB, and HFSS."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    kind: Literal["planar_graph", "planar_legacy", "multilayer", "solid_3d"]
    board_mm: list[float] = Field(default_factory=list)
    layer_polygons: dict[str, list[list[list[float]]]] = Field(default_factory=dict)
    layer_areas_mm2: dict[str, float] = Field(default_factory=dict)
    expected_volumes_mm3: dict[str, float] = Field(default_factory=dict)
    port_anchors: list[PortAnchor] = Field(default_factory=list)
    resistors: list[dict[str, Any]] = Field(default_factory=list)
    vias: list[dict[str, Any]] = Field(default_factory=list)
    via_fence_audits: list[dict[str, Any]] = Field(default_factory=list)
    ground_windows_mm: list[list[float]] = Field(default_factory=list)
    legacy_layout: dict[str, Any] = Field(default_factory=dict)
    drc_summary: dict[str, Any] = Field(default_factory=dict)
    step_path: str | None = None
    brep_audit: dict[str, Any] = Field(default_factory=dict)
