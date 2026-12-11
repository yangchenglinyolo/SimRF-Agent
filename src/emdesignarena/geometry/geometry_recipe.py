from dataclasses import dataclass, field, asdict
import hashlib
import json

from ..predesign.transmission_line import positive


@dataclass(frozen=True)
class Stackup:
    """Single dielectric coupon; dimensions must be supplied, not inferred as DFM."""
    identifier: str
    height_mm: float
    er: float
    copper_mm: float
    loss_tangent: float = 0.0
    source: str = "engineering_assumption"

    def __post_init__(self):
        positive(height_mm=self.height_mm, er=self.er, copper_mm=self.copper_mm)
        if self.er < 1 or not 0 <= self.loss_tangent < 1 or not self.identifier or not self.source:
            raise ValueError("invalid material or missing stackup identity/source")


@dataclass(frozen=True)
class Recipe:
    template: str
    stackup: Stackup
    parameters: dict
    frequency_hz: float
    revision: str = "1.0"
    units: str = "mm"
    connections: dict = field(default_factory=dict)

    def identity(self, solver_config=None, backend="preview"):
        payload = {"recipe": asdict(self), "compiler": "pggs-0.3.4.1", "backend": backend,
                   "solver_config": solver_config}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
