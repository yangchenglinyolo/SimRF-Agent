"""Axis-aligned layer-aware envelopes; no CAD/DFM or packing optimizer claim."""
from dataclasses import dataclass

from ..contracts import ContractError
from ..contracts.hierarchy import _number, _text


@dataclass(frozen=True)
class GeometryEnvelope:
    module_id: str
    layer: str
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    clearance_mm: float
    kind: str

    def __post_init__(self):
        _text(self.module_id, "module_id")
        _text(self.layer, "layer")
        for key in ("x_mm", "y_mm", "width_mm", "height_mm", "clearance_mm"):
            _number(getattr(self, key), key, positive=key in {"width_mm", "height_mm"})
        if self.clearance_mm < 0 or self.kind not in {"occupied", "keepout"}:
            raise ContractError("nonnegative clearance and occupied/keepout kind required")


def check_envelopes(envelopes, *, board_width_mm, board_height_mm, allowed_overlap_pairs=()):
    _number(board_width_mm, "board_width_mm", positive=True)
    _number(board_height_mm, "board_height_mm", positive=True)
    if not envelopes or any(type(e) is not GeometryEnvelope for e in envelopes):
        raise ContractError("explicit nonempty typed envelopes required")
    names = [(e.module_id, e.layer) for e in envelopes]
    if len(set(names)) != len(names):
        raise ContractError("one envelope per instance/layer in this version")
    exceptions = set()
    known = {e.module_id for e in envelopes}
    for a, b in allowed_overlap_pairs:
        if a == b or a not in known or b not in known:
            raise ContractError("explicit known overlap exception pairs required")
        exceptions.add(frozenset((a, b)))
    issues = []
    for e in envelopes:
        c = e.clearance_mm
        if e.x_mm - c < 0 or e.y_mm - c < 0 or e.x_mm + e.width_mm + c > board_width_mm or e.y_mm + e.height_mm + c > board_height_mm:
            issues.append({"code": "BOARD_BOUNDARY", "module_id": e.module_id})
    for i, a in enumerate(envelopes):
        for b in envelopes[i + 1:]:
            if a.layer != b.layer or frozenset((a.module_id, b.module_id)) in exceptions:
                continue
            c = a.clearance_mm + b.clearance_mm
            if (a.x_mm < b.x_mm + b.width_mm + c and b.x_mm < a.x_mm + a.width_mm + c
                    and a.y_mm < b.y_mm + b.height_mm + c and b.y_mm < a.y_mm + a.height_mm + c):
                issues.append({"code": "ENVELOPE_OVERLAP", "modules": [a.module_id, b.module_id], "layer": a.layer})
    return {"status": "FAIL" if issues else "WITHIN_DECLARED_ENVELOPES", "issues": issues,
            "cad_verified": False, "scope": "axis_aligned_expanded_rectangles_only"}
