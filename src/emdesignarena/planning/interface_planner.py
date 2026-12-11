"""Classify planned boundaries. No CAD proximity or mode conversion is inferred."""


def classify_interface(*, same_layer: bool, compatible_ports: bool,
                       coincident_boundary: bool, strong_coupling: bool) -> dict:
    if not compatible_ports:
        return {"status": "INVALID", "reason": "no supported explicit modal/impedance transformation"}
    if strong_coupling:
        return {"status": "JOINT_EM_REQUIRED", "reason": "declared coupled neighborhood must be jointly solved"}
    if not same_layer:
        return {"status": "TRANSITION_REQUIRED", "candidate_types": ["via_transition", "aperture_coupling"],
                "reason": "layer crossing; alternatives need separate layout and EM evidence"}
    if coincident_boundary:
        return {"status": "DIRECT", "reason": "declared aligned shared design boundary, not CAD verified"}
    return {"status": "TRANSITION_REQUIRED", "candidate_types": ["routed_line"], "reason": "same-layer separated boundaries require explicit routing"}
