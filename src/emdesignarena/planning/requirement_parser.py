"""Conservative extraction for a documented Chinese/English RF brief subset.

This is not a general natural-language intent parser. Unrecognized prose is
retained verbatim for review and prevents the brief from being called frozen.
"""
import re

from ..contracts import ContractError
from ..contracts.architecture_proposal import ArrayRequirements, REQUIREMENTS_SCHEMA


def parse_requirements(text: str, *, system_id: str = "array_request") -> dict:
    if not isinstance(text, str) or not text.strip() or len(text) > 20000:
        raise ContractError("brief must be 1..20000 characters")
    values = {"schema": REQUIREMENTS_SCHEMA, "system_id": system_id}
    extracted = {}
    conflicts = []

    def assign(field, matches, transform):
        candidates = [(m.group(0), transform(m)) for m in matches]
        if not candidates:
            return
        if any(value != candidates[0][1] for _, value in candidates):
            conflicts.append(field)
            return
        values[field] = candidates[0][1]
        extracted[field] = [source for source, _ in candidates]

    assign("rows", re.finditer(r"(\d+)\s*[×xX*]\s*(\d+)", text), lambda m: int(m[1]))
    assign("cols", re.finditer(r"(\d+)\s*[×xX*]\s*(\d+)", text), lambda m: int(m[2]))
    assign("frequency_hz", re.finditer(r"(\d+(?:\.\d+)?)\s*[-–—~至]\s*(\d+(?:\.\d+)?)\s*(GHz|MHz)", text, re.I),
           lambda m: [float(m[1]) * (1e9 if m[3].lower() == "ghz" else 1e6), float(m[2]) * (1e9 if m[3].lower() == "ghz" else 1e6)])
    assign("scan_max_deg", re.finditer(r"(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*(?:°|度|deg)", text, re.I), lambda m: float(m[1]))
    assign("phase_bits", re.finditer(r"(\d+)\s*[- ]?\s*(?:bit|位)\s*(?:移相|phase)", text, re.I), lambda m: int(m[1]))
    assign("reference_impedance_ohm", re.finditer(r"(?:参考阻抗|reference\s+impedance)\s*[:：=]?\s*(\d+(?:\.\d+)?)\s*(?:Ω|ohm)", text, re.I), lambda m: float(m[1]))
    assign("feed_layer", re.finditer(r"(?:馈电层|feed\s+layer)\s*[:：=]?\s*(L\d+)", text, re.I), lambda m: m[1].upper())
    assign("radiator_layer", re.finditer(r"(?:天线层|radiator\s+layer)\s*[:：=]?\s*(L\d+)", text, re.I), lambda m: m[1].upper())
    # These deliberately narrow positive phrases don't infer from a bare '2-bit'.
    positive = re.search(r"(?:要求|必须|需)(?:每个)?阵元独立(?:控制|移相)|require\s+independent\s+element\s+control", text, re.I)
    negated = re.search(r"(?:不要求|不必|无需|不需要|不需).{0,12}阵元独立(?:控制|移相)|not\s+require\s+independent\s+element\s+control", text, re.I)
    if positive and not negated:
        values["control_granularity"] = "element"
        extracted["control_granularity"] = ["explicit independent-element phrase; review original text"]
    elif negated:
        conflicts.append("control_granularity_requires_review")
    req = ArrayRequirements.from_dict(values)
    return {"requirements": req.to_dict(), "source_text": text, "extracted_fields": extracted,
            "conflicting_fields": sorted(set(conflicts)), "unresolved_requirements": list(req.unresolved()),
            "status": "UNRESOLVED_REQUIREMENT", "requires_semantic_review": True,
            "parser": "conservative-pattern-extractor-v1"}
