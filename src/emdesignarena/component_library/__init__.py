"""Template availability is distinct from verified native components."""
TEMPLATES = {
    "microstrip": {"revision": "1.0", "maturity": "PREVIEW", "backend": "hfss3d", "scope": "single dielectric coupon"},
    "via_transition": {"revision": "1.0", "maturity": "PREVIEW", "backend": None, "scope": "two-layer coupon solids; G3 blocked"},
    "wilkinson": {"revision": "1.0", "maturity": "PREVIEW", "backend": None, "scope": "physics pre-calculation only"},
}
