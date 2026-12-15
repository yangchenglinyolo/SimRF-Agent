"""Experimental M5 (Physics-Guided Idea Generation) & M6 (Physics-Guided Design Space Expansion) protocols.

NOTE (Scientific Integrity):
M5 and M6 are EXPERIMENTAL data protocols and diagnostic tools. Their effectiveness
relative to direct LLM synthesis or black-box numerical optimization has NOT yet been
established via controlled ablation experiments. All circuit-level Jacobian and screening
outputs must remain explicitly labeled as circuit-level predictions (unverified by HFSS).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

import numpy as np

VALID_NOVELTY_CLASSES = frozenset({
    "existing_method",
    "method_transfer",
    "structural_improvement",
    "candidate_novel",
})

VALID_IDEA_STATUSES = frozenset({
    "registered",
    "screened_circuit",
    "rejected_dfm",
    "hfss_tested",
    "falsified",
    "accepted",
})


@dataclass
class ResearchIdeaCard:
    """Structured M5/M6 record for a physics-motivated RF design idea or space expansion."""

    idea_id: str
    task_id: str
    title: str
    physical_basis: str
    literature_refs: list[dict[str, str]]
    math_model: str
    expected_effect: str
    side_effects: str
    falsification_condition: str
    verification_cost: dict[str, Any]
    novelty_classification: str
    pre_sim_prediction: dict[str, Any]
    acceptance_gate: dict[str, Any]
    status: str = "registered"
    post_sim_comparison: dict[str, Any] = field(default_factory=dict)
    m6_expansion_metrics: dict[str, Any] = field(default_factory=dict)
    experimental_module: str = "M5_M6_EXPERIMENTAL"

    def validate(self) -> None:
        """Validate mandatory scientific tracking fields before registration or serialization."""
        required_text = {
            "idea_id": self.idea_id,
            "task_id": self.task_id,
            "title": self.title,
            "physical_basis": self.physical_basis,
            "math_model": self.math_model,
            "expected_effect": self.expected_effect,
            "side_effects": self.side_effects,
            "falsification_condition": self.falsification_condition,
        }
        for k, v in required_text.items():
            if not str(v).strip():
                raise ValueError(f"ResearchIdeaCard({self.idea_id}) missing required text field: {k}")
        if self.novelty_classification not in VALID_NOVELTY_CLASSES:
            raise ValueError(
                f"Invalid novelty_classification {self.novelty_classification!r}; "
                f"expected one of {sorted(VALID_NOVELTY_CLASSES)}"
            )
        if self.status not in VALID_IDEA_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; expected one of {sorted(VALID_IDEA_STATUSES)}"
            )
        if not self.literature_refs:
            raise ValueError(f"ResearchIdeaCard({self.idea_id}) requires literature_refs (empty list disallowed)")
        if not self.pre_sim_prediction:
            raise ValueError(f"ResearchIdeaCard({self.idea_id}) requires pre_sim_prediction registered before HFSS")
        if not self.acceptance_gate:
            raise ValueError(f"ResearchIdeaCard({self.idea_id}) requires explicit acceptance_gate")
        if self.status in {"hfss_tested", "accepted", "falsified"} and not self.post_sim_comparison:
            raise ValueError(
                f"ResearchIdeaCard({self.idea_id}) status={self.status} requires post_sim_comparison"
            )

    def to_dict(self) -> dict[str, Any]:
        """Validate and export as a JSON-serializable dict."""
        self.validate()
        return asdict(self)


def normalized_jacobian_analysis(
    J_raw: Sequence[Sequence[float]] | np.ndarray,
    dx_scales: Sequence[float],
    dy_tolerances: Sequence[float],
    var_names: Sequence[str],
    metric_names: Sequence[str],
    *,
    source_label: str,
    signed_response: bool = False,
    residual_vector: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute dimensionless J_tilde = D_y^{-1} J D_x, SVD effective rank, and unit-invariant angles.

    Parameters
    ----------
    J_raw:
        Shape (m, n) raw sensitivity matrix where entry (i, k) = d(metric_i) / d(var_k).
    dx_scales:
        Length-n positive adjustment scales per variable (D_x diagonal, e.g. realizable step in mm).
    dy_tolerances:
        Length-m positive target tolerances per metric (D_y diagonal, e.g. 0.3 dB, 3.0 deg).
    var_names / metric_names:
        Labels corresponding to columns and rows of J_raw.
    source_label:
        Explicit provenance string (e.g. 'CIRCUIT_LEVEL_UNVERIFIED_BY_HFSS' or 'HFSS_2026_1_S4P').
    signed_response:
        True when J_raw evaluates fixed-frequency signed derivatives rather than unsigned worst-case extrema.
    residual_vector:
        Optional length-m raw error vector (current - target) in metric units to estimate linearized
        normalized step norm & residual reduction ratio under bounded ||du||_2 <= 1.
    """
    J = np.asarray(J_raw, dtype=float)
    dx = np.asarray(dx_scales, dtype=float)
    dy = np.asarray(dy_tolerances, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J_raw must be 2D, got shape {J.shape}")
    m, n = J.shape
    if dx.shape != (n,) or np.any(dx <= 0):
        raise ValueError(f"dx_scales must have shape ({n},) with strictly positive entries")
    if dy.shape != (m,) or np.any(dy <= 0):
        raise ValueError(f"dy_tolerances must have shape ({m},) with strictly positive entries")
    if len(var_names) != n or len(metric_names) != m:
        raise ValueError("var_names / metric_names lengths must match J_raw shape")

    D_y_inv = np.diag(1.0 / dy)
    D_x = np.diag(dx)
    J_tilde = D_y_inv @ J @ D_x

    _, svals, _ = np.linalg.svd(J_tilde, full_matrices=False)
    svals_list = [float(sv) for sv in svals]
    sigma_max = svals_list[0] if svals_list else 0.0
    sigma_min = svals_list[-1] if svals_list else 0.0
    cond = (sigma_max / sigma_min) if sigma_min > 1e-12 else float("inf")

    # Shannon spectral effective rank (Roy & Vetterli 2007): exp(-sum p_i ln p_i), p_i = s_i^2 / sum s_j^2
    energy = float(np.sum(svals ** 2))
    if energy > 1e-24:
        p = (svals ** 2) / energy
        p_nz = p[p > 1e-18]
        eff_rank_entropy = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
        eff_rank_tol10 = int(np.sum(svals > 0.1 * sigma_max))
    else:
        eff_rank_entropy = 0.0
        eff_rank_tol10 = 0

    col_norms = [float(np.linalg.norm(J_tilde[:, k])) for k in range(n)]
    pairwise_angles: list[dict[str, Any]] = []
    min_angle = 90.0 if n >= 2 else 0.0
    max_angle = 0.0
    for i in range(n):
        ni = col_norms[i]
        for j in range(i + 1, n):
            nj = col_norms[j]
            if ni > 1e-12 and nj > 1e-12:
                cos_val = float(np.dot(J_tilde[:, i], J_tilde[:, j]) / (ni * nj))
                ang = math.degrees(math.acos(min(1.0, max(-1.0, abs(cos_val)))))
            else:
                cos_val = 0.0
                ang = 0.0
            min_angle = min(min_angle, ang)
            max_angle = max(max_angle, ang)
            pairwise_angles.append({
                "var_a": var_names[i],
                "var_b": var_names[j],
                "cosine": round(cos_val, 6),
                "decoupling_angle_deg": round(ang, 3),
            })

    # Optional linearized reachability: min || J_tilde u + r_tilde ||_2 with ||u||_2 <= 1 (or damped LS)
    reachability: dict[str, Any] = {}
    if residual_vector is not None:
        r_raw = np.asarray(residual_vector, dtype=float)
        if r_raw.shape != (m,):
            raise ValueError(f"residual_vector must have shape ({m},)")
        r_tilde = r_raw / dy
        r_norm = float(np.linalg.norm(r_tilde))
        # Damped pseudoinverse step u = -(J_tilde^T J_tilde + lam I)^{-1} J_tilde^T r_tilde
        u_ls, *_ = np.linalg.lstsq(J_tilde, -r_tilde, rcond=0.05)
        u_norm = float(np.linalg.norm(u_ls))
        scale = 1.0 if u_norm <= 1.0 or u_norm <= 1e-12 else (1.0 / u_norm)
        r_after = r_tilde + J_tilde @ (u_ls * scale)
        after_norm = float(np.linalg.norm(r_after))
        reachability = {
            "initial_normalized_residual_norm": round(r_norm, 6),
            "bounded_step_residual_norm": round(after_norm, 6),
            "fractional_reduction": round((r_norm - after_norm) / max(r_norm, 1e-12), 6),
            "ls_step_norm": round(u_norm, 6),
        }

    return {
        "source": source_label,
        "signed_fixed_frequency": bool(signed_response),
        "var_names": list(var_names),
        "metric_names": list(metric_names),
        "dx_scales": [float(v) for v in dx],
        "dy_tolerances": [float(v) for v in dy],
        "J_tilde": np.round(J_tilde, 6).tolist(),
        "col_sensitivity_norms": {var_names[k]: round(col_norms[k], 6) for k in range(n)},
        "singular_values": [round(sv, 6) for sv in svals_list],
        "condition_number": round(cond, 4) if math.isfinite(cond) else None,
        "effective_rank_entropy": round(eff_rank_entropy, 4),
        "effective_rank_tol10": eff_rank_tol10,
        "max_pairwise_decoupling_angle_deg": round(max_angle, 3),
        "min_pairwise_decoupling_angle_deg": round(min_angle, 3),
        "pairwise_angles": pairwise_angles,
        "linearized_reachability": reachability,
    }


def compare_design_space_expansions(
    baseline_name: str,
    baseline_jac: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """M6 experimental comparison of design-space expansions vs baseline normalized Jacobian."""
    base_rank = float(baseline_jac["effective_rank_entropy"])
    base_smin = float(baseline_jac["singular_values"][-1]) if baseline_jac["singular_values"] else 0.0
    rows: list[dict[str, Any]] = []
    for name, jac in candidates.items():
        svals = jac["singular_values"]
        smin = float(svals[-1]) if svals else 0.0
        rank = float(jac["effective_rank_entropy"])
        max_ang = float(jac["max_pairwise_decoupling_angle_deg"])
        red = float(jac.get("linearized_reachability", {}).get("fractional_reduction", 0.0))
        rows.append({
            "candidate_id": name,
            "source": jac["source"],
            "effective_rank_entropy": rank,
            "delta_rank_vs_base": round(rank - base_rank, 4),
            "effective_rank_tol10": int(jac["effective_rank_tol10"]),
            "sigma_min": round(smin, 6),
            "delta_sigma_min_vs_base": round(smin - base_smin, 6),
            "condition_number": jac["condition_number"],
            "max_decoupling_angle_deg": max_ang,
            "linearized_residual_reduction": round(red, 4),
            "adds_effective_dof": bool(rank > base_rank + 0.05 and smin > max(base_smin * 1.1, 0.05)),
        })
    rows.sort(
        key=lambda r: (
            r["linearized_residual_reduction"],
            r["effective_rank_entropy"],
            r["sigma_min"],
        ),
        reverse=True,
    )
    return {
        "experimental_m6": True,
        "baseline": baseline_name,
        "baseline_effective_rank_entropy": base_rank,
        "baseline_sigma_min": round(base_smin, 6),
        "ranked_expansions": rows,
    }
