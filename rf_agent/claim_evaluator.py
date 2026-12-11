"""Atomic causal-claim evaluation, human annotation export, and judge agreement calibration."""

from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path
import random
from typing import Any

CLAIM_LABELS = ("Supported", "Contradicted", "Not Addressed")


def validate_atomic_claims(claims: list[dict[str, Any]]) -> None:
    """Validate required fields on decomposed atomic causal claims."""
    if not isinstance(claims, list):
        raise ValueError("Atomic claims must be a list")
    required = {"claim_id", "claim_text", "cited_evidence_ids", "causal_target"}
    for row in claims:
        if not isinstance(row, dict) or not required <= set(row.keys()):
            raise ValueError(f"Atomic claim missing required fields: {row}")
        if not isinstance(row["cited_evidence_ids"], list):
            raise ValueError(f"cited_evidence_ids must be a list in claim {row['claim_id']}")
        if "label" in row and row["label"] is not None and row["label"] not in CLAIM_LABELS:
            raise ValueError(f"Invalid atomic claim label: {row['label']}")


def deterministic_claim_audit(
    claims: list[dict[str, Any]],
    available_evidence_ids: set[str],
    *,
    valid_evidence: bool = True,
    knowledge_only_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Audit atomic causal claims for missing, hallucinated, invalid, or knowledge-only citations."""
    validate_atomic_claims(claims)
    knowledge_ids = set(knowledge_only_ids or set())
    audited: list[dict[str, Any]] = []

    for claim in claims:
        cited = [str(x) for x in claim["cited_evidence_ids"]]
        if not valid_evidence:
            status = "Not Addressed"
            reason = "invalid_or_unconverged_evidence"
        elif not cited:
            status = "Not Addressed"
            reason = "knowledge_only_or_missing_evidence_citation"
        elif all(cid in knowledge_ids for cid in cited):
            status = "Not Addressed"
            reason = "knowledge_only_or_missing_evidence_citation"
        elif any(cid not in available_evidence_ids for cid in cited):
            status = "Not Addressed"
            reason = "unverified_evidence_citation"
        else:
            status = "SupportedCandidate"
            reason = "cites_verified_current_evidence"

        audited.append(
            {
                "claim_id": claim["claim_id"],
                "causal_target": claim["causal_target"],
                "cited_evidence_ids": cited,
                "audit_status": status,
                "reason": reason,
            }
        )

    total = len(audited)
    eligible = sum(1 for row in audited if row["audit_status"] == "SupportedCandidate")
    unsupported = sum(1 for row in audited if row["audit_status"] == "Not Addressed")
    return {
        "total_claims": total,
        "citation_eligible_claims": eligible,
        "flagged_not_addressed_claims": unsupported,
        "supported_citation_eligible_rate": (eligible / total) if total else 1.0,
        "unsupported_flag_rate": (unsupported / total) if total else 0.0,
        "claims": audited,
    }


def export_human_annotation_sheet(run_records: list[dict[str, Any]], output_csv: Path) -> Path:
    """Export a condition-blind CSV worksheet for RF-literate human claim grading."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_id",
        "task_id",
        "claim_id",
        "evidence_summary",
        "claim_text",
        "cited_evidence_ids",
        "human_label",
        "annotator_notes",
    ]
    rows: list[dict[str, str]] = []
    idx = 0
    for rec in run_records:
        tid = str(rec["task_id"])
        ev_sum = str(rec.get("evidence_summary", ""))
        for claim in rec.get("atomic_claims", []):
            idx += 1
            rows.append(
                {
                    "row_id": f"ANN-{idx:04d}",
                    "task_id": tid,
                    "claim_id": str(claim["claim_id"]),
                    "evidence_summary": ev_sum,
                    "claim_text": str(claim["claim_text"]),
                    "cited_evidence_ids": ";".join(str(x) for x in claim.get("cited_evidence_ids", [])),
                    "human_label": "",
                    "annotator_notes": "",
                }
            )
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's unweighted kappa between two equal-length rating lists."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label sequences must be non-empty and of equal length")
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    categories = sorted(set(labels_a) | set(labels_b))
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return (po - pe) / (1.0 - pe)


def krippendorff_alpha_nominal(ratings: list[list[str | None]]) -> float:
    """Compute nominal Krippendorff's alpha across coders (rows = coders, cols = items)."""
    if not ratings or not ratings[0]:
        raise ValueError("Ratings matrix must be non-empty")
    n_items = len(ratings[0])
    if any(len(row) != n_items for row in ratings):
        raise ValueError("All coder rows must have equal item count")

    item_counts: list[dict[str, int]] = []
    total_counts: dict[str, int] = {}
    n_pairable_total = 0
    do_num = 0.0

    for j in range(n_items):
        vals = [row[j] for row in ratings if row[j] is not None]
        m = len(vals)
        if m < 2:
            continue
        counts: dict[str, int] = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
            total_counts[v] = total_counts.get(v, 0) + 1
        item_counts.append(counts)
        n_pairable_total += m
        # Observed disagreement within item j: sum_{c != k} n_c * n_k / (m - 1)
        pair_disagree = sum(c1 * c2 for k1, c1 in counts.items() for k2, c2 in counts.items() if k1 != k2)
        do_num += pair_disagree / (m - 1)

    if n_pairable_total < 2:
        raise ValueError("Insufficient pairable annotations to compute alpha")
    do = do_num / n_pairable_total

    de_num = sum(
        c1 * c2 for k1, c1 in total_counts.items() for k2, c2 in total_counts.items() if k1 != k2
    )
    de = de_num / (n_pairable_total * (n_pairable_total - 1))
    if math.isclose(de, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(do, 0.0, abs_tol=1e-12) else 0.0
    return 1.0 - (do / de)


def calibrate_llm_judge(human_labels: list[str], judge_labels: list[str]) -> dict[str, Any]:
    """Evaluate LLM claim-judge agreement against calibrated human labels."""
    if len(human_labels) != len(judge_labels) or not human_labels:
        raise ValueError("Human and judge label sequences must be non-empty and equal length")
    for lbl in (*human_labels, *judge_labels):
        if lbl not in CLAIM_LABELS:
            raise ValueError(f"Unsupported claim label: {lbl}")
    acc = sum(1 for h, j in zip(human_labels, judge_labels) if h == j) / len(human_labels)
    kappa = cohen_kappa(human_labels, judge_labels)
    matrix = {h: {j: 0 for j in CLAIM_LABELS} for h in CLAIM_LABELS}
    for h, j in zip(human_labels, judge_labels):
        matrix[h][j] += 1
    return {
        "n_claims": len(human_labels),
        "exact_agreement": acc,
        "cohen_kappa": kappa,
        "confusion_matrix": matrix,
    }


def paired_sign_flip_pvalue(
    scores_a: list[float],
    scores_b: list[float],
    *,
    max_exact_n: int = 12,
    mc_samples: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation p-value (exact when n <= max_exact_n)."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Score lists must be non-empty and equal length")
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    obs = abs(sum(diffs) / len(diffs))
    n = len(diffs)
    if n <= max_exact_n:
        extreme = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(sum(s * d for s, d in zip(signs, diffs)) / n)
            if val >= obs - 1e-12:
                extreme += 1
        return extreme / total

    rng = random.Random(seed)
    extreme = 0
    for _ in range(mc_samples):
        val = abs(sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in diffs) / n)
        if val >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (mc_samples + 1)
