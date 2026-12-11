"""Possible phase travel between measured codes for strictly positive, bounded steps."""
import math

from . import dual_hybrid_steps


def winding_controls(codes, step_limit):
    """Fill the fewest additional positions for disjoint candidate lifts, regardless of endpoint phase."""
    if not 0 < step_limit <= 180 or any(type(c) is not int or not 0 <= c <= 127 for c in codes):
        raise ValueError("Expected valid fixed codes and a positive step ceiling at most 180 degrees")
    max_gap = min(127, math.floor(360 / step_limit)) if step_limit > 360/127 else 127
    original = sorted(set(codes))
    anchors = sorted({0, 127, *original})
    added = []
    for a, b in zip(anchors, anchors[1:]):
        pieces = math.ceil((b-a) / max_gap)
        added.extend(a + (b-a)*i//pieces for i in range(1, pieces))
    return dict(registered_codes=original, boundary_codes_to_source=sorted({0,127}-set(original)),
                interior_codes_to_source=added, max_unambiguous_gap_steps=max_gap,
                planned_codes=sorted(anchors+added))


def phase_travel(anchors, step_limit, goal, *, undefined=()):
    """Compute the exact lifts compatible with the specified positive adjacent step ceiling.

    A lift over n missing or measured steps is possible iff its travel lies in (0, n*limit].
    Dividing the travel equally among n steps proves sufficiency for abstract phase samples.
    This imposes no assumptions about voltages or how the physical board fills missing codes.
    """
    if not 0 < step_limit <= 180 or not math.isfinite(goal) or goal <= 0:
        raise ValueError("Expected a positive phase target and a step ceiling at most 180 degrees")
    gaps = []
    previous = None
    total_principal = 0.
    first_turn = last_turn = 0
    for start, end, principal in anchors:
        if (not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end < 128
                or previous is not None and start < previous or not -180 <= principal <= 180):
            raise ValueError("Invalid ordered phase anchors")
        if previous is not None and start != previous and not undefined:
            raise ValueError("Discontinuous chain of measured code intervals")
        previous = end
        capacity = (end - start) * step_limit
        low = 0 if principal > 0 else 1
        high = math.floor((capacity - principal + 1e-10) / 360)
        choices = [principal + 360 * k for k in range(low, high + 1)]
        gaps.append(dict(codes=[start, end], principal_deg=principal, capacity_deg=capacity,
                         minimum_positive_deg=principal + 360 * low, possible_deg=choices))
        first_turn += low
        last_turn += high
        total_principal += principal
    impossible = [g["codes"] for g in gaps if not g["possible_deg"]]
    out = dict(gaps=gaps, incompatible_gaps=impossible, undefined_pairs=list(undefined),
               missing_edge_steps=None, total_span_intervals_deg=[], lower_end_open=None)
    if impossible:
        return dict(out, status="incompatible_measured_gap")
    if undefined or not gaps:
        return dict(out, status="undefined_phase")
    missing = gaps[0]["codes"][0] + 127 - gaps[-1]["codes"][1]
    spans = [[total_principal + 360 * k, total_principal + 360 * k + missing * step_limit]
             for k in range(first_turn, last_turn + 1)]
    if spans[-1][1] < goal - 1e-10:
        verdict = "insufficient_possible_span"
    elif len(gaps) == 127:
        verdict = "measured_row_meets_phase_targets"
    else:
        verdict = "compatible_with_missing_codes"
    return dict(out, status=verdict, missing_edge_steps=missing, lower_end_open=bool(missing),
                total_span_intervals_deg=spans)


def review(case, step_limit, goal, endpoints=None):
    """Audit native complex transmissions of one frozen code table and board at a time."""
    details = case["details"]
    proposal = None
    if "paired_phase_mesh" in details:
        from .paired_phase_evidence import replay
        base = replay(case)
        observed = base["observed"]
        if observed.get("resolution") == "one_mesh_only":
            records = [(f, "coarse", d) for f, d in zip(observed["direct_mhz"], observed["direct_step_deg"], strict=True)]
        else:
            records = [(r["mhz"], mesh, r[key]) for r in observed["direct_checks"]
                       for mesh, key in (("coarse", "coarse_deg"), ("fine", "fine_deg"))]
        rows = [dict(mhz=f, level="low", mesh=m, **phase_travel([(8, 9, d)], step_limit, goal)) for f, m, d in records]
        forecast = details["paired_phase_mesh"].get("ads_forecast")
        if forecast:
            import json
            from hub.rag.corpus import path_for
            # The native replay verified the digest of this selection against the frozen voltage table.
            selected = json.loads(path_for(forecast["proposal"]).read_bytes())["proposal"]["selection"]
            proposal = dict(action="source_fixed_winding_anchors",
                            tiers=[dict(tier=t, **winding_controls(
                                [c for row in selected if row["tier"] == t for c in row["codes"]], step_limit))
                                for t in sorted({r["tier"] for r in selected})],
                            scope="Includes previously selected, potentially unsolved commands. Use matched native records where available. These anchors can disambiguate whole turns conditional on the step limit; they cannot certify each intermediate step.")
    elif "heldout_phase_transfer" in details:
        from .phase_transfer import replay_holdout
        base = replay_holdout(case)
        observed = base["observed"]
        spec = details["heldout_phase_transfer"]
        i, j = spec["codes"]
        rows = [dict(mhz=f, level=spec["tier"], mesh=m, **phase_travel([(i, j, d)], step_limit, goal))
                for m, key in (("coarse", "coarse_deg"), ("fine", "fine_deg"))
                for f, d in zip(observed["mhz"], observed[key], strict=True)]
    else:
        base = dual_hybrid_steps.review(case, step_limit, endpoints)
        rows = []
        for row in base["rows"]:
            measured = sorted((p["codes"][0], p["codes"][1], p["signed_principal_deg"])
                              for p in row["adjacent"] + row["sparse"])
            rows.append(dict(variant=row["variant"], level=row["level"], mhz=row["mhz"],
                             **phase_travel(measured, step_limit, goal, undefined=row["undefined"])))
    result = dict(case_id=case["id"], step_limit_deg=step_limit, goal_deg=goal, rows=rows,
                evidence=base["evidence"],
                scope="Positive phase travel on each fixed row, at native sampled frequencies. Missing steps may take any positive value up to the ceiling. Feasibility is conditional on the observed phasors. Different tiers and frequencies are evaluated separately.")
    if proposal is not None:
        result["proposal"] = proposal
    return result
