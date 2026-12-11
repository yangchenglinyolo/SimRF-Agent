"""Register and evaluate a one-parameter phase-step correction on unseen command pairs."""
import json

import numpy as np

from .phase_metrology import signed_step


DIRECT_MHZ = np.arange(3400, 3601, 20)


def fit_gain(predicted, measured):
    p, y = (np.asarray(row, dtype=float) for row in (predicted, measured))
    if p.shape != (3,) or y.shape != (3,) or not np.isfinite([p, y]).all() or p @ p == 0:
        raise ValueError("Expected three finite, informative training anchors")
    return float(p @ y / (p @ p))


def register(card, baseline):
    """Use only the three directly solved coarse anchors of the original low-tier 8→9 pair."""
    from hub.rag.corpus import path_for

    obs = baseline["observed"]
    if obs.get("resolution") != "one_mesh_only" or obs["direct_mhz"] != [3400, 3500, 3600]:
        raise ValueError("Transfer predictions must be frozen using the original coarse three-anchor study")
    spec = card["details"]["paired_phase_mesh"]["ads_forecast"]
    metadata = json.loads(path_for(spec["record"]).read_bytes())
    if metadata["frequency_mhz"] != list(range(3400, 3601, 4)):
        raise ValueError("Different original ADS frequency table")
    selection = json.loads(path_for(spec["proposal"]).read_bytes())["proposal"]["selection"]
    fields = ("tier", "codes", "a_v", "b_v", "reasons")
    def identity(row):
        return tuple(tuple(row[k]) if isinstance(row[k], list) else row[k] for k in fields)
    if sorted(map(identity, selection)) != sorted(map(identity, metadata["rows"])):
        raise ValueError("Forecast and preregistered command selection differ")
    p = np.asarray(baseline["prediction"]["signed_deg"])[[0, 25, 50]]
    gain = fit_gain(p, obs["direct_step_deg"])
    holdouts = []
    with np.load(path_for(spec["bank"]), allow_pickle=False) as bank:
        for row in metadata["rows"]:
            tier = row["tier"]
            i, j = row["codes"]
            if (j != i + 1 or not np.array_equal(bank["a_v"][tier,i:j+1], row["a_v"])
                    or bank["b_v"][tier] != row["b_v"]):
                raise ValueError("Forecast uses another voltage table")
            step = signed_step(*bank["matrices"][tier,i:j+1,:,1,0])
            np.testing.assert_allclose(step, row["signed_deg"], atol=1e-10, rtol=0)
            if tier == 0 and [i, j] == [8, 9]:
                continue
            raw = step[::5]
            holdouts.append(dict(**{k: row[k] for k in fields}, raw_deg=raw.tolist(),
                                 scaled_deg=(raw * gain).tolist()))
    holdouts.sort(key=lambda r: ("prespecified_midpoint" not in r["reasons"], r["tier"], r["codes"][0]))
    return dict(case_id=card["id"], evidence=baseline["evidence"],
                observed=dict(training_codes=[8, 9], training_tier=0, training_mhz=obs["direct_mhz"],
                              direct_step_deg=obs["direct_step_deg"]),
                prediction=dict(notice="电路级预测，未经 HFSS 验证", gain=gain, intercept_deg=0,
                                direct_mhz=DIRECT_MHZ.tolist(), rows=holdouts),
                proposal=dict(action="measure_registered_phase_transfer",
                              fit="Least squares through the origin on the coarse training pair, frozen before holdout solves.",
                              scoring="For each pair, compare raw and scaled absolute errors on all direct points and on resolved directions. Report mesh sensitivity and unresolved counts. Report within-tier and cross-tier results separately.",
                              decision="An absolute-error advantage is resolved on a pair only when its worst-case mean advantage over both-mesh empirical intervals exceeds zero. Do not extrapolate to untested codes."))


def evaluate(mhz, coarse_deg, fine_deg, raw_deg, scaled_deg):
    """Score identical fixed commands on two meshes. Preserve unresolved and reversed directions."""
    if not np.array_equal(mhz, DIRECT_MHZ):
        raise ValueError("Expected the registered eleven direct frequencies")
    c, f, raw, scaled = (np.asarray(row, dtype=float) for row in (coarse_deg, fine_deg, raw_deg, scaled_deg))
    if any(row.shape != DIRECT_MHZ.shape for row in (c, f, raw, scaled)) or not np.isfinite([c, f, raw, scaled]).all():
        raise ValueError("Incomplete direct phase steps or predictions")
    if max(np.max(abs(c)), np.max(abs(f))) >= 90:
        raise ValueError("Ambiguous adjacent-command phase lift")
    delta = abs(f - c)
    lo, hi = f - delta, f + delta
    resolved = (lo > 0) | (hi < 0)
    # The difference of distances to two fixed predictions is monotone in the observation.
    def advantage(y):
        return abs(raw - y) - abs(scaled - y)
    lower = np.minimum(advantage(lo), advantage(hi))
    upper = np.maximum(advantage(lo), advantage(hi))
    def score(v, mask):
        if not mask.any():
            return None
        errors = (v - f)[mask]
        return dict(mae_deg=float(abs(errors).mean()), rmse_deg=float(np.sqrt(np.mean(errors**2))),
                    direction_matches=int(np.sum(np.sign(v[mask]) == np.sign(f[mask]))), points=len(errors))
    return dict(mhz=DIRECT_MHZ.tolist(), coarse_deg=c.tolist(), fine_deg=f.tolist(),
                empirical_lower_deg=lo.tolist(), empirical_upper_deg=hi.tolist(),
                unresolved_mhz=DIRECT_MHZ[~resolved].tolist(), reversed_mhz=DIRECT_MHZ[hi < 0].tolist(),
                positive_within_step_mhz=DIRECT_MHZ[(lo > 0) & (hi <= 7)].tolist(),
                above_step_mhz=DIRECT_MHZ[lo > 7].tolist(),
                raw=dict(all=score(raw,np.ones_like(resolved)), resolved=score(raw,resolved)),
                scaled=dict(all=score(scaled,np.ones_like(resolved)), resolved=score(scaled,resolved)),
                mean_mae_advantage_interval_deg=[float(lower.mean()), float(upper.mean())],
                verdict=("scaled_lower_error" if lower.mean() > 0 else
                         "raw_lower_error" if upper.mean() < 0 else "unresolved"),
                scope="One fixed pair at eleven directly solved frequencies. The two meshes give empirical sensitivity.")


def replay_holdout(card):
    from hub.rag.corpus import path_for, digest, check_native_runs
    from .dual_hybrid_interstage import same_observations
    from .paired_phase_evidence import transmission

    d = card["details"]
    spec = d["heldout_phase_transfer"]
    check_native_runs(d, 4)
    receipt = json.loads(path_for(spec["offer"]).read_bytes())
    raw_protocol = json.loads(path_for(spec["protocol"]).read_bytes())
    if (raw_protocol["pins"][spec["original_offer"]] != digest(path_for(spec["offer"]))
            or raw_protocol["pairs"] != receipt["prediction"]["rows"]):
        raise ValueError("Model forecasts were changed after registration")
    row, = (r for r in raw_protocol["pairs"] if (r["tier"],r["codes"]) == (spec["tier"],spec["codes"]))
    runs = {r["arm"]: r for r in d["native_runs"]}
    steps = []
    counts = []
    evidence = []
    if len(spec["endpoints"]) != 2 or len(runs) != 4 or {a for pair in spec["endpoints"] for a in pair} != set(runs):
        raise ValueError("Expected four independent endpoint projects")
    for before, after in spec["endpoints"]:
        pair = [runs[before],runs[after]]
        if pair[0]["mesh_partner_arm"] != after or pair[1]["mesh_partner_arm"] != before:
            raise ValueError("Endpoints do not share the registered volume mesh")
        for run, code, volts in zip(pair,row["codes"],row["a_v"],strict=True):
            rel = json.loads(path_for(run["release"]).read_bytes())
            cfg = json.loads(path_for(run["configuration"]).read_bytes())
            if (rel["pins"][rel["state_config"]] != digest(path_for(run["configuration"]))
                    or rel["pins"][spec["original_protocol"]] != digest(path_for(spec["protocol"]))
                    or raw_protocol["created"] > rel["released_at"]
                    or (cfg["level"],cfg["code"],cfg["a_v"],cfg["b_v"]) != (row["tier"],code,volts,row["b_v"])
                    or run["direct_points"] != len(DIRECT_MHZ)):
                raise ValueError("Native command or timing differs from registration")
            evidence.append({k:run[k] for k in ("project","direct","mesh_identity","convergence","configuration")})
        counts.append(json.loads(path_for(pair[0]["mesh_identity"]).read_bytes())["tets_solved_inside"])
        steps.append(signed_step(*(transmission(path_for(run["direct"]),len(DIRECT_MHZ)) for run in pair)))
    if counts[0] >= counts[1]:
        raise ValueError("Expected the second mesh to be finer")
    score = evaluate(DIRECT_MHZ,*steps,row["raw_deg"],row["scaled_deg"])
    if not same_observations(score, json.loads(path_for(card["source"]).read_bytes())["score"]):
        raise ValueError("Archived transfer score differs from native replay")
    return dict(case_id=card["id"],observed={k:score[k] for k in ("mhz","coarse_deg","fine_deg","empirical_lower_deg",
                "empirical_upper_deg","positive_within_step_mhz","unresolved_mhz","reversed_mhz","above_step_mhz")},
                prediction=dict(notice=receipt["prediction"]["notice"],raw_deg=row["raw_deg"],scaled_deg=row["scaled_deg"],
                                raw_error=score["raw"],scaled_error=score["scaled"],
                                mean_mae_advantage_interval_deg=score["mean_mae_advantage_interval_deg"]),
                decision=score["verdict"],scope=score["scope"],evidence=evidence+[spec["offer"],spec["protocol"]])
