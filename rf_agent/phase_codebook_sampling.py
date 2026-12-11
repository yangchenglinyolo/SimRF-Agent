"""Choose which original adjacent voltage commands to measure beyond the first shared-mesh pair."""
import json
import numpy as np

from .phase_metrology import signed_step


def screen(frequency_mhz, signal, voltages, b_v):
    f = np.asarray(frequency_mhz)
    z = np.asarray(signal)
    a = np.asarray(voltages, dtype=float)
    b = np.asarray(b_v, dtype=float)
    if (not np.array_equal(f, np.arange(3400, 3601, 4)) or z.shape != (2, 128, 51)
            or a.shape != (2, 128) or b.shape != (2,) or not np.isfinite(a).all()
            or not np.isfinite(b).all() or np.any(np.diff(a, axis=1) <= 0)):
        raise ValueError("Expected two frozen, ordered 128-command tables and 51 frequencies")
    phase = signed_step(z[:, :-1], z[:, 1:])
    if np.max(np.abs(phase)) >= 90:
        raise ValueError("An adjacent command has an ambiguous phase lift")
    smallest = phase.min(axis=2)
    largest = phase.max(axis=2)
    chosen = []
    for tier in range(2):
        reasons = {}
        for reason, code in (("smallest_signed_step", int(np.argmin(smallest[tier]))),
                             ("largest_signed_step", int(np.argmax(largest[tier]))),
                             ("prespecified_midpoint", 63)):
            reasons.setdefault(code, []).append(reason)
        for code, why in reasons.items():
            steps = phase[tier, code]
            chosen.append(dict(tier=tier, codes=[code, code+1], a_v=a[tier,code:code+2].tolist(),
                               b_v=float(b[tier]), reasons=why, minimum_mhz=int(f[steps.argmin()]),
                               maximum_mhz=int(f[steps.argmax()])))
    return dict(selected=chosen, smallest_step_deg=smallest.tolist(), largest_step_deg=largest.tolist(),
                fixed_pairs_per_tier=127, scope="ADS ranking only. Midpoint commands are fixed before examining the ranking.")


def propose(case):
    from hub.rag.corpus import path_for
    details = case["details"]
    item, = (r for r in details["coupled_comparison"] if r["name"] == "board")
    record = details["tandem_board_six"]["substitution"]
    metadata = json.loads(path_for(record).read_bytes())
    with np.load(path_for(item["curves"]), allow_pickle=False) as bank:
        if not np.array_equal(bank["board_a"], item["a_v"]) or metadata["a_v"] != item["a_v"] or metadata["b_v"] != item["b_v"]:
            raise ValueError("Command table differs from the original ADS study")
        f = bank["f"] * 1000
        np.testing.assert_allclose(f, np.arange(3400,3601,4), rtol=0, atol=1e-6)
        ranked = screen(np.rint(f).astype(int), bank[item["signal"]], item["a_v"], item["b_v"])
    evidence = [record, item["curves"], details["native_runs"][0]["project"], details["native_runs"][0]["export"]]
    return dict(case_id=case["id"], evidence=evidence,
                observed=dict(tiers=2, fixed_commands_per_tier=128, frequency_points=len(f), command_table=record),
                prediction=dict(notice="电路级预测，未经 HFSS 验证", **ranked),
                proposal=dict(action="measure_additional_fixed_pairs", selection=ranked["selected"],
                              condition="Establish the 8-to-9 measurement resolution first. Measure the new pairs on both shared meshes.",
                              decision="Report direction, upper step and repeatability per tested pair. Keep the untested pairs explicit."))
