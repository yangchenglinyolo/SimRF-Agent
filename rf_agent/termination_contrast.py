"""Separate matched input reflection, load return and their coherent power term."""
import re

import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp, require_convergence
from .hfss_basis_matrices import basis_matrices
from .loaded_port_delivery import loaded_waves
from .passive_intervention import PORT_NAMES, replay as replay_intervention


CHANNELS = ("matched_reflection", "load_return_squared", "interference", "loaded_reflection")
METHOD_ID = "ch9-method-termination-contrast"
# Numerical equality in incident-power units, independent of physical mesh sensitivity.
ROUNDOFF = 1e-12


def components(s, ohm):
    """P1 incident wave is one, port 2 sees a real load, other ports are matched."""
    r = np.asarray(ohm, dtype=float)
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("Expected a finite positive load resistance")
    g = (r - 50) / (r + 50)
    direct = s[..., 0, 0]
    returned = s[..., 0, 1] * s[..., 1, 0] * g / (1 - s[..., 1, 1] * g)
    return np.stack((abs(direct)**2, abs(returned)**2, 2*(direct.conj()*returned).real,
                     abs(direct+returned)**2), axis=-1)


def direction(change):
    return np.where(change > ROUNDOFF, 1, np.where(change < -ROUNDOFF, -1, 0))


def reversal_witness(first, second):
    """Bisect only an observed change of sign; other interior crossings are possible."""
    def difference(r):
        return components(second, r)[..., -1] - components(first, r)[..., -1]

    lo, hi = 50., 100.
    left, right = difference(lo), difference(hi)
    if direction(left)*direction(right) != -1:
        return None
    for _ in range(40):
        mid = (lo+hi)/2
        value = difference(mid)
        if value == 0:
            return [mid, mid]
        if np.signbit(value) == np.signbit(left):
            lo = mid
        else:
            hi = mid
    return [lo, hi]


def contrast(first, second, freq, center):
    change = components(second, 100.) - components(first, 100.)
    np.testing.assert_allclose(change[:, :3].sum(axis=1), change[:, 3], rtol=0, atol=1e-12)
    reversals = direction(change[:, 0])*direction(change[:, 3]) == -1
    magnitude = np.minimum(abs(change[:, 0]), abs(change[:, 3]))
    anchors = {"low": 0, "center": freq.tolist().index(center), "high": len(freq)-1}
    if reversals.any():
        anchors["largest_two_sided_reversal"] = int(np.where(reversals, magnitude, -1).argmax())
    rows = {}
    for name, i in anchors.items():
        rows[name] = dict(frequency_GHz=float(freq[i]), change=change[i].tolist(),
                          reversal_resistance_bracket_ohm=reversal_witness(first[i], second[i]))
    return dict(change=change.tolist(), reversed_samples=int(reversals.sum()), anchors=rows)


def center_passes(run, record, ports, center):
    if record["project"] != run["project"] or record["export"] != run["export"]:
        raise ValueError("Adaptive source differs from registered geometry")
    convergence = path_for(run["convergence"])
    require_convergence(convergence, require_current=True)
    count = int(re.search(r"(?m)^Completed\s*:\s*(\d+)\s*$", convergence.read_text())[1])
    if count < 3 or len(record["matrices"]) != 3:
        raise ValueError("Three terminal adaptive passes are required")
    hz = round(center*1e9)
    values = []
    for number, saved in enumerate(record["matrices"], count-2):
        path = path_for(saved)
        identifiers = re.findall(r"(?m)^\s*AdaptivePass=(\d+)[ \t]*$", path.read_text("latin1"))
        if identifiers != [str(number)] or f"_M{number}_" not in path.name:
            raise ValueError("Unexpected native pass order")
        values.append(basis_matrices(path, "Adaptive_1 ", [hz], ports, solution_type="None")[hz])
    return np.stack(values)


def replay(card, method):
    verified = replay_intervention(card)
    family = card["id"].removeprefix("ch9-m1-m4-")
    ports = PORT_NAMES[family]
    freq = np.asarray(verified["frequency_GHz"])
    center = verified["band_GHz"][1]
    states = {}
    history = {}
    sources = method["details"]["center_passes"][card["id"]]
    for run in card["details"]["native_runs"]:
        grid, matrix, names = read_snp(path_for(run["export"]), len(ports))
        if names != dict(enumerate(ports, 1)):
            raise ValueError("Native port roles changed")
        grid = np.asarray(grid)
        inside = (freq[0] <= grid) & (grid <= freq[-1])
        np.testing.assert_array_equal(grid[inside], freq)
        s = np.asarray(matrix)[inside]
        _, _, power = loaded_waves(s)
        np.testing.assert_allclose(components(s, 100)[:, -1], power[:, 0], rtol=0, atol=1e-12)
        states[run["arm"]] = s
        if run["arm"] in sources:
            history[run["arm"]] = center_passes(run, sources[run["arm"]], ports, center)
    pairs = [(verified["baseline"], "F")]
    if family == "matching":
        pairs += [("B","E"), ("E","C"), ("B","D"), ("D","C"), ("C","G"), ("C","H")]
    comparisons = []
    j = freq.tolist().index(center)
    for a,b in pairs:
        comparison = contrast(states[a], states[b], freq, center)
        diff = components(history[b], 100)[:, None, :] - components(history[a], 100)[None, :, :]
        errors = [float(abs(history[k][-1]-states[k][j]).max()) for k in (a,b)]
        left, right = direction(diff[..., 0]), direction(diff[..., -1])
        signs = direction(np.asarray(comparison["anchors"]["center"]["change"]))
        support = int(np.count_nonzero((left == signs[0]) & (right == signs[-1])))
        comparison["center_mesh_check"] = dict(
            frequency_GHz=center, baseline_passes=sources[a]["matrices"], candidate_passes=sources[b]["matrices"],
            maximum_final_matrix_difference=errors, same_export_matrix=max(errors) <= 1e-9,
            minimum_change=diff.min(axis=(0,1)).tolist(), maximum_change=diff.max(axis=(0,1)).tolist(),
            sign_pairs_matching_export=support, opposite_sign_pairs=int(np.count_nonzero(left*right == -1)),
            combinations=9)
        comparisons.append(dict(baseline=a, candidate=b, **comparison))
    return dict(case_id=card["id"], frequency_GHz=freq.tolist(), channels=CHANNELS,
                reference_ohm=50., loads_ohm=[50., 100.], comparisons=comparisons,
                evidence=verified["evidence"], registered_interpretation=verified["interpretation"],
                scope="Changes are candidate minus its control, per watt incident at P1. The signed interference term is not separately absorbed power. A bracket identifies one nominal resistive load crossover. Counts refer to native Touchstone samples and do not establish mesh resolution or a unique spatial cause.")
