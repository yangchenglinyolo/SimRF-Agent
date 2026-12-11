"""Power absorbed by each external load under the seven registered chapter 9 terminations."""
import numpy as np

from hub.rag.corpus import check_native_runs, path_for
from tools.hfss.hfss_evidence import read_snp
from .passive_intervention import METRICS, PORT_NAMES


def loaded_waves(matrix):
    """One watt incident at port 1, port 2 at 100 ohms, other outputs matched to 50 ohms."""
    s = np.asarray(matrix, dtype=complex)
    if (s.ndim != 3 or s.shape[1] != s.shape[2] or min(s.shape) < 1 or s.shape[1] < 2
            or not np.isfinite(s).all()):
        raise ValueError("Expected a frequency series of finite multiport matrices")
    if np.linalg.svd(s, compute_uv=False)[:,0].max() > 1 + 1e-7:
        raise ValueError("A passive full-port matrix is required")
    incident = np.zeros(s.shape[:2], dtype=complex)
    incident[:,0] = 1
    incident[:,1] = s[:,1,0] / (3 - s[:,1,1])
    outgoing = (s @ incident[:,:,None])[:,:,0]
    np.testing.assert_allclose(outgoing[:,1], 3*incident[:,1], atol=1e-12, rtol=1e-12)
    delivered = abs(outgoing[:,1:])**2 - abs(incident[:,1:])**2
    reflected = abs(outgoing[:,0])**2
    unreturned = 1 - reflected - delivered.sum(axis=1)
    if min(delivered.min(), unreturned.min()) < -1e-7:
        raise ValueError("External power exceeds the available incident power")
    return incident, outgoing, np.column_stack((reflected, delivered, unreturned))


def _crossing_brackets(freq, difference):
    pairs = [[float(freq[i]), float(freq[i+1])] for i in range(len(freq)-1)
             if difference[i]*difference[i+1] < 0]
    return sorted(pairs + [[float(f), float(f)] for f in freq[difference == 0]])


def replay(card):
    family = card["id"].removeprefix("ch9-m1-m4-")
    if card["id"] != "ch9-m1-m4-"+family or family not in PORT_NAMES or card["kind"] != "reviewed_intervention":
        raise ValueError("Expected a reviewed seven-family intervention")
    details = card["details"]
    check_native_runs(details, 2)
    baseline = details["baseline"]
    lo, center, hi = details["band_GHz"]
    ports = PORT_NAMES[family]
    labels = ["reflected", *ports[1:], "unreturned"]
    traces, states, evidence = {}, {}, {}
    grid = None
    for run in details["native_runs"]:
        arm = run["arm"]
        frequency, matrix, names = read_snp(path_for(run["export"]),len(ports))
        if arm in states or names != dict(enumerate(ports,1)):
            raise ValueError("Duplicate arm or unexpected native port order")
        f = np.asarray(frequency)
        inside = (lo <= f) & (f <= hi)
        s = np.asarray(matrix)[inside]
        f = f[inside]
        if not len(f) or min(f)!=lo or max(f)!=hi or np.count_nonzero(f==center)!=1:
            raise ValueError("The sweep is missing a registered anchor")
        if grid is not None:
            np.testing.assert_array_equal(grid, f)
        grid = f
        j = f.tolist().index(center)
        a,b,p = loaded_waves(s)
        reflected_db = 10*np.log10(p[:,0])
        np.testing.assert_allclose([reflected_db[0],reflected_db[j],reflected_db.max()],
                                   [details["reflection_dB"][arm][k] for k in METRICS], rtol=0, atol=1e-9)
        k = int(p[:,1].argmin())
        row = dict(anchors=p[[0,j,-1]].tolist(), minimum_P2=float(p[k,1]), minimum_P2_GHz=float(f[k]))
        if family == "diplexer":
            row["equal_delivery_brackets_GHz"] = _crossing_brackets(f, p[:,1]-p[:,2])
        if family == "balun":
            if tuple(ports[i] for i in (1,3)) != ("P2","P4"):
                raise ValueError("The differential output roles changed")
            for tag, field in (("matched_wave",s[:,:,0]),("loaded_voltage",b+a),("loaded_current",b-a)):
                x, y = field[j,[1,3]]
                row[tag+"_diff_over_sum_dB"] = float(20*np.log10(abs((x-y)/(x+y)))) if abs(x+y)>1e-14 and abs(x-y)>1e-14 else None
        states[arm] = row
        if arm in (baseline,"F"):
            traces[arm] = p
        evidence[arm] = {k:run[k] for k in ("project","export")}
    diff = traces["F"] - traces[baseline]
    # Roundoff is solely for equal numeric readings, not a mesh-resolution test.
    both = (diff[:,0] < -1e-12) & (diff[:,1] < -1e-12)
    witness = None
    if both.any():
        k = int(np.where(both,diff[:,1],np.inf).argmin())
        witness = dict(frequency_GHz=float(grid[k]), baseline=traces[baseline][k].tolist(),
                       candidate=traces["F"][k].tolist(), change=diff[k].tolist())
    return dict(case_id=card["id"], baseline=baseline, candidate="F", conditions=details["controlled_conditions"],
                registered_interpretation=details["interpretation"], band_GHz=[lo,center,hi], frequency_GHz=grid.tolist(),
                channels=labels, states=states, traces={k:v.tolist() for k,v in traces.items()}, evidence=evidence,
                reflection_and_P2_both_lower_samples=int(both.sum()), largest_P2_drop_with_lower_reflection=witness,
                scope="All powers are fractions of P1 incident power. The remainder includes radiation and dissipation. "
                      "P2 labels the 100-ohm physical port; which output is desired depends on the family and frequency. "
                      "Voltage and current rejection are terminal difference-to-sum ratios. Sweep sample counts do not measure mesh resolution.")
