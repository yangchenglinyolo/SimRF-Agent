"""Read the incident-power balance of two diagnostic absorber ports and compare with the original board."""
from importlib import import_module
import numpy as np
from hub.rag.corpus import path_for
from .dual_hybrid import network
from .dual_hybrid_devices import _read, _loaded


def budget(f,s,direct):
    """P1 incident, P2/P3/P4 matched. P3/P4 replace the upper and lower fixed 50-ohm sheets."""
    rtps=import_module("designs.20261030_ps_rtps_128.rtps_two_stage")
    exact=import_module("designs.20261030_ps_rtps_128.rtps_exact")
    order=[0,2,3,1]
    perm=s[:,order,:][:,:,order]
    closed=np.array([rtps.stage_2port(matrix,0j,0j) for matrix in perm])
    if not np.allclose(closed,s[:,:2,:2],atol=1e-12,rtol=0):
        raise ValueError("Matched power readout and exact port elimination disagree")
    check=exact.rtps_metrics(f,perm,band=(float(f[0]),float(f[-1])),gam=0)
    p=abs(s[:,:,0])**2
    residual=1-p.sum(axis=1)
    diff=p[:,1]-abs(direct[:,1,0])**2
    records=[]
    for i in (0,int(np.argmin(abs(f-3.5))),len(f)-1):
        zin=50*(1+direct[i,0,0])/(1-direct[i,0,0])
        records.append(dict(frequency_ghz=float(f[i]),reflected=float(p[i,0]),transmitted=float(p[i,1]),
            upper_absorber=float(p[i,2]),lower_absorber=float(p[i,3]),absorbed_in_pair=float(p[i,2]+p[i,3]),
            unassigned=float(residual[i]),direct_transmission=float(abs(direct[i,1,0])**2),
            substitution_difference=float(diff[i]),direct_input_ohm=[float(zin.real),float(zin.imag)]))
    peak=int(np.argmax(abs(diff)))
    return dict(at_reference_frequencies=records,worst_substitution_difference=float(abs(diff[peak])),
                worst_substitution_frequency_ghz=float(f[peak]),min_unassigned_power=float(residual.min()),
                worst_probe_return_loss_db=check["rl"])


def from_case(case,controls):
    archive={r["arm"]:(c,r) for c in controls for r in c["details"]["native_runs"]}
    out=[];refs=[]
    for r in case["details"]["native_runs"]:
        state,gate,f,s,ev=_read(case,r,4)
        parent,pr=archive[state["parent"]]
        row=_loaded(parent,pr)
        expected=[state[k] for k in ("r_ohm","la1_nh","la2_nh","lb_nh")]
        if (row["control"]!=[state["state_a"],state["state_b"]] or row["part"]!=state["part"] or row["fixed"]!=expected
                or any(row["geometry"][k]!=state[k] for k in row["geometry"])
                or row["boundary_loads"]!=sorted(gate["loads"]) or sorted(gate["source_sha256"].values())!=row["sources"]
                or set(gate["ports"])!={"P1","P2","P3","P4"}):
            raise ValueError("Power-port substitution altered another load or geometry")
        original_f,direct=network(path_for(pr["export"]),2)
        if not np.array_equal(f,original_f):
            raise ValueError("Diagnostic and original frequencies differ")
        out.append(dict(arm=r["arm"],parent=pr["arm"],bias_v=row["control"],**budget(f,s,direct)))
        refs.extend([ev,row["evidence"]])
    return dict(case_id=case["id"],observed=dict(absorber_power=out),proposal=None,evidence=refs)
