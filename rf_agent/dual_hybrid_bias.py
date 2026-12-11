"""M3 absorber-bias selection from a registered sheet fixture and direct fixed-device controls."""
import json
import numpy as np

from hub.rag.corpus import path_for
from .dual_hybrid import LIMITS, NOTICE
from .dual_hybrid_devices import _read, _loaded
from .mxd_loads import fixture_response


def select(bias, predicted, measured, anchor_index, target, phase_deg=None):
    """Calibrate the complex voltage-wave response at the native anchor, keeping one code across frequency."""
    bias = np.asarray(bias, dtype=float)
    predicted = np.asarray(predicted, dtype=complex)
    if (bias.ndim != 1 or len(bias) < 2 or not np.isfinite(bias).all() or np.any(np.diff(bias) <= 0)
            or predicted.shape != bias.shape or not np.isfinite(predicted).all()
            or not 0 <= anchor_index < len(bias) or not np.isfinite(measured) or not 0 <= target <= 1):
        raise ValueError("Invalid bias grid, native anchor or power target")
    estimate = predicted + measured - predicted[anchor_index]
    error = abs(abs(estimate)**2 - target)
    eligible = (abs(estimate) <= 1) & (error < abs(abs(measured)**2-target)-1e-12)
    if phase_deg is not None:
        if not np.isfinite(phase_deg):
            raise ValueError("Invalid reference phase")
        difference = np.angle(estimate * np.exp(-1j*np.deg2rad(phase_deg)),deg=True)
        eligible &= (abs(difference) <= LIMITS["phase_error_deg"]) & (abs(estimate)>1e-12)
    valid = np.flatnonzero(eligible)
    if not len(valid):
        return None
    chosen = min(valid, key=lambda i: (error[i], abs(bias[i]-bias[anchor_index])))
    return dict(index=int(chosen), new_bias_v=float(bias[chosen]), predicted_power=float(abs(estimate[chosen])**2),
                predicted_phase_deg=float(np.angle(estimate[chosen],deg=True)), baseline_abs_error=float(abs(abs(measured)**2-target)))


def verified_fixture(case):
    details, pins = case["details"], case["file_sha256"]
    protocol = details["bias_scan"]
    if protocol["index"] not in pins or protocol["mapping"] not in pins:
        raise ValueError("Missing fingerprinted candidate index or sheet map")
    grid = json.loads(path_for(protocol["index"]).read_bytes())
    if pins.get(grid["ads_dataset"]) != grid["ads_sha256"]:
        raise ValueError("The native ADS dataset is absent from the candidate source lock")
    run, = details["native_runs"]
    settings, gate, f, s, evidence = _read(case, run, 10)
    mapping = json.loads(path_for(protocol["mapping"]).read_bytes())["ports"]
    expected = ["LoadA00","LoadA01","LoadR0","LoadB0","LoadA10","LoadA11","LoadR1","LoadB1"]
    if (mapping!=gate["loads"] or [r[0] for r in mapping] != [f"P{i}" for i in range(3,11)]
            or [r[1] for r in mapping] != expected):
        raise ValueError("Unsupported internal sheet assignment")
    geometry = grid["geometry"]
    if any(settings[k] != geometry[k] for k in geometry) or grid["fixed"] != [50,2.2,4.7,1.2]:
        raise ValueError("The candidate grid uses a different board or load topology")
    for k, g in [("arm_mm","common_arm_mm"),("vertical_arm_mm","vertical_arm_mm"),("horizontal_width_mm","horizontal_width_mm")]:
        if geometry[k] != gate[g]:
            raise ValueError("Fixture geometry was not confirmed in the presolve readback")
    return grid, f, s, evidence


def from_case(case, control_case, attenuation_db, phase_deg=None):
    protocol = case["details"]["bias_scan"]
    grid, f, s, evidence = verified_fixture(case)
    geometry = grid["geometry"]
    def load_gamma(pairs):
        v = np.asarray(pairs, dtype=float)
        if v.ndim!=2 or v.shape[1]!=2 or not np.isfinite(v).all() or np.any(np.linalg.norm(v,axis=1)>=1):
            raise ValueError("Invalid finite passive component input")
        return v[:,0]+1j*v[:,1]
    index = int(np.argmin(abs(f-3.5)))
    def terminated(ga, gb):
        return fixture_response(s[index],float(f[index]),load_gamma(ga),load_gamma(gb))[...,1,0]
    raw = terminated(grid["gamma_a"],grid["gamma_b"])
    bias = np.asarray(grid["bias_v"],dtype=float)
    if raw.shape!=bias.shape or len(grid["gamma_a"])!=len(bias) or len(set(map(tuple,grid["gamma_a"])))!=1:
        raise ValueError("The purported single-variable grid changes the phase side")
    by_name = {r["arm"]:r for r in control_case["details"]["native_runs"]}
    if len({ctrl["arm"] for ctrl in grid["controls"]}) != len(grid["controls"]):
        raise ValueError("Calibration controls must be distinct directly solved states")
    checks=[];anchor=None
    for ctrl in grid["controls"]:
        row = _loaded(control_case, by_name[ctrl["arm"]])
        if (row["part"]!=grid["part"] or row["geometry"]!=geometry or row["fixed"]!=grid["fixed"]
                or row["control"]!=ctrl["bias_v"] or row["sources"]!=sorted(grid["component_source_sha256"])):
            raise ValueError("Direct control and fixture candidate differ in their frozen inputs")
        z=np.sqrt(row["power"])*np.exp(1j*np.deg2rad(row["phase_deg"]))
        z0=terminated([ctrl["gamma_a"]],[ctrl["gamma_b"]])[0]
        if row["arm"]==protocol["anchor"]:
            i,=np.flatnonzero(bias==row["control"][1])
            if (row["control"][0]!=grid["fixed_a_v"] or grid["gamma_a"][i]!=ctrl["gamma_a"]
                    or grid["gamma_b"][i]!=ctrl["gamma_b"]):
                raise ValueError("The direct anchor is missing from the ADS sweep")
            anchor=(z,int(i),row)
        checks.append((row,z,z0))
    if anchor is None or not any(v["control"]!=anchor[2]["control"] for v,_,_ in checks):
        raise ValueError("A directly solved anchor and independent control are required")
    z,i,row=anchor
    correction=z-raw[i]
    held=[dict(arm=v["arm"],control=v["control"],observed_power=v["power"],
               predicted_power=float(abs(estimate+correction)**2),complex_error=float(abs(estimate+correction-actual)),
               evidence=v["evidence"]) for v,actual,estimate in checks if v["arm"]!=row["arm"]]
    target=10**(-attenuation_db/10)
    proposal=select(bias,raw,z,i,target,phase_deg)
    if proposal:
        proposal.update(status="candidate",notice=NOTICE,parameter="state_b",fixed_a_v=grid["fixed_a_v"],
                        anchor=row["arm"],old_bias_v=float(bias[i]),target_power=target,
                        method="Exact sheet-port termination with a constant complex residual from the direct anchor.")
        if phase_deg is not None:
            proposal.update(phase_reference_deg=phase_deg, phase_limit_deg=LIMITS["phase_error_deg"])
    return dict(case_id=case["id"],observed=dict(anchor=row,control_count=len(checks)),proposal=proposal,
                calibration=dict(notice=NOTICE,held_out=held,center_ghz=float(f[index])),
                evidence=[evidence]+[v["evidence"] for v,_,_ in checks])
