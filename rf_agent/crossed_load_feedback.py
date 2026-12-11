"""Audit a two-capacitor switch against measured endpoints and isolate the pending B-first control."""
import json

import numpy as np

from hub.rag.corpus import digest, path_for
from .dual_hybrid_absorber_l import native_board
from .sheet_fixture_feedback import NOTICE, OLD_SHEETS, SHEETS, checked, local_loads, ten_response


def _read(path):
    return json.loads(path_for(path).read_bytes())


def _metrics(signal, mhz):
    power = abs(signal) ** 2
    i = int(np.argmin(power))
    return dict(edge_power=float(power[-1]), minimum_power=float(power[i]), minimum_mhz=int(mhz[i]))


def _contrast(start, end, mhz):
    if min(np.min(abs(start)), np.min(abs(end))) <= 1e-10:
        raise ValueError("The phase contrast crosses a transmission null")
    phase = np.angle(end * start.conj(), deg=True)
    return dict(edge_power_change=float(abs(end[-1])**2 - abs(start[-1])**2),
                floor_change=float(np.min(abs(end)**2) - np.min(abs(start)**2)),
                edge_phase_deg=float(phase[-1]), center_phase_deg=float(phase[mhz == 3500].item()),
                max_abs_phase_deg=float(np.max(abs(phase))))


def replay(card):
    spec = card["details"]["crossed_code0_loads"]
    fixture, first, last = (spec[k] for k in ("fixture", "baseline", "both"))
    mapping = _read(spec["mapping"])["ports"]
    if [(row[0], row[1]) for row in mapping] != list(zip([f"P{i}" for i in range(3, 11)], OLD_SHEETS)):
        raise ValueError("Unexpected fixture sheet or port order")
    f, s10 = checked(fixture, 10)
    band = (f >= 3.4-1e-9) & (f <= 3.6+1e-9)
    mhz = np.rint(1000*f[band]).astype(int)
    np.testing.assert_array_equal(mhz, np.arange(3400, 3601, 4))
    pending = spec["candidate"]
    rb = _read(pending["readback"])
    if not rb["pass"] or rb["presolve_sha256"] != digest(path_for(pending["project"])):
        raise ValueError("B-first candidate readback or project differs")
    geometry = native_board(path_for(pending["project"]).read_text("ascii", errors="replace"))
    actual = {}
    for name, run in (("baseline", first), ("both", last)):
        grid, matrix = checked(run, 2)
        np.testing.assert_array_equal(f, grid)
        if native_board(path_for(run["project"]).read_text("ascii", errors="replace")) != geometry:
            raise ValueError("Copper or external port planes differ")
        gate = _read(run["readback"])
        if any(gate[k] != rb[k] for k in ("contact_faces", "ports", "exterior_faces", "port_contact_area_mm2")):
            raise ValueError("Electrode or boundary contacts changed")
        actual[name] = matrix[band, 1, 0]
    settings = {k: _read(run["configuration"]) for k,run in (("baseline", first), ("both", last), ("b_only", pending))}
    for q in settings.values():
        if q["code"] != 0 or tuple(q[k] for k in ("r_ohm","la1_nh","la2_nh","lb_nh")) != (50,2.2,4.7,1.2):
            raise ValueError("The intended fixed elements or phase command changed")
    lo, hi = settings["baseline"], settings["both"]
    corners = {"baseline": (lo,lo), "b_only": (lo,hi), "a_only": (hi,lo), "both": (hi,hi)}
    if lo["ca_pf"] == hi["ca_pf"] or lo["cb_pf"] == hi["cb_pf"]:
        raise ValueError("Four distinct load combinations required")
    if (settings["b_only"]["ca_pf"],settings["b_only"]["cb_pf"]) != (lo["ca_pf"], hi["cb_pf"]):
        raise ValueError("The pending measurement changes more than B")
    ads = {}
    pad = {}
    role_map = dict(zip(OLD_SHEETS, SHEETS, strict=True))
    for corner, (a, b) in corners.items():
        model = spec["ads"][corner]
        if (model["ca_pf"], model["cb_pf"]) != (a["ca_pf"], b["cb_pf"]):
            raise ValueError("ADS and native command capacitances differ")
        with np.load(path_for(model["matrix"]), allow_pickle=False) as dataset:
            np.testing.assert_allclose(dataset["freq"]/1e9, f, atol=1e-9, rtol=0)
            s = dataset["s"]
            if s.shape != (len(f), 2, 2) or not np.isfinite(s).all():
                raise ValueError("ADS dataset is incomplete")
            ads[corner] = s[band, 1, 0]
        roles = {}
        for name, mode, res, ind, cap, overlap in rb["loads"]:
            values = {}
            if res:
                values["Resistance"] = f"{res}ohm"
            if ind:
                values["Inductance"] = f"{ind}nH"
            if cap:
                side = "ca_pf" if name.startswith("LoadA") else "cb_pf"
                if cap != settings["b_only"][side] or overlap <= 0:
                    raise ValueError("Inconsistent B-first physical readback")
                values["Capacitance"] = f"{(a if side == 'ca_pf' else b)[side]}pF"
            roles[role_map[name]] = dict(mode=mode, values=values)
        pad[corner] = ten_response(s10[band], local_loads(f[band], {}, roles, 1.0))[:, 1, 0]
    observed = _contrast(actual["baseline"], actual["both"], mhz)
    models = {}
    for name, signals in (("ads_microstrip",ads),("nominal_pad_fixture",pad)):
        end = _contrast(signals["baseline"], signals["both"], mhz)
        scores = {}
        for k in ("edge_power_change", "floor_change"):
            scores[k] = dict(error=end[k]-observed[k], sign_agrees=bool(end[k]*observed[k] > 0))
        models[name] = dict(endpoint=end, endpoint_checks=scores,
            b_first=_contrast(signals["baseline"], signals["b_only"], mhz),
            a_after_b=_contrast(signals["b_only"], signals["both"], mhz),
            a_first=_contrast(signals["baseline"], signals["a_only"], mhz))
    return dict(case_id=card["id"], observed=dict(mhz=mhz.tolist(), endpoint=observed,
                states={k:_metrics(z,mhz) for k,z in actual.items()}),
                prediction=dict(notice=NOTICE, models=models),
                proposal=dict(action="measure_one_B_first_control", status="candidate", primary_mhz=3600,
                              model=pending["project"], physical_parameters_changed=1,
                              scope="Historical single-section board; fixed code 0 at both tiers. Test at 3.6 GHz and score the entire fixed-state band floor separately."),
                evidence=[first["project"],first["export"],last["project"],last["export"],
                          fixture["project"],fixture["export"],pending["project"],pending["readback"]])
