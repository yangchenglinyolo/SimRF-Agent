"""Read HFSS complex sheet voltages and compare them with the surrounding power flux."""
import json
import numpy as np
from .dual_hybrid_branch_fields import integrate,phasor,unpack
from .tandem_terminal_audit import _mesh
from .resistor_site_contrast import SITES
from .b_bias_evidence import sign_interval
from tools.hfss.hfss_evidence import read_snp


def check_ports(resources, config, frequency, matrix, tolerance):
    xyz, ez = _mesh(resources, "Ports", "Z", 1, frequency)
    errors = []
    for i, port in enumerate(config["board"]["terminals"][:2]):
        axis = "XY".index(port["axis"])
        u, v = port["xy"][axis], port["xy"][1-axis]
        mask = np.isclose(xyz[:, :, axis], u, atol=1e-7, rtol=0).all(axis=1)
        cut = integrate(xyz[mask][:, :, [2, 1-axis, axis]], ez[mask], v, -.7445, .0175)
        reference = 10 * (int(i == 0) + matrix[i, 0])
        if abs(reference) < 1e-10:
            raise ValueError("External voltage calibration undefined")
        errors.append(float(abs(unpack(cut["value"]) - reference) / abs(reference)))
    if len(errors) != 2 or max(errors) > tolerance:
        raise ValueError("Port E-field integrals disagree with the 1 W direct solution")
    return errors


def site_voltage(xyz, ex, site, role, offsets, config, contact):
    if role["mode"] != "Serial" or role["values"] != {"Resistance": "50ohm"}:
        raise ValueError("Expected a purely resistive 50-ohm sheet")
    start, end = np.asarray(role["line"])
    np.testing.assert_allclose(role["line"], site["current_line"], rtol=0, atol=1e-7)
    verts = np.asarray(role["vertices"])
    low, high = verts.min(axis=0), verts.max(axis=0)
    np.testing.assert_allclose([*low[:2], *high[:2]], site["bounds"], rtol=0, atol=1e-7)
    if (site["ends"] != ["Coupled", "Island"+site["name"][:-1]] or start[0] >= end[0]
            or not np.allclose(start[1:], end[1:], atol=1e-7, rtol=0)):
        raise ValueError("Resistor voltages require the same copper-to-island orientation")
    within = (xyz >= low-1e-7) & (xyz <= high+1e-7)
    mask = within.all(axis=(1,2))
    if not mask.any():
        raise ValueError("Resistor face missing from saved electric field")
    lands = {p["name"]: p["bounds"] for p in config["board"]["additions"]+config["lands"]["pads"]}
    left, right = lands[site["name"][:-1]], lands[site["ends"][1]]
    edges = (left[2], right[0])
    width = high[1]-low[1]
    if (not low[0] < start[0] < edges[0] < edges[1] < end[0] < high[0]
            or max(left[1],right[1]) > low[1] or min(left[3],right[3]) < high[1]
            or len(set(contact["faces"])) != 2):
        raise ValueError("Cannot locate both overlap contacts of the 50-ohm sheet")
    np.testing.assert_allclose([(edges[0]-low[0])*width,(high[0]-edges[1])*width],contact["area_each_mm2"],atol=1e-7,rtol=0)
    # The registered current line is first. Alternative endpoints test sensitivity to finite copper overlap.
    spans = [(start[0],end[0]), edges, (low[0],high[0])]
    cuts = [integrate(xyz[mask], -ex[mask], start[1]+offset*width, a, b) for a,b in spans for offset in offsets]
    return [unpack(c["value"]) for c in cuts], [c["sided_difference"] / 2 for c in cuts]


def compare_power(volts, sided, voltage_error, box_w, flux_error, resistance=50.):
    """Peak phasors under 1 W excitation. Keep each integration method's observed sensitivities."""
    volts, sided, box = np.asarray(volts), np.asarray(sided), np.asarray(box_w)
    if (volts.shape != (9,) or sided.shape != volts.shape or box.shape != (6,)
            or not all(np.isfinite(x).all() for x in (volts,sided,box))
            or np.any(sided < 0) or np.any(box <= 0) or resistance <= 0
            or not 0 <= voltage_error < 1 or not 0 <= flux_error < 1):
        raise ValueError("Invalid paired terminal and flux observations")
    magnitude = np.abs(volts)
    low = max(0., np.min(magnitude-sided)) / (1+voltage_error)
    high = np.max(magnitude+sided) / (1-voltage_error)
    terminal = [float(low**2/(2*resistance)), float(high**2/(2*resistance))]
    neighborhood = [float(box.min()/(1+flux_error)), float(box.max()/(1-flux_error))]
    gap = sign_interval(neighborhood[0]-terminal[1], neighborhood[1]-terminal[0])
    return dict(voltage_peak_v=[phasor(v) for v in volts], cut_difference_v=(2*sided).tolist(),
                terminal_paths_w=(magnitude**2/(2*resistance)).tolist(), terminal_w=terminal,
                neighborhood_w=neighborhood, neighborhood_minus_terminal_w=gap)


def relative_phase(lower, upper, lower_side, upper_side):
    """Principal phase, with cut variations unwrapped around the center-line phase."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (min(abs(lower)) <= max(max(lower_side),1e-12) or min(abs(upper)) <= max(max(upper_side),1e-12)):
        return dict(resolved=False)
    center = float(np.angle(lower[1]*upper[1].conjugate(), deg=True))
    ratios = lower[:, None]*upper.conjugate()[None, :]
    offsets = np.angle(ratios*np.exp(-1j*np.deg2rad(center)), deg=True)
    extra = np.rad2deg(np.arcsin(np.asarray(lower_side)/abs(lower))[:, None]
                       + np.arcsin(np.asarray(upper_side)/abs(upper))[None, :])
    a,b=float((offsets-extra).min()),float((offsets+extra).max())
    if b-a>=180:
        return dict(resolved=False)
    return dict(resolved=True, center_deg=center, interval_deg=[center+a,center+b])


def measure(resources, paired, direct, config, readback, reg, previous):
    spec=reg["spec"]
    if (spec["sites"] != list(SITES) or spec["mhz"] != [3400,3500,3600] or spec["drive_w"] != [1,0]
            or spec["ref_ohm"] != 50 or spec["phase_deg"] != 0 or spec["solution"] != "Setup1 : Direct"
            or spec["port_voltage_relative_tolerance"] != .0001 or spec["offsets_in_sheet_width"] != [-.25,0,.25]
            or previous["observed"]["direct_mhz"] != spec["mhz"]
            or config["code"] != 2 or config["a_v"] != .98 or config["b_v"] != 4.2):
        raise ValueError("Terminal voltage measurement differs from its physical registration")
    f,s,n=read_snp(direct,2);ff,ss,nn=read_snp(paired,2)
    if f!=[3.4,3.5,3.6] or ff!=f or n!={1:"P1",2:"P2"} or n!=nn:
        raise ValueError("Port map or frequency grid differs")
    np.testing.assert_allclose(s,ss,rtol=0,atol=1e-12)
    sheet_by_name={q["name"]:q for q in config["lands"]["sites"]}
    rows=[]
    for mhz,matrix,prior in zip(spec["mhz"],np.asarray(s),previous["observed"]["rows"],strict=True):
        errors=check_ports(resources,config,mhz,matrix,spec["port_voltage_relative_tolerance"])
        xyz,ex=_mesh(resources,"Sheets","X",1,mhz)
        results={}; raw=[]; sides=[]
        for name in SITES:
            v,h=site_voltage(xyz,ex,sheet_by_name[name],readback["roles"][name],spec["offsets_in_sheet_width"],config,readback["contacts"][name])
            raw.append(v);sides.append(h)
            if not prior["groups"]["R"]["usable"]:
                raise ValueError("Closed-surface reference failed its registered checks")
            results[name]=compare_power(v,h,max(errors),prior["site_inward_w"][name],prior["port_relative_error"])
        phase=relative_phase(raw[1],raw[0],sides[1],sides[0])
        rows.append(dict(mhz=mhz,port_voltage_relative_errors=errors,sites=results,lower_relative_to_upper=phase))
    increases={}
    for name in SITES:
        lo,hi=rows[0]["sites"][name]["terminal_w"]
        a,b=rows[-1]["sites"][name]["terminal_w"]
        increases[name]=sign_interval(a-hi,b-lo)
    first,second=[increases[k] for k in SITES]
    return dict(rows=rows,terminal_edge_changes_w=increases,
                path_groups=["registered_current_line","exposed_gap","full_sheet"],
                transverse_offsets_in_sheet_width=spec["offsets_in_sheet_width"],
                lower_minus_upper_edge_change_w=sign_interval(second["lower"]-first["upper"],second["upper"]-first["lower"]))


def replay(card, field_parent, board_parent):
    from pathlib import PureWindowsPath
    from hub.rag.corpus import path_for,digest
    from .dual_hybrid_interstage import same_observations
    from .tandem_load_flux_evidence import replay as replay_flux
    from .native_discrete_sweep_fields import require_full_field_points

    details=card["details"];study=details["resistor_terminal_voltage"]
    run,=details["native_runs"]
    if (study["field_parent"]!=field_parent["id"] or field_parent["details"]["load_site_flux"]["parent_case"]!=board_parent["id"]
            or details["project"]!=run["project"] or run!=board_parent["details"]["native_runs"][0]
            or study["direct"]!=board_parent["details"]["tandem_high_probe"]["direct"]):
        raise ValueError("Terminal extraction has a different loaded board or direct solution")
    read=lambda key:json.loads(path_for(key).read_bytes())
    extraction=read(study["extraction"]);reg=read(study["protocol"]);session=read(study["session"])
    for key,sha_field in (("protocol","protocol_sha256"),("direct","direct_sha256"),("paired","paired_sha256"),("session","session_sha256")):
        if digest(path_for(study[key]))!=extraction[sha_field]:raise ValueError("Changed source "+key)
    recorded={PureWindowsPath(k).name:v for k,v in reg["spec"]["pins"].items()}
    board_hash=digest(path_for(run["project"]))
    models=[h for p,h in reg["spec"]["pins"].items() if PureWindowsPath(p).name=="loaded.aedt"]
    if (models!=[board_hash,board_hash] or board_hash!=extraction["model_sha256"]
            or recorded["tandem_high02_resistor_sites_mcp.json"]!=digest(path_for(study["baseline"]))
            or recorded["export_terminal.py"]!=digest(path_for(study["driver"]))
            or recorded["direct.s2p"]!=extraction["direct_sha256"]
            or recorded["command.json"]!=digest(path_for(run["configuration"]))
            or recorded["readback_review.json"]!=digest(path_for(run["readback"]))
            or recorded["session.json"]!=digest(path_for(run["log"]))):
        raise ValueError("Native excitation, source, or reference flux changed")
    resources={name:path_for(key) for name,key in study["fields"].items()}
    if (not session.get("finished") or session.get("error") or session["sheets"]!=list(SITES)
            or session["drive_ports"]!=[1] or session["source_ports"]!=["P1","P2"] or session["incident_w"]!=1
            or session["ref_ohm"]!=50 or session["phase_deg"]!=0 or session["solution"]!="Setup1 : Direct"
            or session["mhz"]!=[3400,3500,3600] or set(session["exports"])!=resources.keys() or len(session["exports"])!=12
            or {n:digest(p) for n,p in resources.items()}!=extraction["exports"]):
        raise ValueError("Incomplete native complex-field acquisition")
    require_full_field_points(path_for(run["project"]).read_text("latin1"),"Direct",session["mhz"])
    baseline=read(study["baseline"]);actual=replay_flux(field_parent,board_parent,individual=True)
    if not all(same_observations(actual[k],baseline[k]) for k in ("case_id","observed","edge_site_contrast")):
        raise ValueError("Independent closed-surface comparison changed")
    observed=measure(resources,path_for(study["paired"]),path_for(study["direct"]),read(run["configuration"]),
                     read(run["readback"]),reg,baseline)
    if not same_observations(observed,read(card["source"])):
        raise ValueError("Native complex-voltage replay differs from the archived values")
    return dict(case_id=card["id"],observed=observed,evidence=[run["project"],study["direct"],study["paired"],
                run["readback"],study["session"],study["protocol"],study["baseline"],*study["fields"].values()],
                scope="One saved HFSS mesh. Power from the peak voltage across a nominal 50-ohm resistor. "
                      "Sensitivity includes transverse cuts and alternative integration endpoints. "
                      "The closed-surface measurement includes adjacent materials.")
