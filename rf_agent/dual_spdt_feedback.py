"""Full three-port switch pairs, coupled parallel branches and fixed-table phase diagnostics."""
import re
from pathlib import Path

import numpy as np

from tools.hfss.hfss_evidence import read_snp
from .external_attenuator_feedback import two_port_product
from .fixed_table_coverage_band import reference_paths
from .same_phase_power import assess_bank, nearest_power_difference
from .tandem_inset_match import chain


def sampled(path, ports, frequencies):
    grid, raw, _ = read_snp(Path(path), ports)
    grid = np.asarray(grid)
    data = np.asarray(raw)
    f = np.asarray(frequencies)
    if np.any(np.diff(grid) <= 0) or f.ndim != 1 or not np.isfinite(f).all() or f.min() < grid[0] or f.max() > grid[-1]:
        raise ValueError("Incomplete manufacturer frequency grid")
    values = [np.interp(f, grid, v) for v in data.reshape(-1, ports * ports).T]
    return np.stack(values, axis=-1).reshape(len(f), ports, ports)


def switched_model(path, state, frequencies):
    """Verify measurement-header port roles independently of the nominal package pin numbers."""
    labels = re.findall(r"\bPort\s*([123])\s*[:=]\s*(RFC|RF1|RF2)\b", Path(path).read_text(encoding="utf-8-sig"), re.I)
    mapping = [(int(i), value.upper()) for i, value in labels]
    if sorted(mapping) != [(1, "RFC"), (2, "RF1"), (3, "RF2")] or state not in (1, 2):
        raise ValueError("Expected unambiguous RFC,RF1,RF2 measurement-port mapping")
    s = sampled(path, 3, frequencies)
    if np.any(abs(s[:, state, 0]) <= abs(s[:, 3-state, 0])) or np.any(abs(s[:, 0, state]) <= abs(s[:, 0, 3-state])):
        raise ValueError("Active RF path does not agree with the supplied switch state")
    return s


def switch_pair(first, second, direct, attenuated):
    """External ports are RFCs. Both path two-ports run from first throw to second throw."""
    lhs, rhs, top, bottom = map(np.asarray, [first, second, direct, attenuated])
    if (lhs.shape[-2:] != (3, 3) or rhs.shape != lhs.shape or
        top.shape != lhs.shape[:-2]+(2, 2) or bottom.shape != top.shape or
        not all(np.isfinite(x).all() for x in [lhs, rhs, top, bottom])):
        raise ValueError("Expected compatible finite full switch and branch S matrices")
    shape = lhs.shape[:-2]
    ports = np.zeros((*shape, 2, 2), complex)
    drive = np.zeros((*shape, 4, 2), complex)
    sense = np.zeros((*shape, 2, 4), complex)
    internal = np.zeros((*shape, 4, 4), complex)
    paths = np.zeros_like(internal)
    for i, device in enumerate([lhs, rhs]):
        sub = slice(i*2, i*2+2)
        ports[..., i, i] = device[..., 0, 0]
        drive[..., sub, i] = device[..., 1:, 0]
        sense[..., i, sub] = device[..., 0, 1:]
        internal[..., sub, sub] = device[..., 1:, 1:]
    for i, branch in enumerate([top, bottom]):
        for j in range(2):
            for k in range(2):
                paths[..., i+2*j, i+2*k] = branch[..., j, k]
    return ports + sense @ np.linalg.solve(np.eye(4)-paths@internal, paths@drive)


def upstream_from_control(total, end):
    """Remove a known output two-port using the full normalized transfer matrices."""
    upstream = chain(total) @ np.linalg.inv(chain(end))
    a, b = upstream[..., 0, 0], upstream[..., 0, 1]
    c, d = upstream[..., 1, 0], upstream[..., 1, 1]
    divisor = a+b+c+d
    return np.stack([a+b-c-d, 2*(a*d-b*c), 2*np.ones_like(a), -a+b-c+d],
        axis=-1).reshape(upstream.shape) / divisor[..., None, None]


def phase_tracks(z, freq):
    """Fixed-order tracks; physical tier-zero phase difference lifted outward from 3.5 GHz."""
    z = np.asarray(z)
    if z.shape != (2, 128, len(freq)) or not np.isfinite(z).all() or np.any(abs(z) <= 1e-12):
        raise ValueError("Missing, undefined or nonfinite state phase")
    data = {("C", t, 0, f):z[t, 0, j] for j, f in enumerate(freq) for t in (0, 1)}
    refs = reference_paths(data, freq, "fixed_external_P1_P2")
    deltas = np.angle(z[:, 1:]*z[:, :-1].conj(), deg=True)
    if np.any(np.isclose(abs(deltas), 180, atol=1e-9, rtol=0)):
        raise ValueError("Adjacent phase step has unresolved half-turn")
    phase = np.concatenate([np.zeros_like(z[:, :1].real), np.cumsum(deltas, axis=1)], axis=1)
    for j, f in enumerate(freq):
        ref = refs["C",f]
        if ref["relative_status"] != "connected" or ref["low_status"] != "connected":
            raise ValueError("Unresolved common phase reference")
        phase[:, :, j] += np.array([ref["low_deg"], ref["low_deg"]+ref["relative_deg"]])[:, None]
    return phase


def phase_diagnostics(z, freq):
    phase = phase_tracks(z, freq)
    exact = assess_bank(z, freq)
    step = np.diff(phase, axis=1)
    p = abs(z)**2
    rows = []
    offset = phase[1, 0]-phase[0, 0]
    center_offset = float(offset[list(freq).index(3500)])
    delay_ps = -np.gradient(offset, np.asarray(freq)*1e6)*1e12/360
    for j, f in enumerate(freq):
        ph = phase[:, :, j]
        lower, upper = ph.min(axis=1), ph.max(axis=1)
        width = np.maximum(0, min(upper)-max(lower))
        lower0, upper0 = lower-ph[:, 0], upper-ph[:, 0]
        aligned = np.maximum(0, min(upper0)-max(lower0))
        center_shifted = max(0, min(upper[0],upper[1]-center_offset)-max(lower[0],lower[1]-center_offset))
        correction_range = [float(lower[0]+380-upper[1]),float(upper[0]-380-lower[1])]
        signed = step[:, :, j]
        rows.append(dict(mhz=f, code_zero_high_minus_low_deg=float(offset[j]),
            code_zero_relative_group_delay_ps=float(delay_ps[j]), tier_span_deg=(upper-lower).tolist(),
            tier_endpoint_travel_deg=(ph[:, -1]-ph[:, 0]).tolist(), negative_steps=(signed<0).sum(axis=1).tolist(),
            minimum_signed_step_deg=signed.min(axis=1).tolist(), peak_step_deg=abs(signed).max(axis=1).tolist(),
            common_deg=float(width), common_window_deg=[float(max(lower)),float(min(upper))],
            hypothetical_common_zeroed_deg=float(aligned), center_shifted_common_deg=float(center_shifted),
            constant_high_rotation_interval_for_380_deg=correction_range, power_range=np.stack([p[:,:,j].min(axis=1),p[:,:,j].max(axis=1)],axis=1).tolist(),
            own_same_phase_worst=exact["by_frequency"][j]["worst"]))
    lo=max(r["constant_high_rotation_interval_for_380_deg"][0] for r in rows)
    hi=min(r["constant_high_rotation_interval_for_380_deg"][1] for r in rows)
    rotation=dict(signed_rotation_to_high_deg=-center_offset,center_only_compensated_min_common_deg=min(r["center_shifted_common_deg"] for r in rows),
                  all_frequency_380_intersection_deg=[lo,hi],can_one_constant_rotation_cover_380=bool(lo<=hi and np.ptp(phase,axis=1).min()>=380),
                  scope="Mathematical non-dispersive phase rotation. No physical delay or network is added.")
    return dict(constant_rotation_diagnostic=rotation,min_common_deg=min(r["common_deg"] for r in rows), max_common_deg=max(r["common_deg"] for r in rows),
        min_tier_span_deg=np.min([r["tier_span_deg"] for r in rows],axis=0).tolist(), merged_gates=sum(r["common_deg"]>=380 and min(r["minimum_signed_step_deg"])>0 and max(r["peak_step_deg"])<=8 for r in rows),
        ordered_frequency_count=(step.min(axis=1)>0).sum(axis=1).tolist(), min_hypothetical_common_zeroed_deg=min(r["hypothetical_common_zeroed_deg"] for r in rows),
        zero_offset_range_deg=[float(np.min(offset)),float(np.max(offset))], own_global_worst=exact["worst"], rows=rows)


def shared_targets(banks, freq):
    """Intersect the actual output phase windows. Choose a single 360° lift per design at center."""
    tracks={name:phase_tracks(v, freq) for name,v in banks.items()}
    j0=list(freq).index(3500)
    anchor=next(iter(tracks.values()))[0,0,j0]
    for ph in tracks.values():
        turns=(anchor-ph[0,0,j0])/360
        if np.isclose(abs(turns-np.rint(turns)),.5,rtol=0,atol=1e-12):
            raise ValueError("Ambiguous cross-design 360 degree lift")
        ph += 360*np.rint(turns)
    rows=[]
    for j,f in enumerate(freq):
        left=max(ph[:,:,j].min(axis=1).max() for ph in tracks.values())
        right=min(ph[:,:,j].max(axis=1).min() for ph in tracks.values())
        row=dict(mhz=f, common_interval_deg=[float(left),float(right)], targets_available=bool(right>=left), worst={})
        if right>=left:
            for name,ph in tracks.items():
                row["worst"][name]=nearest_power_difference(ph[:,:,j],abs(banks[name][:,:,j])**2,[left,right])["worst"]
        rows.append(row)
    return rows


def evaluate(config, resolve=Path, native=None):
    """Rebuild both complete assemblies from the frozen parent bank and the five measured device states."""
    import json
    from hub.rag.corpus import digest, NOTICE
    from .ads_board_replay import read_native

    def path(record):
        p = resolve(record["path"])
        if digest(p) != record["sha256"]:
            raise ValueError("Changed source " + record["path"])
        return p

    parent = config["parent"]
    parent_bank = path(parent["bank"])
    baseline_check=read_native(parent_bank, [path(r) for r in parent["datasets"]])
    with np.load(parent_bank, allow_pickle=False) as raw, np.load(path(parent["commands"]), allow_pickle=False) as fixed:
        f = raw["frequency_ghz"]
        commands={key:fixed[key].copy() for key in ("a_v","b_v")}
        for key,vector in commands.items():
            np.testing.assert_array_equal(raw[key],np.broadcast_to(vector,(2,128)))
        control = raw["matrices"]
    mhz = np.rint(f*1000).astype(int).tolist()
    if mhz != list(range(3400,3601,2)):raise ValueError("Expected the native 101-frequency archive")
    direct = np.broadcast_to([[0j,1+0j],[1+0j,0j]], (len(f),2,2))
    reference = sampled(path(config["qpc_0dB"]),2,f)
    attenuator = sampled(path(config["qpc_5dB"]),2,f)
    upstream = upstream_from_control(control[1], reference)
    baseline_error = float(abs(two_port_product(upstream, attenuator)-control[0]).max())
    if baseline_error > 2e-7:
        raise ValueError("Recovered input-side assembly differs from the second native control")
    vendor_audit = json.loads(path(config["supplier_audit"]).read_bytes())
    model = path(parent["model"]); board_s6p = path(parent["s6p"])
    result = dict(notice=NOTICE, original_readback=baseline_check, recovered_upstream_crosscheck=baseline_error,
        model=str(model), board_s6p=str(board_s6p), choices={},
        boundary="Manufacturer S3P RFC-RF1-RF2, zero-length ADS junctions on both arms, original QPC EVB including its reference planes, no EM model of added interconnects.",
        diagnostic="Physical code-zero offset retained. Per-frequency zero alignment is a counterfactual for separating offset from within-tier ordered travel, not a correction to reported overlap.")
    result["choices"]["control"] = phase_diagnostics(control[...,1,0],mhz)
    banks = {"control":control[...,1,0]}
    for label, spec in config["switches"].items():
        coupon = spec.get("line")
        branch = direct
        coupon_summary = None
        if coupon:
            from .hfss_line_branch import evaluate_coupon
            coupon_summary = evaluate_coupon(coupon,path,model)
            branch = sampled(path(coupon["files"]["s2p"]),2,f)
            result["boundary"] = "HFSS line S2P is connected on RF1 in both enabled states. The zero-length control and the 5 dB QPC EVB remain at their original planes. Switch-to-PCB launches outside the measured models are unmodeled."
        part = vendor_audit["parts"][spec["vendor_key"]]
        if part["touchstone_ports"] != {"1":"RFC","2":"RF1","3":"RF2"}:raise ValueError("Wrong component port map")
        cells=[]
        for enabled in [2,1]:
            src=spec["RF"+str(enabled)]
            if src["sha256"]!=part["manufacturer_states"]["RF"+str(enabled)]["sha256"]:
                raise ValueError("Changed device state file")
            sw=switched_model(path(src),enabled,f)
            cells.append(switch_pair(sw,sw,branch,attenuator))
        cell=np.stack(cells)
        calculated=np.stack([two_port_product(upstream,r) for r in cells])
        observed=calculated
        comparison={}
        if native is not None:
            entry=native[label]
            evidence=path(entry["bank"])
            for ordinal, (enabled, net) in enumerate(zip([2,1],entry["nets"],strict=True)):
                nettext = path(net).read_text(encoding="utf8")
                tx,rx = ("DirectTx","DirectRx") if coupon else ("DirectNode","DirectNode")
                expected = {"S3P:SelectIn": (f"BEXT {tx} DSAin 0",path(spec["RF"+str(enabled)]).name),
                            "S3P:SelectOut": (f"DSARFOUT {rx} DSAout 0",path(spec["RF"+str(enabled)]).name),
                            "S2P:AttenuationBranch": ("DSAin DSAout 0",path(config["qpc_5dB"]).name)}
                if coupon:
                    expected["S2P:BypassLine"]=(tx+" "+rx+" 0",path(coupon["files"]["s2p"]).name)
                for component,(nodes,name) in expected.items():
                    lines=[s for s in nettext.splitlines() if s.startswith(component+" ")]
                    if len(lines)!=1 or not re.match(re.escape(component)+r"\s+"+nodes+r'\s+File="',lines[0]):
                        raise ValueError(f"Incorrect {component} terminals in tier {ordinal}")
                    part=re.search(r'\bFile="([^"]+)"',lines[0])
                    if not part or Path(part.group(1)).name!=name or 'InterpDom="ri"' not in lines[0]:
                        raise ValueError(f"Wrong manufacturer model or interpolation in tier {ordinal}")
                    if component=="S2P:BypassLine":
                        verified=json.loads(path(coupon["files"]["verified"]).read_bytes())
                        if Path(part.group(1))!=Path(verified["s2p"]["path"]):
                            raise ValueError("Wrong HFSS line reference in the solved ADS netlist")
                if not re.search(r'^Port:P2\s+DSARFOUT 0\s+Num=2\s+Z=50 Ohm',nettext,re.M):
                    raise ValueError("External output port or reference impedance differs")
            comparison["raw_native"]=read_native(evidence,[path(s) for s in entry["datasets"]])
            with np.load(evidence,allow_pickle=False) as raw:
                np.testing.assert_array_equal(f, raw["frequency_ghz"])
                for key,vector in commands.items():
                    np.testing.assert_array_equal(raw[key],np.broadcast_to(vector,(2,128)))
                observed = raw["matrices"]
            comparison["max_error_each_s"]=abs(observed-calculated).max(axis=(0,1,2)).tolist()
            comparison["max_error_each_tier"]=abs(observed-calculated).max(axis=(1,2,3,4)).tolist()
            if max(comparison["max_error_each_tier"])>2e-6:raise ValueError("Original ADS and coupled branches disagree: "+str(comparison))
        report=phase_diagnostics(observed[...,1,0],mhz)
        if coupon_summary is not None:
            report["hfss_coupon"]=coupon_summary
        report["compared_with_native"]=comparison
        report["cell_center_db"]=(20*np.log10(abs(cell[:,50,1,0]))).tolist()
        report["cell_center_s21_degrees"]=np.angle(cell[:,50,1,0],deg=True).tolist()
        report["cell_ri"] = np.stack([cell.real,cell.imag],axis=-1).tolist()
        result["choices"][label]=report
        banks[label]=observed[...,1,0]
    comparison_keys=config.get("compare",list(banks))
    result["shared_targets"] = shared_targets({k:banks[k] for k in comparison_keys},mhz)
    return result


def replay(card):
    import json
    from hub.rag.corpus import path_for
    config = json.loads(path_for(card["details"]["dual_spdt"]["index"]).read_bytes())
    data = evaluate(config["sources"], path_for, config["native"])
    audited = json.loads(path_for(card["details"]["dual_spdt"]["result"]).read_bytes())
    compact={}
    for name,row in data["choices"].items():
        check = audited["choices"][name]
        np.testing.assert_allclose([r["common_deg"] for r in row["rows"]],[r["common_deg"] for r in check["rows"]],atol=1e-8,rtol=0)
        if name != "control":
            np.testing.assert_array_equal(row["cell_ri"], check["cell_ri"])
        compact[name]={key:v for key,v in row.items() if key not in ("rows","cell_ri")}
    for a,b in zip(data["shared_targets"],audited["shared_targets"],strict=True):
        np.testing.assert_allclose(a["common_interval_deg"],b["common_interval_deg"],rtol=0,atol=1e-8)
        for key in a["worst"]:
            np.testing.assert_allclose(a["worst"][key]["difference"],b["worst"][key]["difference"],atol=1e-12)
    result=dict(notice=data["notice"], original_readback=data["original_readback"],
        recovered_upstream_crosscheck=data["recovered_upstream_crosscheck"], choices=compact,
        evidence_record=card["details"]["dual_spdt"]["result"],frequencies_replayed=len(data["shared_targets"]), boundary=data["boundary"])
    if "power_balance" in config:
        from .hfss_line_branch import read_power_balance
        ledger=config["power_balance"]
        result["external_power_balance"]=read_power_balance(ledger,config["native"][ledger["case"]]["bank"],path_for)
    return dict(case_id=card["id"],observed=result,evidence=card["details"]["files"])
