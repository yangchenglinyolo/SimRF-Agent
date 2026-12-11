"""Read native fixed-code ADS datasets when both bias rails vary with Code."""
import csv
import json
import re

import numpy as np

from hub.rag.corpus import NOTICE, digest, path_for
from .ads_board_replay import read_native
from .fixed_table_coverage_band import SWEEP_MHZ, assess_frequency, reference_paths

CASE_ID = "dual35-method-b6-dual-rail-codebooks"
LOOKUP_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def read_json(ref):
    return json.loads(path_for(ref).read_bytes())


def check_pin(ref, expected):
    if digest(path_for(ref)) != expected:
        raise ValueError("Different archived input: " + ref)


def lookup_capacitances(net, rail):
    """Parse the full generated nested if/else expression, including the default code 127."""
    prefix = f"C_{rail}_State="
    lines = [x for x in net.splitlines() if x.startswith(prefix)]
    if len(lines) != 1:
        raise ValueError("Missing or duplicate bias expression " + rail)
    expr = lines[0][len(prefix):].strip()
    branch = re.compile(rf"if Code==(\d+) then ({LOOKUP_NUMBER}) pF else ")
    pos, values = 0, []
    for code in range(127):
        term = branch.match(expr, pos)
        if term is None or int(term[1]) != code:
            raise ValueError(f"Invalid {rail} bias lookup at code {code}")
        values.append(float(term[2]))
        pos = term.end()
    final = re.fullmatch(rf"({LOOKUP_NUMBER}) pF(?: endif){{127}}", expr[pos:])
    if final is None:
        raise ValueError("Invalid last command in bias expression " + rail)
    return np.array(values + [float(final[1])])


def verify_net(net, control, va, vb, model, midpoint_sweep=False):
    if midpoint_sweep:
        prior = "SweepPlan: SP1_stim Start=3.4 GHz Stop=3.6 GHz Step=0.004 GHz"
        if control.count(prior) != 1:
            raise ValueError("Unexpected reference sweep")
        control = control.replace(prior,prior.replace("0.004","0.002"))
    lookup = ("C_A_State=", "C_B_State=")
    def unchanged_lines(text):
        return [x for x in text.splitlines() if not x.startswith(lookup)]
    if unchanged_lines(net) != unchanged_lines(control):
        raise ValueError("Topology or stimulus changed outside the two voltage expressions")
    for rail, volts in (("A", va), ("B", vb)):
        capacitance_pf = model["cj0"] / (1 + volts / model["vj"]) ** model["m"]
        np.testing.assert_allclose(lookup_capacitances(net,rail), capacitance_pf, atol=8e-15, rtol=0)


def interleaved_check(spec, z, a, b, frozen, points):
    """Split one native ADS sweep into its board-sampled and interpolation-only frequencies."""
    mid = read_json(spec["midpoints"])
    freqs = list(range(3400,3601,2))
    if (mid["frequency_MHz"] != freqs[1::2] or
            digest(path_for(spec["freeze"])) not in mid["input_sha256"].values()):
        raise ValueError("Incorrect interpolated holdout grid or freeze")
    with np.load(path_for(spec["full_bank"]),allow_pickle=False) as bank:
        np.testing.assert_allclose(bank["frequency_ghz"]*1000,freqs,rtol=0,atol=1e-6)
        np.testing.assert_array_equal(bank["a_v"],a)
        np.testing.assert_array_equal(bank["b_v"],b)
        matrix = bank["matrices"]
    with np.load(path_for(spec["bank"]),allow_pickle=False) as subset:
        np.testing.assert_array_equal(matrix[:,:,::2],subset["matrices"])
    with np.load(path_for(spec["parent_commands"]),allow_pickle=False) as parent:
        changed = (parent["a_v"] != a) | (parent["b_v"] != b)
    edits = [np.flatnonzero(x).tolist() for x in changed]
    if (changed[:,[0,-1]].any() or edits != frozen["changed_codes_by_tier"]
            or int(changed.sum()) != frozen["changed_states"]):
        raise ValueError("Different local repair or changed endpoints")
    w = matrix[...,1,0]
    if not np.isfinite(w).all() or np.any(abs(w)<1e-13):
        raise ValueError("Unresolved repaired fixed-table transmission")
    np.testing.assert_array_equal(w[:,:,::2],z)
    samples = {("C",t,c,f):w[t,c,i] for t in range(2) for c in range(128) for i,f in enumerate(freqs)}
    refs = reference_paths(samples,freqs,"native_ads_frozen_interleaved")
    rows = []
    for i,f in enumerate(freqs):
        tiers,common = assess_frequency([dict(enumerate(w[t,:,i])) for t in range(2)],refs["C",f])
        if not common["exact"] or common["interval_deg"] is None:
            raise ValueError("No shared code-zero reference")
        p = abs(w[:,:,i])**2
        steps = np.angle(w[:,1:,i]*w[:,:-1,i].conjugate(),deg=True)
        spans = [tier["measured_span_lower_bound_deg"] for tier in tiers]
        peak, minimum, floors = abs(steps).max(axis=1),steps.min(axis=1),p.min(axis=1)
        if i % 2:
            reference = mid["rows"][i//2]
            expected = [reference["mhz"],reference["low_span"],reference["high_span"],reference["common"],
                        *reference["min_signed_step"],*reference["max_abs_step"],*reference["power_min"]]
            np.testing.assert_allclose([f,*spans,common["span_deg"],*minimum,*peak,*floors],expected,rtol=0,atol=2e-7)
        else:
            np.testing.assert_allclose([common["span_deg"],*peak],
                [points[i//2][k] for k in ("common_span_deg","low_max_abs_step_deg","high_max_abs_step_deg")],rtol=0,atol=2e-9)
        phase_pass = bool(common["span_deg"] >= 380 and peak.max() <= 8 and minimum.min() >= -1e-9)
        rows.append(dict(mhz=f,span=common["span_deg"],peaks=peak.tolist(),min_step=minimum.tolist(),
                         floors=floors.tolist(),ordered_phase=phase_pass,power_and_phase=bool(phase_pass and floors[0]>=.30 and floors[1]>=.55)))
    def summary(values):
        tight = min(values,key=lambda row:row["span"])
        return dict(count=len(values),min_common_deg=tight["span"],min_common_mhz=tight["mhz"],
                    max_abs_steps_deg=np.max([r["peaks"] for r in values],axis=0).tolist(),
                    min_signed_steps_deg=np.min([r["min_step"] for r in values],axis=0).tolist(),
                    min_output_power_ratio=np.min([r["floors"] for r in values],axis=0).tolist(),
                    ordered_380_step8_count=sum(r["ordered_phase"] for r in values),
                    with_power_floors_030_055_count=sum(r["power_and_phase"] for r in values))
    return dict(native_bank=spec["full_bank"],reference_51_bank=spec["bank"],frozen_midpoint_check=spec["midpoints"],
                changed_codes_by_tier=edits,endpoints_unchanged=True,phase_step_sign_tolerance_deg=1e-9,
                board_s6p_grid=summary(rows[::2]),interpolated_midpoints=summary(rows[1::2]),all_native_ads=summary(rows),
                scope="ADS solved all 101 points. The 51 retained board S6P frequencies were used in the repair. The 50 interleaved points were held out and use the interpolated board and component S parameters.")


def replay_table(spec, model):
    manifest = read_json(spec["manifest"])
    freeze = read_json(spec["freeze"])
    release = read_json(spec["release"])
    coverage = read_json(spec["coverage"])
    archive = manifest["variants"][spec["variant"]]
    for ref, pin in (("freeze",manifest["freeze"]), ("release",manifest["release"]),
                     ("board",manifest["reference_model"]), ("s6p",manifest["board_s6p"]),
                     ("part",archive["part"]), ("bank",archive["matrices"]), ("coverage",archive["coverage"]),
                     ("commands",freeze["voltage_table"]), ("commands_csv",freeze["csv"]),
                     ("freeze",coverage["source_freeze"])):
        check_pin(spec[ref],pin["sha256"])
    gate = release["decision"]
    if (manifest["actual_ads_sweeps"] != 2 or manifest["notice"] != NOTICE or coverage["notice"] != NOTICE
            or gate["evidence_scope"] != "circuit_prediction" or gate["status"] != "validated"
            or gate["hfss_budget"] != 0 or release["cases"] != [spec["variant"]]):
        raise ValueError("Different release or model scope")
    for ref in ("commands","commands_csv","freeze","board","s6p","part"):
        if digest(path_for(spec[ref])) not in release["pins"].values():
            raise ValueError("Release omitted frozen input " + ref)
    with np.load(path_for(spec["commands"]),allow_pickle=False) as frozen:
        a, b = frozen["a_v"], frozen["b_v"]
        center = frozen["center_s21"]
        anchor = frozen["anchor_s21"] if "anchor_s21" in frozen else None
        development = frozen["development_s21"] if "development_s21" in frozen else None
    with np.load(path_for(spec["bank"]),allow_pickle=False) as bank:
        np.testing.assert_array_equal(a,bank["a_v"])
        np.testing.assert_array_equal(b,bank["b_v"])
        np.testing.assert_allclose(bank["frequency_ghz"]*1000,SWEEP_MHZ,rtol=0,atol=1e-6)
        z = bank["matrices"][...,1,0]
    if a.shape != (2,128) or b.shape != a.shape or center.shape != a.shape or not np.isfinite([a,b]).all():
        raise ValueError("Invalid finite ordered two-rail command table")
    with path_for(spec["commands_csv"]).open(encoding="utf-8-sig",newline="") as fp:
        csvrows = list(csv.DictReader(fp))
    coords = [(int(r["tier"]),int(r["code"])) for r in csvrows]
    if coords != [(t,c) for t in range(2) for c in range(128)]:
        raise ValueError("Missing or misplaced human-readable command")
    csv_bias = np.array([[float(r["va_v"]),float(r["vb_v"])] for r in csvrows])
    np.testing.assert_allclose(csv_bias,np.stack([a,b],axis=-1).reshape(-1,2),rtol=0,atol=1e-12)
    selection = spec["selection_mhz"]
    repaired = selection == list(SWEEP_MHZ)
    if selection == [3500]:
        if freeze.get("frequency_ghz") != 3.5 or anchor is not None:
            raise ValueError("Incorrect center-only provenance")
    elif selection == [3400,3500,3600]:
        if (anchor is None or freeze.get("development_mhz") != selection
                or freeze.get("unused_by_selection_mhz") != [f for f in SWEEP_MHZ if f not in selection]):
            raise ValueError("Three-anchor provenance lacks the frozen anchor responses")
    elif repaired:
        if (freeze["development_mhz"] != selection or development is None or manifest["frequencies_per_code"]!=101
                or manifest["development_points"]!=51 or manifest["interpolated_check_points"]!=50):
            raise ValueError("Different repair development and evaluation frequencies")
        check_pin(spec["full_bank"],archive["native_101"]["sha256"])
    else:
        raise ValueError("Unregistered table selection protocol")
    freqs = list(SWEEP_MHZ)
    anchor_error = float(np.max(abs(z[:,:,freqs.index(3500)]-center)))
    if anchor is not None:
        expected = z[:,:,[freqs.index(f) for f in (3400,3500,3600)]]
        if anchor.shape == (3,2,128):
            anchor = np.moveaxis(anchor,0,-1)
        np.testing.assert_equal(anchor.shape,expected.shape)
        anchor_error = max(anchor_error,float(abs(expected-anchor).max()))
    if development is not None:
        if not repaired or development.shape != z.shape:
            raise ValueError("Different pre-release development bank")
        anchor_error=max(anchor_error,float(abs(z-development).max()))
    if anchor_error > 2e-7:
        raise ValueError("Released command does not reproduce its selected waveform")
    datasets = []
    if len(archive["tiers"]) != 2 or len(spec["tiers"]) != 2:
        raise ValueError("Two native ADS tiers are required")
    for tier,(row,refs) in enumerate(zip(archive["tiers"],spec["tiers"])):
        if row["tier"] != tier or row["block"] != "SweepState.SP1.SP":
            raise ValueError("Unexpected native ADS row identity")
        for ref in ("netlist","original_netlist","dataset","log"):
            check_pin(refs[ref],row[ref]["sha256"])
        net = path_for(refs["netlist"]).read_text(encoding="utf8")
        control = path_for(refs["original_netlist"]).read_text(encoding="utf8")
        verify_net(net,control,a[tier],b[tier],model,midpoint_sweep=repaired)
        datasets.append(path_for(refs["dataset"]))
    native = read_native(path_for(spec["full_bank"] if repaired else spec["bank"]),datasets)
    samples = {("C",t,c,f):z[t,c,i] for t in range(2) for c in range(128) for i,f in enumerate(freqs)}
    references = reference_paths(samples,freqs,"native_ads_fixed_two_rail")
    if [r["mhz"] for r in coverage["rows"]] != freqs:
        raise ValueError("Frequency grid differs from the booked measurements")
    rows, joint = [], []
    for i,(f,saved) in enumerate(zip(freqs,coverage["rows"])):
        tiers,common = assess_frequency([dict(enumerate(z[t,:,i])) for t in range(2)],references["C",f])
        if not common["exact"] or common["interval_deg"] is None:
            raise ValueError("Shared phase reference is incomplete")
        p = abs(z[:,:,i])**2
        step = np.angle(z[:,1:,i]*z[:,:-1,i].conjugate(),deg=True)
        fields = {"common_span_deg":common["span_deg"],"common_min_deg":common["interval_deg"][0],
                  "common_max_deg":common["interval_deg"][1]}
        for t,name in enumerate(("low","high")):
            fields.update({name+"_span_deg":tiers[t]["measured_span_lower_bound_deg"],
                           name+"_power_min":float(p[t].min()),name+"_power_max":float(p[t].max()),
                           name+"_max_abs_step_deg":float(abs(step[t]).max())})
        np.testing.assert_allclose(list(fields.values()),[saved[k] for k in fields],atol=2e-9,rtol=0)
        rows.append(dict(mhz=f,**fields))
        if p[0].min()>=.30 and p[1].min()>=.55 and common["span_deg"]>=380 and abs(step).max()<=8:
            joint.append(f)
    if "joint_powers_phase_steps_mhz" in coverage and joint != coverage["joint_powers_phase_steps_mhz"]:
        raise ValueError("Registered combined diagnostic differs")
    minrow = min(rows,key=lambda r:r["common_span_deg"])
    evaluated = list(range(3400,3601,2)) if repaired else freqs
    result = dict(selection_mhz=selection,held_out_mhz=[f for f in evaluated if f not in selection],
                note=NOTICE,table=spec["variant"],checked_per_rail_commands=256,checked_capacitances=512,
                native=native,bank=spec["bank"],model=spec["board"],board_s6p=spec["s6p"],
                unique_rail_levels={k:[int(np.unique(v[t]).size) for t in (0,1)] for k,v in (("A",a),("B",b))},
                unique_bias_pairs=int(np.unique(csv_bias,axis=0).shape[0]),
                max_selection_complex_error=anchor_error,center=rows[freqs.index(3500)],minimum_common=minrow,
                count_common_380=sum(r["common_span_deg"]>=380 for r in rows),
                descriptive_joint_030_055_380_8_mhz=joint,coverage_by_frequency=spec["coverage"])
    if repaired:
        result["interleaved_sweep"] = interleaved_check(spec,z,a,b,freeze,rows)
    return result


def replay(card,variant=None):
    spec = card["details"]["dual_rail_codebooks"]
    selected = variant or "center_only"
    if selected not in spec["tables"]:
        raise ValueError("No native fixed table registered for " + selected)
    actual = replay_table(spec["tables"][selected],spec["diode_model"])
    diag = spec["linked_diagnostics"]
    robust, boundary = read_json(diag["robust_power"]),read_json(diag["eight_degree_floor"])
    if (digest(path_for(diag["robust_power"])) not in boundary["evidence"].values()
            or robust["results"]["all_51_samples"]["frequency_mhz"] != list(SWEEP_MHZ)
            or boundary["frequencies_mhz"] != list(SWEEP_MHZ)):
        raise ValueError("Different linked boundary or frequency grid")
    gaps = robust["results"]["all_51_samples"]["thresholds"]
    limits = boundary["practical_bracket"]
    diagnostics = dict(scope=boundary["scope"],source="Archived full-grid computation, not recomputed by this replay",
                       lattice_states=robust["finite_states"],phase_mhz=robust["frequency_for_phase_mhz"],
                       gaps_deg={k:v["max_gap_deg"] for k,v in gaps.items()},
                       power_floor_bracket=[dict(floor=x["power_floor"],max_gap_deg=x["max_gap_deg"]) for x in limits],
                       records=diag)
    return dict(case_id=card["id"],observed=dict(notice=NOTICE,selection=str(selected),table=actual,
                necessary_condition=diagnostics,registered_tables=sorted(spec["tables"])),
                evidence=card["details"]["files"])
