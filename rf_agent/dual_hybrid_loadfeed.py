"""Use matched-drive branch fields to select a common load-feed length, then verify its as-built geometry."""
import json
import re
import numpy as np

from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import require_convergence
from .dual_hybrid import network
from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import branch_record
from .dual_hybrid_interstage import validate_load_lines
from .dual_hybrid_point_audit import direct_matrix

LEVELS = ("low", "middle", "high")
MODES = ("original", "width", "inductor")


def read(name):
    return json.loads(path_for(name).read_bytes())


def sheet_rectangles(raw):
    result = {}
    for part in raw.split("$begin 'GeometryPart'")[1:]:
        body = part.split("$end 'GeometryPart'",1)[0]
        if "$begin 'RectangleParameters'" not in body:
            continue
        name = re.search(r"^\s*Name='([^']+)'", body, re.M)[1]
        params = body.split("$begin 'RectangleParameters'",1)[1].split("$end 'RectangleParameters'",1)[0]
        result[name] = (re.search(r"WhichAxis='([XYZ])'",params)[1],
                        tuple(float(re.search(k+r"='([-+.\deE]+)mm'",params)[1]) for k in ("XStart","YStart","ZStart","Width","Height")))
    return result


def verify_feed(before, after, delta):
    """Only the two B line ends and their attached loads, pads and vias may move."""
    base, ports = native_board(before)
    trial, actual_ports = native_board(after)
    feeds = {"LoadFeedBB", "LoadFeedBT"}
    pads = {"Island0", "Island1", "PadB0", "PadB1", "ViaB0", "ViaB1"}
    if set(base) != set(trial) or not (feeds | pads) <= set(base) or actual_ports != ports:
        raise ValueError("Geometry inventory or external reference planes differ")
    for name, old in base.items():
        expected = old.copy()
        if name in feeds:
            if not np.isclose(expected["XSize"], 2, rtol=0, atol=1e-7):
                raise ValueError("The control load feed is not 2 mm")
            expected["XSize"] += delta
        if name in pads:
            expected["XPosition"] += delta
        if expected.keys() != trial[name].keys() or any(abs(v-trial[name][k])>1e-7 for k,v in expected.items()):
            raise ValueError("Unexpected copper or dielectric change on " + name)
    validate_load_lines(before, after, delta)
    s0,s1=sheet_rectangles(before),sheet_rectangles(after)
    if len(s0)!=10 or s0.keys()!=s1.keys():raise ValueError("Incomplete port or lumped sheets")
    for name,(axis,coords) in s0.items():
        original=np.array(coords)
        if name in {"LoadB0","LoadB1","LoadR0","LoadR1"}:original[0]+=delta
        if axis!=s1[name][0] or not np.allclose(s1[name][1],original,rtol=0,atol=1e-7):
            raise ValueError("Sheet extent or orientation differs on "+name)


def criteria(power):
    low, mid, high = power
    return dict(band_margin=float(np.min(high-mid)), center_middle_error=float(abs(mid[100]-10**-.5)),
                high_floor=float(high.min()), low_error=float(max(abs(low-.1))))


def gains(before, after):
    return dict(band_margin=after["band_margin"]-before["band_margin"],
                center_middle_error=before["center_middle_error"]-after["center_middle_error"],
                high_floor=after["high_floor"]-before["high_floor"],low_error=before["low_error"]-after["low_error"])


def analyze(case, outer, inductor):
    c=case["details"]; pins=case["file_sha256"]
    plan=read(c["branch_field_plan"])["proposal"]
    screen=read(c["loadfeed_ads"])
    bank={(r["delta_mm"],r["level"]):r for r in screen["rows"]}
    if len(screen["rows"])!=9 or set(bank)!={(x,l) for x in (-.5,0,.5) for l in LEVELS}:
        raise ValueError("Incomplete editable ADS sweep")
    actual={(r["mode"],r["level"]):r for r in c["native_runs"]}
    if len(c["native_runs"])!=9 or set(actual)!={(m,l) for m in MODES for l in LEVELS}:
        raise ValueError("Need all three unchanged bias levels for all three boards")
    widths={r["level"]:r for r in outer["details"]["native_runs"] if r["level"] in LEVELS}
    inductors={r["level"]:r for r in inductor["details"]["native_runs"]}
    arch=[read(c[k]) for k in ("width_receipt","inductance_receipt")]
    if [k["case_id"] for k in arch]!=[outer["id"],inductor["id"]]:
        raise ValueError("Wrong archived HFSS comparisons")
    rows=[]; evidence=[]; full=[];controls=[]
    levels={r["level"]:r for r in plan["arms"]}
    for mode in MODES:
        for level in LEVELS:
            r=actual[mode,level]
            g,rel,log,ex=[read(r[k]) for k in ("readback","release","log","field_record")]
            state=read(r["configuration"])
            if (g.get("pass") is not True or log["errors"] or pins[r["project"]]!=log["final_sha256"]
                or pins[r["presolve"]]!=g["presolve_sha256"] or rel["field_mhz"]!=[3316,3500] or g["adapt_mhz"]!=3316
                or not rel["released_at"]<=g["checked_at"]<=log["solve_start"]<=log["solve_end"]
                or state["code"]!=plan["code"] or state["state_a"]!=12 or state["state_b"]!=levels[level]["b_v"]
                or state["lb_nh"]!=(1.3 if mode=="inductor" else 1.2) or state["la2_nh"]!=.82
                or ex["errors"] or not ex.get("finished") or ex["arm"]!=r["arm"] or ex["sources"]!=[1,0]
                or ex["ref_ohm"]!=50 or ex["point_mhz"]!=rel["field_mhz"] or ex["lines"]!=g["resolved_load_lines"]):
                raise ValueError("Wrong voltage, source, model, release or stored field selection")
            require_convergence(path_for(r["convergence"]),target=.01,require_current=True)
            parent = widths[level] if mode=="width" else inductors[level] if mode=="inductor" else None
            if parent is not None:
                source=outer if mode=="width" else inductor
                for k in ("project","export","presolve","readback"):
                    if pins[r[k]]!=source["file_sha256"][parent["direct_"+k]]:
                        raise ValueError("Fields do not belong to the native control used in the hardware study")
            if any(r["surfaces"][name] not in pins for name in ex["exports"]) or set(r["surfaces"])!=set(ex["exports"]):
                raise ValueError("Unregistered field export")
            surface={k:path_for(v) for k,v in r["surfaces"].items()}
            f=g["frequency_mhz"];matrix=direct_matrix(path_for(r["export"]),f)
            raw=path_for(r["presolve"]).read_bytes().decode("latin1")
            for mhz in rel["field_mhz"]:
                rec=branch_record(surface,g,raw,mhz,matrix[f.index(mhz)])
                idx=LEVELS.index(level)
                previous=next(row for row in arch[0]["observed"]["direct"] if row["mhz"]==mhz)
                lrow=next(row for row in arch[1]["observed"]["direct"] if row["mhz"]==mhz)
                control=(previous["original_power"][idx] if mode=="original" else previous["trial_power"][idx] if mode=="width" else lrow["trial_levels"][idx]["output"])
                if abs(rec["transmission"]-control)>1e-12 or abs(rec["width_mm"]-(1.6 if mode=="width" else 1.7))>1e-7:
                    raise ValueError("HFSS transmission or measured outer width differs")
                rows.append(dict(mode=mode,level=level,arm=r["arm"],**rec))
            if mode=="original":
                ff,s=network(path_for(r["full_export"]),2)
                np.testing.assert_allclose(ff,screen["frequency_ghz"],rtol=0,atol=1e-9)
                full.append(abs(s[:,1,0])**2);controls.append(dict(level=level,arm=r["arm"],b_v=state["state_b"]))
            evidence.append({k:r[k] for k in ("project","export","presolve","readback","field_record","mode","level","arm")})
    full=np.array(full)
    def ads(delta):
        values=[]
        for ref in controls:
            row=bank[delta,ref["level"]]
            if (row["arm"]!=ref["arm"] or pins[row["dataset"]]!=row["sha256"] or pins[row["netlist"]]!=row["netlist_sha256"]
                or abs(row["ads_length_mm"]-2.2-delta)>1e-9 or abs(row["native_length_mm"]-2-delta)>1e-9):
                raise ValueError("Changed feed-length ADS controls")
            values.append(row["power"])
        data=np.asarray(values)
        if data.shape!=(3,201) or not np.isfinite(data).all():raise ValueError("Invalid ADS dataset")
        return data
    base=criteria(full);screen0=ads(0);ranking=[]
    for delta in (-.5,.5):
        change=gains(base,criteria(full+ads(delta)-screen0))
        ranking.append(dict(delta_mm=delta,gains=change,min_gain=min(change.values())))
    chosen=max(ranking,key=lambda r:(r["min_gain"],r["gains"]["band_margin"],r["gains"]["center_middle_error"]))
    return dict(case_id=case["id"],evidence=evidence,observed=dict(records=rows,reference=base),
        prediction=dict(notice=screen["notice"],ranking=ranking),
        proposal=dict(test="common_b_load_feeds",delta_mm=chosen["delta_mm"],length_mm=2+chosen["delta_mm"],reference_mm=2,
            code=plan["code"],arms=controls,frequency_mhz=plan["frequency_mhz"],field_mhz=[3316,3500],adapt_mhz=3316,
            criterion="Improve worst high-minus-middle band margin while preserving center middle error, high-state floor and low-state error. Resolve the sign of the margin improvement at the limiting frequency by independent 3.316 GHz adaptation."))
