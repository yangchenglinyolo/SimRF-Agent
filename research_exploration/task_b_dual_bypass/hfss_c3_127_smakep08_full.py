"""Pre-tape-out Turn 6: full-board HFSS verification.

c3_v4_dStub2 copper + two physical 3D face-up 0805 127-ohm assemblies (identical to hfss_tapeout_resistor_3d.py)
+ bilateral QYMW SMAKEP-TB (0.8 mm narrow-slot variant) edge launches (Turn-5 geometry of hfss_smakep_08_launch.py, mirrored at x=78).
Board-edge lumped ports removed; excitation = internal coaxial wave ports P1_SMA (x=-9.5) / P2_SMA (x=87.5) on the PTFE end faces,
each backed by a 0.5 mm solid copper cap (dia 5.5 mm) united into Ground. 50 ohm, deembed 0 (VNA coax calibration plane).
FEED_MM = 5.0 mm lead from core3_layout is used exactly once per side (feed_L x 0-5.1, feed_R x 72.9-78); no extra launch trace.
Frozen archives are only read.  Run ONLY with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe  --precheck | --solve | --archive
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_tapeout_resistor_3d as rs  # noqa: E402  (read-only reuse: layout, 0805 constants, native-block parsers)
import hfss_smakep_08_launch as sm  # noqa: E402  (read-only reuse: Turn-5 launch variables, gamma parser, helpers)
import hfss_core3 as hc  # noqa: E402
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import _parse_convergence, check_physical_validity, parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "c3_127_smakep08_full"
PART = sm.PART
OUT_BASE = hc.OUT_BASE
OUT = OUT_BASE / "tapeout_c3_127_smakep08_full"
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\c3_sma08")
AEDT_NAME, S2P_NAME, SETUP = f"{CASE}.aedt", "native_sma.s2p", "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
PORT_ORDER = ["P1_SMA", "P2_SMA"]
SUB = rs.SUB
H, T = SUB.height_mm, SUB.copper_thickness_mm
PTFE_NAME, PTFE_ER, PTFE_TAND = sm.PTFE_NAME, sm.PTFE_ER, sm.PTFE_TAND
V = dict(sm.V)
assert abs(cl.FEED_MM - 5.0) < 1e-12 and abs(V["w50"] - 1.7) < 1e-12 and abs(V["sub_h"] - H) < 1e-12 and abs(V["cu_t"] - T) < 1e-12
ZAX = V["cu_t"] + V["pin_d"] / 2 - V["pin_embed"]           # 0.475 mm
BRD_X1 = 78.0
CAP_T = 0.5
CAP_D = V["shell_d"]
AIR = (-35.0, -70.6, -35.0, 113.0, 52.7, 35.0)
ZG0 = -H - T                                                # -0.797


def side_geom(side: str) -> dict:
    """x-mirrored launch geometry. s=+1 left (edge x=0, coax towards -x); s=-1 right (edge x=78, coax towards +x)."""
    s, x0 = (1, 0.0) if side == "L" else (-1, BRD_X1)
    X = lambda d: x0 + s * d
    rng = lambda a, b: (min(X(a), X(b)), max(X(a), X(b)))
    return {"side": side, "s": s, "x_edge": x0,
            "pin_x": rng(0.0, V["pin_L"]), "leg_x": rng(0.0, V["leg_L"]), "pad_x": rng(0.0, V["pad_L"]),
            "via_x": [X(V["via_x1"]), X(V["via_x2"])],
            "coax_x": rng(-V["coax_L"], 0.0), "shell_x": rng(-V["coax_L"], -V["fl_t"]), "flange_x": rng(-V["fl_t"], 0.0),
            "cap_x": rng(-V["coax_L"] - CAP_T, -V["coax_L"]), "port_x": X(-V["coax_L"])}


SIDES = {k: side_geom(k) for k in ("L", "R")}
FROZEN_DIRS = sorted(p for p in (OUT_BASE.parent / "task_b_r3").glob("*") if p.is_dir()) + \
    sorted(p for p in OUT_BASE.glob("hfss_*") if p.is_dir()) + sorted(p for p in OUT_BASE.glob("tapeout_resistor_*") if p.is_dir()) + \
    [OUT_BASE / "tapeout_sma_2xthru", OUT_BASE / "tapeout_smakep_08_launch", OUT_BASE / "edge_tuning_verification"]
SPEC_NOTES = [
    "Board-edge lumped ports P1/P2 of Turn 2 removed; the c3 feed_L/feed_R (FEED_MM=5.0, w50=1.7) are the only launch traces (no Turn-5 12 mm trace).",
    "P1_SMA/P2_SMA are internal wave ports on the PTFE end faces (x=-9.5 / 87.5), each backed by a 0.5 mm solid copper cap (dia 5.5) "
    "united into Ground; the cap touches the inner-conductor end face behind the port plane only (outside the field domain).",
    "AirBox [-35,-70.6,-35,113,52.7,35] with Radiation on all 6 exterior faces; AirBox subtracts all model solids.",
    "Launch dimensions are numeric (Turn-5 values); filter/stack-up keeps Turn-2 design variables (no '$').",
]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def frozen_manifest() -> dict:
    out = {}
    for d in FROZEN_DIRS:
        if not d.is_dir():
            out[str(d)] = "MISSING"
            continue
        h, n = hashlib.sha256(), 0
        for p in sorted(q for q in d.rglob("*") if q.is_file()):
            h.update(str(p.relative_to(d)).encode())
            h.update(hashlib.sha256(Path(hf.long_path(p)).read_bytes()).digest())
            n += 1
        out[str(d)] = {"n_files": n, "tree_sha256": h.hexdigest()}
    return out


def precheck(lay, nm) -> dict:
    from shapely.geometry import box, Point
    from shapely.ops import unary_union
    base = rs.geometry_prechecks(lay, nm)
    cu = unary_union([box(x, y, x + dx, y + dy) for x, y, dx, dy in lay["rects"]])
    c3_vias = unary_union([Point(v["x"], v["y"]).buffer(v["radius"]) for v in lay["vias"]]) if lay["vias"] else None
    rows = []
    for k, g in SIDES.items():
        pads = [box(g["pad_x"][0], V["pad_y0"], g["pad_x"][1], V["pad_y1"]), box(g["pad_x"][0], -V["pad_y1"], g["pad_x"][1], -V["pad_y0"])]
        vias = [Point(x, sy * V["via_y"]).buffer(V["via_r"]) for x in g["via_x"] for sy in (1, -1)]
        pin = box(g["pin_x"][0], -V["pin_d"] / 2, g["pin_x"][1], V["pin_d"] / 2)
        pad_u = unary_union(pads)
        fname = "feed_L" if k == "L" else "feed_R"
        feed = box(*nm[fname])
        rows.append({"side": k, "geom": g,
                     "pad_c3_copper_overlap_mm2": round(pad_u.intersection(cu).area, 9),
                     "pad_to_c3_copper_min_gap_mm": round(min(p.distance(cu) for p in pads), 6),
                     "launch_vias_inside_pads": all(pad_u.buffer(1e-9).contains(v) for v in vias),
                     "launch_vias_c3_copper_overlap_mm2": round(unary_union(vias).intersection(cu).area, 9),
                     "launch_vias_vs_c3_vias_overlap_mm2": round(unary_union(vias).intersection(c3_vias).area, 9) if c3_vias else 0.0,
                     "pin_footprint_inside_feed": bool(feed.buffer(1e-9).contains(pin)), "feed_bbox": nm[fname]})
    ok = base["passed"] and all(r["pad_c3_copper_overlap_mm2"] == 0.0 and r["pad_to_c3_copper_min_gap_mm"] > 1.0 and r["launch_vias_inside_pads"]
                                and r["launch_vias_c3_copper_overlap_mm2"] == 0.0 and r["launch_vias_vs_c3_vias_overlap_mm2"] == 0.0
                                and r["pin_footprint_inside_feed"] for r in rows)
    feeds_once = sum(1 for r in lay["named_rects"] if r["name"].startswith("feed_")) == 2
    return {"passed": bool(ok and feeds_once), "feed_rects_exactly_two": feeds_once, "launch": rows, "resistor_precheck": base,
            "copper_area_mm2": base["copper_area_mm2"], "endcap_volume_total_mm3": base["endcap_volume_total_mm3"]}


def expected_signal_volume(pre) -> float:
    r, hh = V["pin_d"] / 2, V["pin_embed"]
    seg = r * r * math.acos((r - hh) / r) - (r - hh) * math.sqrt(2 * r * hh - hh * hh)
    per_side = math.pi * (V["in_d"] / 2) ** 2 * V["coax_L"] + (math.pi * r * r - seg) * V["pin_L"]
    return pre["copper_area_mm2"] * T + pre["endcap_volume_total_mm3"] + 2 * per_side

def build(app, lay, pre) -> dict:
    m = app.modeler
    rec: dict = {}
    app["z_SUB_h_Dielectric"] = f"{H:g}mm"
    app["z_CU_h_Copper"] = f"{T:g}mm"
    app["g_PORT_Z_Reference"] = "50ohm"
    for k, meta in hc.VAR_META.items():
        if meta["unit"] == "mm":
            app[meta["var"]] = f"{rs.PARAMS[k]:g}mm"
    from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4
    ensure_material_v4(app, SUB.name, SUB.er, SUB.tand)
    ensure_material_v4(app, "Al2O3_0805", rs.AL_ER, rs.AL_TAND)
    ensure_material_v4(app, PTFE_NAME, PTFE_ER, PTFE_TAND)
    bx0, by0, bx1, by1 = lay["board_mm"]
    m.create_box([bx0, by0, "-z_SUB_h_Dielectric"], [bx1 - bx0, by1 - by0, "z_SUB_h_Dielectric"], name="Substrate", material=SUB.name)
    m.create_box([bx0, by0, "-z_SUB_h_Dielectric-z_CU_h_Copper"], [bx1 - bx0, by1 - by0, "z_CU_h_Copper"], name="Ground", material="copper")
    # filter top copper + 0805 end-caps (identical to Turn 2)
    parts = []
    for i, (x, y, dx, dy) in enumerate(lay["rects"]):
        b = m.create_box([x, y, 0.0], [dx, dy, "z_CU_h_Copper"], name="SignalCopper" if not parts else f"TraceR_{i:03d}", material="copper")
        parts.append(b.name)
    cap_rec = []
    for side, a in rs.ASSY.items():
        for j, (cx0, cx1, pad) in enumerate(a["caps"]):
            nmc = f"Ra{side}_Cap{j}"
            m.create_box([cx0, rs.Y0, rs.Z_CAP0], [cx1 - cx0, rs.Y1 - rs.Y0, rs.Z_CAP1 - rs.Z_CAP0], name=nmc, material="copper")
            parts.append(nmc)
            cap_rec.append({"name": nmc, "side": side, "pad": pad, "bbox_mm": [cx0, rs.Y0, rs.Z_CAP0, cx1, rs.Y1, rs.Z_CAP1]})
    # bilateral SMAKEP-TB 0.8 mm launches (Turn-5 geometry, right side mirrored about x=78)
    gnd, vias, ptfe, launch_rec = [], [], [], {}
    r_in, r_pt, r_sh = V["in_d"] / 2, V["ptfe_d"] / 2, V["shell_d"] / 2
    for k, g in SIDES.items():
        for tag, sy in (("p", 1), ("n", -1)):
            py0 = V["pad_y0"] if sy > 0 else -V["pad_y1"]
            gnd.append(m.create_box([g["pad_x"][0], py0, 0], [g["pad_x"][1] - g["pad_x"][0], V["pad_y1"] - V["pad_y0"], T],
                                    name=f"CPW_Pad{k}{tag}", material="copper").name)
            ly = V["leg_y0"] if sy > 0 else -V["leg_y0"] - V["leg_w"]
            lx, lL = g["leg_x"][0], g["leg_x"][1] - g["leg_x"][0]
            gnd.append(m.create_box([lx, ly, T], [lL, V["leg_w"], V["leg_h"]], name=f"Leg_Top{k}{tag}", material="copper").name)
            gnd.append(m.create_box([lx, ly, ZG0 - V["leg_h"]], [lL, V["leg_w"], V["leg_h"]], name=f"Leg_Bot{k}{tag}", material="copper").name)
            for i, xv in enumerate(g["via_x"], 1):
                vias.append(m.create_cylinder("Z", [xv, sy * V["via_y"], -H], V["via_r"], H, name=f"Via_{k}{tag}{i}", material="copper").name)
        cx0, cx1 = g["coax_x"]
        sx0, sx1 = g["shell_x"]
        fx0, fx1 = g["flange_x"]
        gnd.append(m.create_cylinder("X", [sx0, 0, ZAX], r_sh, sx1 - sx0, name=f"SMA_Shell{k}", material="copper").name)
        gnd.append(m.create_box([fx0, -V["fl_w"] / 2, ZAX - V["fl_w"] / 2], [fx1 - fx0, V["fl_w"], V["fl_w"]], name=f"SMA_Flange{k}", material="copper").name)
        pn = f"PTFE_{k}"
        m.create_cylinder("X", [cx0, 0, ZAX], r_pt, cx1 - cx0, name=pn, material=PTFE_NAME)
        ptfe.append(pn)
        inn = m.create_cylinder("X", [cx0, 0, ZAX], r_in, cx1 - cx0, name=f"SMA_Inner{k}", material="copper").name
        pin = m.create_cylinder("X", [g["pin_x"][0], 0, ZAX], V["pin_d"] / 2, V["pin_L"], name=f"SMA_Pin{k}", material="copper").name
        if not m.subtract(pn, [inn], keep_originals=True):
            raise RuntimeError(f"subtract inner from {pn} failed")
        parts += [inn, pin]
        launch_rec[k] = {**g, "z_coax_mm": ZAX}
    if not m.unite(parts):
        raise RuntimeError("unite SignalCopper (traces + end-caps + inner conductors + pins) failed")
    c3v = []
    for v in lay["vias"]:
        c = m.create_cylinder("Z", [v["x"], v["y"], "-z_SUB_h_Dielectric"], f"{v['radius']:g}mm", "z_SUB_h_Dielectric", name=v["name"], material="copper")
        c3v.append(c.name)
    if not m.subtract("Substrate", c3v + vias, keep_originals=True):
        raise RuntimeError("subtract vias failed")
    if not m.unite(["Ground", *c3v, *vias, *gnd]):
        raise RuntimeError("unite Ground failed")
    for k, g in SIDES.items():
        cx0, cx1 = g["coax_x"]
        bore = m.create_cylinder("X", [cx0, 0, ZAX], r_pt, cx1 - cx0, name=f"Bore{k}", material="vacuum").name
        if not m.subtract("Ground", [bore], keep_originals=False):
            raise RuntimeError(f"bore {k} failed")
    caps = []
    for k, g in SIDES.items():
        k0, k1 = g["cap_x"]
        caps.append(m.create_cylinder("X", [k0, 0, ZAX], CAP_D / 2, k1 - k0, name=f"PortCap{k}", material="copper").name)
        launch_rec[k]["port_cap_bbox_mm"] = [k0, -CAP_D / 2, ZAX - CAP_D / 2, k1, CAP_D / 2, ZAX + CAP_D / 2]
    if not m.unite(["Ground", *caps]):
        raise RuntimeError("unite port caps into Ground failed")
    for n in ("SignalCopper", "Ground"):
        m[n].solve_inside = False
    for pn in ptfe:
        m[pn].solve_inside = True
    # 0805 bodies + 127-ohm films (identical to Turn 2)
    body_rec, rlc_rec = [], []
    for side, a in rs.ASSY.items():
        x0, x1 = a["body"]
        bn = f"Ra{side}_Body_Al2O3"
        m.create_box([x0, rs.Y0, rs.Z_CAP0], [x1 - x0, rs.Y1 - rs.Y0, rs.Z_BODY1 - rs.Z_CAP0], name=bn, material="Al2O3_0805")
        m[bn].solve_inside = True
        body_rec.append({"name": bn, "bbox_mm": [x0, rs.Y0, rs.Z_CAP0, x1, rs.Y1, rs.Z_BODY1]})
        fn = f"Ra{side}_Film_127"
        m.create_rectangle("XY", [x0, rs.Y0, rs.Z_FILM], [x1 - x0, rs.Y1 - rs.Y0], name=fn)
        sd = [[x0, rs.YC, rs.Z_FILM], [x1, rs.YC, rs.Z_FILM]]
        if not app.assign_lumped_rlc_to_sheet(fn, start_direction=sd, rlc_type="Serial", resistance=rs.R_OHM, name=f"RLC_Ra{side}"):
            raise RuntimeError(f"Lumped RLC on {fn} failed")
        rlc_rec.append({"name": f"RLC_Ra{side}", "sheet": fn, "resistance_ohm": rs.R_OHM, "rlc_type": "Serial", "start_direction_mm": sd,
                        "direction": "+X", "span_mm": round(x1 - x0, 6)})
    # AirBox (Radiation on 6 faces) + coaxial wave ports on PTFE end faces
    hf.create_airbox(app, AIR, None)
    ports = {}
    rmid = (r_in + r_pt) / 2
    for k, pname in (("L", "P1_SMA"), ("R", "P2_SMA")):
        px = SIDES[k]["port_x"]
        fid = m.get_faceid_from_position([px, 0.0, ZAX + rmid], assignment=f"PTFE_{k}", units="mm")
        il = [[px, 0.0, ZAX + r_in], [px, 0.0, ZAX + r_pt]]
        if not fid or not app.wave_port(int(fid), integration_line=il, impedance=50, name=pname, renormalize=True, deembed=0):
            raise RuntimeError(f"wave port {pname} failed (face {fid})")
        ports[pname] = {"face_id": int(fid), "object": f"PTFE_{k}", "x_mm": px, "integration_line_mm": il, "impedance_ohm": 50.0,
                        "deembed_mm": 0.0, "backing_cap": f"PortCap{k} (united into Ground)"}
    for n in m.object_names:
        o = m[n]
        if str(o.object_type).lower() == "solid" and str(o.material_name).lower() == "copper" and o.solve_inside:
            o.solve_inside = False
    vol, ve = float(m["SignalCopper"].volume), expected_signal_volume(pre)
    rec["signal_volume_check"] = {"aedt_mm3": round(vol, 6), "expected_mm3": round(ve, 6), "rel_err": abs(vol - ve) / ve,
                                  "formula": "c3 copper area x t + 4 end-caps + 2 x (coax inner 1.27x9.5 + pin 0.9x4.0 minus 10um trace overlap)"}
    if abs(vol - ve) / ve > 3e-3:
        raise RuntimeError(f"SignalCopper volume mismatch {rec['signal_volume_check']}")
    rec.update({"ports": ports, "launch": launch_rec, "endcaps": cap_rec, "bodies": body_rec, "rlc": rlc_rec, "airbox_mm": AIR})
    return rec


def solve() -> int:
    hf.assert_ascii_short_path(WORK, max_len=120)
    if WORK.exists():
        raise FileExistsError(f"{WORK} exists; refusing to reuse")
    if OUT.exists() and any(OUT.glob("*.aedt")):
        raise FileExistsError(f"{OUT} already has an AEDT")
    lay, nm = rs.layout()
    pre = precheck(lay, nm)
    if not pre["passed"]:
        raise RuntimeError(f"precheck failed: {json.dumps(pre, default=str)[:2000]}")
    WORK.mkdir(parents=True)
    hf.write_json(WORK / "geometry_precheck.json", pre)
    hf.write_json(WORK / "frozen_manifest_pre.json", frozen_manifest())
    t0 = time.time()
    run: dict = {"hfss_start_utc": utc(), "work_dir": str(WORK), "part": PART}
    app = None
    try:
        app = hf.launch_hfss("TBBP_c3_127_smakep08_full")
        time.sleep(1.5)
        app.save_project(str(WORK / AEDT_NAME))
        rec = build(app, lay, pre)
        run["signal_volume_check"] = rec["signal_volume_check"]
        setup = app.create_setup(name=SETUP, Frequency="3.5GHz", MaximumPasses=24, MinimumConvergedPasses=2, MaxDeltaS=0.01)
        setup.props["SaveFields"] = False
        setup.enable_adaptive_setup_multifrequency(frequencies=[f"{f:g}GHz" for f in FREQS], max_delta_s=0.01)
        setup.props["MaximumPasses"] = 24
        setup.props["MinimumPasses"] = 3
        setup.props["MinimumConvergedPasses"] = 2
        setup.update()
        app.create_linear_count_sweep(setup=SETUP, unit="GHz", start_frequency=2.0, stop_frequency=5.0, num_of_freq_points=301, name="Sweep1",
                                      save_fields=False, sweep_type="Interpolating", interpolation_tol=0.5, interpolation_max_solutions=250)
        so = next(s for s in app.setups if s.name == SETUP)
        hf.write_json(WORK / "setupmulti_props.json", {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in dict(so.props).items()})
        run["validate_simple"] = bool(app.validate_simple())
        hf.write_json(WORK / "preflight.json", {"part": PART, "variables_mm": V, "z_coax_mm": ZAX, "spec_notes": SPEC_NOTES, "precheck": pre,
                                                 "board_mm": lay["board_mm"], "params": rs.PARAMS, **rec})
        if not run["validate_simple"]:
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("validate_simple failed")
        app.save_project(str(WORK / AEDT_NAME))
        ta = time.monotonic()
        if not app.analyze_setup(SETUP, blocking=True, use_auto_settings=False, cores=4):
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("SetupMulti failed")
        run["adaptive_s"] = round(time.monotonic() - ta, 1)
        if not app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4):
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("Sweep1 failed")
        for fn, call in (("convergence.prop", lambda p: app.export_convergence(SETUP, output_file=p)),
                         ("mesh_stats.txt", lambda p: app.export_mesh_stats(SETUP, output_file=p)),
                         ("solver_profile.prof", lambda p: app.export_profile(SETUP, output_file=p))):
            try:
                call(str(WORK / fn))
            except Exception as exc:
                run[f"{fn}_error"] = repr(exc)
        hf._write_messages(app, WORK / "solver_log.txt")
        ts = WORK / S2P_NAME
        if not app.export_touchstone(setup=SETUP, sweep="Sweep1", output_file=str(ts), renormalization=True, impedance=50,
                                     gamma_impedance_comments=True) or not ts.is_file():
            raise RuntimeError("touchstone export failed")
        app.save_project(str(WORK / AEDT_NAME))
        run["audit_3d"] = audit_in_session(app, rec, pre)
        app.save_project(str(WORK / AEDT_NAME))
    except Exception:
        run["error"] = traceback.format_exc()
        raise
    finally:
        sm._release(app)
        run["hfss_end_utc"] = utc()
        run["wall_s"] = round(time.time() - t0, 1)
        hf.write_json(WORK / "solve_run.json", run)
    archive()
    return 0

def audit_in_session(app, rec, pre) -> dict:
    m = app.modeler
    solids = sorted(str(n) for n in m.solid_names)
    sheets = sorted(str(n) for n in m.sheet_names)
    mats = {n: str(m[n].material_name) for n in solids}
    cu = {n: bool(m[n].solve_inside) for n in solids if mats[n].lower() == "copper"}
    pec = [n for n in solids if mats[n].lower() == "pec"]
    proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
    des_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
    aedt = WORK / AEDT_NAME
    bnds, rlc, wports, lports, rad = [], [], [], [], []
    for b in app.boundaries:
        r = {"name": str(b.name), "type": str(b.type)}
        t = r["type"].lower()
        if "rlc" in t:
            props = dict(b.props) if b.props else {}
            blk = rs._native_block(aedt, r["name"])
            clp = rs._native_line(blk, "CurrentLine")
            try:
                rnum = float(str(props.get("Resistance")).lower().replace("ohm", ""))
            except Exception:
                rnum = None
            plus_x = len(clp) == 2 and clp[1][0] - clp[0][0] > 0.999 and abs(clp[1][1] - clp[0][1]) < 1e-6 and abs(clp[1][2] - clp[0][2]) < 1e-6
            r.update({"resistance_ohm": rnum, "native_current_line_mm": clp, "current_line_plus_X_1p0mm": bool(plus_x),
                      "native_flags": dict(re.findall(r"(UseResist|UseInduct|UseCap)=(true|false)", blk))})
            rlc.append(r)
        elif "wave" in t:
            r["native_integration_line_mm"] = rs._native_line(rs._native_block(aedt, r["name"]), "IntLine")
            wports.append(r)
        elif "port" in t:
            lports.append(r)
        elif "radiation" in t:
            rad.append(r)
        bnds.append(r)
    gv = lambda q: float(q.value) if hasattr(q, "value") else float(q)
    mat = {n_: {"er": gv(app.materials[n_].permittivity), "tand": gv(app.materials[n_].dielectric_loss_tangent)}
           for n_ in (SUB.name, "Al2O3_0805", PTFE_NAME)}
    q = lambda p: sorted(str(x) for x in (m.get_bodynames_from_position(p, units="mm") or []))
    S, G, B = "SignalCopper", "Ground", "Substrate"
    yl = V["leg_y0"] + V["leg_w"] / 2
    probes, want, absent = {}, {}, {}
    for k, g in SIDES.items():
        X = (lambda gg: (lambda d: gg["x_edge"] + gg["s"] * d))(g)
        P = f"PTFE_{k}"
        pts = {
            "pin_center": ([X(2.0), 0, ZAX], S), "pin_embed_in_trace": ([X(2.0), 0, T - 0.004], S), "trace_below_pin": ([X(2.0), 0, T / 2], S),
            "inner_mid": ([X(-5.0), 0, ZAX], S), "ptfe_annulus_mid": ([X(-5.0), 0, ZAX + (V["in_d"] + V["ptfe_d"]) / 4], P),
            "ptfe_in_flange_bore": ([X(-0.75), 0, ZAX + 1.5], P), "shell_wall": ([X(-5.0), 0, ZAX + (V["ptfe_d"] + V["shell_d"]) / 4], G),
            "flange_corner": ([X(-0.75), 3.0, ZAX + 3.0], G), "leg_top": ([X(2.0), yl, T + V["leg_h"] / 2], G),
            "leg_top_neg": ([X(2.0), -yl, T + V["leg_h"] / 2], G), "pad_below_leg": ([X(2.0), yl, T / 2], G),
            "leg_bot": ([X(2.0), yl, ZG0 - V["leg_h"] / 2], G), "slot_substrate": ([X(2.0), yl, -H / 2], B),
            "via1": ([g["via_x"][0], V["via_y"], -H / 2], G), "via2_neg": ([g["via_x"][1], -V["via_y"], -H / 2], G),
            "port_cap_center": ([X(-V["coax_L"] - CAP_T / 2), 0, ZAX], G), "port_cap_rim": ([X(-V["coax_L"] - CAP_T / 2), 0, ZAX + 2.5], G),
            "trace_at_feed_end": ([X(5.0), 0, T / 2], S),
        }
        for n, (p, w) in pts.items():
            probes[f"{k}_{n}"] = q(p)
            want[f"{k}_{n}"] = w
        for n, p in {"cpw_gap": [X(2.0), 1.6, T / 2], "leg_gap_air": [X(2.0), 1.6, 0.6], "beyond_pin_tip": [X(4.05), 0, ZAX],
                     "behind_cap_air": [X(-V["coax_L"] - CAP_T - 0.2), 0, ZAX]}.items():
            probes[f"{k}_{n}"] = q(p)
            absent[f"{k}_{n}"] = {S} if n == "beyond_pin_tip" else {S, G}
    for side, a in rs.ASSY.items():
        bx0, bx1 = a["body"]
        xc = 0.5 * (bx0 + bx1)
        cA = 0.5 * (a["caps"][0][0] + a["caps"][0][1])
        for n, (p, w) in {"body_centre": ([xc, rs.YC, 0.275], f"Ra{side}_Body_Al2O3"), "capA": ([cA, rs.YC, 0.3], S),
                          "film_edge_x0": ([bx0, rs.YC, rs.Z_FILM], S), "film_edge_x1": ([bx1, rs.YC, rs.Z_FILM], S)}.items():
            probes[f"Ra{side}_{n}"] = q(p)
            want[f"Ra{side}_{n}"] = w
        probes[f"Ra{side}_gap_pad_layer"] = q([xc, rs.YC, T / 2])
        absent[f"Ra{side}_gap_pad_layer"] = {S}
    probe_fail = [k for k, w in want.items() if w not in probes[k]] + [k for k, s_ in absent.items() if s_ & set(probes[k])]
    for k in ("L", "R"):
        if {S, G} & set(probes[f"{k}_ptfe_annulus_mid"]):
            probe_fail.append(f"{k}_ptfe_annulus_mid_conductor")
    names = ["SignalCopper", "Ground", "Substrate", "AirBox", "PTFE_L", "PTFE_R", "RaL_Body_Al2O3", "RaR_Body_Al2O3"]
    bbox = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in names}
    leftovers = [n for n in solids if n.startswith(("SMA_", "CPW_", "Via_", "Leg_", "PortCap", "Bore", "TraceR_")) or "_Cap" in n]
    views = export_views(app)
    checks = {
        "units_mm": str(m.model_units) == "mm",
        "copper_solve_inside_false": bool(cu) and not any(cu.values()),
        "no_pec_solids": not pec,
        "no_dollar_or_project_vars": not proj_vars and not any(v.startswith("$") for v in des_vars),
        "materials_RO4350B_Al2O3_PTFE": abs(mat[SUB.name]["er"] - SUB.er) < 1e-9 and abs(mat[SUB.name]["tand"] - SUB.tand) < 1e-12
            and abs(mat["Al2O3_0805"]["er"] - rs.AL_ER) < 1e-9 and abs(mat["Al2O3_0805"]["tand"] - rs.AL_TAND) < 1e-12
            and abs(mat[PTFE_NAME]["er"] - PTFE_ER) < 1e-9 and abs(mat[PTFE_NAME]["tand"] - PTFE_TAND) < 1e-12,
        "substrate_bodies_ptfe_assigned": material_assignments_match(mats),
        "dielectrics_solve_inside_true": all(bool(m[n].solve_inside) for n in ("PTFE_L", "PTFE_R", "RaL_Body_Al2O3", "RaR_Body_Al2O3")),
        "two_wave_ports_P1_SMA_P2_SMA": sorted(p["name"] for p in wports) == PORT_ORDER,
        "no_lumped_ports": not lports,
        "two_rlc_127ohm_plusX": len(rlc) == 2 and all(r["resistance_ohm"] is not None and abs(r["resistance_ohm"] - rs.R_OHM) < 1e-9
                                                      and r["current_line_plus_X_1p0mm"] and r["native_flags"].get("UseResist") == "true" for r in rlc),
        "radiation_boundary_present": len(rad) >= 1,
        "airbox_bbox": all(abs(a - b) < 1e-4 for a, b in zip(bbox["AirBox"], AIR)),
        "ptfe_x_extents": abs(bbox["PTFE_L"][0] + 9.5) < 1e-4 and abs(bbox["PTFE_L"][3]) < 1e-4 and abs(bbox["PTFE_R"][0] - 78) < 1e-4
            and abs(bbox["PTFE_R"][3] - 87.5) < 1e-4,
        "ground_x_extent_includes_caps": abs(bbox["Ground"][0] + 10.0) < 1e-4 and abs(bbox["Ground"][3] - 88.0) < 1e-4,
        "stackup_z": abs(bbox["Substrate"][2] + H) < 1e-4 and abs(bbox["Substrate"][5]) < 1e-4,
        "signal_volume_union_ok": rec["signal_volume_check"]["rel_err"] < 3e-3,
        "single_body_unions": not leftovers,
        "pin_pad_gap_probes_ok": not probe_fail,
        "geometry_precheck_passed": bool(pre["passed"]),
        "views_ok": all(v.get("ok") for v in views),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(), "part": PART,
            "audit_mode": "in-session (same AEDT session as solve, after save)", "units": str(m.model_units), "spec_notes": SPEC_NOTES,
            "solid_materials": mats, "copper_solve_inside": cu, "pec_solids": pec, "project_vars": proj_vars, "design_vars": des_vars,
            "materials": mat, "boundaries": bnds, "rlc": rlc, "wave_ports": wports, "ports_preflight": rec["ports"], "bounding_boxes_mm": bbox,
            "sheets": sheets, "probes": probes, "probe_failures": probe_fail, "leftover_unmerged_solids": leftovers,
            "signal_volume_check": rec["signal_volume_check"], "views": views}

def export_views(app) -> list:
    m = app.modeler
    tmp = WORK / "_views"
    tmp.mkdir(exist_ok=True)
    for n, col, tr in (("Ground", (190, 120, 60), 0.6), ("SignalCopper", (230, 160, 30), 0.0), ("PTFE_L", (240, 240, 240), 0.7),
                       ("PTFE_R", (240, 240, 240), 0.7), ("Substrate", (120, 190, 120), 0.65), ("RaL_Body_Al2O3", (235, 235, 225), 0.35),
                       ("RaR_Body_Al2O3", (235, 235, 225), 0.35), ("RaL_Film_127", (30, 90, 230), 0.0), ("RaR_Film_127", (30, 90, 230), 0.0)):
        try:
            m[n].color = col
            m[n].transparency = tr
        except Exception:
            pass
    try:
        model = app.post.get_model_plotter_geometries(plot_air_objects=False, generate_mesh=False)
    except Exception as exc:
        return [{"tag": "all", "ok": False, "error": repr(exc)}]
    cxb, cyb = 39.0, -9.0
    specs = [("iso", (cxb + 70, cyb - 90, 70), (cxb, cyb, 0.0), (0, 0, 1), 42.0, "full-board iso: 2x SMAKEP-TB 0.8mm launches, c3 filter, 2x 0805"),
             ("xy_full", (cxb, cyb, 300.0), (cxb, cyb, 0.0), (0, 1, 0), 30.0, "XY top, full board incl. coax x -10..88"),
             ("xz_sma", (-2.5, -60.0, 0.0), (-2.5, 0.0, 0.0), (0, 0, 1), 5.0, "XZ side, left launch: port cap, coax, flange, pin on feed, legs"),
             ("iso_sma_R", (86.0, -12.0, 8.0), (78.0, 0.0, 0.0), (0, 0, 1), 7.0, "iso zoom, right launch (mirrored)"),
             ("xz_0805", (13.0, rs.YC - 30.0, 0.25), (13.0, rs.YC, 0.25), (0, 0, 1), 1.1, "XZ side, left 0805 assembly")]
    views = []
    for tag, pos, foc, up, scale, txt in specs:
        out = tmp / f"view_{tag}.png"
        r = {"tag": tag, "camera_position": pos, "focal_point": foc, "parallel_scale_mm": scale, "caption": txt}
        try:
            model.populate_pyvista_object()
            pl = model.pv
            try:
                pl.enable_parallel_projection()
            except Exception:
                pass
            pl.camera.position, pl.camera.focal_point, pl.camera.up, pl.camera.parallel_scale = pos, foc, up, scale
            pl.add_text(f"{CASE} {tag}: {txt}", font_size=8)
            pl.show(auto_close=True, screenshot=str(out))
            r["ok"] = out.is_file() and out.stat().st_size > 512
            r["path_work"] = str(out)
        except Exception as exc:
            r["ok"], r["error"] = False, repr(exc)
        views.append(r)
    return views


def port_solve_check(path: Path) -> dict:
    gz = sm.parse_gamma_zo(path)
    out = {"source": "HFSS export_touchstone gamma_impedance_comments (Sweep1)", "at_adaptive_freqs": {}}
    ok = bool(gz)
    scale = 1e-9 if gz and max(r["f_raw"] for r in gz) > 1e6 else 1.0
    for f0 in FREQS:
        r = min(gz, key=lambda rr: abs(rr["f_raw"] * scale - f0)) if gz else {}
        ga, zo = r.get("gamma", []), r.get("zo", [])
        d = {"f_ghz": r.get("f_raw", 0) * scale, "gamma_raw": ga, "zo_raw": zo}
        good = len(ga) >= 4 and len(zo) >= 4
        if good:
            k0 = 2 * math.pi * d["f_ghz"] * 1e9 / 299792458.0
            d["eps_eff_P1_SMA"] = round((ga[1] / k0) ** 2, 4)
            d["eps_eff_P2_SMA"] = round((ga[3] / k0) ** 2, 4)
            good = all(abs(d[e] - PTFE_ER) < 0.05 for e in ("eps_eff_P1_SMA", "eps_eff_P2_SMA")) and 20 < zo[0] < 100 and 20 < zo[2] < 100
        d["ok"] = bool(good)
        ok = ok and good
        out["at_adaptive_freqs"][f"{f0:g}"] = d
    out["criterion"] = "eps_eff=(beta/k0)^2 within 2.1 +/- 0.05 at both coax ports (TEM in PTFE), finite Zo"
    out["ok"] = bool(ok)
    return out


def material_assignments_match(materials):
    expected = {"Substrate": SUB.name, "PTFE_L": PTFE_NAME, "PTFE_R": PTFE_NAME,
                "RaL_Body_Al2O3": "Al2O3_0805", "RaR_Body_Al2O3": "Al2O3_0805"}
    return all(str(materials.get(body, "")).casefold() == name.casefold()
               for body, name in expected.items())


def archive() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for n in [AEDT_NAME, S2P_NAME, "convergence.prop", "mesh_stats.txt", "solver_profile.prof", "solver_log.txt", "setupmulti_props.json",
              "preflight.json", "geometry_precheck.json", "solve_run.json", "frozen_manifest_pre.json"]:
        if (WORK / n).is_file():
            shutil.copy2(hf.long_path(WORK / n), hf.long_path(OUT / n))
    run = json.loads((WORK / "solve_run.json").read_text(encoding="utf-8"))
    aud = run.get("audit_3d", {})
    for v in aud.get("views", []):
        if v.get("ok"):
            dst = OUT / f"view_{v['tag']}.png"
            shutil.copy2(v["path_work"], dst)
            v["path"] = str(dst)
    aud["checks"]["substrate_bodies_ptfe_assigned"] = material_assignments_match(aud.get("solid_materials", {}))
    pchk = port_solve_check(OUT / S2P_NAME)
    aud["wave_port_solve_check"] = pchk
    aud.setdefault("checks", {})["both_coax_wave_ports_eps_eff_2p1"] = bool(pchk["ok"])
    aud["status"] = "PASS" if aud["checks"] and all(aud["checks"].values()) else "FAIL"
    aud["aedt_path"], aud["aedt_sha256"] = str(OUT / AEDT_NAME), sha256_file(OUT / AEDT_NAME)
    hf.write_json(OUT / "audit_3d.json", aud)
    write_evidence()


def write_evidence() -> None:
    aedt, s2p = OUT / AEDT_NAME, OUT / S2P_NAME
    conv = _parse_convergence(OUT / "convergence.prop")
    conv["gate_passed"] = bool(conv["converged"] and conv["delta_s"] is not None and conv["delta_s"] <= 0.01 and (conv["consecutive"] or 0) >= 2)
    ts = parse_touchstone(s2p, n_ports=2)
    phys = check_physical_validity(ts, reciprocal=True)
    tot, rows = sm._tets(OUT / "mesh_stats.txt")
    run = json.loads((OUT / "solve_run.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "audit_3d.json").read_text(encoding="utf-8"))
    pre_m = json.loads((OUT / "frozen_manifest_pre.json").read_text(encoding="utf-8"))
    post_m = frozen_manifest()
    names = [str(p).split(":")[0] for p in ts["port_names"]]
    ev = {"status": "SOLVED", "case_id": CASE, "part": PART, "solver": "HFSS 2026.1 DrivenModal",
          "evidence_rule": "Direct 2-port HFSS full-wave solve of the full board: coax wave port P1_SMA -> SMAKEP-TB 0.8 mm launch -> "
                           "c3_v4_dStub2 + 3D 0805 127-ohm -> SMAKEP-TB launch -> coax wave port P2_SMA. No cascade.",
          "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s2p), "touchstone_sha256": sha256_file(s2p),
          "port_order_in_touchstone": ts["port_names"], "port_order_expected": PORT_ORDER, "port_order_ok": names == PORT_ORDER,
          "convergence": {**conv, "history": sm._conv_history(OUT / "convergence.prop"), "max_delta_s_target": 0.01, "max_passes": 24,
                          "min_passes": 3, "min_converged": 2, "adaptive_freqs_ghz": list(FREQS)},
          "mesh": {"total_tets": tot, "per_object": rows}, "physical_validity": phys, "wave_port_solve_check": aud.get("wave_port_solve_check"),
          "setup": {"Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301}},
          "variables_mm": V, "z_coax_mm": ZAX, "feed_mm": cl.FEED_MM, "spec_notes": SPEC_NOTES,
          "audit_3d_status": aud.get("status"), "audit_3d_checks": aud.get("checks"),
          "solve_run": {k: run.get(k) for k in ("hfss_start_utc", "hfss_end_utc", "wall_s", "adaptive_s", "validate_simple", "work_dir", "signal_volume_check")},
          "frozen_archive_verification": {"pre_solve": pre_m, "post_solve": post_m, "unchanged": pre_m == post_m}, "written_utc": utc()}
    ev["gate_passed"] = bool(conv["gate_passed"] and phys["valid"] and ev["port_order_ok"] and aud.get("status") == "PASS")
    hf.write_json(OUT / "evidence.json", ev)
    print(json.dumps({k: ev[k] for k in ("gate_passed", "port_order_in_touchstone", "audit_3d_status")}
                     | {"conv": conv, "tets": tot, "phys": phys, "frozen_unchanged": pre_m == post_m, "checks": aud.get("checks"),
                        "probe_failures": aud.get("probe_failures"), "ports": aud.get("wave_port_solve_check")}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--precheck", action="store_true")
    g.add_argument("--solve", action="store_true")
    g.add_argument("--archive", action="store_true")
    a = ap.parse_args()
    if a.precheck:
        lay, nm = rs.layout()
        p = precheck(lay, nm)
        print(json.dumps({"passed": p["passed"], "feeds_once": p["feed_rects_exactly_two"], "resistor_precheck_passed": p["resistor_precheck"]["passed"],
                          "launch": p["launch"], "expected_signal_volume_mm3": expected_signal_volume(p)}, indent=1, default=str))
    elif a.solve:
        raise SystemExit(solve())
    else:
        archive()
