"""Pre-tape-out Turn 2: direct 2-port HFSS verification of a physical 3D face-up 0805 127-ohm resistor on c3_v4_dStub2.

Geometry = c3_v4_dStub2 copper/vias/substrate/ports P1,P2 (same builder as hfss_tapeout_resistor.py), with no P3/P4 and
no old overlapped RLC sheets. Each resistor gap gets: 2 copper end-caps (z 0.035-0.535, united into SignalCopper), an Al2O3_0805
body strictly between the caps (z 0.035-0.515), and a 1.0 x 1.25 mm Lumped RLC film sheet (R=127, L=C=0) at z=0.515 whose two
X-edges lie on the inner vertical faces of the caps. Current line +X across the 1.0 mm span.

Frozen archives are only read.  Run ONLY with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe
  --precheck  geometry precheck only
  --solve     one HFSS 2026.1 solve + in-session audit + views + archive + evidence
  --post      comparison_3d_vs_s4p.json/png + audit_report_t2.md
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hfss_core3 as hc  # noqa: E402
import core3_layout as cl  # noqa: E402
from rf_agent.evidence_reliability import _parse_convergence, check_physical_validity, parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE_SRC = "c3_v4_dStub2"
CASE = "c3_v4_dStub2_127ohm_0805"
hc.set_case(CASE_SRC)
PARAMS = dict(hc.PARAMS)
SUB = hc.SUB
H, T = SUB.height_mm, SUB.copper_thickness_mm
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\c3_r127_3d")
OUT = hc.OUT_BASE / "tapeout_resistor_3d_127ohm"
SRC = hc.OUT_BASE / "hfss_c3_v4_dStub2"            # READ-ONLY
T1 = hc.OUT_BASE / "tapeout_resistor_audit"        # READ-ONLY
AEDT_NAME = f"{CASE}.aedt"
S2P_NAME = "native.s2p"
SETUP = "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
PORT_ORDER = ["P1", "P2"]
R_OHM = 127.0
AL_ER, AL_TAND = 9.8, 0.0005
YC, YSPAN = -29.8, 1.25
Y0, Y1 = round(YC - YSPAN / 2, 6), round(YC + YSPAN / 2, 6)
Z_CAP0, Z_CAP1, Z_BODY1 = T, 0.535, 0.515
Z_FILM = Z_BODY1
ASSY = {"L": {"xc": 13.0, "caps": [(12.0, 12.5, "padG_L"), (13.5, 14.0, "padS_L")], "body": (12.5, 13.5)},
        "R": {"xc": 65.0, "caps": [(64.0, 64.5, "padS_R"), (65.5, 66.0, "padG_R")], "body": (64.5, 65.5)}}
FROZEN_DIRS = [hc.OUT_BASE.parent / "task_b_r3" / n for n in ("b9_r3_sv_wa1", "b9_r3_inner_fields")] + \
              sorted(p for p in hc.OUT_BASE.glob("hfss_c3_v4*") if p.is_dir()) + [T1]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def frozen_manifest() -> dict:
    """SHA-256 tree hash of every file in the frozen archives (read-only verification)."""
    out = {}
    for d in FROZEN_DIRS:
        if not d.is_dir():
            out[str(d)] = "MISSING"
            continue
        h = hashlib.sha256()
        n = 0
        for p in sorted(q for q in d.rglob("*") if q.is_file()):
            h.update(str(p.relative_to(d)).encode())
            h.update(hashlib.sha256(Path(hf.long_path(p)).read_bytes()).digest())
            n += 1
        out[str(d)] = {"n_files": n, "tree_sha256": h.hexdigest()}
    return out


def layout():
    lay = cl.build_layout(PARAMS, hc.ORIENT)
    nm = {r["name"]: r["bbox"] for r in lay["named_rects"]}
    return lay, nm


def geometry_prechecks(lay, nm) -> dict:
    from shapely.geometry import box
    from shapely.ops import unary_union
    cu = unary_union([box(x, y, x + dx, y + dy) for x, y, dx, dy in lay["rects"]])
    rows = []
    for side, a in ASSY.items():
        bx0, bx1 = a["body"]
        body = box(bx0, Y0, bx1, Y1)
        caps = []
        for cx0, cx1, pad in a["caps"]:
            cap = box(cx0, Y0, cx1, Y1)
            pb = box(*nm[pad])
            caps.append({"cap_x": [cx0, cx1], "pad": pad, "pad_bbox": nm[pad], "cap_inside_pad_xy": bool(pb.buffer(1e-9).contains(cap)),
                         "cap_body_shared_edge_len_mm": round(cap.intersection(body).length, 6), "cap_body_overlap_area": round(cap.intersection(body).area, 9)})
        rows.append({"side": side, "body_x": [bx0, bx1], "y": [Y0, Y1], "body_len_x_mm": round(bx1 - bx0, 6), "caps": caps,
                     "copper_area_under_body_mm2": round(body.intersection(cu).area, 9),
                     "pads_disjoint_through_gap": bool(not body.buffer(-1e-6).intersects(cu))})
    ok = all(abs(r["body_len_x_mm"] - 1.0) < 1e-9 and r["copper_area_under_body_mm2"] == 0.0 and r["pads_disjoint_through_gap"]
             and all(c["cap_inside_pad_xy"] and abs(c["cap_body_shared_edge_len_mm"] - YSPAN) < 1e-6 and c["cap_body_overlap_area"] == 0.0 for c in r["caps"])
             for r in rows)
    return {"assemblies": rows, "passed": bool(ok), "copper_area_mm2": round(cu.area, 6),
            "endcap_volume_total_mm3": round(4 * 0.5 * YSPAN * (Z_CAP1 - Z_CAP0), 6),
            "z_mm": {"pad_top": T, "cap": [Z_CAP0, Z_CAP1], "body": [Z_CAP0, Z_BODY1], "film": Z_FILM}}


def _release(app):
    if app is None:
        return
    try:
        app.desktop_class.release_desktop(close_projects=True, close_on_exit=True)
    except Exception:
        try:
            app.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass


# ------------------------------------------------------------------------------------------------ solve
def solve() -> int:
    hf.assert_ascii_short_path(WORK, max_len=120)
    if WORK.exists():
        raise FileExistsError(f"{WORK} exists; refusing to reuse/delete it")
    if OUT.exists() and any(OUT.glob("*.aedt")):
        raise FileExistsError(f"{OUT} already contains an AEDT archive; refusing to overwrite")
    WORK.mkdir(parents=True)
    lay, nm = layout()
    pre = geometry_prechecks(lay, nm)
    hf.write_json(WORK / "geometry_precheck.json", pre)
    if not pre["passed"]:
        raise RuntimeError(f"geometry precheck failed: {pre}")
    hf.write_json(WORK / "frozen_manifest_pre.json", frozen_manifest())
    t0, t0u = time.time(), utc()
    app = None
    run: dict = {"hfss_start_utc": t0u, "work_dir": str(WORK)}
    try:
        app = hf.launch_hfss("TBBP_c3_v4_dStub2_127ohm_0805")
        time.sleep(1.5)
        app.save_project(str(WORK / AEDT_NAME))
        app["z_SUB_h_Dielectric"] = f"{H:g}mm"
        app["z_CU_h_Copper"] = f"{T:g}mm"
        app["g_PORT_Z_Reference"] = "50ohm"
        for k, meta in hc.VAR_META.items():
            if meta["unit"] == "mm":
                app[meta["var"]] = f"{PARAMS[k]:g}mm"
        from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4
        ensure_material_v4(app, SUB.name, SUB.er, SUB.tand)
        ensure_material_v4(app, "Al2O3_0805", AL_ER, AL_TAND)
        m = app.modeler
        bx0, by0, bx1, by1 = lay["board_mm"]
        m.create_box([bx0, by0, "-z_SUB_h_Dielectric"], [bx1 - bx0, by1 - by0, "z_SUB_h_Dielectric"], name="Substrate", material=SUB.name)
        m.create_box([bx0, by0, "-z_SUB_h_Dielectric-z_CU_h_Copper"], [bx1 - bx0, by1 - by0, "z_CU_h_Copper"], name="Ground", material="copper")
        m["Ground"].solve_inside = False
        parts = []
        for i, (x, y, dx, dy) in enumerate(lay["rects"]):
            b = m.create_box([x, y, 0.0], [dx, dy, "z_CU_h_Copper"], name="SignalCopper" if not parts else f"TraceR_{i:03d}", material="copper")
            m[b.name].solve_inside = False
            parts.append(b.name)
        cap_rec = []
        for side, a in ASSY.items():
            for j, (cx0, cx1, pad) in enumerate(a["caps"]):
                nmc = f"Ra{side}_Cap{j}"
                b = m.create_box([cx0, Y0, Z_CAP0], [cx1 - cx0, Y1 - Y0, Z_CAP1 - Z_CAP0], name=nmc, material="copper")
                m[b.name].solve_inside = False
                parts.append(b.name)
                cap_rec.append({"name": nmc, "side": side, "pad": pad, "bbox_mm": [cx0, Y0, Z_CAP0, cx1, Y1, Z_CAP1]})
        if not m.unite(parts):
            raise RuntimeError("unite SignalCopper (traces + end-caps) failed")
        m["SignalCopper"].solve_inside = False
        vnames = []
        for v in lay["vias"]:
            c = m.create_cylinder("Z", [v["x"], v["y"], "-z_SUB_h_Dielectric"], f"{v['radius']:g}mm", "z_SUB_h_Dielectric", name=v["name"], material="copper")
            m[c.name].solve_inside = False
            vnames.append(c.name)
        if not m.subtract("Substrate", vnames, keep_originals=True):
            raise RuntimeError("subtract vias failed")
        if not m.unite(["Ground", *vnames]):
            raise RuntimeError("unite vias failed")
        m["Ground"].solve_inside = False
        body_rec, rlc_rec = [], []
        for side, a in ASSY.items():
            x0, x1 = a["body"]
            bn = f"Ra{side}_Body_Al2O3"
            m.create_box([x0, Y0, Z_CAP0], [x1 - x0, Y1 - Y0, Z_BODY1 - Z_CAP0], name=bn, material="Al2O3_0805")
            m[bn].solve_inside = True
            body_rec.append({"name": bn, "bbox_mm": [x0, Y0, Z_CAP0, x1, Y1, Z_BODY1]})
            fn = f"Ra{side}_Film_127"
            m.create_rectangle("XY", [x0, Y0, Z_FILM], [x1 - x0, Y1 - Y0], name=fn)
            sd = [[x0, YC, Z_FILM], [x1, YC, Z_FILM]]
            bnd = app.assign_lumped_rlc_to_sheet(fn, start_direction=sd, rlc_type="Serial", resistance=R_OHM, name=f"RLC_Ra{side}")
            if not bnd:
                raise RuntimeError(f"Lumped RLC on {fn} failed")
            rlc_rec.append({"name": f"RLC_Ra{side}", "sheet": fn, "resistance_ohm": R_OHM, "inductance_nH": 0.0, "capacitance_pF": 0.0,
                            "rlc_type": "Serial", "start_direction_mm": sd, "direction": "+X", "span_mm": round(x1 - x0, 6),
                            "api": "Hfss.assign_lumped_rlc_to_sheet(sheet, start_direction=[[x0,yc,z],[x1,yc,z]], rlc_type='Serial', resistance=127.0); "
                                   "only resistance given -> UseResist true, UseInduct/UseCap false",
                            "props": {k: str(v) for k, v in dict(bnd.props).items() if k in ("Resistance", "Inductance", "Capacitance", "UseResist", "UseInduct", "UseCap", "RLC Type")}})
        port_rec = {}
        for p in lay["ports"]:
            px, py, pw = float(p["x"]), float(p["y"]), float(p["width"])
            sh = m.create_rectangle("YZ", [px, py - pw / 2, "-z_SUB_h_Dielectric-z_CU_h_Copper"], [pw, "z_SUB_h_Dielectric+2*z_CU_h_Copper"], name=f"{p['name']}_sheet")
            il = [[px, py, -H], [px, py, 0.0]]
            if not app.lumped_port(sh.name, integration_line=il, impedance=50, name=p["name"], renormalize=True):
                raise RuntimeError(f"lumped port {p['name']} failed")
            port_rec[p["name"]] = {"sheet_bounds_mm": [round(float(q), 6) for q in m[sh.name].bounding_box], "integration_line_mm": il, "impedance_ohm": 50.0}
        outer = (bx0 - 35.0, by0 - 35.0, -35.0, bx1 + 35.0, by1 + 35.0, 35.0)
        hf.create_airbox(app, outer, None)
        for n in m.object_names:
            o = m[n]
            if str(o.object_type).lower() == "solid" and str(o.material_name).lower() == "copper" and o.solve_inside:
                o.solve_inside = False
        vol = float(m["SignalCopper"].volume)
        vol_exp = pre["copper_area_mm2"] * T + pre["endcap_volume_total_mm3"]
        run["copper_volume_check"] = {"aedt_mm3": round(vol, 6), "expected_mm3": round(vol_exp, 6), "rel_err": round(abs(vol - vol_exp) / vol_exp, 8),
                                      "expected_formula": "trace area x t + 4 x (0.5 x 1.25 x 0.5) mm3 end-caps"}
        if abs(vol - vol_exp) / vol_exp > 0.001:
            raise RuntimeError(f"copper volume mismatch {run['copper_volume_check']}")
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
        if not run["validate_simple"]:
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("validate_simple failed")
        hf.write_json(WORK / "preflight.json", {"ports": port_rec, "endcaps": cap_rec, "bodies": body_rec, "rlc": rlc_rec, "precheck": pre,
                                                 "airbox_mm": outer, "board_mm": lay["board_mm"], "copper_volume_check": run["copper_volume_check"], "params": PARAMS})
        app.save_project(str(WORK / AEDT_NAME))
        ta = time.monotonic()
        ok = app.analyze_setup(SETUP, blocking=True, use_auto_settings=False, cores=4)
        run["adaptive_s"] = round(time.monotonic() - ta, 1)
        if not ok:
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("SetupMulti analyze failed")
        if not app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4):
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("Sweep1 failed")
        for fn, call in (("solver_profile.prof", lambda p: app.export_profile(SETUP, output_file=p)),
                         ("convergence.prop", lambda p: app.export_convergence(SETUP, output_file=p)),
                         ("mesh_stats.txt", lambda p: app.export_mesh_stats(SETUP, output_file=p))):
            try:
                call(str(WORK / fn))
            except Exception as exc:
                run[f"{fn}_error"] = repr(exc)
        hf._write_messages(app, WORK / "solver_log.txt")
        ts_path = WORK / S2P_NAME
        if not app.export_touchstone(setup=SETUP, sweep="Sweep1", output_file=str(ts_path), renormalization=True, impedance=50) or not ts_path.is_file():
            raise RuntimeError("touchstone export failed")
        app.save_project(str(WORK / AEDT_NAME))
        run["audit_3d"] = audit_in_session(app, rlc_rec, port_rec, pre)
        app.save_project(str(WORK / AEDT_NAME))
    except Exception:
        run["error"] = traceback.format_exc()
        raise
    finally:
        _release(app)
        run["hfss_end_utc"] = utc()
        run["wall_s"] = round(time.time() - t0, 1)
        hf.write_json(WORK / "solve_run.json", run)
    archive()
    return 0


def _native_block(aedt: Path, bname: str) -> str:
    txt = aedt.read_text(encoding="utf-8", errors="replace")
    i = txt.find(f"$begin '{bname}'")
    return txt[i:txt.find(f"$end '{bname}'", i)] if i >= 0 else ""


def _native_line(blk: str, tag: str):
    k = blk.find(f"$begin '{tag}'")
    if k < 0:
        return []
    sub = blk[k:blk.find(f"$end '{tag}'", k)]
    pts = re.findall(r"XPosition='([^']+)'\s+YPosition='([^']+)'\s+ZPosition='([^']+)'", sub)
    return [[float(str(v).lower().replace("mm", "")) for v in p] for p in pts]


def audit_in_session(app, rlc_rec, port_rec, pre) -> dict:
    m = app.modeler
    solids = sorted(str(n) for n in m.solid_names)
    sheets = sorted(str(n) for n in m.sheet_names)
    mats = {n: str(m[n].material_name) for n in solids}
    cu = {n: bool(m[n].solve_inside) for n in solids if mats[n].lower() == "copper"}
    pec = [n for n in solids if mats[n].lower() == "pec"]
    proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
    des_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
    aedt = WORK / AEDT_NAME
    bnds, rlc, ports, rad = [], [], [], []
    for b in app.boundaries:
        rec = {"name": str(b.name), "type": str(b.type)}
        t = rec["type"].lower()
        if "rlc" in t:
            props = dict(b.props) if b.props else {}
            blk = _native_block(aedt, rec["name"])
            cl_pts = _native_line(blk, "CurrentLine")
            rv = props.get("Resistance")
            try:
                rnum = float(str(rv).lower().replace("ohm", ""))
            except Exception:
                rnum = None
            plus_x = (len(cl_pts) == 2 and cl_pts[1][0] - cl_pts[0][0] > 0.999 and abs(cl_pts[1][1] - cl_pts[0][1]) < 1e-6
                      and abs(cl_pts[1][2] - cl_pts[0][2]) < 1e-6)
            rec.update({"objects": [str(o) for o in (props.get("Objects") or [])], "resistance": str(rv), "resistance_ohm": rnum,
                        "native_current_line_mm": cl_pts, "current_line_plus_X_1p0mm": bool(plus_x),
                        "native_flags": dict(re.findall(r"(UseResist|UseInduct|UseCap)=(true|false)", blk)),
                        "native_rlc_type": (re.findall(r"'RLC Type'='([^']+)'", blk) or [None])[0], "native_block": blk[:1500]})
            rlc.append(rec)
        elif "port" in t:
            rec["native_integration_line_mm"] = _native_line(_native_block(aedt, rec["name"]), "IntLine")
            ports.append(rec)
        elif "radiation" in t:
            rad.append(rec)
        bnds.append(rec)
    names = ["SignalCopper", "Ground", "Substrate", "AirBox", "RaL_Body_Al2O3", "RaR_Body_Al2O3"]
    bb = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in names}
    sbb = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in sheets}
    gv = lambda q: float(q.value) if hasattr(q, "value") else float(q)
    al = app.materials["Al2O3_0805"]
    al_er, al_td = gv(al.permittivity), gv(al.dielectric_loss_tangent)
    sm = app.materials[str(m["Substrate"].material_name)]
    s_er, s_td = gv(sm.permittivity), gv(sm.dielectric_loss_tangent)
    body_si = {n: bool(m[n].solve_inside) for n in ("RaL_Body_Al2O3", "RaR_Body_Al2O3")}
    q = lambda p: sorted(str(x) for x in (m.get_bodynames_from_position(p, units="mm") or []))
    probes = {}
    for side, a in ASSY.items():
        bx0, bx1 = a["body"]
        xc = 0.5 * (bx0 + bx1)
        (ax0, ax1, _), (bx0c, bx1c, _) = a["caps"]
        cA, cB = 0.5 * (ax0 + ax1), 0.5 * (bx0c + bx1c)
        probes[side] = {
            "gap_centre_pad_layer_z_t_half": q([xc, YC, T / 2]),
            "gap_near_capA_pad_layer": q([bx0 + 0.02, YC, T / 2]), "gap_near_capB_pad_layer": q([bx1 - 0.02, YC, T / 2]),
            "body_centre_z0p275": q([xc, YC, 0.275]), "body_near_bottom_z0p04": q([xc, YC, 0.04]),
            "capA_centre_z0p3": q([cA, YC, 0.3]), "capB_centre_z0p3": q([cB, YC, 0.3]),
            "capA_step_z0p525": q([cA, YC, 0.525]), "above_body_step_z0p525": q([xc, YC, 0.525]),
            "padA_under_cap_z_t_half": q([cA, YC, T / 2]), "padB_under_cap_z_t_half": q([cB, YC, T / 2]),
            "film_edge_x0_z0p515": q([bx0, YC, Z_FILM]), "film_edge_x1_z0p515": q([bx1, YC, Z_FILM]),
        }
    sc = "SignalCopper"
    probe_ok = all(
        sc not in p["gap_centre_pad_layer_z_t_half"] and sc not in p["gap_near_capA_pad_layer"] and sc not in p["gap_near_capB_pad_layer"]
        and f"Ra{s}_Body_Al2O3" in p["body_centre_z0p275"] and sc not in p["body_centre_z0p275"]
        and f"Ra{s}_Body_Al2O3" in p["body_near_bottom_z0p04"] and sc not in p["body_near_bottom_z0p04"]
        and sc in p["capA_centre_z0p3"] and sc in p["capB_centre_z0p3"] and sc in p["capA_step_z0p525"]
        and sc not in p["above_body_step_z0p525"] and f"Ra{s}_Body_Al2O3" not in p["above_body_step_z0p525"]
        and sc in p["padA_under_cap_z_t_half"] and sc in p["padB_under_cap_z_t_half"]
        and sc in p["film_edge_x0_z0p515"] and sc in p["film_edge_x1_z0p515"]
        for s, p in probes.items())
    def bb_ok(b, x0, x1, z0, z1):
        return abs(b[0] - x0) < 1e-4 and abs(b[3] - x1) < 1e-4 and abs(b[1] - Y0) < 1e-4 and abs(b[4] - Y1) < 1e-4 and abs(b[2] - z0) < 1e-5 and abs(b[5] - z1) < 1e-5
    film_ok = all(bb_ok(sbb[f"Ra{s}_Film_127"], *a["body"], Z_FILM, Z_FILM) for s, a in ASSY.items())
    body_ok = all(bb_ok(bb[f"Ra{s}_Body_Al2O3"], *a["body"], Z_CAP0, Z_BODY1) for s, a in ASSY.items())
    stack_ok = (abs(bb["SignalCopper"][2]) < 1e-4 and abs(bb["SignalCopper"][5] - Z_CAP1) < 1e-4 and abs(bb["Ground"][2] + H + T) < 1e-4
                and abs(bb["Substrate"][2] + H) < 1e-4 and abs(bb["Substrate"][5]) < 1e-4)
    caps_left = [n for n in solids if n.startswith("RaL_Cap") or n.startswith("RaR_Cap")]
    views = export_views(app)
    checks = {
        "units_mm": str(m.model_units) == "mm",
        "copper_solve_inside_false": bool(cu) and not any(cu.values()),
        "SignalCopper_and_Ground_solve_inside_false": cu.get("SignalCopper") is False and cu.get("Ground") is False,
        "endcaps_united_into_SignalCopper": not caps_left,
        "no_pec_solids": not pec,
        "no_dollar_or_project_vars": not proj_vars and not any(v.startswith("$") for v in des_vars),
        "Al2O3_0805_er9p8_tand0p0005": abs(al_er - AL_ER) < 1e-9 and abs(al_td - AL_TAND) < 1e-12,
        "bodies_material_Al2O3_solve_inside_true": all(mats[n].lower() == "al2o3_0805" for n in body_si) and all(body_si.values()),
        "substrate_er_tand": abs(s_er - SUB.er) < 1e-6 and abs(s_td - SUB.tand) < 1e-9,
        "two_lumped_ports_P1_P2": sorted(p["name"] for p in ports) == PORT_ORDER,
        "two_rlc_127ohm_plusX": len(rlc) == 2 and all(r["resistance_ohm"] is not None and abs(r["resistance_ohm"] - R_OHM) < 1e-9 and r["current_line_plus_X_1p0mm"] for r in rlc),
        "rlc_only_R_flag": all(r["native_flags"].get("UseResist") == "true" and r["native_flags"].get("UseInduct", "false") == "false"
                               and r["native_flags"].get("UseCap", "false") == "false" for r in rlc),
        "no_old_Ra_sheets_or_internal_ports": not any(s.startswith("Ra_") or s.startswith("P3") or s.startswith("P4") for s in sheets),
        "radiation_boundary_present": len(rad) >= 1,
        "stackup_z_ok_SignalCopper_top_0p535": bool(stack_ok),
        "body_bboxes_exact": bool(body_ok),
        "film_bboxes_exact_z0p515": bool(film_ok),
        "body_probes_gap_copper_free_caps_united_film_edges_on_copper": bool(probe_ok),
        "views_iso_xy_xz": all(v in [r["tag"] for r in views if r.get("ok")] for v in ("iso", "xy", "xz_resistor")),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(),
            "audit_mode": "in-session (same AEDT session as solve, after save)", "units": str(m.model_units),
            "solid_materials": mats, "copper_solids_solve_inside": cu, "body_solve_inside": body_si, "pec_solids": pec,
            "project_vars": proj_vars, "design_vars": des_vars,
            "materials": {"Al2O3_0805": {"er": al_er, "tand": al_td}, "substrate": {"name": str(m["Substrate"].material_name), "er": s_er, "tand": s_td}},
            "bounding_boxes_mm": bb, "sheet_bounding_boxes_mm": sbb, "boundaries": bnds, "rlc": rlc, "rlc_preflight": rlc_rec,
            "ports": ports, "ports_preflight": port_rec, "body_probes": probes, "geometry_precheck": pre, "views": views}


def export_views(app) -> list:
    views = []
    tmp = WORK / "_views"
    tmp.mkdir(exist_ok=True)
    m = app.modeler
    for n, col in (("RaL_Film_127", (30, 90, 230)), ("RaR_Film_127", (30, 90, 230)), ("RaL_Body_Al2O3", (235, 235, 225)), ("RaR_Body_Al2O3", (235, 235, 225))):
        try:
            m[n].color = col
            m[n].transparency = 0.0 if "Film" in n else 0.35
        except Exception:
            pass
    m["SignalCopper"].transparency = 0.2
    m["Ground"].transparency = 0.85
    try:
        m["Substrate"].transparency = 0.6
    except Exception:
        pass
    try:
        model = app.post.get_model_plotter_geometries(plot_air_objects=False, generate_mesh=False)
    except Exception as exc:
        return [{"tag": "all", "ok": False, "error": repr(exc)}]
    cx = ASSY["L"]["xc"]
    specs = [("iso", (cx + 4.0, YC - 4.0, 3.5), (cx, YC, 0.25), (0, 0, 1), 1.8, "iso zoom, left 0805 assembly"),
             ("xy", (cx, YC, 30.0), (cx, YC, 0.0), (0, 1, 0), 2.2, "XY top, left 0805 (blue film, white Al2O3, copper caps)"),
             ("xz_resistor", (cx, YC - 30.0, 0.25), (cx, YC, 0.25), (0, 0, 1), 1.1,
              "XZ side: padG_L | cap | Al2O3 z0.035-0.515 + film z0.515 | cap | padS_L")]
    for tag, pos, foc, up, scale, txt in specs:
        out = tmp / f"view_{tag}.png"
        rec = {"tag": tag, "camera_position": pos, "focal_point": foc, "parallel_scale_mm": scale}
        try:
            model.populate_pyvista_object()
            pl = model.pv
            try:
                pl.enable_parallel_projection()
            except Exception:
                pass
            pl.camera.position = pos
            pl.camera.focal_point = foc
            pl.camera.up = up
            pl.camera.parallel_scale = scale
            pl.add_text(f"{CASE} {tag}: {txt}", font_size=9)
            pl.show(auto_close=True, screenshot=str(out))
            rec["ok"] = out.is_file() and out.stat().st_size > 512
            rec["path_work"] = str(out)
        except Exception as exc:
            rec["ok"] = False
            rec["error"] = repr(exc)
        views.append(rec)
    return views


def xz_section_png(aud: dict, path: Path) -> None:
    """Supplementary XZ section at y=yc drawn from AEDT-audited bounding boxes (diagram, not an AEDT render)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
    lay, nm = layout()
    for ax, (side, a) in zip(axs, ASSY.items()):
        xl, xr = a["xc"] - 3, a["xc"] + 3
        ax.add_patch(Rectangle((xl, -0.2), 6, 0.2, color="#c9e3c0", label="RO4350B (z<0)"))
        for (cx0, cx1, pad) in a["caps"]:
            p = nm[pad]
            px0, px1 = max(p[0], xl), min(p[2], xr)
            ax.add_patch(Rectangle((px0, 0), px1 - px0, T, color="#b87333"))
            ax.text(0.5 * (px0 + px1), -0.12, pad, ha="center", fontsize=8)
            ax.add_patch(Rectangle((cx0, Z_CAP0), cx1 - cx0, Z_CAP1 - Z_CAP0, color="#d08a40"))
        bb = aud["bounding_boxes_mm"][f"Ra{side}_Body_Al2O3"]
        ax.add_patch(Rectangle((bb[0], bb[2]), bb[3] - bb[0], bb[5] - bb[2], fc="#eeeeea", ec="k", lw=0.6, label="Al2O3_0805 body"))
        fb = aud["sheet_bounding_boxes_mm"][f"Ra{side}_Film_127"]
        ax.plot([fb[0], fb[3]], [fb[2], fb[2]], color="blue", lw=3, label=f"RLC film 127 ohm z={fb[2]}")
        ax.annotate("", xy=(fb[3] - 0.05, fb[2] + 0.06), xytext=(fb[0] + 0.05, fb[2] + 0.06), arrowprops=dict(arrowstyle="->", color="blue"))
        ax.text(a["xc"], fb[2] + 0.08, "+X current line", color="blue", ha="center", fontsize=8)
        ax.set_xlim(a["xc"] - 2.2, a["xc"] + 2.2); ax.set_ylim(-0.2, 0.7); ax.set_aspect("equal")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)"); ax.set_title(f"{side} assembly, XZ section at y={YC}")
        ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{CASE}: supplementary XZ section from AEDT-audited bounding boxes (copper = pads + united end-caps)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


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
    try:
        xz_section_png(aud, OUT / "view_xz_resistor_section.png")
        aud["supplementary_xz_section"] = str(OUT / "view_xz_resistor_section.png")
    except Exception as exc:
        aud["supplementary_xz_section_error"] = repr(exc)
    aud["aedt_path"] = str(OUT / AEDT_NAME)
    aud["aedt_sha256"] = sha256_file(OUT / AEDT_NAME)
    hf.write_json(OUT / "audit_3d.json", aud)
    write_evidence()


def _tets(path: Path):
    txt = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    mm = re.search(r"Total number of mesh elements:\s*(\d+)", txt)
    rows = {r[0]: int(r[1]) for r in re.findall(r"^\s*(\w+)\s*\|\s*(\d+)\s*\|", txt, re.M)}
    return (int(mm.group(1)) if mm else None), rows


def write_evidence() -> None:
    aedt, s2p = OUT / AEDT_NAME, OUT / S2P_NAME
    conv = _parse_convergence(OUT / "convergence.prop")
    conv["gate_passed"] = bool(conv["converged"] and conv["delta_s"] is not None and conv["delta_s"] <= 0.01 and (conv["consecutive"] or 0) >= 2)
    ts = parse_touchstone(s2p, n_ports=2)
    phys = check_physical_validity(ts, reciprocal=True)
    tot, rows = _tets(OUT / "mesh_stats.txt")
    run = json.loads((OUT / "solve_run.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "audit_3d.json").read_text(encoding="utf-8"))
    pf = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))
    pre_m = json.loads((OUT / "frozen_manifest_pre.json").read_text(encoding="utf-8"))
    post_m = frozen_manifest()
    ev = {"status": "SOLVED", "case_id": CASE, "derived_from": CASE_SRC, "solver": "HFSS 2026.1 DrivenModal",
          "evidence_rule": "Direct 2-port HFSS full-wave solve of the physical 3D 0805 assembly (copper end-caps + Al2O3 body + 127-ohm RLC film).",
          "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s2p), "touchstone_sha256": sha256_file(s2p),
          "port_order_in_touchstone": ts["port_names"], "port_order_expected": PORT_ORDER, "port_order_ok": ts["port_names"] == PORT_ORDER,
          "convergence": {**conv, "history": hc._conv_history(OUT / "convergence.prop"), "max_delta_s_target": 0.01, "max_passes": 24,
                          "min_passes": 3, "min_converged": 2, "adaptive_freqs_ghz": list(FREQS)},
          "mesh": {"total_tets": tot, "per_object": rows}, "physical_validity": phys,
          "setup": {"SetupMulti": json.loads((OUT / "setupmulti_props.json").read_text(encoding="utf-8")),
                    "Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301}},
          "geometry": {"copper_identical_to": str(SRC / "c3_v4_dStub2.aedt"), "params": PARAMS, "board_mm": pf["board_mm"],
                       "rlc": pf["rlc"], "endcaps": pf["endcaps"], "bodies": pf["bodies"], "Al2O3_0805": {"er": AL_ER, "tand": AL_TAND},
                       "copper_volume_check": run.get("copper_volume_check")},
          "audit_3d_status": aud.get("status"), "audit_3d_checks": aud.get("checks"),
          "solve_run": {k: run.get(k) for k in ("hfss_start_utc", "hfss_end_utc", "wall_s", "adaptive_s", "validate_simple", "work_dir")},
          "frozen_reference": {"aedt": str(SRC / "c3_v4_dStub2.aedt"), "aedt_sha256": sha256_file(SRC / "c3_v4_dStub2.aedt"),
                               "s2p": str(SRC / "native.s2p"), "s2p_sha256": sha256_file(SRC / "native.s2p"),
                               "t1_s4p": str(T1 / "c3_v4_dStub2_4p.s4p"), "t1_s4p_sha256": sha256_file(T1 / "c3_v4_dStub2_4p.s4p")},
          "frozen_archive_verification": {"pre_solve": pre_m, "post_solve": post_m, "unchanged": pre_m == post_m},
          "written_utc": utc()}
    ev["gate_passed"] = bool(conv["gate_passed"] and phys["valid"] and ev["port_order_ok"] and aud.get("status") == "PASS")
    hf.write_json(OUT / "evidence.json", ev)
    print(json.dumps({k: ev[k] for k in ("gate_passed", "port_order_in_touchstone", "audit_3d_status")}
                     | {"conv": conv, "tets": tot, "frozen_unchanged": pre_m == post_m, "checks": aud.get("checks")}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solve", action="store_true")
    g.add_argument("--archive", action="store_true")
    g.add_argument("--post", action="store_true")
    g.add_argument("--precheck", action="store_true")
    a = ap.parse_args()
    if a.precheck:
        lay, nm = layout()
        print(json.dumps(geometry_prechecks(lay, nm), indent=1))
    elif a.solve:
        raise SystemExit(solve())
    elif a.archive:
        archive()
    else:
        import tapeout_resistor_3d_post as tp
        raise SystemExit(tp.main())
