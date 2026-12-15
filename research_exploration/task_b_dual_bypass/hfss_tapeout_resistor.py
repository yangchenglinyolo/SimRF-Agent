"""Pre-tape-out Turn 1: c3_v4_dStub2_res4p 4-port HFSS extraction (resistor gaps opened as internal 50-ohm lumped ports).

Geometry = c3_v4_dStub2 (core3_layout.build_layout(CASES['c3_v4_dStub2'], inward/inward)) with the two Lumped RLC sheets
Ra_L_0805 / Ra_R_0805 removed and replaced by internal lumped ports P3_RaL / P4_RaR spanning exactly the 1.0 mm (X) x 1.2 mm (Y)
exposed pad gap (no pad overlap). Port sheets lie in the XY plane at z = t/2 so their two X-edges lie inside the padG / padS
X-faces (z in [0, t]). Integration lines run along +X for both ports (left: padG -> padS, right: padS -> padG); the sign of an
internal port's wave normalisation does not change any Schur-complement terminated 2-port result (diagonal loads).

Frozen archives (task_b_r3/*, task_b_dual_bypass/hfss_c3_v4*) are only read.
Run ONLY with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe
  --solve   one HFSS 2026.1 solve + in-session 3D audit + views + archive
  --post    Schur-complement termination screening (resistor_sensitivity.json/png, audit_report_t1.md)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
CASE = "c3_v4_dStub2_res4p"
hc.set_case(CASE_SRC)
PARAMS = dict(hc.PARAMS)
SUB = hc.SUB
H, T = SUB.height_mm, SUB.copper_thickness_mm
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\c3_res4p")
OUT = hc.OUT_BASE / "tapeout_resistor_audit"
SRC = hc.OUT_BASE / "hfss_c3_v4_dStub2"            # READ-ONLY
B9 = hc.B9_DIR                                    # READ-ONLY
AEDT_NAME = f"{CASE}.aedt"
S4P_NAME = "c3_v4_dStub2_4p.s4p"
SETUP = "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
PORT_ORDER = ["P1", "P2", "P3_RaL", "P4_RaR"]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def layout():
    lay = cl.build_layout(PARAMS, hc.ORIENT)
    nm = {r["name"]: r["bbox"] for r in lay["named_rects"]}
    gaps = []
    for side, pname in (("L", "P3_RaL"), ("R", "P4_RaR")):
        g, s = nm[f"padG_{side}"], nm[f"padS_{side}"]
        x0 = min(g[2], s[2]) if side == "L" else min(s[2], g[2])
        x0, x1 = (g[2], s[0]) if g[2] < s[0] else (s[2], g[0])
        res = next(r for r in lay["resistors"] if r["name"] == f"Ra_{side}_0805")
        y0, y1 = res["y0"], res["y1"]
        gaps.append({"name": pname, "side": side, "x0": round(x0, 6), "x1": round(x1, 6), "y0": y0, "y1": y1,
                     "z": T / 2, "padG_bbox": g, "padS_bbox": s, "replaces_rlc": res["name"], "rlc_sheet_bounds": [res["x0"], res["y0"], res["x1"], res["y1"]]})
    for gp in gaps:
        assert abs(gp["x1"] - gp["x0"] - cl.PAD_GAP) < 1e-6 and abs(gp["y1"] - gp["y0"] - cl.R_SHEET) < 1e-6, gp
    return lay, nm, gaps


def geometry_prechecks(lay, nm, gaps):
    from shapely.geometry import box
    from shapely.ops import unary_union
    cu = unary_union([box(x, y, x + dx, y + dy) for x, y, dx, dy in lay["rects"]])
    out = []
    for gp in gaps:
        sh = box(gp["x0"], gp["y0"], gp["x1"], gp["y1"])
        g, s = box(*gp["padG_bbox"]), box(*gp["padS_bbox"])
        out.append({"port": gp["name"], "sheet_xy_mm": [gp["x0"], gp["y0"], gp["x1"], gp["y1"]], "sheet_z_mm": gp["z"],
                    "copper_overlap_area_mm2": round(sh.intersection(cu).area, 9),
                    "touches_padG_edge_len_mm": round(sh.intersection(g).length, 6), "touches_padS_edge_len_mm": round(sh.intersection(s).length, 6),
                    "padG_padS_disjoint_through_gap": bool(not sh.buffer(-1e-6).intersects(cu))})
    ok = all(o["copper_overlap_area_mm2"] == 0.0 and abs(o["touches_padG_edge_len_mm"] - 1.2) < 1e-6 and abs(o["touches_padS_edge_len_mm"] - 1.2) < 1e-6
             and o["padG_padS_disjoint_through_gap"] for o in out)
    return {"ports": out, "passed": bool(ok), "copper_area_mm2": round(cu.area, 6)}


# ------------------------------------------------------------------------------------------------ solve
def solve() -> int:
    hf.assert_ascii_short_path(WORK, max_len=120)
    if WORK.exists():
        raise FileExistsError(f"{WORK} exists; refusing to reuse/delete it")
    if OUT.exists() and any(OUT.glob("*.aedt")):
        raise FileExistsError(f"{OUT} already contains an AEDT archive; refusing to overwrite")
    WORK.mkdir(parents=True)
    lay, nm, gaps = layout()
    pre = geometry_prechecks(lay, nm, gaps)
    hf.write_json(WORK / "geometry_precheck.json", pre)
    if not pre["passed"]:
        raise RuntimeError(f"port gap precheck failed: {pre}")
    t0, t0u = time.time(), utc()
    app = None
    run: dict = {"hfss_start_utc": t0u, "work_dir": str(WORK)}
    try:
        app = hf.launch_hfss("TBBP_c3_v4_dStub2_res4p")
        time.sleep(1.5)
        app.save_project(str(WORK / AEDT_NAME))
        # design-level variables (no $)
        app["z_SUB_h_Dielectric"] = f"{H:g}mm"
        app["z_CU_h_Copper"] = f"{T:g}mm"
        app["g_PORT_Z_Reference"] = "50ohm"
        for k, meta in hc.VAR_META.items():
            if meta["unit"] == "mm":
                app[meta["var"]] = f"{PARAMS[k]:g}mm"
        app["c3_R_Abs_removed_ref"] = f"{PARAMS['ra_ohm']:g}ohm"   # record only: original RLC value, not assigned
        from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4
        ensure_material_v4(app, SUB.name, SUB.er, SUB.tand)
        m = app.modeler
        bx0, by0, bx1, by1 = lay["board_mm"]
        sub = m.create_box([bx0, by0, "-z_SUB_h_Dielectric"], [bx1 - bx0, by1 - by0, "z_SUB_h_Dielectric"], name="Substrate", material=SUB.name)
        gnd = m.create_box([bx0, by0, "-z_SUB_h_Dielectric-z_CU_h_Copper"], [bx1 - bx0, by1 - by0, "z_CU_h_Copper"], name="Ground", material="copper")
        m["Ground"].solve_inside = False
        parts = []
        for i, (x, y, dx, dy) in enumerate(lay["rects"]):
            b = m.create_box([x, y, 0.0], [dx, dy, "z_CU_h_Copper"], name="SignalCopper" if not parts else f"TraceR_{i:03d}", material="copper")
            m[b.name].solve_inside = False
            parts.append(b.name)
        if len(parts) > 1 and not m.unite(parts):
            raise RuntimeError("unite SignalCopper failed")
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
        # P1 / P2: identical to builder (YZ sheets flush at board edges, +z integration line from GND top to strip bottom)
        port_rec = {}
        for p in lay["ports"]:
            px, py, pw = float(p["x"]), float(p["y"]), float(p["width"])
            sh = m.create_rectangle("YZ", [px, py - pw / 2, "-z_SUB_h_Dielectric-z_CU_h_Copper"], [pw, "z_SUB_h_Dielectric+2*z_CU_h_Copper"], name=f"{p['name']}_sheet")
            il = [[px, py, -H], [px, py, 0.0]]
            bnd = app.lumped_port(sh.name, integration_line=il, impedance=50, name=p["name"], renormalize=True)
            if not bnd:
                raise RuntimeError(f"lumped port {p['name']} failed")
            port_rec[p["name"]] = {"sheet_bounds_mm": [round(float(q), 6) for q in m[sh.name].bounding_box], "integration_line_mm": il, "impedance_ohm": 50.0, "kind": "edge"}
        # P3 / P4: internal gap ports
        for gp in gaps:
            sh = m.create_rectangle("XY", [gp["x0"], gp["y0"], "z_CU_h_Copper/2"], [gp["x1"] - gp["x0"], gp["y1"] - gp["y0"]], name=f"{gp['name']}_sheet")
            ym = 0.5 * (gp["y0"] + gp["y1"])
            il = [[gp["x0"], ym, T / 2], [gp["x1"], ym, T / 2]]
            bnd = app.lumped_port(sh.name, integration_line=il, impedance=50, name=gp["name"], renormalize=True)
            if not bnd:
                raise RuntimeError(f"lumped port {gp['name']} failed")
            port_rec[gp["name"]] = {"sheet_bounds_mm": [round(float(q), 6) for q in m[sh.name].bounding_box], "integration_line_mm": il, "impedance_ohm": 50.0,
                                    "kind": "internal_gap", "replaces_rlc": gp["replaces_rlc"], "integration_direction": "+X"}
        outer = (bx0 - 35.0, by0 - 35.0, -35.0, bx1 + 35.0, by1 + 35.0, 35.0)
        hf.create_airbox(app, outer, None)
        for n in m.object_names:
            o = m[n]
            if str(o.object_type).lower() == "solid" and str(o.material_name).lower() == "copper" and o.solve_inside:
                o.solve_inside = False
        vol = float(m["SignalCopper"].volume)
        vol_exp = pre["copper_area_mm2"] * T
        run["copper_volume_check"] = {"aedt_mm3": round(vol, 6), "expected_mm3": round(vol_exp, 6), "rel_err": round(abs(vol - vol_exp) / vol_exp, 8)}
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
        hf.write_json(WORK / "preflight.json", {"ports": port_rec, "gap_precheck": pre, "airbox_mm": outer, "board_mm": lay["board_mm"],
                                                 "vias": lay["vias"], "copper_volume_check": run["copper_volume_check"], "params": PARAMS})
        app.save_project(str(WORK / AEDT_NAME))
        ta = time.monotonic()
        ok = app.analyze_setup(SETUP, blocking=True, use_auto_settings=False, cores=4)
        run["adaptive_s"] = round(time.monotonic() - ta, 1)
        if not ok:
            hf._write_messages(app, WORK / "solver_log.txt")
            raise RuntimeError("SetupMulti analyze failed")
        sw = app.analyze_setup("Sweep1", blocking=True, use_auto_settings=False, cores=4)
        if not sw:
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
        ts_path = WORK / S4P_NAME
        if not app.export_touchstone(setup=SETUP, sweep="Sweep1", output_file=str(ts_path), renormalization=True, impedance=50) or not ts_path.is_file():
            raise RuntimeError("touchstone export failed")
        app.save_project(str(WORK / AEDT_NAME))
        run["audit_3d"] = audit_in_session(app, lay, gaps, port_rec)
        app.save_project(str(WORK / AEDT_NAME))
    except Exception:
        run["error"] = traceback.format_exc()
        raise
    finally:
        if app is not None:
            try:
                app.desktop_class.release_desktop(close_projects=True, close_on_exit=True)
            except Exception:
                try:
                    app.release_desktop(close_projects=True, close_desktop=True)
                except Exception:
                    pass
        run["hfss_end_utc"] = utc()
        run["wall_s"] = round(time.time() - t0, 1)
        hf.write_json(WORK / "solve_run.json", run)
    archive()
    return 0


def _native_intline(aedt: Path, bname: str):
    txt = aedt.read_text(encoding="utf-8", errors="replace")
    i = txt.find(f"$begin '{bname}'")
    blk = txt[i:txt.find(f"$end '{bname}'", i)]
    k = blk.find("$begin 'IntLine'")
    blk = blk[k:blk.find("$end 'IntLine'", k)]
    pts = re.findall(r"XPosition='([^']+)'\s+YPosition='([^']+)'\s+ZPosition='([^']+)'", blk)
    return [[float(v) for v in p] for p in pts]


def audit_in_session(app, lay, gaps, port_rec) -> dict:
    m = app.modeler
    solids = sorted(str(n) for n in m.solid_names)
    sheets = sorted(str(n) for n in m.sheet_names)
    cu = {n: bool(m[n].solve_inside) for n in solids if str(m[n].material_name).lower() == "copper"}
    pec = [n for n in solids if str(m[n].material_name).lower() == "pec"]
    proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
    des_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
    bnds = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]
    rlc = [b for b in bnds if "rlc" in b["type"].lower()]
    ports = [b for b in bnds if "port" in b["type"].lower()]
    rad = [b for b in bnds if "radiation" in b["type"].lower()]
    bb = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in ("SignalCopper", "Ground", "Substrate", "AirBox")}
    sbb = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in sheets}
    contacts = {}
    for gp in gaps:
        ym = 0.5 * (gp["y0"] + gp["y1"])
        probe = {"edge_x0": [gp["x0"], ym, T / 2], "edge_x1": [gp["x1"], ym, T / 2], "gap_centre": [0.5 * (gp["x0"] + gp["x1"]), ym, T / 2],
                 "inside_padG_0p05": [gp["x0"] - 0.05 if gp["side"] == "L" else gp["x1"] + 0.05, ym, T / 2],
                 "inside_padS_0p05": [gp["x1"] + 0.05 if gp["side"] == "L" else gp["x0"] - 0.05, ym, T / 2]}
        contacts[gp["name"]] = {k: sorted(str(x) for x in (m.get_bodynames_from_position(v, units="mm") or [])) for k, v in probe.items()}
    contact_ok = all("SignalCopper" in c["edge_x0"] and "SignalCopper" in c["edge_x1"] and "SignalCopper" not in c["gap_centre"]
                     and "SignalCopper" in c["inside_padG_0p05"] and "SignalCopper" in c["inside_padS_0p05"] for c in contacts.values())
    sheet_ok = all(abs(sbb[f"{g['name']}_sheet"][0] - g["x0"]) < 1e-4 and abs(sbb[f"{g['name']}_sheet"][3] - g["x1"]) < 1e-4
                   and abs(sbb[f"{g['name']}_sheet"][1] - g["y0"]) < 1e-4 and abs(sbb[f"{g['name']}_sheet"][4] - g["y1"]) < 1e-4
                   and abs(sbb[f"{g['name']}_sheet"][2] - T / 2) < 1e-5 and abs(sbb[f"{g['name']}_sheet"][5] - T / 2) < 1e-5 for g in gaps)
    sub_mat = app.materials[str(m["Substrate"].material_name)]
    er = float(sub_mat.permittivity.value) if hasattr(sub_mat.permittivity, "value") else float(sub_mat.permittivity)
    td = sub_mat.dielectric_loss_tangent
    tand = float(td.value) if hasattr(td, "value") else float(td)
    stack_ok = (abs(bb["SignalCopper"][2]) < 1e-4 and abs(bb["SignalCopper"][5] - T) < 1e-4 and abs(bb["Ground"][2] + H + T) < 1e-4
                and abs(bb["Substrate"][2] + H) < 1e-4 and abs(bb["Substrate"][5]) < 1e-4)
    intl = {}
    try:
        aedt = WORK / AEDT_NAME
        for p in PORT_ORDER:
            intl[p] = _native_intline(aedt, p)
    except Exception as exc:
        intl["error"] = repr(exc)
    il_ok = all(len(intl.get(g["name"], [])) == 2 and intl[g["name"]][1][0] - intl[g["name"]][0][0] > 0.999
                and abs(intl[g["name"]][1][1] - intl[g["name"]][0][1]) < 1e-6 and abs(intl[g["name"]][1][2] - intl[g["name"]][0][2]) < 1e-6 for g in gaps)
    views = export_views(app, gaps)
    checks = {
        "units_mm": str(m.model_units) == "mm",
        "copper_solve_inside_false": bool(cu) and not any(cu.values()),
        "no_pec_solids": not pec,
        "no_dollar_or_project_vars": not proj_vars and not any(v.startswith("$") for v in des_vars),
        "zero_rlc_boundaries": len(rlc) == 0,
        "no_Ra_sheets": not any(s.startswith("Ra_") for s in sheets),
        "four_lumped_ports": sorted(p["name"] for p in ports) == sorted(PORT_ORDER),
        "internal_port_sheets_exact_1p0x1p2_gap_at_z_t_half": bool(sheet_ok),
        "internal_port_edges_touch_padG_padS_gap_empty": bool(contact_ok),
        "internal_port_integration_lines_plusX_1p0mm": bool(il_ok),
        "radiation_boundary_present": len(rad) >= 1,
        "stackup_z_ok": bool(stack_ok),
        "substrate_er_tand": abs(er - SUB.er) < 1e-6 and abs(tand - SUB.tand) < 1e-9,
        "views_iso_xy": all(v in [q["tag"] for q in views if q.get("ok")] for v in ("iso", "xy")),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(), "audit_mode": "in-session (same AEDT session as solve, after save)",
            "units": str(m.model_units), "copper_solids_solve_inside": cu, "pec_solids": pec, "project_vars": proj_vars, "design_vars": des_vars,
            "substrate": {"material": str(m["Substrate"].material_name), "er": er, "tand": tand}, "bounding_boxes_mm": bb, "sheet_bounding_boxes_mm": sbb,
            "boundaries": bnds, "ports_preflight": port_rec, "native_integration_lines_mm": intl, "body_probe_contacts": contacts, "views": views}


def export_views(app, gaps) -> list:
    views = []
    tmp = WORK / "_views"
    tmp.mkdir(exist_ok=True)
    sig, gnd = app.modeler["SignalCopper"], app.modeler["Ground"]
    for n in ("P3_RaL_sheet", "P4_RaR_sheet", "P1_sheet", "P2_sheet"):
        try:
            app.modeler[n].color = (30, 90, 230)
            app.modeler[n].transparency = 0.0
        except Exception:
            pass
    sig.transparency = 0.3
    gnd.transparency = 0.85
    try:
        model = app.post.get_model_plotter_geometries(plot_air_objects=False, generate_mesh=False)
    except Exception as exc:
        return [{"tag": "all", "ok": False, "error": repr(exc)}]
    g = gaps[0]
    cx, cy = 0.5 * (g["x0"] + g["x1"]), 0.5 * (g["y0"] + g["y1"])
    specs = [("xy", (cx, cy, 40.0), (cx, cy, 0.0), (0, 1, 0), 3.2),
             ("iso", (cx + 9.0, cy - 9.0, 9.0), (cx, cy, 0.0), (0, 0, 1), 3.2),
             ("xy_full", (39.0, -9.0, 200.0), (39.0, -9.0, 0.0), (0, 1, 0), 30.0),
             ("xy_R", (0.5 * (gaps[1]["x0"] + gaps[1]["x1"]), cy, 40.0), (0.5 * (gaps[1]["x0"] + gaps[1]["x1"]), cy, 0.0), (0, 1, 0), 3.2)]
    for tag, pos, foc, up, scale in specs:
        out = tmp / f"view_{tag}.png"
        rec = {"tag": tag, "camera_position": pos, "focal_point": foc, "parallel_scale_mm": scale}
        try:
            model.populate_pyvista_object()
            pl = model.pv
            pl.camera.position = pos
            pl.camera.focal_point = foc
            pl.camera.up = up
            pl.camera.parallel_scale = scale
            pl.add_text(f"{CASE} {tag}: blue = lumped-port sheets (P3_RaL left, P4_RaR right), orange = copper", font_size=9)
            pl.show(auto_close=True, screenshot=str(out))
            rec["ok"] = out.is_file() and out.stat().st_size > 512
            rec["path_work"] = str(out)
        except Exception as exc:
            rec["ok"] = False
            rec["error"] = repr(exc)
        views.append(rec)
    return views


def archive() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = [AEDT_NAME, S4P_NAME, "convergence.prop", "mesh_stats.txt", "solver_profile.prof", "solver_log.txt", "setupmulti_props.json",
             "preflight.json", "geometry_precheck.json", "solve_run.json"]
    for n in names:
        if (WORK / n).is_file():
            shutil.copy2(hf.long_path(WORK / n), hf.long_path(OUT / n))
    res = WORK / f"{CASE}.aedtresults"
    if res.is_dir() and not (OUT / res.name).exists():
        shutil.copytree(hf.long_path(res), hf.long_path(OUT / res.name), ignore=shutil.ignore_patterns("*.semaphore", "*.lock", "*.lck"))
    run = json.loads((WORK / "solve_run.json").read_text(encoding="utf-8"))
    aud = run.get("audit_3d", {})
    for v in aud.get("views", []):
        if v.get("ok"):
            dst = OUT / f"view_{v['tag']}.png"
            shutil.copy2(v["path_work"], dst)
            v["path"] = str(dst)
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
    aedt, s4p = OUT / AEDT_NAME, OUT / S4P_NAME
    conv = _parse_convergence(OUT / "convergence.prop")
    conv["gate_passed"] = bool(conv["converged"] and conv["delta_s"] is not None and conv["delta_s"] <= 0.01 and (conv["consecutive"] or 0) >= 2)
    ts = parse_touchstone(s4p, n_ports=4)
    phys = check_physical_validity(ts, reciprocal=True)
    tot, rows = _tets(OUT / "mesh_stats.txt")
    run = json.loads((OUT / "solve_run.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "audit_3d.json").read_text(encoding="utf-8"))
    ev = {"status": "SOLVED", "case_id": CASE, "derived_from": CASE_SRC, "solver": "HFSS 2026.1 DrivenModal",
          "evidence_rule": "4-port HFSS full-wave S-parameters; terminated 2-port values derived from this S4P are linear termination screening, not direct HFSS verification of a physical part.",
          "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s4p), "touchstone_sha256": sha256_file(s4p),
          "port_order_in_touchstone": ts["port_names"], "port_order_expected": PORT_ORDER, "port_order_ok": ts["port_names"] == PORT_ORDER,
          "convergence": {**conv, "history": hc._conv_history(OUT / "convergence.prop"), "max_delta_s_target": 0.01, "max_passes": 24, "min_passes": 3, "min_converged": 2,
                          "adaptive_freqs_ghz": list(FREQS)},
          "mesh": {"total_tets": tot, "per_object": rows}, "physical_validity": phys,
          "setup": {"SetupMulti": json.loads((OUT / "setupmulti_props.json").read_text(encoding="utf-8")),
                    "Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301}},
          "geometry": {"copper_identical_to": str(SRC / "c3_v4_dStub2.aedt"), "params": PARAMS, "board_mm": cl.build_layout(PARAMS, hc.ORIENT)["board_mm"],
                       "removed": ["Ra_L_0805 (Lumped RLC, 139 ohm sheet 1.2x1.2 at z=t, 0.1 mm overlap per pad)", "Ra_R_0805 (same)"],
                       "added_internal_ports": json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))["ports"],
                       "ceramic_body_included": False,
                       "ceramic_body_note": "No 3D resistor body/end caps modelled. P3/P4 are clean 1.0 x 1.2 mm planar gap ports, so (R, Ls, Cp) of a part is added only once in post-processing.",
                       "copper_volume_check": run.get("copper_volume_check")},
          "audit_3d_status": aud.get("status"), "audit_3d_checks": aud.get("checks"),
          "solve_run": {k: run.get(k) for k in ("hfss_start_utc", "hfss_end_utc", "wall_s", "adaptive_s", "validate_simple", "work_dir")},
          "frozen_reference": {"aedt": str(SRC / "c3_v4_dStub2.aedt"), "aedt_sha256": sha256_file(SRC / "c3_v4_dStub2.aedt"),
                               "s2p": str(SRC / "native.s2p"), "s2p_sha256": sha256_file(SRC / "native.s2p")},
          "written_utc": utc()}
    ev["gate_passed"] = bool(conv["gate_passed"] and phys["valid"] and ev["port_order_ok"] and aud.get("status") == "PASS")
    hf.write_json(OUT / "evidence.json", ev)
    print(json.dumps({k: ev[k] for k in ("gate_passed", "port_order_in_touchstone", "audit_3d_status")} | {"conv": conv, "tets": tot}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solve", action="store_true")
    g.add_argument("--archive", action="store_true")
    g.add_argument("--post", action="store_true")
    g.add_argument("--precheck", action="store_true")
    a = ap.parse_args()
    if a.precheck:
        lay, nm, gaps = layout()
        print(json.dumps({"gaps": gaps, "pre": geometry_prechecks(lay, nm, gaps)}, indent=1))
    elif a.solve:
        raise SystemExit(solve())
    elif a.archive:
        archive()
    else:
        import tapeout_resistor_post as tp
        raise SystemExit(tp.main())
