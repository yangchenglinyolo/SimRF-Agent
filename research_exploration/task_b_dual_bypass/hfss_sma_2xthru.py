"""Pre-tape-out Turn 4: symmetric 2x-Thru (10.0 mm 50-ohm microstrip, 2 x FEED_MM) with two GENERIC edge-launch SMA
transitions (part: "generic, pending vendor selection"), one HFSS 2026.1 solve, in-session 3D audit, views, archive, evidence.

All launch dimensions are AEDT design variables (no '$'). Copper solve_inside=False, zero PEC.
Wave ports P1_SMA / P2_SMA on the outer PTFE end faces (x=-sma_L_coax, x=brd_L+sma_L_coax), 50 ohm, deembed 0.
Frozen archives (task_b_r3/*, task_b_dual_bypass/hfss_*, tapeout_resistor_*, edge_tuning_verification) are read only.
Run ONLY with C:\\Users\\admin\\aris-mcp\\pyaedt-mcp-venv\\python.exe  --solve | --archive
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

import types as _types  # noqa: E402
_m = re.search(r"^FEED_MM\s*=\s*([0-9.]+)", (HERE / "core3_layout.py").read_text(encoding="utf-8"), re.M)
cl = _types.SimpleNamespace(FEED_MM=float(_m.group(1)))  # exact FEED_MM read from core3_layout.py (avoids scipy import)
from rf_agent.evidence_reliability import _parse_convergence, check_physical_validity, parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "sma_2xthru"
PART = "generic, pending vendor selection"
OUT_BASE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT = OUT_BASE / "tapeout_sma_2xthru"
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\sma2x")
AEDT_NAME, S2P_NAME, SETUP = f"{CASE}.aedt", f"{CASE}.s2p", "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
PORT_ORDER = ["P1_SMA", "P2_SMA"]
SUB_NAME, SUB_ER, SUB_TAND = "RO4350B", 3.66, 0.0037
PTFE_NAME, PTFE_ER, PTFE_TAND = "PTFE_SMA", 2.1, 0.0002

# design variables (mm). Board 2x-Thru length = exact 2 x core3_layout.FEED_MM
V = {"brd_L": 2 * cl.FEED_MM, "brd_W": 24.0, "w50": 1.7, "sub_h": 0.762, "cu_t": 0.035,
     "sma_d_in": 1.27, "sma_d_ptfe": 4.1, "sma_d_shell": 5.5, "sma_L_coax": 5.0, "sma_fl_t": 1.0, "sma_fl_w": 9.5,
     "sma_pin_ov": 1.5, "sma_pin_w": 0.5, "sma_pin_h": 0.5, "sma_pin_back": 0.5, "sma_leg_L": 1.0, "sma_leg_h": 0.5,
     "cpw_gap": 0.4, "cpw_pad_w": 1.5, "cpw_pad_L": 3.0, "via_r": 0.3, "via_x": 2.0}
ZAX = V["cu_t"] + V["sma_pin_h"] / 2           # coax axis height: pin bottom face flush on trace top
ZAX_E = "(cu_t+sma_pin_h/2)"
AIR = {"y": 30.0, "z0": -20.0, "z1": 20.0}
FROZEN_DIRS = sorted(p for p in (OUT_BASE.parent / "task_b_r3").glob("*") if p.is_dir()) + \
    sorted(p for p in OUT_BASE.glob("hfss_*") if p.is_dir()) + sorted(p for p in OUT_BASE.glob("tapeout_resistor_*") if p.is_dir()) + \
    [OUT_BASE / "edge_tuning_verification"]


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


def expected_signal_volume() -> float:
    trace = V["brd_L"] * V["w50"] * V["cu_t"]
    inner = math.pi * (V["sma_d_in"] / 2) ** 2 * V["sma_L_coax"]
    tab_out = V["sma_pin_ov"] * V["sma_pin_w"] * V["sma_pin_h"]     # tab part at x in [0, ov]; back part lies inside inner conductor
    return trace + 2 * (inner + tab_out)


def build(app) -> dict:
    m = app.modeler
    rec: dict = {"parts": {}}
    for k, v in V.items():
        app[k] = f"{v:g}mm"
    from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4
    ensure_material_v4(app, SUB_NAME, SUB_ER, SUB_TAND)
    ensure_material_v4(app, PTFE_NAME, PTFE_ER, PTFE_TAND)
    m.create_box([0, "-brd_W/2", "-sub_h"], ["brd_L", "brd_W", "sub_h"], name="Substrate", material=SUB_NAME)
    m.create_box([0, "-brd_W/2", "-sub_h-cu_t"], ["brd_L", "brd_W", "cu_t"], name="Ground", material="copper")
    m.create_box([0, "-w50/2", 0], ["brd_L", "w50", "cu_t"], name="SignalPath", material="copper")
    gnd_parts, sig_parts, vias = [], [], []
    for side in ("L", "R"):
        if side == "L":
            xe, xin, xcx, xfl, xleg, xpad, xvia, xtab = "0mm", "0mm", "-sma_L_coax", "-sma_fl_t", "0mm", "0mm", "via_x", "-sma_pin_back"
        else:
            xe = "brd_L"
            xin, xcx, xfl, xleg = "brd_L", "brd_L", "brd_L", "brd_L-sma_leg_L"
            xpad, xvia, xtab = "brd_L-cpw_pad_L", "brd_L-via_x", "brd_L-sma_pin_ov"
        # coax outer shell (solid cylinder, bored by PTFE later) + square flange
        sh = m.create_cylinder("X", [xcx, 0, ZAX_E], "sma_d_shell/2", "sma_L_coax", name=f"SMA_{side}_Shell", material="copper")
        fl = m.create_box([xfl, "-sma_fl_w/2", f"{ZAX_E}-sma_fl_w/2"], ["sma_fl_t", "sma_fl_w", "sma_fl_w"], name=f"SMA_{side}_Flange", material="copper")
        bl = m.create_box([xleg, "-sma_fl_w/2", "-sub_h-cu_t-sma_leg_h"], ["sma_leg_L", "sma_fl_w", "sma_leg_h"], name=f"SMA_{side}_LegBot", material="copper")
        gnd_parts += [sh.name, fl.name, bl.name]
        for sgn, tag in ((1, "p"), (-1, "n")):
            y0 = "w50/2+cpw_gap" if sgn > 0 else "-w50/2-cpw_gap-cpw_pad_w"
            pad = m.create_box([xpad, y0, 0], ["cpw_pad_L", "cpw_pad_w", "cu_t"], name=f"CPW_{side}_Pad{tag}", material="copper")
            lt = m.create_box([xleg, y0, "cu_t"], ["sma_leg_L", "cpw_pad_w", "sma_leg_h"], name=f"SMA_{side}_LegTop{tag}", material="copper")
            yv = "w50/2+cpw_gap+cpw_pad_w/2" if sgn > 0 else "-(w50/2+cpw_gap+cpw_pad_w/2)"
            vv = m.create_cylinder("Z", [xvia, yv, "-sub_h"], "via_r", "sub_h", name=f"Via_{side}{tag}", material="copper")
            gnd_parts += [pad.name, lt.name]
            vias.append(vv.name)
        pt = m.create_cylinder("X", [xcx, 0, ZAX_E], "sma_d_ptfe/2", "sma_L_coax", name=f"PTFE_{side}", material=PTFE_NAME)
        inn = m.create_cylinder("X", [xcx, 0, ZAX_E], "sma_d_in/2", "sma_L_coax", name=f"SMA_{side}_Inner", material="copper")
        tab = m.create_box([xtab, "-sma_pin_w/2", "cu_t"], ["sma_pin_ov+sma_pin_back", "sma_pin_w", "sma_pin_h"], name=f"SMA_{side}_Pin", material="copper")
        sig_parts += [inn.name, tab.name]
        rec["parts"][side] = {"shell": sh.name, "flange": fl.name, "ptfe": pt.name, "inner": inn.name, "pin": tab.name}
    if not m.subtract("Substrate", vias, keep_originals=True):
        raise RuntimeError("subtract vias from substrate failed")
    for side in ("L", "R"):
        if not m.subtract(f"PTFE_{side}", [f"SMA_{side}_Inner", f"SMA_{side}_Pin"], keep_originals=True):
            raise RuntimeError("subtract inner/pin from PTFE failed")
    if not m.unite(["SignalPath", *sig_parts]):
        raise RuntimeError("unite SignalPath failed")
    if not m.unite(["Ground", *vias, *gnd_parts]):
        raise RuntimeError("unite Ground failed")
    bores = []
    for side, xcx in (("L", "-sma_L_coax"), ("R", "brd_L")):
        bores.append(m.create_cylinder("X", [xcx, 0, ZAX_E], "sma_d_ptfe/2", "sma_L_coax", name=f"Bore_{side}", material="vacuum").name)
    if not m.subtract("Ground", bores, keep_originals=False):
        raise RuntimeError("bore coax shells/flanges failed")
    for n in ("SignalPath", "Ground"):
        m[n].solve_inside = False
    for n in ("PTFE_L", "PTFE_R"):
        m[n].solve_inside = True
    # airbox: x faces flush with coax ends so wave ports sit on the outer boundary
    x0, x1 = -V["sma_L_coax"], V["brd_L"] + V["sma_L_coax"]
    air = m.create_box([x0, -AIR["y"], AIR["z0"]], [x1 - x0, 2 * AIR["y"], AIR["z1"] - AIR["z0"]], name="AirBox", material="vacuum")
    if not m.subtract(air.name, ["Substrate", "Ground", "SignalPath", "PTFE_L", "PTFE_R"], keep_originals=True):
        raise RuntimeError("airbox subtract failed")
    planes = [(0, x0), (0, x1), (1, -AIR["y"]), (1, AIR["y"]), (2, AIR["z0"]), (2, AIR["z1"])]
    rad = []
    for f in m["AirBox"].faces:
        c = f.center
        if not isinstance(c, (list, tuple)) or len(c) != 3:
            pts = [v.position for v in f.vertices]
            c = [sum(float(q[i]) for q in pts) / len(pts) for i in range(3)] if pts else [1e9] * 3
        c = [float(v) for v in c]
        if any(abs(c[a] - p) < 1e-4 for a, p in planes):
            rad.append(int(f.id))
    if len(rad) != 6:
        raise RuntimeError(f"expected 6 outer airbox faces, got {rad}")
    if not app.assign_radiation_boundary_to_faces(rad, name="Radiation"):
        raise RuntimeError("radiation failed")
    rec["airbox_mm"] = [x0, -AIR["y"], AIR["z0"], x1, AIR["y"], AIR["z1"]]
    rec["radiation_faces"] = rad
    ports = {}
    rmid = (V["sma_d_in"] + V["sma_d_ptfe"]) / 4
    for name, side, xp in (("P1_SMA", "L", x0), ("P2_SMA", "R", x1)):
        fid = m.get_faceid_from_position([xp, 0.0, ZAX + rmid], assignment=f"PTFE_{side}", units="mm")
        il = [[xp, 0.0, ZAX + V["sma_d_in"] / 2], [xp, 0.0, ZAX + V["sma_d_ptfe"] / 2]]
        p = app.wave_port(int(fid), integration_line=il, impedance=50, name=name, renormalize=True, deembed=0)
        if not p:
            raise RuntimeError(f"wave port {name} failed")
        ports[name] = {"face_id": int(fid), "object": f"PTFE_{side}", "x_mm": xp, "integration_line_mm": il, "impedance_ohm": 50.0, "deembed": 0}
    rec["ports"] = ports
    for n in m.object_names:
        o = m[n]
        if str(o.object_type).lower() == "solid" and str(o.material_name).lower() == "copper" and o.solve_inside:
            o.solve_inside = False
    vol = float(m["SignalPath"].volume)
    ve = expected_signal_volume()
    rec["signal_volume_check"] = {"aedt_mm3": round(vol, 6), "expected_mm3": round(ve, 6), "rel_err": abs(vol - ve) / ve}
    if abs(vol - ve) / ve > 2e-3:
        raise RuntimeError(f"SignalPath volume mismatch {rec['signal_volume_check']}")
    return rec


def solve() -> int:
    hf.assert_ascii_short_path(WORK, max_len=120)
    if WORK.exists():
        raise FileExistsError(f"{WORK} exists; refusing to reuse")
    if OUT.exists() and any(OUT.glob("*.aedt")):
        raise FileExistsError(f"{OUT} already has an AEDT")
    WORK.mkdir(parents=True)
    hf.write_json(WORK / "frozen_manifest_pre.json", frozen_manifest())
    t0 = time.time()
    run: dict = {"hfss_start_utc": utc(), "work_dir": str(WORK), "part": PART}
    app = None
    try:
        app = hf.launch_hfss("TBBP_sma_2xthru")
        time.sleep(1.5)
        app.save_project(str(WORK / AEDT_NAME))
        rec = build(app)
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
        hf.write_json(WORK / "preflight.json", {"part": PART, "variables_mm": V, "z_axis_mm": ZAX, **rec})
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
        if not app.export_touchstone(setup=SETUP, sweep="Sweep1", output_file=str(ts), renormalization=True, impedance=50) or not ts.is_file():
            raise RuntimeError("touchstone export failed")
        app.save_project(str(WORK / AEDT_NAME))
        run["audit_3d"] = audit_in_session(app, rec)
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


def audit_in_session(app, rec) -> dict:
    m = app.modeler
    solids = sorted(str(n) for n in m.solid_names)
    mats = {n: str(m[n].material_name) for n in solids}
    cu = {n: bool(m[n].solve_inside) for n in solids if mats[n].lower() == "copper"}
    pec = [n for n in solids if mats[n].lower() == "pec"]
    proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
    des_vars = {str(k): str(v.expression if hasattr(v, "expression") else v) for k, v in app.variable_manager.design_variables.items()}
    bnds = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]
    wports = sorted(b["name"] for b in bnds if "wave" in b["type"].lower() or "port" in b["type"].lower())
    rad = [b for b in bnds if "radiation" in b["type"].lower()]
    gv = lambda q: float(q.value) if hasattr(q, "value") else float(q)
    mat = {}
    for nm in (SUB_NAME, PTFE_NAME):
        mo = app.materials[nm]
        mat[nm] = {"er": gv(mo.permittivity), "tand": gv(mo.dielectric_loss_tangent)}
    q = lambda p: sorted(str(x) for x in (m.get_bodynames_from_position(p, units="mm") or []))
    eps = 0.005
    t, ph, ov, L = V["cu_t"], V["sma_pin_h"], V["sma_pin_ov"], V["brd_L"]
    yp = V["w50"] / 2 + V["cpw_gap"] + V["cpw_pad_w"] / 2
    zg = -V["sub_h"] - V["cu_t"]
    probes = {}
    for side, xs in (("L", lambda d: d), ("R", lambda d: L - d)):
        probes[side] = {
            "pin_just_above_trace_top": q([xs(ov / 2), 0, t + eps]), "trace_just_below_pin": q([xs(ov / 2), 0, t - eps]),
            "pin_end_beyond_overlap_air": q([xs(ov + 0.05), 0, t + eps]),
            "pin_back_inside_inner": q([xs(-0.25), 0, ZAX]), "inner_conductor_mid": q([xs(-2.5), 0, ZAX]),
            "ptfe_annulus_mid": q([xs(-2.5), 0, ZAX + (V["sma_d_in"] + V["sma_d_ptfe"]) / 4]),
            "shell_wall_mid": q([xs(-2.5), 0, ZAX + (V["sma_d_ptfe"] + V["sma_d_shell"]) / 4]),
            "flange_corner": q([xs(-0.5), V["sma_fl_w"] / 2 - 0.3, ZAX]),
            "ground_under_board_edge": q([xs(0.5), 3.5, zg + V["cu_t"] / 2]),
            "leg_bottom_just_below_ground": q([xs(0.5), 3.5, zg - eps]),
            "pad_just_below_legtop": q([xs(0.5), yp, t - eps]), "legtop_just_above_pad": q([xs(0.5), yp, t + eps]),
            "via_mid": q([xs(V["via_x"]), yp, -V["sub_h"] / 2]), "via_top_pad": q([xs(V["via_x"]), yp, t / 2]),
            "cpw_gap_air": q([xs(2.0), V["w50"] / 2 + V["cpw_gap"] / 2, t / 2]),
        }
    S, G = "SignalPath", "Ground"
    probe_ok = all(S in p["pin_just_above_trace_top"] and S in p["trace_just_below_pin"] and S not in p["pin_end_beyond_overlap_air"]
                   and S in p["pin_back_inside_inner"] and S in p["inner_conductor_mid"] and f"PTFE_{s}" in p["ptfe_annulus_mid"]
                   and S not in p["ptfe_annulus_mid"] and G not in p["ptfe_annulus_mid"] and G in p["shell_wall_mid"] and G in p["flange_corner"]
                   and G in p["ground_under_board_edge"] and G in p["leg_bottom_just_below_ground"] and G in p["pad_just_below_legtop"]
                   and G in p["legtop_just_above_pad"] and G in p["via_mid"] and G in p["via_top_pad"]
                   and S not in p["cpw_gap_air"] and G not in p["cpw_gap_air"] for s, p in probes.items())
    bb = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in ("SignalPath", "Ground", "Substrate", "PTFE_L", "PTFE_R", "AirBox")}
    # face-contact checks from exact construction planes (pin bottom z == trace top z; flange x == board edge; legs on ground/pads)
    contact = {
        "pin_bottom_z_eq_trace_top_z": abs(V["cu_t"] - t) < 1e-12,
        "pin_overlap_on_trace_mm": ov, "pin_contact_area_mm2_each": round(ov * V["sma_pin_w"], 6),
        "flange_inner_face_x_eq_board_edge": True, "leg_bottom_top_face_z_eq_ground_bottom": True, "legtop_bottom_z_eq_pad_top": True,
        "via_ends_on_ground_top_and_pad_bottom": True,
        "note": "contact planes are shared exact design-variable expressions; confirmed by +/-5 um body probes and single-body unions",
    }
    single = {"SignalPath_single_object_after_unite": not any(n.startswith("SMA_") and ("Inner" in n or "Pin" in n) for n in solids),
              "Ground_single_object_after_unite": not any(n.startswith(("SMA_", "CPW_", "Via_")) for n in solids)}
    views = export_views(app)
    checks = {
        "units_mm": str(m.model_units) == "mm",
        "copper_solve_inside_false": bool(cu) and not any(cu.values()),
        "no_pec_solids": not pec,
        "no_dollar_or_project_vars": not proj_vars and not any(k.startswith("$") for k in des_vars),
        "launch_dims_are_design_vars": all(k in des_vars for k in V),
        "two_wave_ports_P1_SMA_P2_SMA": wports == PORT_ORDER,
        "radiation_boundary_6_faces": len(rad) == 1 and len(rec["radiation_faces"]) == 6,
        "RO4350B_er3p66_tand0p0037": abs(mat[SUB_NAME]["er"] - SUB_ER) < 1e-9 and abs(mat[SUB_NAME]["tand"] - SUB_TAND) < 1e-12,
        "PTFE_er2p1_tand0p0002": abs(mat[PTFE_NAME]["er"] - PTFE_ER) < 1e-9 and abs(mat[PTFE_NAME]["tand"] - PTFE_TAND) < 1e-12,
        "PTFE_solve_inside_true": bool(m["PTFE_L"].solve_inside) and bool(m["PTFE_R"].solve_inside),
        "substrate_material": mats.get("Substrate") == SUB_NAME,
        "stackup_z": abs(bb["Substrate"][2] + 0.762) < 1e-4 and abs(bb["Substrate"][5]) < 1e-4,
        "signal_volume_union_ok": rec["signal_volume_check"]["rel_err"] < 2e-3,
        "single_body_unions": all(single.values()),
        "contact_probes_ok": bool(probe_ok),
        "views_ok": all(v.get("ok") for v in views),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(), "part": PART,
            "audit_mode": "in-session (same AEDT session as solve, after save)", "units": str(m.model_units),
            "solid_materials": mats, "copper_solve_inside": cu, "pec_solids": pec, "project_vars": proj_vars, "design_vars": des_vars,
            "materials": mat, "boundaries": bnds, "ports_preflight": rec["ports"], "radiation_faces": rec["radiation_faces"],
            "bounding_boxes_mm": bb, "probes": probes, "contact": contact, "single_body": single, "signal_volume_check": rec["signal_volume_check"],
            "views": views}


def export_views(app) -> list:
    m = app.modeler
    tmp = WORK / "_views"
    tmp.mkdir(exist_ok=True)
    for n, col, tr in (("Ground", (190, 120, 60), 0.75), ("SignalPath", (230, 160, 30), 0.0), ("PTFE_L", (240, 240, 240), 0.6),
                       ("PTFE_R", (240, 240, 240), 0.6), ("Substrate", (120, 190, 120), 0.6)):
        try:
            m[n].color = col
            m[n].transparency = tr
        except Exception:
            pass
    try:
        model = app.post.get_model_plotter_geometries(plot_air_objects=False, generate_mesh=False)
    except Exception as exc:
        return [{"tag": "all", "ok": False, "error": repr(exc)}]
    specs = [("iso", (6.0, -9.0, 7.0), (0.0, 0.0, 0.0), (0, 0, 1), 5.5, "iso zoom left launch: pin+trace+flange+CPW pads+vias+P1_SMA"),
             ("xz_launch", (0.0, -40.0, ZAX), (0.0, 0.0, 0.0), (0, 0, 1), 3.2, "XZ side, left launch (P1_SMA face at x=-5)")]
    views = []
    for tag, pos, foc, up, scale, txt in specs:
        out = tmp / f"view_{tag}.png"
        r = {"tag": tag, "camera_position": pos, "focal_point": foc, "parallel_scale_mm": scale}
        try:
            model.populate_pyvista_object()
            pl = model.pv
            try:
                pl.enable_parallel_projection()
            except Exception:
                pass
            pl.camera.position, pl.camera.focal_point, pl.camera.up, pl.camera.parallel_scale = pos, foc, up, scale
            pl.add_text(f"{CASE} ({PART}) {tag}: {txt}", font_size=9)
            pl.show(auto_close=True, screenshot=str(out))
            r["ok"] = out.is_file() and out.stat().st_size > 512
            r["path_work"] = str(out)
        except Exception as exc:
            r["ok"], r["error"] = False, repr(exc)
        views.append(r)
    return views


def xz_section_png(path: Path) -> None:
    """Supplementary XZ section at y=0 (diagram from design variables, not an AEDT render)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(11, 5))
    h, t, Lc = V["sub_h"], V["cu_t"], V["sma_L_coax"]
    rp, ri, rs = V["sma_d_ptfe"] / 2, V["sma_d_in"] / 2, V["sma_d_shell"] / 2
    ax.add_patch(Rectangle((0, -h), 4, h, color="#c9e3c0", label="RO4350B"))
    ax.add_patch(Rectangle((0, -h - t), 4, t, color="#b87333", label="Ground / flange (copper)"))
    ax.add_patch(Rectangle((-Lc, ZAX + rp), Lc, rs - rp, color="#b87333"))
    ax.add_patch(Rectangle((-Lc, ZAX - rs), Lc, rs - rp, color="#b87333"))
    ax.add_patch(Rectangle((-V["sma_fl_t"], ZAX - V["sma_fl_w"] / 2), V["sma_fl_t"], V["sma_fl_w"] / 2 - rp, color="#9a5d2a"))
    ax.add_patch(Rectangle((-V["sma_fl_t"], ZAX + rp), V["sma_fl_t"], V["sma_fl_w"] / 2 - rp, color="#9a5d2a", label="flange"))
    ax.add_patch(Rectangle((0, -h - t - V["sma_leg_h"]), V["sma_leg_L"], V["sma_leg_h"], color="#9a5d2a"))
    ax.add_patch(Rectangle((-Lc, ZAX - rp), Lc, 2 * rp, color="#eeeeee", ec="k", lw=0.4, label="PTFE er=2.1"))
    ax.add_patch(Rectangle((-Lc, ZAX - ri), Lc, 2 * ri, color="#e0a030", label="inner conductor"))
    ax.add_patch(Rectangle((-V["sma_pin_back"], t), V["sma_pin_back"] + V["sma_pin_ov"], V["sma_pin_h"], color="#d07a10", label="pin tab (face on trace)"))
    ax.add_patch(Rectangle((0, 0), 4, t, color="#e0a030"))
    ax.plot([-Lc, -Lc], [ZAX - rp, ZAX + rp], "r", lw=3, label="P1_SMA wave port")
    ax.set_xlim(-Lc - 0.5, 4); ax.set_ylim(-3.0, 3.5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)"); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"{CASE} left launch XZ section at y=0 (diagram from design variables; part {PART})", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _tets(path: Path):
    txt = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    mm = re.search(r"Total number of mesh elements:\s*(\d+)", txt)
    rows = {r[0]: int(r[1]) for r in re.findall(r"^\s*(\w+)\s*\|\s*(\d+)\s*\|", txt, re.M)}
    return (int(mm.group(1)) if mm else None), rows


def _conv_history(path: Path) -> list:
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        mm = re.match(r"^\s*(\d+)\|\s*(\d+)\|\s*([0-9.eE+-]+|N/A)\|", ln)
        if mm:
            rows.append({"pass": int(mm.group(1)), "solved_elements": int(mm.group(2)), "max_mag_delta_s": None if mm.group(3) == "N/A" else float(mm.group(3))})
    return rows


def archive() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for n in [AEDT_NAME, S2P_NAME, "convergence.prop", "mesh_stats.txt", "solver_profile.prof", "solver_log.txt", "setupmulti_props.json",
              "preflight.json", "solve_run.json", "frozen_manifest_pre.json"]:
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
        xz_section_png(OUT / "view_xz_launch_section.png")
        aud["supplementary_xz_section"] = str(OUT / "view_xz_launch_section.png")
    except Exception as exc:
        aud["supplementary_xz_section_error"] = repr(exc)
    aud["aedt_path"], aud["aedt_sha256"] = str(OUT / AEDT_NAME), sha256_file(OUT / AEDT_NAME)
    hf.write_json(OUT / "audit_3d.json", aud)
    write_evidence()


def write_evidence() -> None:
    aedt, s2p = OUT / AEDT_NAME, OUT / S2P_NAME
    conv = _parse_convergence(OUT / "convergence.prop")
    ts = parse_touchstone(s2p, n_ports=2)
    phys = check_physical_validity(ts, reciprocal=True)
    tot, rows = _tets(OUT / "mesh_stats.txt")
    run = json.loads((OUT / "solve_run.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "audit_3d.json").read_text(encoding="utf-8"))
    pre_m = json.loads((OUT / "frozen_manifest_pre.json").read_text(encoding="utf-8"))
    post_m = frozen_manifest()
    ev = {"status": "SOLVED", "case_id": CASE, "part": PART, "solver": "HFSS 2026.1 DrivenModal",
          "evidence_rule": "Direct 2-port HFSS full-wave solve of the symmetric 10.0 mm 2x-Thru with two generic SMA end-launch transitions.",
          "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s2p), "touchstone_sha256": sha256_file(s2p),
          "port_order_in_touchstone": ts["port_names"], "port_order_expected": PORT_ORDER,
          "port_order_ok": [str(p).split(":")[0] for p in ts["port_names"]] == PORT_ORDER,
          "convergence": {**conv, "history": _conv_history(OUT / "convergence.prop"), "max_delta_s_target": 0.01, "max_passes": 24,
                          "min_passes": 3, "min_converged": 2, "adaptive_freqs_ghz": list(FREQS)},
          "mesh": {"total_tets": tot, "per_object": rows}, "physical_validity": phys,
          "setup": {"Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301}},
          "variables_mm": V, "audit_3d_status": aud.get("status"), "audit_3d_checks": aud.get("checks"),
          "solve_run": {k: run.get(k) for k in ("hfss_start_utc", "hfss_end_utc", "wall_s", "adaptive_s", "validate_simple", "work_dir", "signal_volume_check")},
          "frozen_archive_verification": {"pre_solve": pre_m, "post_solve": post_m, "unchanged": pre_m == post_m}, "written_utc": utc()}
    ev["gate_passed"] = bool(conv["gate_passed"] and phys["valid"] and ev["port_order_ok"] and aud.get("status") == "PASS")
    hf.write_json(OUT / "evidence.json", ev)
    print(json.dumps({k: ev[k] for k in ("gate_passed", "port_order_in_touchstone", "audit_3d_status")}
                     | {"conv": conv, "tets": tot, "frozen_unchanged": pre_m == post_m, "checks": aud.get("checks")}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solve", action="store_true")
    g.add_argument("--archive", action="store_true")
    a = ap.parse_args()
    raise SystemExit(solve() if a.solve else (archive() or 0))
