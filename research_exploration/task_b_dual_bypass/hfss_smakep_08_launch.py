"""Pre-tape-out Turn 5: single QYMW SMAKEP-TB (0.8 mm narrow-slot variant) edge launch + 50-ohm microstrip, ONE HFSS 2026.1 solve.

P1_SMA: wave port on PTFE outer end face (x=-coax_L), 50 ohm, deembed 0.
P2_uStrip: microstrip wave port sheet (YZ, x=brd_L), 50 ohm renormalized, deembed 7.0 mm -> reference plane x = FEED_MM = 5.0 mm.
All dimensions are AEDT design variables (no '$'); copper solve_inside=False, no PEC. Frozen archives are read only.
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

_m = re.search(r"^FEED_MM\s*=\s*([0-9.]+)", (HERE / "core3_layout.py").read_text(encoding="utf-8"), re.M)
FEED_MM = float(_m.group(1))
from rf_agent.evidence_reliability import _parse_convergence, check_physical_validity, parse_touchstone, sha256_file  # noqa: E402
from tools.hfss import hfss_common as hf  # noqa: E402

CASE = "smakep_08_launch"
PART = ("QYMW SMAKEP-TB (0.8 mm narrow-slot variant extrapolated from 1.6 mm datasheet drawing; "
        "confirm official 0.8 mm vendor drawing before Gerber release)")
OUT_BASE = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass"
OUT = OUT_BASE / "tapeout_smakep_08_launch"
WORK = Path(r"D:\Users\admin\Desktop\com\srf\rexp\tb_bp\smakep08")
AEDT_NAME, S2P_NAME, SETUP = f"{CASE}.aedt", f"{CASE}.s2p", "SetupMulti"
FREQS = (2.8, 3.5, 4.2)
PORT_ORDER = ["P1_SMA", "P2_uStrip"]
SUB_NAME, SUB_ER, SUB_TAND = "RO4350B", 3.66, 0.0037
PTFE_NAME, PTFE_ER, PTFE_TAND = "PTFE_SMA", 2.1, 0.0002
PTFE_OBJ = "PTFE_Coax"

V = {"brd_L": 12.0, "brd_W": 20.0, "w50": 1.7, "sub_h": 0.762, "cu_t": 0.035,
     "pad_L": 4.5, "pad_y0": 2.35, "pad_y1": 4.0, "via_r": 0.3, "via_x1": 1.5, "via_x2": 3.2, "via_y": 3.1,
     "pin_d": 0.9, "pin_L": 4.0, "pin_embed": 0.01, "in_d": 1.27, "ptfe_d": 4.1, "shell_d": 5.5, "coax_L": 9.5,
     "fl_t": 1.5, "fl_w": 6.5, "leg_L": 4.0, "leg_y0": 2.35, "leg_w": 0.9, "leg_h": 1.1,
     "p2_w": 9.0, "p2_ztop": 4.0, "p2_deembed": 7.0}
ZAX = V["cu_t"] + V["pin_d"] / 2 - V["pin_embed"]          # 0.475 mm
ZAX_E = "(cu_t+pin_d/2-pin_embed)"
XA0, XA1 = -V["coax_L"], V["brd_L"]
AIR = {"y": 25.0, "z0": -20.0, "z1": 20.0}
ZG0, ZG1 = -V["sub_h"] - V["cu_t"], -V["sub_h"]           # bottom Ground z in [-0.797, -0.762]
FROZEN_DIRS = sorted(p for p in (OUT_BASE.parent / "task_b_r3").glob("*") if p.is_dir()) + \
    sorted(p for p in OUT_BASE.glob("hfss_*") if p.is_dir()) + sorted(p for p in OUT_BASE.glob("tapeout_resistor_*") if p.is_dir()) + \
    [OUT_BASE / "tapeout_sma_2xthru", OUT_BASE / "edge_tuning_verification"]
SPEC_NOTES = [
    "Ground: prompt line 'z in [-0.797, 0.0]' conflicts with its own later note and with a 0.762 mm dielectric; modelled as the 35 um "
    "bottom foil z in [-0.797, -0.762] (consistent with the stated 0.832 mm clamping slot and P2 bottom edge at z=-0.762).",
    "AirBox x faces flush with both port planes; Radiation on the 5 exterior AirBox faces not carrying a port sheet (x=-9.5, +/-y, +/-z). "
    "At x=-9.5 the P1 face belongs to PTFE_Coax (the coax bore is not part of AirBox); the x=12 AirBox face holding the P2_uStrip "
    "sheet is left at the default PEC outside the port aperture.",
    "P2_uStrip deembed +7.0 mm moves the reference plane inward to x=5.0 mm (FEED_MM); x in [4.5, 12] is uniform 50-ohm microstrip.",
    "Pin: 0.9 mm cylinder whose bottom dips 10 um into the trace copper (z_coax=0.475) for volumetric contact, x in [0, 4.0].",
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
    inner = math.pi * (V["in_d"] / 2) ** 2 * V["coax_L"]
    r, hh = V["pin_d"] / 2, V["pin_embed"]
    seg = r * r * math.acos((r - hh) / r) - (r - hh) * math.sqrt(2 * r * hh - hh * hh)   # pin/trace overlap segment
    pin = (math.pi * r * r - seg) * V["pin_L"]
    return trace + inner + pin


def _face_center(f):
    c = f.center
    if not isinstance(c, (list, tuple)) or len(c) != 3:
        pts = [v.position for v in f.vertices]
        c = [sum(float(q[i]) for q in pts) / len(pts) for i in range(3)] if pts else [1e9] * 3
    return [float(v) for v in c]


def build(app) -> dict:
    m = app.modeler
    rec: dict = {}
    for k, v in V.items():
        app[k] = f"{v:g}mm"
    from rf_agent.devices_v4.parametric_hfss_v4 import ensure_material_v4
    ensure_material_v4(app, SUB_NAME, SUB_ER, SUB_TAND)
    ensure_material_v4(app, PTFE_NAME, PTFE_ER, PTFE_TAND)
    m.create_box([0, "-brd_W/2", "-sub_h"], ["brd_L", "brd_W", "sub_h"], name="Substrate", material=SUB_NAME)
    m.create_box([0, "-brd_W/2", "-sub_h-cu_t"], ["brd_L", "brd_W", "cu_t"], name="Ground", material="copper")
    m.create_box([0, "-w50/2", 0], ["brd_L", "w50", "cu_t"], name="SignalPath", material="copper")
    gnd, vias = [], []
    for tag in ("p", "n"):
        y0 = "pad_y0" if tag == "p" else "-pad_y1"
        gnd.append(m.create_box([0, y0, 0], ["pad_L", "pad_y1-pad_y0", "cu_t"], name=f"CPW_Pad{tag}", material="copper").name)
        yl = "leg_y0" if tag == "p" else "-leg_y0-leg_w"
        gnd.append(m.create_box([0, yl, "cu_t"], ["leg_L", "leg_w", "leg_h"], name=f"Leg_Top{tag}", material="copper").name)
        gnd.append(m.create_box([0, yl, "-sub_h-cu_t-leg_h"], ["leg_L", "leg_w", "leg_h"], name=f"Leg_Bot{tag}", material="copper").name)
        yv = "via_y" if tag == "p" else "-via_y"
        for i, xv in enumerate(("via_x1", "via_x2"), 1):
            vias.append(m.create_cylinder("Z", [xv, yv, "-sub_h"], "via_r", "sub_h", name=f"Via_{tag}{i}", material="copper").name)
    gnd.append(m.create_cylinder("X", ["-coax_L", 0, ZAX_E], "shell_d/2", "coax_L-fl_t", name="SMA_Shell", material="copper").name)
    gnd.append(m.create_box(["-fl_t", "-fl_w/2", f"{ZAX_E}-fl_w/2"], ["fl_t", "fl_w", "fl_w"], name="SMA_Flange", material="copper").name)
    m.create_cylinder("X", ["-coax_L", 0, ZAX_E], "ptfe_d/2", "coax_L", name=PTFE_OBJ, material=PTFE_NAME)
    inn = m.create_cylinder("X", ["-coax_L", 0, ZAX_E], "in_d/2", "coax_L", name="SMA_Inner", material="copper").name
    pin = m.create_cylinder("X", [0, 0, ZAX_E], "pin_d/2", "pin_L", name="SMA_Pin", material="copper").name
    if not m.subtract("Substrate", vias, keep_originals=True):
        raise RuntimeError("subtract vias from substrate failed")
    if not m.subtract(PTFE_OBJ, [inn], keep_originals=True):
        raise RuntimeError("subtract inner from PTFE failed")
    if not m.unite(["SignalPath", inn, pin]):
        raise RuntimeError("unite SignalPath failed")
    if not m.unite(["Ground", *vias, *gnd]):
        raise RuntimeError("unite Ground failed")
    bore = m.create_cylinder("X", ["-coax_L", 0, ZAX_E], "ptfe_d/2", "coax_L", name="Bore", material="vacuum").name
    if not m.subtract("Ground", [bore], keep_originals=False):
        raise RuntimeError("bore shell/flange failed")
    for n in ("SignalPath", "Ground"):
        m[n].solve_inside = False
    m[PTFE_OBJ].solve_inside = True
    air = m.create_box([XA0, -AIR["y"], AIR["z0"]], [XA1 - XA0, 2 * AIR["y"], AIR["z1"] - AIR["z0"]], name="AirBox", material="vacuum")
    if not m.subtract(air.name, ["Substrate", "Ground", "SignalPath", PTFE_OBJ], keep_originals=True):
        raise RuntimeError("airbox subtract failed")
    rad_planes = [(0, XA0), (1, -AIR["y"]), (1, AIR["y"]), (2, AIR["z0"]), (2, AIR["z1"])]
    rad, xend = [], []
    for f in m["AirBox"].faces:
        c = _face_center(f)
        if any(abs(c[a] - p) < 1e-4 for a, p in rad_planes):
            rad.append(int(f.id))
        if abs(c[0] - XA1) < 1e-4:
            xend.append(int(f.id))
    if len(rad) != 5:
        raise RuntimeError(f"expected 5 non-port airbox faces, got {rad}")
    if not app.assign_radiation_boundary_to_faces(rad, name="Radiation"):
        raise RuntimeError("radiation failed")
    rec["airbox_mm"] = [XA0, -AIR["y"], AIR["z0"], XA1, AIR["y"], AIR["z1"]]
    rec["radiation_faces"], rec["airbox_xmax_face_not_radiation"] = rad, xend
    ports = {}
    rmid = (V["in_d"] + V["ptfe_d"]) / 4
    fid = m.get_faceid_from_position([XA0, 0.0, ZAX + rmid], assignment=PTFE_OBJ, units="mm")
    il1 = [[XA0, 0.0, ZAX + V["in_d"] / 2], [XA0, 0.0, ZAX + V["ptfe_d"] / 2]]
    if not app.wave_port(int(fid), integration_line=il1, impedance=50, name="P1_SMA", renormalize=True, deembed=0):
        raise RuntimeError("wave port P1_SMA failed")
    ports["P1_SMA"] = {"face_id": int(fid), "object": PTFE_OBJ, "x_mm": XA0, "integration_line_mm": il1, "impedance_ohm": 50.0, "deembed_mm": 0.0}
    ok_bb = lambda b: abs(b[1] + 4.5) < 1e-6 and abs(b[4] - 4.5) < 1e-6 and abs(b[2] + 0.762) < 1e-6 and abs(b[5] - 4.0) < 1e-6
    sh = m.create_rectangle("YZ", ["brd_L", "-p2_w/2", "-sub_h"], ["p2_w", "p2_ztop+sub_h"], name="P2_Sheet")
    bb = [float(v) for v in sh.bounding_box]
    if not ok_bb(bb):
        m.delete("P2_Sheet")
        sh = m.create_rectangle("YZ", ["brd_L", "-p2_w/2", "-sub_h"], ["p2_ztop+sub_h", "p2_w"], name="P2_Sheet")
        bb = [float(v) for v in sh.bounding_box]
        if not ok_bb(bb):
            raise RuntimeError(f"P2 sheet bbox wrong {bb}")
    il2 = [[XA1, 0.0, -V["sub_h"]], [XA1, 0.0, 0.0]]
    if not app.wave_port(sh.name, integration_line=il2, impedance=50, name="P2_uStrip", renormalize=True, deembed=V["p2_deembed"]):
        raise RuntimeError("wave port P2_uStrip failed")
    ports["P2_uStrip"] = {"sheet": sh.name, "sheet_bbox_mm": [round(v, 6) for v in bb], "x_mm": XA1, "integration_line_mm": il2,
                          "impedance_ohm": 50.0, "deembed_mm": V["p2_deembed"], "reference_plane_x_mm": XA1 - V["p2_deembed"]}
    rec["ports"] = ports
    for n in m.object_names:
        o = m[n]
        if str(o.object_type).lower() == "solid" and str(o.material_name).lower() == "copper" and o.solve_inside:
            o.solve_inside = False
    vol, ve = float(m["SignalPath"].volume), expected_signal_volume()
    rec["signal_volume_check"] = {"aedt_mm3": round(vol, 6), "expected_mm3": round(ve, 6), "rel_err": abs(vol - ve) / ve}
    if abs(vol - ve) / ve > 3e-3:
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
        app = hf.launch_hfss("TBBP_smakep08")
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
        hf.write_json(WORK / "preflight.json", {"part": PART, "variables_mm": V, "z_coax_mm": ZAX, "spec_notes": SPEC_NOTES, **rec})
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
        run["port_zo_adaptive"] = port_zo_solution_data(app)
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


def port_zo_solution_data(app) -> dict:
    out = {}
    for p in PORT_ORDER:
        try:
            ex = [f"re(Zo({p}:1))", f"im(Zo({p}:1))"]
            sd = app.post.get_solution_data(expressions=ex, setup_sweep_name=f"{SETUP} : Sweep1", report_category="Modal Solution Data")
            fr = [float(f) for f in sd.primary_sweep_values]
            vals = {}
            for e in ex:
                try:
                    vals[e] = [float(v) for v in sd.get_expression_data(e)[1]]
                except Exception:
                    vals[e] = [float(v) for v in sd.data_real(e)]
            pick = {}
            for f0 in FREQS:
                i = min(range(len(fr)), key=lambda k: abs(fr[k] - f0))
                pick[f"{f0:g}"] = {"f_ghz": fr[i], "Zo_re": vals[ex[0]][i], "Zo_im": vals[ex[1]][i]}
            out[p] = pick
        except Exception as exc:
            out[p] = {"error": repr(exc)}
    return out


def parse_gamma_zo(path: Path) -> list:
    """Per-frequency HFSS port Gamma and Zo comment lines from export_touchstone(gamma_impedance_comments=True)."""
    rows, cur = [], None
    num = lambda t: [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", t)]
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if not s.startswith("!"):
            vals = s.split()
            try:
                cur = {"f_raw": float(vals[0])}
                rows.append(cur)
            except ValueError:
                pass
            continue
        if cur is None:
            continue
        mg = re.match(r"!\s*Gamma\s*!?(.*)", s, re.I)
        mz = re.match(r"!\s*Port\s*Impedance\s*!?(.*)", s, re.I)
        if mg:
            cur.setdefault("gamma", []).extend(num(mg.group(1)))
        elif mz:
            cur.setdefault("zo", []).extend(num(mz.group(1)))
        elif "gamma" in cur and "zo" not in cur and len(cur["gamma"]) < 4:
            cur["gamma"].extend(num(s[1:]))
        elif "zo" in cur and len(cur["zo"]) < 4:
            cur["zo"].extend(num(s[1:]))
    return rows

def audit_in_session(app, rec) -> dict:
    m = app.modeler
    solids = sorted(str(n) for n in m.solid_names)
    mats = {n: str(m[n].material_name) for n in solids}
    cu = {n: bool(m[n].solve_inside) for n in solids if mats[n].lower() == "copper"}
    pec = [n for n in solids if mats[n].lower() == "pec"]
    proj_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
    des_vars = {str(k): str(v.expression if hasattr(v, "expression") else v) for k, v in app.variable_manager.design_variables.items()}
    bnds = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]
    wports = sorted(b["name"] for b in bnds if "port" in b["type"].lower())
    rad = [b for b in bnds if "radiation" in b["type"].lower()]
    gv = lambda q: float(q.value) if hasattr(q, "value") else float(q)
    mat = {nm: {"er": gv(app.materials[nm].permittivity), "tand": gv(app.materials[nm].dielectric_loss_tangent)} for nm in (SUB_NAME, PTFE_NAME)}
    q = lambda p: sorted(str(x) for x in (m.get_bodynames_from_position(p, units="mm") or []))
    t = V["cu_t"]
    yl = V["leg_y0"] + V["leg_w"] / 2
    probes = {
        "pin_center": q([2.0, 0, ZAX]), "pin_embed_in_trace": q([2.0, 0, t - 0.004]), "trace_below_pin": q([2.0, 0, t / 2]),
        "beyond_pin_tip_air_above_trace": q([4.05, 0, ZAX]), "trace_at_ref_plane": q([5.0, 0, t / 2]),
        "inner_conductor_mid": q([-5.0, 0, ZAX]), "ptfe_annulus_mid": q([-5.0, 0, ZAX + (V["in_d"] + V["ptfe_d"]) / 4]),
        "ptfe_in_flange_bore": q([-0.75, 0, ZAX + 1.5]), "shell_wall_mid": q([-5.0, 0, ZAX + (V["ptfe_d"] + V["shell_d"]) / 4]),
        "flange_corner": q([-0.75, 3.0, ZAX + 3.0]), "flange_bottom_below_board": q([-0.75, 0, ZAX - 3.0]),
        "leg_top_center": q([2.0, yl, t + V["leg_h"] / 2]), "leg_top_neg_center": q([2.0, -yl, t + V["leg_h"] / 2]),
        "pad_below_leg_top": q([2.0, yl, t / 2]), "leg_bot_center": q([2.0, yl, ZG0 - V["leg_h"] / 2]),
        "ground_above_leg_bot": q([2.0, yl, (ZG0 + ZG1) / 2]), "slot_substrate_mid": q([2.0, yl, -V["sub_h"] / 2]),
        "via_mid": q([V["via_x1"], V["via_y"], -V["sub_h"] / 2]), "via2_neg_mid": q([V["via_x2"], -V["via_y"], -V["sub_h"] / 2]),
        "cpw_gap_air": q([2.0, 1.6, t / 2]), "leg_gap_air_between_legs": q([2.0, 1.6, 0.6]),
    }
    S, G, P, B = "SignalPath", "Ground", PTFE_OBJ, "Substrate"
    want = {"pin_center": S, "pin_embed_in_trace": S, "trace_below_pin": S, "trace_at_ref_plane": S, "inner_conductor_mid": S,
            "ptfe_annulus_mid": P, "ptfe_in_flange_bore": P, "shell_wall_mid": G, "flange_corner": G, "flange_bottom_below_board": G,
            "leg_top_center": G, "leg_top_neg_center": G, "pad_below_leg_top": G, "leg_bot_center": G, "ground_above_leg_bot": G,
            "slot_substrate_mid": B, "via_mid": G, "via2_neg_mid": G}
    probe_fail = [k for k in want if want[k] not in probes[k]]
    if S in probes["beyond_pin_tip_air_above_trace"]:
        probe_fail.append("beyond_pin_tip_air_above_trace")
    for k in ("cpw_gap_air", "leg_gap_air_between_legs"):
        if {S, G} & set(probes[k]):
            probe_fail.append(k)
    if S in probes["ptfe_annulus_mid"] or G in probes["ptfe_annulus_mid"]:
        probe_fail.append("ptfe_annulus_mid_conductor")
    bbox = {n: [round(float(v), 5) for v in m[n].bounding_box] for n in ("SignalPath", "Ground", "Substrate", PTFE_OBJ, "AirBox", "P2_Sheet")}
    slot = {"leg_top_bottom_z": t, "leg_bot_top_z": ZG0, "slot_gap_mm": round(t - ZG0, 6), "leg_inner_spacing_mm": 2 * V["leg_y0"],
            "z_coax_mm": ZAX, "pin_embed_mm": V["pin_embed"], "flange_z_range_mm": [ZAX - V["fl_w"] / 2, ZAX + V["fl_w"] / 2]}
    views = export_views(app)
    checks = {
        "units_mm": str(m.model_units) == "mm",
        "copper_solve_inside_false": bool(cu) and not any(cu.values()),
        "no_pec_solids": not pec,
        "no_dollar_or_project_vars": not proj_vars and not any(k.startswith("$") for k in des_vars),
        "launch_dims_are_design_vars": all(k in des_vars for k in V),
        "two_wave_ports_P1_SMA_P2_uStrip": wports == PORT_ORDER,
        "radiation_boundary_5_nonport_faces": len(rad) == 1 and len(rec["radiation_faces"]) == 5,
        "RO4350B_er3p66_tand0p0037": abs(mat[SUB_NAME]["er"] - SUB_ER) < 1e-9 and abs(mat[SUB_NAME]["tand"] - SUB_TAND) < 1e-12,
        "PTFE_er2p1_tand0p0002": abs(mat[PTFE_NAME]["er"] - PTFE_ER) < 1e-9 and abs(mat[PTFE_NAME]["tand"] - PTFE_TAND) < 1e-12,
        "PTFE_solve_inside_true": bool(m[PTFE_OBJ].solve_inside),
        "substrate_material": mats.get("Substrate") == SUB_NAME,
        "stackup_z": abs(bbox["Substrate"][2] + 0.762) < 1e-4 and abs(bbox["Substrate"][5]) < 1e-4,
        "slot_gap_0p832": abs(slot["slot_gap_mm"] - 0.832) < 1e-9,
        "p2_sheet_bbox": abs(bbox["P2_Sheet"][2] + 0.762) < 1e-4 and abs(bbox["P2_Sheet"][5] - 4.0) < 1e-4 and abs(bbox["P2_Sheet"][4] - 4.5) < 1e-4,
        "airbox_x_flush_ports": abs(bbox["AirBox"][0] - XA0) < 1e-4 and abs(bbox["AirBox"][3] - XA1) < 1e-4,
        "signal_volume_union_ok": rec["signal_volume_check"]["rel_err"] < 3e-3,
        "single_body_unions": not any(n.startswith(("SMA_", "CPW_", "Via_", "Leg_")) for n in solids),
        "contact_probes_ok": not probe_fail,
        "views_ok": all(v.get("ok") for v in views),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "audited_utc": utc(), "part": PART,
            "audit_mode": "in-session (same AEDT session as solve, after save)", "units": str(m.model_units), "spec_notes": SPEC_NOTES,
            "solid_materials": mats, "copper_solve_inside": cu, "pec_solids": pec, "project_vars": proj_vars, "design_vars": des_vars,
            "materials": mat, "boundaries": bnds, "ports_preflight": rec["ports"], "radiation_faces": rec["radiation_faces"],
            "airbox_xmax_face_not_radiation": rec["airbox_xmax_face_not_radiation"], "bounding_boxes_mm": bbox, "probes": probes,
            "probe_failures": probe_fail, "slot_geometry": slot, "signal_volume_check": rec["signal_volume_check"], "views": views}


def export_views(app) -> list:
    m = app.modeler
    tmp = WORK / "_views"
    tmp.mkdir(exist_ok=True)
    for n, col, tr in (("Ground", (190, 120, 60), 0.55), ("SignalPath", (230, 160, 30), 0.0), (PTFE_OBJ, (240, 240, 240), 0.7),
                       ("Substrate", (120, 190, 120), 0.65)):
        try:
            m[n].color = col
            m[n].transparency = tr
        except Exception:
            pass
    try:
        model = app.post.get_model_plotter_geometries(plot_air_objects=False, generate_mesh=False)
    except Exception as exc:
        return [{"tag": "all", "ok": False, "error": repr(exc)}]
    specs = [("iso", (9.0, -13.0, 9.0), (0.0, 0.0, 0.0), (0, 0, 1), 7.0, "iso: coax, flange, pin on trace, CPW pads, legs, vias"),
             ("xz_launch", (-2.5, -60.0, 0.0), (-2.5, 0.0, 0.0), (0, 0, 1), 5.0, "XZ side: coax, pin on trace, 0.832mm slot legs, vias, flange"),
             ("end", (-60.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0, 0, 1), 4.2, "end-on looking +X: 4.7mm leg spacing, 0.832mm slot"),
             ("end_board_side", (60.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0, 0, 1), 4.2, "end-on looking -X from board: legs, slot, pin, flange")]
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
            pl.add_text(f"{CASE} SMAKEP-TB 0.8mm (extrapolated) {tag}: {txt}", font_size=8)
            pl.show(auto_close=True, screenshot=str(out))
            r["ok"] = out.is_file() and out.stat().st_size > 512
            r["path_work"] = str(out)
        except Exception as exc:
            r["ok"], r["error"] = False, repr(exc)
        views.append(r)
    return views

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


def port_solve_check(gz: list, sd: dict | None) -> dict:
    out = {"source": "HFSS export_touchstone gamma_impedance_comments (Sweep1) + Modal Solution Data Zo", "at_adaptive_freqs": {}}
    ok = bool(gz)
    scale = 1e-9 if gz and max(r["f_raw"] for r in gz) > 1e6 else 1.0
    for f0 in FREQS:
        d = {}
        good = False
        if gz:
            r = min(gz, key=lambda rr: abs(rr["f_raw"] * scale - f0))
            zo, ga = r.get("zo", []), r.get("gamma", [])
            d["f_ghz"] = r["f_raw"] * scale
            d["gamma_raw"], d["zo_raw"] = ga, zo
            if len(zo) >= 4:
                d["Zo_P1_SMA_ohm"], d["Zo_P2_uStrip_ohm"] = [zo[0], zo[1]], [zo[2], zo[3]]
            if len(ga) >= 4:
                d["gamma_P1"], d["gamma_P2"] = [ga[0], ga[1]], [ga[2], ga[3]]
            good = len(zo) >= 4 and all(math.isfinite(v) for v in zo[:4]) and 20 < zo[0] < 100 and 20 < zo[2] < 100 and \
                len(ga) >= 4 and ga[1] > 0 and ga[3] > 0
        d["ok"] = bool(good)
        ok = ok and good
        out["at_adaptive_freqs"][f"{f0:g}"] = d
    out["solution_data_Zo"] = sd
    out["ok"] = bool(ok)
    return out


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
    gz = parse_gamma_zo(s2p)
    pchk = port_solve_check(gz, run.get("port_zo_adaptive"))
    aud["wave_port_solve_check"] = pchk
    aud.setdefault("checks", {})["both_wave_ports_solved_cleanly"] = bool(pchk["ok"])
    aud["status"] = "PASS" if all(aud["checks"].values()) else "FAIL"
    hf.write_json(OUT / "audit_3d.json", aud)
    ev = {"status": "SOLVED", "case_id": CASE, "part": PART, "solver": "HFSS 2026.1 DrivenModal",
          "evidence_rule": "Direct 2-port HFSS full-wave solve: SMA coax wave port P1_SMA -> SMAKEP-TB 0.8 mm launch -> 50-ohm microstrip "
                           "wave port P2_uStrip (deembed 7.0 mm, ref plane x=5.0 mm). No 2x-Thru surrogate.",
          "model_path": str(aedt), "model_sha256": sha256_file(aedt), "touchstone_path": str(s2p), "touchstone_sha256": sha256_file(s2p),
          "port_order_in_touchstone": ts["port_names"], "port_order_expected": PORT_ORDER,
          "port_order_ok": [str(p).split(":")[0] for p in ts["port_names"]] == PORT_ORDER,
          "convergence": {**conv, "history": _conv_history(OUT / "convergence.prop"), "max_delta_s_target": 0.01, "max_passes": 24,
                          "min_passes": 3, "min_converged": 2, "adaptive_freqs_ghz": list(FREQS)},
          "mesh": {"total_tets": tot, "per_object": rows}, "physical_validity": phys, "wave_port_solve_check": pchk,
          "setup": {"Sweep1": {"type": "Interpolating", "start_ghz": 2.0, "stop_ghz": 5.0, "points": 301}},
          "variables_mm": V, "z_coax_mm": ZAX, "feed_mm_core3_layout": FEED_MM, "spec_notes": SPEC_NOTES,
          "audit_3d_status": aud.get("status"), "audit_3d_checks": aud.get("checks"),
          "solve_run": {k: run.get(k) for k in ("hfss_start_utc", "hfss_end_utc", "wall_s", "adaptive_s", "validate_simple", "work_dir", "signal_volume_check")},
          "frozen_archive_verification": {"pre_solve": pre_m, "post_solve": post_m, "unchanged": pre_m == post_m}, "written_utc": utc()}
    ev["gate_passed"] = bool(conv["gate_passed"] and phys["valid"] and ev["port_order_ok"] and aud.get("status") == "PASS")
    hf.write_json(OUT / "evidence.json", ev)
    print(json.dumps({k: ev[k] for k in ("gate_passed", "port_order_in_touchstone", "audit_3d_status")}
                     | {"conv": conv, "tets": tot, "frozen_unchanged": pre_m == post_m, "checks": aud.get("checks"),
                        "probe_failures": aud.get("probe_failures"), "ports": pchk}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solve", action="store_true")
    g.add_argument("--archive", action="store_true")
    a = ap.parse_args()
    raise SystemExit(solve() if a.solve else (archive() or 0))
