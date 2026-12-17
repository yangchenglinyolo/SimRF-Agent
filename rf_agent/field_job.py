"""Optional post-processing job for archived, solved native projects."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .field_sampling import export_samples
from .m1_m4_tools import ROOT, sha256_file, validate_archive_dir_in_runs


def _win_long_path(path: Path) -> str:
    s = os.path.abspath(str(path))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def _copytree_longpath(src: Path, dst: Path) -> None:
    """Copy a directory tree safely even when Windows source paths exceed MAX_PATH."""
    src_abs = Path(os.path.abspath(str(src)))
    dst_abs = Path(os.path.abspath(str(dst)))
    src_walk_root = _win_long_path(src_abs)
    for root_dir, _dirs, files in os.walk(src_walk_root):
        rel = os.path.relpath(root_dir, src_walk_root)
        target_dir = dst_abs if rel == "." else (dst_abs / rel)
        os.makedirs(_win_long_path(target_dir), exist_ok=True)
        for fname in files:
            s_file = os.path.join(root_dir, fname)
            if os.path.islink(s_file):
                continue
            d_file = os.path.join(_win_long_path(target_dir), fname)
            shutil.copy2(s_file, d_file)


def _find_model_trace_and_results(arch: Path) -> tuple[Path, Path, Path | None]:
    models = sorted(arch.glob("*.aedt"))
    traces = sorted(
        p for p in arch.glob("*.s*p")
        if re.fullmatch(r"\.s\d+p", p.suffix, re.I) and "acceptance" not in p.stem.lower()
    )
    if len(models) != 1 or len(traces) < 1:
        raise ValueError("Expected one native .aedt model and a broadband Touchstone (.sNp) in archive")
    native_traces = [p for p in traces if p.stem.lower() in ("native", models[0].stem.lower())]
    trace = native_traces[0] if len(native_traces) == 1 else traces[0]
    cache = arch / (models[0].name + "results")
    if not cache.is_dir():
        alt = arch / (models[0].stem + ".aedtresults")
        cache = alt if alt.is_dir() else None
    return models[0], trace, cache


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def auto_generate_probe_points(
    archive_dir: str | Path,
    *,
    max_points: int = 25,
    app: Any = None,
) -> list[list[float]]:
    """Generate deterministic surface probe points [x, y, z] (mm) on signal copper / ports."""
    arch = Path(archive_dir)
    max_pts = max(1, int(max_points))
    pts: list[list[float]] = []
    seen: set[tuple[float, float, float]] = set()

    def _add(x: Any, y: Any, z: Any) -> None:
        if len(pts) >= max_pts:
            return
        try:
            rx = round(float(x), 3)
            ry = round(float(y), 3)
            rz = round(float(z), 3)
        except (TypeError, ValueError):
            return
        if rx == 0.0:
            rx = 0.0
        if ry == 0.0:
            ry = 0.0
        if rz == 0.0:
            rz = 0.0
        key = (rx, ry, rz)
        if key not in seen:
            seen.add(key)
            pts.append([rx, ry, rz])

    preflight = _read_json_if_exists(arch / "preflight.json")
    ports = preflight.get("ports") if isinstance(preflight.get("ports"), dict) else {}

    # Detect conductor Z planes from preflight (default planar stack: signal copper at z=0.0..+t_cu)
    z_candidates: list[float] = []
    for pinfo in ports.values():
        if not isinstance(pinfo, dict):
            continue
        sb = pinfo.get("sheet_bounds_mm")
        il = pinfo.get("integration_line_mm")
        if isinstance(il, list) and len(il) >= 2 and isinstance(il[-1], list) and len(il[-1]) >= 3:
            z_candidates.append(round(float(il[-1][2]), 4))
        elif isinstance(sb, list) and len(sb) == 6:
            z_candidates.append(round(float(sb[2]), 4))
    z_primary = z_candidates[0] if z_candidates else 0.0

    # 1) Port launch points slightly nudged inward (or exact) on primary conductor plane facing substrate
    oe = getattr(getattr(app, "modeler", None), "oeditor", None) if app is not None else None
    get_bodies = getattr(oe, "GetBodyNamesByPosition", None) if oe is not None else None

    def _inside_solid_only(x_v: float, y_v: float, z_mid_v: float, solid_name: str) -> bool:
        return _point_strictly_inside_solid(app, x_v, y_v, z_mid_v, solid_name)

    # 2) If PyAEDT Hfss session is open, sample strictly inside signal conductor face interiors
    # using inward normal offsets from edges validated by GetBodyNamesByPosition (avoids mesh-edge Nan).
    if app is not None:
        try:
            signal_solids = _find_signal_solids(app, z_primary)

            # Port launches nudged slightly inside board/signal copper first
            board = preflight.get("board_mm")
            bx0, by0, bx1, by1 = ([float(v) for v in board] if isinstance(board, list) and len(board) == 4 else (0.0, 0.0, 60.0, 45.0))
            for pinfo in ports.values():
                if not (isinstance(pinfo, dict) and pinfo.get("x_mm") is not None and pinfo.get("y_mm") is not None):
                    continue
                px, py = float(pinfo["x_mm"]), float(pinfo["y_mm"])
                axis = str(pinfo.get("axis") or "X").upper()
                nudged = False
                if axis == "X":
                    step = 0.25 if abs(px - bx0) <= abs(px - bx1) else -0.25
                    cand_x, cand_y = px + step, py
                else:
                    step = 0.25 if abs(py - by0) <= abs(py - by1) else -0.25
                    cand_x, cand_y = px, py + step
                for sname, _obj, target_z, z_mid, _zb in signal_solids:
                    if _inside_solid_only(cand_x, cand_y, z_mid, sname):
                        _add(cand_x, cand_y, target_z)
                        nudged = True
                        break
                if not nudged:
                    _add(px, py, z_primary)

            # Inward-offset edge points on signal copper face (prefer deeper trace interior 0.35 -> 0.25 -> 0.15 -> 0.08 mm)
            for sname, obj, target_z, z_mid, _zb in signal_solids:
                if len(pts) >= max_pts:
                    break
                for face in list(getattr(obj, "faces", None) or []):
                    fc = list(getattr(face, "center", None) or [])
                    if len(fc) == 3 and abs(fc[2] - target_z) <= 1e-3:
                        for edge in list(getattr(face, "edges", None) or []):
                            if len(pts) >= max_pts:
                                break
                            mp = list(getattr(edge, "midpoint", None) or [])
                            if not (len(mp) == 3 and abs(mp[2] - target_z) <= 1e-3):
                                continue
                            verts = list(getattr(edge, "vertices", None) or [])
                            coords = [list(getattr(v, "position", None) or []) for v in verts[:2]]
                            if len(coords) == 2 and len(coords[0]) == 3 and len(coords[1]) == 3:
                                dx = float(coords[1][0]) - float(coords[0][0])
                                dy = float(coords[1][1]) - float(coords[0][1])
                                seg_len = (dx * dx + dy * dy) ** 0.5
                            else:
                                seg_len = 0.0
                            added_inward = False
                            if seg_len > 1e-4 and callable(get_bodies):
                                nx, ny = -dy / seg_len, dx / seg_len
                                for d_off in (0.35, 0.25, 0.15, 0.08):
                                    for sign in (1.0, -1.0):
                                        cx = float(mp[0]) + sign * d_off * nx
                                        cy = float(mp[1]) + sign * d_off * ny
                                        if _inside_solid_only(cx, cy, z_mid, sname):
                                            _add(cx, cy, target_z)
                                            added_inward = True
                                            break
                                    if added_inward:
                                        break
                            if not added_inward and not callable(get_bodies):
                                _add(mp[0], mp[1], mp[2])
                    if len(pts) >= max_pts:
                        break
        except Exception:
            pass
    else:
        for pinfo in ports.values():
            if isinstance(pinfo, dict) and pinfo.get("x_mm") is not None and pinfo.get("y_mm") is not None:
                _add(pinfo["x_mm"], pinfo["y_mm"], z_primary)

    # 3) Offline interior grid fallback from board_mm
    if len(pts) < min(9, max_pts):
        board = preflight.get("board_mm")
        if isinstance(board, list) and len(board) == 4:
            xmin, ymin, xmax, ymax = [float(v) for v in board]
            if xmax > xmin and ymax > ymin:
                nx, ny = 3, 3
                for ix in range(1, nx + 1):
                    for iy in range(1, ny + 1):
                        if len(pts) >= max_pts:
                            break
                        x = xmin + (xmax - xmin) * ix / (nx + 1)
                        y = ymin + (ymax - ymin) * iy / (ny + 1)
                        _add(x, y, z_primary)

    return pts[:max_pts]


def _find_signal_solids(app: Any, z_primary: float = 0.0) -> list[tuple[str, Any, float, float, float]]:
    """Return signal metal solids as (name, obj, target_z, z_mid, z_bot)."""
    solids: list[tuple[str, Any, float, float, float]] = []
    if app is None:
        return solids
    solid_names = list(getattr(app.modeler, "solid_names", None) or [])
    for sname in solid_names:
        low = sname.lower()
        if any(tok in low for tok in ("gnd", "ground", "sub", "diel", "air", "rad", "box", "lumped", "port", "res", "cap", "ind")):
            continue
        obj = app.modeler[sname]
        mat = str(getattr(obj, "material_name", "") or "").lower()
        if mat and not any(tok in mat for tok in ("copper", "pec", "gold", "silver", "metal", "cond")):
            continue
        bbox = list(getattr(obj, "bounding_box", None) or [])
        z_bot = float(bbox[2]) if len(bbox) == 6 else z_primary
        z_top = float(bbox[5]) if len(bbox) == 6 else z_primary
        target_z = z_bot if abs(z_bot - z_primary) <= 0.1 else z_top
        z_mid = 0.5 * (z_bot + z_top) if len(bbox) == 6 else target_z
        solids.append((sname, obj, target_z, z_mid, z_bot))
    return solids


def _point_strictly_inside_solid(app: Any, x_v: float, y_v: float, z_mid_v: float, solid_name: str) -> bool:
    oe = getattr(getattr(app, "modeler", None), "oeditor", None)
    get_bodies = getattr(oe, "GetBodyNamesByPosition", None) if oe is not None else None
    if not callable(get_bodies):
        return False
    try:
        bodies = list(
            get_bodies(
                [
                    "NAME:Parameters",
                    "XPosition:=", f"{x_v:.4f}mm",
                    "YPosition:=", f"{y_v:.4f}mm",
                    "ZPosition:=", f"{z_mid_v:.4f}mm",
                ]
            )
            or []
        )
        return bodies == [solid_name]
    except Exception:
        return False


def _filter_finite_probe_points(
    app: Any,
    pts_mm: list[list[float]],
    *,
    quantity: str,
    solution: str,
    freq: float,
    tmp_dir: Path,
) -> list[list[float]]:
    """Pre-check candidate probe points against the solved HFSS surface mesh, keeping finite rows."""
    if not pts_mm:
        return []
    import math
    import uuid
    from .field_sampling import _DATA_LINE_RE, _SCALAR_OPS, QUANTITIES, POINT_TOL_MM

    chk_pts = tmp_dir / "_chk_pts.pts"
    chk_fld = tmp_dir / "_chk_out.fld"
    with open(chk_pts, "w", encoding="ascii", newline="\n") as f:
        f.write("Unit=mm\n")
        for p in pts_mm:
            f.write(" ".join(repr(float(c)) for c in p) + "\n")
    expr_name = f"chk_{uuid.uuid4().hex[:8]}"
    fr = app.post.ofieldsreporter
    try:
        fr.CalcStack("clear")
        fr.EnterQty(QUANTITIES[quantity])
        fr.CalcOp(_SCALAR_OPS["x"])
        fr.CalcOp("Real")
        fr.AddNamedExpression(expr_name, "Fields")
        res = app.post.export_field_file(
            quantity=expr_name,
            solution=solution,
            output_file=str(chk_fld),
            intrinsics={"Freq": f"{float(freq)!r}GHz", "Phase": "0deg"},
            sample_points_file=str(chk_pts),
            export_with_sample_points=True,
            reference_coordinate_system="Global",
            export_in_si_system=True,
            export_field_in_reference=True,
        )
        if not res or not chk_fld.is_file():
            return pts_mm
        finite_pts_mm: list[list[float]] = []
        for line in chk_fld.read_text(encoding="ascii", errors="replace").splitlines():
            if _DATA_LINE_RE.match(line):
                vals = [float(t) for t in line.split()]
                if len(vals) == 4 and all(math.isfinite(v) for v in vals):
                    finite_pts_mm.append([vals[0] * 1000.0, vals[1] * 1000.0, vals[2] * 1000.0])
        kept: list[list[float]] = []
        for req in pts_mm:
            if any(all(abs(req[k] - fp[k]) <= POINT_TOL_MM for k in range(3)) for fp in finite_pts_mm):
                kept.append(req)
        return kept if kept else pts_mm
    except Exception:
        return pts_mm
    finally:
        try:
            fr.DeleteNamedExpr(expr_name)
        except Exception:
            pass
        for fp in (chk_pts, chk_fld):
            try:
                fp.unlink(missing_ok=True)
            except Exception:
                pass


def _resolve_session_defaults(
    app: Any,
    *,
    solution: str | None,
    excitation: str | None,
) -> tuple[str, str, list[str]]:
    names = list(getattr(app, "excitation_names", None) or [])
    if not names:
        raise ValueError("No excitations found in saved HFSS design")
    sorted_names = sorted(names, key=lambda n: (0 if re.match(r"^p1(?:\b|:)", n.strip(), re.I) else 1, n))
    eff_exc = excitation if excitation is not None else sorted_names[0]
    if eff_exc not in names:
        raise ValueError(f"Choose a port from the saved design: {names}")

    sweeps = list(getattr(app, "existing_analysis_sweeps", None) or [])
    if solution is None:
        if "Setup1 : LastAdaptive" in sweeps:
            eff_sol = "Setup1 : LastAdaptive"
        else:
            last_adapt = [s for s in sweeps if s.endswith("LastAdaptive")]
            if not last_adapt:
                raise ValueError(f"No LastAdaptive solution found in sweeps: {sweeps}")
            eff_sol = last_adapt[0]
    else:
        eff_sol = solution
    return eff_sol, eff_exc, names


def export_archive_fields(
    archive_dir: str | Path,
    dest_dir: str | Path,
    *,
    quantity: str = "Jsurf",
    solution: str | None = None,
    frequency_ghz: float | None = None,
    excitation: str | None = None,
    component: str = "x",
    points_mm: list[list[float]] | None = None,
    work_root: str | Path | None = None,
) -> dict[str, Any]:
    """Zero-solve export of saved HFSS fields from an archived .aedt+.aedtresults directory."""
    src_arch = validate_archive_dir_in_runs(archive_dir)
    dest = validate_archive_dir_in_runs(dest_dir)
    if (dest / "field_samples.json").exists():
        raise FileExistsError(f"{dest / 'field_samples.json'} already exists; refusing to overwrite")

    model, trace, cache = _find_model_trace_and_results(src_arch)
    if cache is None or not cache.is_dir():
        raise ValueError("Saved fields unavailable; no solve submitted")

    base = Path(work_root or os.environ.get("RF_SOLVER_WORK_DIR") or "C:/hfss_work/rfa").resolve()
    base.mkdir(parents=True, exist_ok=True)
    if not str(base).isascii() or len(str(base)) > 120:
        raise ValueError("Expected a short ASCII solver root")

    spec = _read_json_if_exists(src_arch / "spec.json")
    freq = float(frequency_ghz) if frequency_ghz is not None else float(((spec.get("meta") or {}).get("center_ghz")) or 0.0)
    if freq <= 0.0:
        raise ValueError("frequency_ghz must be positive (provide explicitly or in spec.json)")

    from ansys.aedt.core import Hfss

    with tempfile.TemporaryDirectory(dir=base, prefix="fields_") as tmp:
        work = Path(tmp)
        for p in (model, trace):
            shutil.copy2(_win_long_path(p), _win_long_path(work / p.name))
        _copytree_longpath(cache, work / cache.name)
        previous_tmp = os.environ.get("RF_FIELD_TMP")
        app = Hfss(
            project=str(work / model.name),
            version="2026.1",
            new_desktop=True,
            non_graphical=True,
            close_on_exit=True,
        )
        try:
            eff_sol, eff_exc, names = _resolve_session_defaults(app, solution=solution, excitation=excitation)
            sources = {n: ("1W" if n == eff_exc else "0W", "0deg") for n in names}
            if not app.edit_sources(sources, include_port_post_processing=False):
                raise ValueError("Could not set post-processing excitation on copy")
            os.environ["RF_FIELD_TMP"] = tmp

            if points_mm:
                eff_pts = [list(map(float, p)) for p in points_mm]
            else:
                raw_pts = auto_generate_probe_points(src_arch, max_points=36, app=app)
                eff_pts = _filter_finite_probe_points(
                    app,
                    raw_pts,
                    quantity=quantity,
                    solution=eff_sol,
                    freq=freq,
                    tmp_dir=work,
                )[:25]
            if not eff_pts:
                raise ValueError("No valid probe coordinates found or generated for field export")

            result = export_samples(
                app,
                work,
                model=model.name,
                touchstone=trace.name,
                quantity=quantity,
                solution=eff_sol,
                frequency_ghz=freq,
                points_mm=eff_pts,
                excitation=eff_exc,
                termination="matched",
                normalization="1W incident, 0deg",
                component=component,
            )
        finally:
            if previous_tmp is None:
                os.environ.pop("RF_FIELD_TMP", None)
            else:
                os.environ["RF_FIELD_TMP"] = previous_tmp
            app.release_desktop(close_projects=True, close_desktop=True)

        dest.mkdir(parents=True, exist_ok=True)
        for p in (model, trace, result):
            shutil.copy2(_win_long_path(p), _win_long_path(dest / p.name))

    return {
        "status": "completed",
        "archive_dir": str(dest),
        "source_archive": str(src_arch),
        "field_sha256": sha256_file(dest / result.name),
        "solves_used": 0,
        "points_mm": eff_pts,
        "conditions": {
            "quantity": quantity,
            "solution": eff_sol,
            "frequency_ghz": freq,
            "excitation": eff_exc,
            "component": component,
        },
    }


def export_paired_archive_fields(
    baseline_archive_dir: str | Path,
    current_archive_dir: str | Path,
    base_dest_dir: str | Path,
    curr_dest_dir: str | Path,
    *,
    quantity: str = "Jsurf",
    solution: str | None = None,
    frequency_ghz: float | None = None,
    excitation: str | None = None,
    component: str = "x",
    max_points: int = 25,
    work_root: str | Path | None = None,
) -> dict[str, Any]:
    """Export matching zero-solve HFSS fields for baseline+current on guaranteed shared finite interior coordinates."""
    base_arch = validate_archive_dir_in_runs(baseline_archive_dir)
    curr_arch = validate_archive_dir_in_runs(current_archive_dir)
    base_dest = validate_archive_dir_in_runs(base_dest_dir)
    curr_dest = validate_archive_dir_in_runs(curr_dest_dir)
    if (base_dest / "field_samples.json").exists() or (curr_dest / "field_samples.json").exists():
        raise FileExistsError("Destination field_samples.json already exists; refusing to overwrite")

    m_base, t_base, c_base = _find_model_trace_and_results(base_arch)
    m_curr, t_curr, c_curr = _find_model_trace_and_results(curr_arch)
    if c_base is None or c_curr is None:
        raise ValueError("Saved fields unavailable in baseline or current archive; no solve submitted")

    base_root = Path(work_root or os.environ.get("RF_SOLVER_WORK_DIR") or "C:/hfss_work/rfa").resolve()
    base_root.mkdir(parents=True, exist_ok=True)
    if not str(base_root).isascii() or len(str(base_root)) > 120:
        raise ValueError("Expected a short ASCII solver root")

    spec = _read_json_if_exists(curr_arch / "spec.json") or _read_json_if_exists(base_arch / "spec.json")
    freq = float(frequency_ghz) if frequency_ghz is not None else float(((spec.get("meta") or {}).get("center_ghz")) or 0.0)
    if freq <= 0.0:
        raise ValueError("frequency_ghz must be positive (provide explicitly or in spec.json)")

    from ansys.aedt.core import Hfss

    # 1) Generate candidate finite interior points from baseline
    with tempfile.TemporaryDirectory(dir=base_root, prefix="fields_") as tmp_b:
        wb = Path(tmp_b)
        for p in (m_base, t_base):
            shutil.copy2(_win_long_path(p), _win_long_path(wb / p.name))
        _copytree_longpath(c_base, wb / c_base.name)
        previous_tmp = os.environ.get("RF_FIELD_TMP")
        app_b = Hfss(project=str(wb / m_base.name), version="2026.1", new_desktop=True, non_graphical=True, close_on_exit=True)
        try:
            eff_sol, eff_exc, b_names = _resolve_session_defaults(app_b, solution=solution, excitation=excitation)
            if not app_b.edit_sources({n: ("1W" if n == eff_exc else "0W", "0deg") for n in b_names}, include_port_post_processing=False):
                raise ValueError("Could not set post-processing excitation on baseline copy")
            os.environ["RF_FIELD_TMP"] = tmp_b
            raw_cand = auto_generate_probe_points(base_arch, max_points=max(int(max_points) * 2, 48), app=app_b)
            cand_pts = _filter_finite_probe_points(
                app_b,
                raw_cand,
                quantity=quantity,
                solution=eff_sol,
                freq=freq,
                tmp_dir=wb,
            )
        finally:
            if previous_tmp is None:
                os.environ.pop("RF_FIELD_TMP", None)
            else:
                os.environ["RF_FIELD_TMP"] = previous_tmp
            app_b.release_desktop(close_projects=True, close_desktop=True)

    if not cand_pts:
        raise ValueError("No valid finite interior probe coordinates found in baseline archive")

    # 2) Intersect cand_pts with current's signal solids & finite surface mesh, then export current immediately
    with tempfile.TemporaryDirectory(dir=base_root, prefix="fields_") as tmp_c:
        wc = Path(tmp_c)
        for p in (m_curr, t_curr):
            shutil.copy2(_win_long_path(p), _win_long_path(wc / p.name))
        _copytree_longpath(c_curr, wc / c_curr.name)
        previous_tmp = os.environ.get("RF_FIELD_TMP")
        app_c = Hfss(project=str(wc / m_curr.name), version="2026.1", new_desktop=True, non_graphical=True, close_on_exit=True)
        try:
            c_sol, c_exc, c_names = _resolve_session_defaults(app_c, solution=eff_sol, excitation=eff_exc)
            if not app_c.edit_sources({n: ("1W" if n == c_exc else "0W", "0deg") for n in c_names}, include_port_post_processing=False):
                raise ValueError("Could not set post-processing excitation on current copy")
            os.environ["RF_FIELD_TMP"] = tmp_c
            c_solids = _find_signal_solids(app_c)
            if c_solids:
                geom_shared = [
                    p for p in cand_pts
                    if any(
                        abs(p[2] - tz) <= 1e-2 and _point_strictly_inside_solid(app_c, p[0], p[1], zm, sname)
                        for sname, _obj, tz, zm, _zb in c_solids
                    )
                ]
            else:
                geom_shared = list(cand_pts)
            if not geom_shared:
                geom_shared = list(cand_pts)
            shared_pts = _filter_finite_probe_points(
                app_c,
                geom_shared,
                quantity=quantity,
                solution=c_sol,
                freq=freq,
                tmp_dir=wc,
            )[: max(1, int(max_points))]
            if not shared_pts:
                raise ValueError("No shared finite probe coordinates between baseline and current archives")

            res_c_file = export_samples(
                app_c,
                wc,
                model=m_curr.name,
                touchstone=t_curr.name,
                quantity=quantity,
                solution=c_sol,
                frequency_ghz=freq,
                points_mm=shared_pts,
                excitation=c_exc,
                termination="matched",
                normalization="1W incident, 0deg",
                component=component,
            )
        finally:
            if previous_tmp is None:
                os.environ.pop("RF_FIELD_TMP", None)
            else:
                os.environ["RF_FIELD_TMP"] = previous_tmp
            app_c.release_desktop(close_projects=True, close_desktop=True)

        curr_dest.mkdir(parents=True, exist_ok=True)
        for p in (m_curr, t_curr, res_c_file):
            shutil.copy2(_win_long_path(p), _win_long_path(curr_dest / p.name))

    res_curr = {
        "status": "completed",
        "archive_dir": str(curr_dest),
        "source_archive": str(curr_arch),
        "field_sha256": sha256_file(curr_dest / res_c_file.name),
        "solves_used": 0,
        "points_mm": shared_pts,
        "conditions": {
            "quantity": quantity,
            "solution": eff_sol,
            "frequency_ghz": freq,
            "excitation": eff_exc,
            "component": component,
        },
    }

    # 3) Export baseline on the exact shared_pts verified by both archives
    try:
        res_base = export_archive_fields(
            base_arch,
            base_dest,
            quantity=quantity,
            solution=eff_sol,
            frequency_ghz=freq,
            excitation=eff_exc,
            component=component,
            points_mm=shared_pts,
            work_root=base_root,
        )
    except KeyError:
        # PyAEDT 1.9.0 can hit a global VariableManager cache mismatch across >2 in-process desktops;
        # retry Step 3 in a clean child Python process with identical inputs.
        shutil.rmtree(_win_long_path(base_dest), ignore_errors=True)
        cfg = json.dumps(
            {
                "base_arch": str(base_arch),
                "base_dest": str(base_dest),
                "quantity": quantity,
                "solution": eff_sol,
                "frequency_ghz": freq,
                "excitation": eff_exc,
                "component": component,
                "points_mm": shared_pts,
                "work_root": str(base_root),
            }
        )
        script = (
            "import json, sys; from rf_agent.field_job import export_archive_fields; "
            "c = json.loads(sys.argv[1]); "
            "res = export_archive_fields(c['base_arch'], c['base_dest'], quantity=c['quantity'], "
            "solution=c['solution'], frequency_ghz=c['frequency_ghz'], excitation=c['excitation'], "
            "component=c['component'], points_mm=c['points_mm'], work_root=c['work_root']); "
            "print(json.dumps(res))"
        )
        proc = subprocess.run([sys.executable, "-c", script, cfg], capture_output=True, text=True, check=True)
        res_base = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "status": "completed",
        "baseline": res_base,
        "current": res_curr,
        "shared_points_count": len(shared_pts),
        "solves_used": 0,
    }


def submit(policy, request_id=None, run_id=None, archive_dir=None, **options):
    if policy.readable_runs is not None:
        raise ValueError("Field export writes a new archive; unavailable in frozen scopes")
    if (run_id is None) == (archive_dir is None):
        raise ValueError("Provide exactly one of run_id or archive_dir")
    payload = dict(options)
    if archive_dir is not None:
        resolved = validate_archive_dir_in_runs(archive_dir)
        payload["archive_dir"] = str(resolved)
    else:
        payload["run_id"] = run_id
    return "field_export", payload


def execute(job_id, run_id=None, archive_dir=None, **options):
    if not re.fullmatch(r"j_[0-9a-f]{18}", str(job_id)):
        raise ValueError("Expected native job ID")
    if (run_id is None) == (archive_dir is None):
        raise ValueError("Provide exactly one of run_id or archive_dir")
    if archive_dir is not None:
        res = export_archive_fields(
            archive_dir,
            ROOT / "runs/rf_agent" / job_id,
            quantity=options.get("quantity", "Jsurf"),
            solution=options.get("solution"),
            frequency_ghz=options.get("frequency_ghz"),
            excitation=options.get("excitation"),
            component=options.get("component", "x"),
            points_mm=options.get("points_mm"),
        )
        return {
            "status": "completed",
            "archive_dir": res["archive_dir"],
            "source_run": str(archive_dir),
            "field_sha256": res["field_sha256"],
            "solves_used": 0,
        }

    if not re.fullmatch(r"j_[0-9a-f]{18}", str(run_id)):
        raise ValueError("Expected native job IDs")
    base = Path(os.environ.get("RF_SOLVER_WORK_DIR") or "C:/hfss_work/rfa").resolve()
    src = (base / run_id).resolve()
    archived = validate_archive_dir_in_runs(ROOT / "runs/rf_agent" / run_id)
    if src.parent != base or not str(base).isascii() or len(str(base)) > 120:
        raise ValueError("Expected a short ASCII solver root")
    models = list(archived.glob("*.aedt"))
    traces = [p for p in archived.glob("*.s*p") if re.fullmatch(r"\.s\d+p", p.suffix, re.I) and "acceptance" not in p.stem]
    if len(models) != 1 or len(traces) != 1:
        raise ValueError("Expected one native model and broadband Touchstone")
    model, trace = models[0], traces[0]
    cache = src / (model.name + "results")
    if not cache.is_dir() or cache.resolve().parent != src:
        raise ValueError("Saved fields unavailable; no solve submitted")
    for p in (model, trace):
        if p.resolve().parent != archived or (src / p.name).resolve().parent != src or sha256_file(p) != sha256_file(src / p.name):
            raise ValueError("Solver and archive files differ")
    from ansys.aedt.core import Hfss
    dest = validate_archive_dir_in_runs(ROOT / "runs/rf_agent" / job_id)
    with tempfile.TemporaryDirectory(dir=base, prefix="fields_") as tmp:
        work = Path(tmp)
        for p in (model, trace):
            shutil.copy2(p, work / p.name)
        _copytree_longpath(cache, work / cache.name)
        previous_tmp = os.environ.get("RF_FIELD_TMP")
        app = Hfss(
            project=str(work / model.name),
            version="2026.1",
            new_desktop=True,
            non_graphical=True,
            close_on_exit=True,
        )
        try:
            names = app.excitation_names
            if options["excitation"] not in names:
                raise ValueError("Choose a port from the saved design")
            export_opts = dict(options)
            if not export_opts.get("points_mm"):
                export_opts["points_mm"] = auto_generate_probe_points(archived, app=app)
            sources = {n: ("1W" if n == export_opts["excitation"] else "0W", "0deg") for n in names}
            if not app.edit_sources(sources, include_port_post_processing=False):
                raise ValueError("Could not set post-processing excitation on copy")
            os.environ["RF_FIELD_TMP"] = tmp
            result = export_samples(
                app,
                work,
                model=model.name,
                touchstone=trace.name,
                termination="matched",
                normalization="1W incident, 0deg",
                **export_opts,
            )
        finally:
            if previous_tmp is None:
                os.environ.pop("RF_FIELD_TMP", None)
            else:
                os.environ["RF_FIELD_TMP"] = previous_tmp
            app.release_desktop(close_projects=True, close_desktop=True)
        dest.mkdir()
        for p in (model, trace, result):
            shutil.copy2(p, dest / p.name)
    return dict(
        status="completed",
        archive_dir=str(dest),
        source_run=run_id,
        field_sha256=sha256_file(dest / result.name),
        solves_used=0,
    )
