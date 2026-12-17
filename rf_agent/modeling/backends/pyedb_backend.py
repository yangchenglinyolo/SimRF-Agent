"""Headless PyEDB 0.85.0 multilayer ECAD exporter and AEDT 2026.1 Hfss3dLayout solver backend."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from rf_agent.devices_v4.unified_planar_builder import expand_via_fences
from rf_agent.modeling.ir import CompiledModel, coerce_board_mm

_MM_TO_M = 1e-3


def _assert_safe_aedt_path(path: Path, label: str) -> Path:
    resolved = path.resolve()
    s = str(resolved)
    if not s.isascii():
        raise ValueError(f"{label} path must be ASCII for AEDT/EDB, got {s!r}")
    if len(s) >= 245:
        raise ValueError(f"{label} path too long ({len(s)} >= 245 chars for Windows AEDT), got {s!r}")
    return resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_compiled_to_edb(
    compiled: CompiledModel,
    edb_path: str | Path,
    *,
    edb_version: str = "2026.1",
) -> dict[str, Any]:
    """Export a compiled planar or multilayer model to a standalone headless .aedb database via pyedb."""
    from pyedb import Edb

    if compiled.kind == "solid_3d":
        raise ValueError("export_compiled_to_edb supports planar/multilayer models, not solid_3d")

    t0 = time.monotonic()
    target = Path(edb_path).resolve()
    if target.suffix.lower() != ".aedb":
        target = target.with_suffix(".aedb")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Build inside short ASCII temp directory first if archive path contains non-ASCII or long segments
    build_inside_tmp = (not str(target).isascii()) or (len(str(target)) >= 220)
    tmp_dir = Path(tempfile.mkdtemp(prefix="rfa_edb_")) if build_inside_tmp else None
    stage_path = (tmp_dir / target.name) if tmp_dir is not None else target

    if stage_path.exists():
        shutil.rmtree(stage_path, ignore_errors=True)

    lay = dict(compiled.legacy_layout or {})
    board = coerce_board_mm(compiled.board_mm, "board_mm")
    bx0, by0, bx1, by1 = [v * _MM_TO_M for v in board]
    board_pts_m = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]

    sub = dict(lay.get("substrate") or {})
    stack = dict(lay.get("stackup") or {})
    diels = list(stack.get("dielectrics") or [])
    cu_layers = list(stack.get("copper_layers") or [])

    # Normalize into ordered bottom-to-top dielectric / copper stackup descriptors
    if not diels or not cu_layers:
        mat_name = str(sub.get("name", "RO4350B"))
        er = float(sub.get("er", 3.66))
        tand = float(sub.get("tand", 0.0037))
        h_mm = float(sub.get("height_mm", 0.762))
        t_mm = float(sub.get("copper_thickness_mm", 0.035))
        diels = [{"name": "Substrate", "material": mat_name, "er": er, "tand": tand, "h_mm": h_mm}]
        cu_layers = [
            {"name": "Ground", "role": "ground", "interface": 0, "t_mm": t_mm, "windows_mm": list(compiled.ground_windows_mm)},
            {"name": "SignalCopper", "role": "signal", "interface": 1, "t_mm": t_mm},
        ]

    edb = Edb(edbpath=str(stage_path), version=edb_version)
    polygons_created = 0
    voids_created = 0
    vias_created = 0
    ports_created: list[str] = []
    signal_layer_names: list[str] = []
    ground_layer_names: list[str] = []
    signal_prims: dict[str, list[Any]] = {}

    try:
        # 1. Register dielectric materials
        added_mats: set[str] = set()
        for d in diels:
            mname = str(d.get("material", "RO4350B"))
            if mname not in added_mats:
                edb.materials.add_dielectric_material(mname, float(d.get("er", 3.66)), float(d.get("tand", 0.0037)))
                added_mats.add(mname)

        # 2. Construct bottom-to-top physical stackup (signal/ground + dielectrics interleaved)
        cu_by_iface: dict[int, list[dict[str, Any]]] = {}
        for cl in cu_layers:
            cu_by_iface.setdefault(int(cl.get("interface", 0)), []).append(cl)

        first_added = False
        ordered_metal_layers: list[str] = []
        for iface_idx in range(len(diels) + 1):
            for cl in cu_by_iface.get(iface_idx, []):
                lname = str(cl["name"])
                t_str = f"{float(cl.get('t_mm', 0.035)):.6f}mm"
                kw = {"method": "add_on_top"} if first_added else {}
                edb.stackup.add_layer(lname, layer_type="signal", material="copper", thickness=t_str, **kw)
                first_added = True
                ordered_metal_layers.append(lname)
                if str(cl.get("role", "signal")).lower() == "ground":
                    ground_layer_names.append(lname)
                else:
                    signal_layer_names.append(lname)
            if iface_idx < len(diels):
                d = diels[iface_idx]
                dname = str(d.get("name", f"Diel_{iface_idx}"))
                h_str = f"{float(d.get('h_mm', 0.508)):.6f}mm"
                mname = str(d.get("material", "RO4350B"))
                kw = {"method": "add_on_top"} if first_added else {}
                edb.stackup.add_layer(dname, layer_type="dielectric", material=mname, thickness=h_str, **kw)
                first_added = True

        # 3. Create ground planes + window voids & signal polygons
        for cl in cu_layers:
            lname = str(cl["name"])
            role = str(cl.get("role", "signal")).lower()
            if role == "ground":
                gprim = edb.modeler.create_polygon(board_pts_m, lname, net_name="GND")
                polygons_created += 1
                for win in cl.get("windows_mm") or []:
                    w = coerce_board_mm(win, f"{lname}.window")
                    wpts = [
                        [w[0] * _MM_TO_M, w[1] * _MM_TO_M],
                        [w[2] * _MM_TO_M, w[1] * _MM_TO_M],
                        [w[2] * _MM_TO_M, w[3] * _MM_TO_M],
                        [w[0] * _MM_TO_M, w[3] * _MM_TO_M],
                    ]
                    vprim = edb.modeler.create_polygon(wpts, lname, net_name="")
                    if gprim is not None and vprim is not None:
                        edb.modeler.add_void(gprim, vprim)
                        voids_created += 1
            else:
                polys = compiled.layer_polygons.get(lname) or []
                for pcoords in polys:
                    pts_m = [[float(c[0]) * _MM_TO_M, float(c[1]) * _MM_TO_M] for c in pcoords]
                    sprim = edb.modeler.create_polygon(pts_m, lname, net_name="SIG")
                    if sprim is not None:
                        polygons_created += 1
                        signal_prims.setdefault(lname, []).append(sprim)

        # 4. Expand via fences + explicit vias into padstack definitions & placed instances
        fence_vias, fence_audits = expand_via_fences(lay.get("via_fences"), board)
        all_vias = list(lay.get("vias") or []) + fence_vias
        top_metal = ordered_metal_layers[-1]
        bot_metal = ordered_metal_layers[0]
        padstack_cache: dict[tuple[float, float, float, str, str], str] = {}
        for idx, v in enumerate(all_vias):
            drill_mm = float(v["drill_mm"]) if "drill_mm" in v else 2.0 * float(v["radius"])
            pad_mm = float(v.get("pad_mm", v.get("pad_diameter_mm", drill_mm + 0.2)))
            antipad_mm = float(v.get("antipad_mm", pad_mm + 0.3))
            from_l = str(v.get("from_layer", top_metal))
            to_l = str(v.get("to_layer", bot_metal))
            # Ensure padstack span uses valid ordered names
            if from_l not in ordered_metal_layers:
                from_l = top_metal
            if to_l not in ordered_metal_layers:
                to_l = bot_metal
            pkey = (round(drill_mm, 4), round(pad_mm, 4), round(antipad_mm, 4), from_l, to_l)
            if pkey not in padstack_cache:
                pname = f"VIA_{len(padstack_cache):02d}"
                edb.padstacks.create(
                    padstackname=pname,
                    holediam=f"{drill_mm:.4f}mm",
                    paddiam=f"{pad_mm:.4f}mm",
                    antipaddiam=f"{antipad_mm:.4f}mm",
                    start_layer=from_l,
                    stop_layer=to_l,
                )
                padstack_cache[pkey] = pname
            net = "SIG" if str(v.get("kind", "ground")) == "signal" else "GND"
            inst = edb.padstacks.place(
                [float(v["x"]) * _MM_TO_M, float(v["y"]) * _MM_TO_M],
                padstack_cache[pkey],
                net_name=net,
                via_name=str(v.get("name", f"V_{idx:03d}")),
                from_layer=from_l,
                to_layer=to_l,
            )
            if inst is not None:
                vias_created += 1

        # 5. Attach edge / wave ports to closest signal primitive
        primary_sig_layer = signal_layer_names[0] if signal_layer_names else top_metal
        for pa in compiled.port_anchors:
            target_layer = pa.layer if pa.layer in signal_prims else primary_sig_layer
            prims = signal_prims.get(target_layer) or []
            if not prims:
                continue
            px_m, py_m = float(pa.x) * _MM_TO_M, float(pa.y) * _MM_TO_M

            def _prim_dist(pr: Any) -> float:
                bb = getattr(pr, "bbox", None) or [0.0, 0.0, 0.0, 0.0]
                cx = min(max(px_m, float(bb[0])), float(bb[2]))
                cy = min(max(py_m, float(bb[1])), float(bb[3]))
                return (px_m - cx) ** 2 + (py_m - cy) ** 2

            best_prim = min(prims, key=_prim_dist)
            prim_name = getattr(best_prim, "aedt_name", None) or str(getattr(best_prim, "id", ""))
            is_wp = (pa.port_type == "wave") or (len(ground_layer_names) >= 2)
            if is_wp:
                ep = edb.excitation_manager.create_wave_port(
                    best_prim,
                    [px_m, py_m],
                    port_name=pa.name,
                    impedance=float(pa.impedance_ohm),
                    horizontal_extent_factor=8,
                    vertical_extent_factor=3,
                )
            elif ground_layer_names:
                ep = edb.excitation_manager.create_edge_port_vertical(
                    getattr(best_prim, "id", prim_name),
                    [px_m, py_m],
                    port_name=pa.name,
                    impedance=float(pa.impedance_ohm),
                    reference_layer=ground_layer_names[0],
                    hfss_type="Gap",
                )
            else:
                ep = edb.excitation_manager.create_edge_port(
                    location=[px_m, py_m],
                    primitive_name=prim_name,
                    name=pa.name,
                    impedance=float(pa.impedance_ohm),
                    is_wave_port=False,
                )
            if ep is not None:
                ports_created.append(pa.name)

        edb.save()
    finally:
        edb.close()

    if tmp_dir is not None:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(stage_path, target)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "edb_path": str(target),
        "edb_version": edb_version,
        "layers": ordered_metal_layers,
        "polygons_created": polygons_created,
        "voids_created": voids_created,
        "vias_created": vias_created,
        "via_fence_audits": fence_audits,
        "ports_created": ports_created,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def solve_edb_via_hfss(
    edb_path: str | Path,
    archive_dir: str | Path,
    *,
    freq_ghz: float,
    sweep_ghz: tuple[float, float, int],
    aedt_version: str = "2026.1",
    max_delta_s: float = 0.02,
    max_passes: int = 12,
) -> dict[str, Any]:
    """Open a .aedb database in AEDT 2026.1 Hfss3dLayout, run adaptive solve + sweep, and export Touchstone."""
    from ansys.aedt.core import Hfss3dLayout

    src_edb = Path(edb_path).resolve()
    if not src_edb.is_dir():
        raise FileNotFoundError(f"EDB directory not found: {src_edb}")

    arch = Path(archive_dir).resolve()
    arch.mkdir(parents=True, exist_ok=True)
    case_name = src_edb.stem

    # Stage inside short ASCII temp directory for reliable AEDT mesh file generation (Rule 2)
    tmp_work = _assert_safe_aedt_path(Path(tempfile.mkdtemp(prefix="rfa_h3d_")), "temp Hfss3dLayout dir")
    staged_edb = tmp_work / src_edb.name
    shutil.copytree(src_edb, staged_edb)

    f0_ghz = float(freq_ghz)
    f_lo, f_hi, n_pts = float(sweep_ghz[0]), float(sweep_ghz[1]), int(sweep_ghz[2])
    step_ghz = (f_hi - f_lo) / max(n_pts - 1, 1)

    h3d = Hfss3dLayout(
        project=str(staged_edb),
        version=aedt_version,
        non_graphical=True,
        new_desktop=True,
    )
    solved_ok = False
    ts_staged: Path | None = None
    aedt_staged: Path | None = None
    n_ports = 0
    try:
        n_ports = len(list(getattr(h3d, "port_list", []) or [])) or len(list(getattr(h3d, "excitations", []) or []))
        setup = h3d.create_setup(name="Setup1")
        try:
            sfd = setup.props["AdaptiveSettings"]["SingleFrequencyDataList"]["AdaptiveFrequencyData"]
            sfd["AdaptiveFrequency"] = f"{f0_ghz}GHz"
            sfd["MaxDelta"] = float(max_delta_s)
            sfd["MaxPasses"] = int(max_passes)
            setup.update()
        except Exception:
            pass
        h3d.create_linear_step_sweep(
            setup="Setup1",
            unit="GHz",
            start_frequency=f_lo,
            stop_frequency=f_hi,
            step_size=step_ghz,
            name="Sweep1",
            sweep_type="Interpolating",
            save_fields=False,
        )
        solved_ok = bool(h3d.analyze_setup("Setup1", blocking=True))
        if n_ports <= 0:
            n_ports = len(list(getattr(h3d, "port_list", []) or [])) or len(list(getattr(h3d, "excitations", []) or [])) or 2
        ext = f"s{max(n_ports, 2)}p"
        ts_staged = tmp_work / f"native.{ext}"
        exported = h3d.export_touchstone(setup="Setup1", sweep="Sweep1", output_file=str(ts_staged))
        if not exported or not ts_staged.is_file():
            raise RuntimeError(f"Hfss3dLayout failed to export Touchstone to {ts_staged}")
        import re as _re
        port_hdrs = _re.findall(r"^\s*!\s*Port\[\d+\]", ts_staged.read_text(encoding="utf-8", errors="ignore"), _re.M)
        if port_hdrs:
            n_ports = len(port_hdrs)
        h3d.save_project()
        aedt_staged = Path(h3d.project_file)
    finally:
        h3d.release_desktop(close_projects=True, close_desktop=True)

    # Archive deliverables cleanly
    arch_aedt = arch / f"{case_name}.aedt"
    arch_ts = arch / ts_staged.name
    if aedt_staged and aedt_staged.is_file():
        shutil.copy2(aedt_staged, arch_aedt)
    shutil.copy2(ts_staged, arch_ts)
    arch_edb = arch / src_edb.name
    if arch_edb.exists() and arch_edb != src_edb:
        shutil.rmtree(arch_edb, ignore_errors=True)
    if arch_edb != src_edb:
        shutil.copytree(src_edb, arch_edb)
    shutil.rmtree(tmp_work, ignore_errors=True)

    return {
        "solved": bool(solved_ok),
        "n_ports": n_ports,
        "aedt": str(arch_aedt),
        "aedt_sha256": _sha256_file(arch_aedt) if arch_aedt.is_file() else None,
        "touchstone": str(arch_ts),
        "touchstone_sha256": _sha256_file(arch_ts),
        "edb": str(arch_edb),
        "freq_ghz": f0_ghz,
        "sweep_ghz": [f_lo, f_hi, n_pts],
    }
