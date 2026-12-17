"""Live 3D .aedt model inspection and offscreen 3D screenshot audit for all 11 v4 devices."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any

from ansys.aedt.core import Desktop, Hfss

from tools.hfss import hfss_common as hf

from ..visual_self_check import (
    audit_planar_polygon_defects,
    evaluate_3d_solid_integrity,
    render_post_solve_image_quad_zoom,
    render_som_roi_zoom_sheet,
    run_vision_self_check,
    stitch_multiview_contact_sheet,
)
from .parametric_hfss_v4 import APPEARANCE, ARCHIVE_V4, WORK_V4

ALL_11_V4_IDS = [
    "wilkinson_1to4_wideband_v4",
    "butler_matrix_4x4_v4",
    "patch_array_2x2_corp_v4",
    "mmw_28g_siw_bpf_v4",
    "mmw_28g_siw_coupler_v4",
    "mmw_28g_patch_array_2x2_v4",
    "paper_p04_zhu_mwcl2005_uwb_mmr_v4",
    "paper_p02_zhang_mwcl2007_dualband_blc_v4",
    "paper_p06_deng_tap2014_cp_array_v4",
    "paper_muntoni_access2024_cp_stacked_v4",
    "paper_chen_awpl2025_cp_decoupled_v4",
]


def _inspect_obj(obj: Any) -> dict[str, Any]:
    return {
        "material": getattr(obj, "material_name", None),
        "solve_inside": bool(getattr(obj, "solve_inside", True)),
        "color": list(obj.color) if getattr(obj, "color", None) is not None else None,
        "transparency": float(obj.transparency) if getattr(obj, "transparency", None) is not None else None,
        "bounding_box": [round(float(v), 5) for v in obj.bounding_box],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bbox_overlaps(a: list[float], b: list[float], tol: float = 1e-6) -> bool:
    return (
        a[0] <= b[3] + tol and a[3] >= b[0] - tol
        and a[1] <= b[4] + tol and a[4] >= b[1] - tol
        and a[2] <= b[5] + tol and a[5] >= b[2] - tol
    )


def audit_and_render_aedt_3d(
    aedt_path: str | Path,
    output_dir: str | Path,
    *,
    device_id: str | None = None,
    expected_vars: list[str] | None = None,
    preflight_mesh_names: set[str] | None = None,
    is_waveguide: bool = False,
    check_v4_appearance: bool = False,
    work_root: str | Path | None = None,
    vlm_callable: Any = None,
    aedt_sha256_override: str | None = None,
    layout_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a saved .aedt in headless HFSS 2026.1, render 4 views, stitch contact sheet, and run visual self-check."""
    src = Path(aedt_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Missing .aedt file: {src}")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (device_id or src.stem)[:16]
    aedt_sha = aedt_sha256_override or _sha256_file(src)

    base_work = Path(work_root) if work_root is not None else WORK_V4
    base_work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base_work, prefix="_3d_") as tmp_str:
        tmp_dir = Path(tmp_str)
        staged_aedt = tmp_dir / f"{tag}.aedt"
        shutil.copy2(src, staged_aedt)

        desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
        time.sleep(1.0)
        try:
            app = Hfss(
                project=str(staged_aedt),
                version="2026.1",
                non_graphical=True,
                new_desktop=False,
                close_on_exit=False,
            )
            try:
                m = app.modeler
                units = str(m.model_units)
                all_names = list(m.object_names)
                solids = sorted(str(n) for n in m.solid_names)
                sheets = sorted(str(n) for n in m.sheet_names)

                copper_solids = [
                    n for n in solids
                    if str(getattr(m[n], "material_name", "")).lower() == "copper"
                ]
                copper_solve_inside_false = bool(copper_solids) and all(
                    not bool(m[n].solve_inside) for n in copper_solids
                )
                pec_solids = [
                    n for n in solids
                    if str(getattr(m[n], "material_name", "")).lower() == "pec"
                ]

                sig_bb = [float(v) for v in m["SignalCopper"].bounding_box] if "SignalCopper" in m.object_names else None
                mesh_names = set(preflight_mesh_names or set())
                mesh_objs = [n for n in all_names if n.startswith("Mesh_") or n in mesh_names]
                mesh_checks: list[dict[str, Any]] = []
                mesh_all_ok = True
                for mn in mesh_objs:
                    mo = m[mn]
                    is_non_model = not bool(getattr(mo, "is_model", True))
                    mbb = [float(v) for v in mo.bounding_box]
                    overlaps_sig = _bbox_overlaps(mbb, sig_bb) if sig_bb is not None else True
                    ok = bool(is_non_model and overlaps_sig)
                    if not ok:
                        mesh_all_ok = False
                    mesh_checks.append(
                        {
                            "name": mn,
                            "is_model": bool(getattr(mo, "is_model", True)),
                            "is_non_model": is_non_model,
                            "bounds_mm": [round(v, 5) for v in mbb],
                            "overlaps_signal_copper": overlaps_sig,
                            "passed": ok,
                        }
                    )

                all_solid_checks = {
                    name: {
                        **_inspect_obj(m[name]),
                        "is_model": bool(getattr(m[name], "is_model", True)),
                    }
                    for name in solids
                    if name in m.object_names
                }
                solid_checks = {
                    name: all_solid_checks[name]
                    for name in all_solid_checks
                    if name in ("SignalCopper", "Ground", "Ground_Top", "Substrate", "Substrate_1", "AirBox", "WaveguideAir", "ViaFenceCopper", "SignalViaCopper")
                    or name.startswith(("Substrate_", "Ground_", "SignalCopper_"))
                }
                sheet_checks = {name: _inspect_obj(m[name]) for name in sheets if name in m.object_names}

                live_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
                project_vars = sorted(str(k) for k in app.variable_manager.project_variables.keys())
                exp_vars = list(expected_vars or [])
                missing_vars = sorted(set(exp_vars) - set(live_vars))
                boundaries = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]
                port_sheets = [
                    n for n in sheets
                    if ("0805" not in n) and (
                        bool(re.fullmatch(r"P\d+(?:_sheet)?", n, re.I))
                        or (n.startswith("P") and n.endswith("_sheet"))
                    )
                ]

                views: list[dict[str, str]] = []
                view_map: dict[str, Path] = {}
                orig_sig_t = float(m["SignalCopper"].transparency) if "SignalCopper" in m.object_names else None
                orig_gnd_t = float(m["Ground"].transparency) if "Ground" in m.object_names else None
                for view_tag, view_name in (("iso", "isometric"), ("top", "xy"), ("side", "xz"), ("front", "yz")):
                    if view_tag == "top":
                        if "SignalCopper" in m.object_names:
                            m["SignalCopper"].transparency = 0.45
                        if "Ground" in m.object_names:
                            m["Ground"].transparency = 0.78
                    else:
                        if orig_sig_t is not None and "SignalCopper" in m.object_names:
                            m["SignalCopper"].transparency = orig_sig_t
                        if orig_gnd_t is not None and "Ground" in m.object_names:
                            m["Ground"].transparency = orig_gnd_t
                    tmp_png = tmp_dir / f"{view_tag}.png"
                    prefix = device_id or src.stem
                    dst_png = out_dir / f"{prefix}_{view_tag}.png"
                    if len(str(dst_png)) > 225:
                        dst_png = out_dir / f"{view_tag}.png"
                    try:
                        app.plot(
                            show=False,
                            output_file=str(tmp_png),
                            plot_air_objects=is_waveguide,
                            view=view_name,
                            show_grid=True,
                            clean_files=True,
                        )
                    except Exception:
                        continue
                    if tmp_png.is_file() and tmp_png.stat().st_size > 512:
                        dst_png.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(tmp_png, dst_png)
                        views.append({"view": view_tag, "filename": dst_png.name, "path": str(dst_png)})
                        view_map[view_tag] = dst_png

                grid_png: Path | None = None
                if view_map:
                    grid_target = out_dir / "multiview_grid.png"
                    grid_png = stitch_multiview_contact_sheet(
                        view_map,
                        grid_target,
                        title=f"HFSS 3D Audit: {device_id or src.stem}",
                    )

                # Port/solid geometry check: synthesize pseudo-port sheets from boundaries if port geometry lives in boundaries
                integrity_sheets = dict(sheet_checks)
                if not port_sheets and boundaries:
                    for b in app.boundaries:
                        btype = str(getattr(b, "type", ""))
                        if "port" in btype.lower():
                            for obj_name in list((getattr(b, "props", None) or {}).get("Objects", []) or []):
                                if obj_name in m.object_names and obj_name not in integrity_sheets:
                                    integrity_sheets[obj_name] = _inspect_obj(m[obj_name])
                if not port_sheets and boundaries:
                    port_sheets = [
                        b["name"] for b in boundaries if "port" in b["type"].lower()
                    ]

                integrity = evaluate_3d_solid_integrity(
                    all_solid_checks,
                    integrity_sheets,
                    is_waveguide=is_waveguide,
                )
                poly_audit: dict[str, Any] | None = None
                roi_zoom_png: Path | None = None
                eff_layout = layout_args
                if eff_layout is None and not is_waveguide:
                    for cand_name in ("spec.json",):
                        cand_p = src.parent / cand_name
                        if cand_p.is_file():
                            try:
                                loaded = json.loads(cand_p.read_text(encoding="utf-8"))
                                if isinstance(loaded.get("layout"), dict) and loaded["layout"].get("traces"):
                                    eff_layout = {**loaded["layout"], "substrate": loaded.get("substrate")}
                                    break
                            except Exception:
                                pass
                if isinstance(eff_layout, dict) and eff_layout.get("traces") and not is_waveguide:
                    poly_audit = audit_planar_polygon_defects(eff_layout)
                    for dcode in poly_audit.get("defects") or []:
                        if dcode not in integrity["floating_defects"] + integrity["short_circuit_defects"] + integrity["port_alignment_defects"]:
                            integrity["floating_defects"].append(dcode)
                            integrity["total_defects"] += 1
                            integrity["passed"] = False
                    roi_zoom_png = render_som_roi_zoom_sheet(
                        eff_layout,
                        poly_audit.get("marks") or [],
                        out_dir / "roi_zoom_sheet.png",
                        title=f"HFSS 3D Audit · ROI Zoom: {device_id or src.stem}",
                    )
                if roi_zoom_png is None:
                    detail_src = view_map.get("top") or view_map.get("iso")
                    if detail_src is not None:
                        roi_zoom_png = render_post_solve_image_quad_zoom(
                            detail_src,
                            out_dir / "roi_zoom_sheet.png",
                            title=f"HFSS 3D Detail Zoom: {device_id or src.stem}",
                        )
                visual_check = (
                    run_vision_self_check(
                        grid_png,
                        deterministic_checks=integrity,
                        stage="post_solve",
                        device_id=device_id,
                        vlm_callable=vlm_callable,
                        roi_zoom_png=roi_zoom_png,
                        polygon_audit=poly_audit,
                    )
                    if grid_png is not None and grid_png.is_file()
                    else None
                )

                if is_waveguide:
                    wg_info = solid_checks.get("WaveguideAir", {})
                    wg_ok = bool("WaveguideAir" in solids and str(wg_info.get("material", "")).lower() == "vacuum")
                    has_waveport = any("wave" in b["type"].lower() for b in boundaries)
                    checks_passed = bool(
                        units == "mm"
                        and wg_ok
                        and not pec_solids
                        and not project_vars
                        and not missing_vars
                        and mesh_all_ok
                        and has_waveport
                        and integrity["passed"]
                        and len(views) >= 1
                    )
                else:
                    gnd_info = solid_checks.get("Ground", {})
                    sub_info = solid_checks.get("Substrate", {})
                    color_ok = (
                        (
                            gnd_info.get("color") == list(APPEARANCE["Ground"]["color"])
                            and sub_info.get("color") == list(APPEARANCE["Substrate"]["color"])
                        )
                        if check_v4_appearance
                        else True
                    )
                    checks_passed = bool(
                        units == "mm"
                        and "Ground" in solids
                        and "Substrate" in solids
                        and copper_solve_inside_false
                        and not pec_solids
                        and (not project_vars if check_v4_appearance else True)
                        and not missing_vars
                        and mesh_all_ok
                        and (bool(port_sheets) or bool(boundaries))
                        and bool(boundaries)
                        and color_ok
                        and integrity["passed"]
                        and len(views) >= 1
                    )

                audit_payload: dict[str, Any] = {
                    "status": "PASS" if checks_passed else "FAIL",
                    "checks_passed": checks_passed,
                    "device_id": device_id,
                    "aedt_path": str(src),
                    "aedt_sha256": aedt_sha,
                    "units": units,
                    "copper_solids_count": len(copper_solids),
                    "copper_solve_inside_false": copper_solve_inside_false,
                    "pec_solids": pec_solids,
                    "project_vars_dollar": project_vars,
                    "live_var_count": len(live_vars),
                    "expected_var_count": len(exp_vars),
                    "missing_vars": missing_vars,
                    "mesh_box_checks": mesh_checks,
                    "mesh_all_ok": mesh_all_ok,
                    "port_sheets": port_sheets,
                    "boundaries": boundaries,
                    "solid_checks": solid_checks,
                    "integrity_checks": integrity,
                    "views": views,
                    "multiview_grid_png": str(grid_png) if grid_png is not None else None,
                    "roi_zoom_png": str(roi_zoom_png) if roi_zoom_png is not None else None,
                    "visual_self_check": visual_check,
                    "audited_utc": datetime.now(timezone.utc).isoformat(),
                }
            finally:
                try:
                    app.close_project(save=False)
                except Exception:
                    pass
        finally:
            try:
                desktop.release_desktop(close_projects=True, close_on_exit=True)
            except Exception:
                pass

    hf.write_json(out_dir / "audit_3d.json", audit_payload)
    return audit_payload


def run_3d_audit_v4() -> dict[str, Any]:
    out_dir = ARCHIVE_V4 / "review_3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK_V4 / "_3d_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        for idx, cid in enumerate(ALL_11_V4_IDS, 1):
            aedt_path = (WORK_V4 / cid / f"{cid}.aedt").resolve()
            if not aedt_path.exists():
                aedt_path = (ARCHIVE_V4 / cid / f"{cid}.aedt").resolve()
            dv_path = ARCHIVE_V4 / cid / "design_variables.json"
            dv = json.loads(dv_path.read_text(encoding="utf-8-sig"))
            expected_vars = [v["name"] for v in dv["variables"]]

            app = Hfss(
                project=str(aedt_path),
                version="2026.1",
                non_graphical=True,
                new_desktop=False,
                close_on_exit=False,
            )
            try:
                m = app.modeler
                units = str(m.model_units)
                solids = sorted(str(n) for n in m.solid_names)
                sheets = sorted(str(n) for n in m.sheet_names)

                copper_solids = [
                    name
                    for name in solids
                    if str(getattr(m[name], "material_name", "")).lower() == "copper"
                ]
                copper_solve_inside_false = bool(copper_solids) and all(
                    not bool(m[name].solve_inside) for name in copper_solids
                )

                solid_checks = {
                    name: _inspect_obj(m[name])
                    for name in ("SignalCopper", "Ground", "Substrate", "AirBox")
                    if name in m.object_names
                }
                sheet_checks = {name: _inspect_obj(m[name]) for name in sheets}
                live_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
                missing_vars = sorted(set(expected_vars) - set(live_vars))
                boundaries = [{"name": str(b.name), "type": str(b.type)} for b in app.boundaries]

                ascii_png = tmp_dir / f"{idx:02d}_{cid}_3d.png"
                png_path = out_dir / f"{idx:02d}_{cid}_3d.png"
                app.plot(
                    show=False,
                    output_file=str(ascii_png),
                    plot_air_objects=False,
                    view="isometric",
                    show_grid=True,
                    clean_files=True,
                )
                if ascii_png.is_file():
                    shutil.copy2(ascii_png, png_path)

                port_sheets = [
                    info
                    for name, info in sheet_checks.items()
                    if name.startswith("P") and name.endswith("_sheet") and "0805" not in name
                ]
                gnd_info = solid_checks.get("Ground", {})
                sub_info = solid_checks.get("Substrate", {})
                checks_passed = (
                    units == "mm"
                    and "Ground" in solids
                    and "Substrate" in solids
                    and copper_solve_inside_false
                    and not missing_vars
                    and bool(port_sheets)
                    and bool(boundaries)
                    and gnd_info.get("color") == list(APPEARANCE["Ground"]["color"])
                    and sub_info.get("color") == list(APPEARANCE["Substrate"]["color"])
                    and png_path.is_file()
                    and png_path.stat().st_size > 1024
                )

                records.append(
                    {
                        "index": idx,
                        "case_id": cid,
                        "aedt_path": str(aedt_path),
                        "png_path": str(png_path),
                        "units": units,
                        "copper_solids_count": len(copper_solids),
                        "copper_solve_inside_false": copper_solve_inside_false,
                        "solids_sample": solids[:15],
                        "sheets": sheets,
                        "solid_checks": solid_checks,
                        "live_var_count": len(live_vars),
                        "expected_var_count": len(expected_vars),
                        "missing_vars": missing_vars,
                        "boundaries": boundaries,
                        "checks_passed": checks_passed,
                    }
                )
            finally:
                try:
                    app.close_project(save=False)
                except Exception:
                    pass
    finally:
        try:
            desktop.release_desktop(close_projects=True, close_on_exit=True)
        except Exception:
            pass

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "total": len(records),
        "all_checks_passed": all(r["checks_passed"] for r in records),
        "records": records,
    }
    (ARCHIVE_V4 / "review_3d_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_3d_audit_v4()
    print(json.dumps({"total": out["total"], "all_checks_passed": out["all_checks_passed"]}, indent=2))
