"""Live 3D .aedt model inspection and offscreen 3D screenshot audit for all 11 v4 devices."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from ansys.aedt.core import Desktop, Hfss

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
