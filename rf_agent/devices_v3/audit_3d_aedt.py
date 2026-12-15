"""Live 3D .aedt model inspection and offscreen 3D screenshot audit for all 13 v3 devices."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from ansys.aedt.core import Desktop, Hfss

from .audit_and_review_v3 import ALL_13_V3_IDS
from .parametric_hfss import APPEARANCE, ARCHIVE_V3, WORK_V3


def _inspect_obj(obj: Any) -> dict[str, Any]:
    return {
        "material": getattr(obj, "material_name", None),
        "solve_inside": bool(getattr(obj, "solve_inside", True)),
        "color": list(obj.color) if getattr(obj, "color", None) is not None else None,
        "transparency": float(obj.transparency) if getattr(obj, "transparency", None) is not None else None,
        "bounding_box": [round(float(v), 5) for v in obj.bounding_box],
    }


def run_3d_audit() -> dict[str, Any]:
    out_dir = ARCHIVE_V3 / "review_3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK_V3 / "_3d_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    desktop = Desktop(version="2026.1", non_graphical=True, new_desktop=True)
    time.sleep(1.5)
    try:
        for idx, cid in enumerate(ALL_13_V3_IDS, 1):
            aedt_path = (WORK_V3 / cid / f"{cid}.aedt").resolve()
            dv_path = ARCHIVE_V3 / cid / "design_variables.json"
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

                solid_checks = {
                    name: _inspect_obj(m[name])
                    for name in ("SignalCopper", "Ground", "Substrate", "AirBox")
                    if name in m.object_names
                }
                sheet_checks = {
                    name: _inspect_obj(m[name])
                    for name in sheets
                }
                live_vars = sorted(str(k) for k in app.variable_manager.design_variables.keys())
                missing_vars = sorted(set(expected_vars) - set(live_vars))
                boundaries = [
                    {"name": str(b.name), "type": str(b.type)}
                    for b in app.boundaries
                ]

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

                # Verify key physical 3D checks directly on live AEDT objects
                sc_info = solid_checks.get("SignalCopper", {})
                gnd_info = solid_checks.get("Ground", {})
                sub_info = solid_checks.get("Substrate", {})
                z_sc = sc_info.get("bounding_box", [0]*6)[2:6:3] if sc_info else []
                z_gnd = gnd_info.get("bounding_box", [0]*6)[2:6:3] if gnd_info else []
                z_sub = sub_info.get("bounding_box", [0]*6)[2:6:3] if sub_info else []

                port_sheets = [info for name, info in sheet_checks.items() if name.startswith("P") and name.endswith("_sheet") and "0805" not in name]
                rlc_sheets = [info for name, info in sheet_checks.items() if "0805" in name]
                port_z_ok = bool(port_sheets) and all(
                    abs(info["bounding_box"][2] - (-0.797)) < 1e-3
                    and abs(info["bounding_box"][5] - 0.035) < 1e-3
                    for info in port_sheets
                )
                rlc_z_ok = all(
                    abs(info["bounding_box"][2] - 0.035) < 1e-3
                    and abs(info["bounding_box"][5] - 0.035) < 1e-3
                    for info in rlc_sheets
                )
                colors_ok = (
                    sc_info.get("color") == list(APPEARANCE["SignalCopper"]["color"])
                    and abs((sc_info.get("transparency") or -1) - APPEARANCE["SignalCopper"]["transparency"]) < 1e-3
                    and gnd_info.get("color") == list(APPEARANCE["Ground"]["color"])
                    and abs((gnd_info.get("transparency") or -1) - APPEARANCE["Ground"]["transparency"]) < 1e-3
                    and sub_info.get("color") == list(APPEARANCE["Substrate"]["color"])
                    and abs((sub_info.get("transparency") or -1) - APPEARANCE["Substrate"]["transparency"]) < 1e-3
                )
                checks_passed = (
                    units == "mm"
                    and "SignalCopper" in solids
                    and "Ground" in solids
                    and "Substrate" in solids
                    and sc_info.get("solve_inside") is False
                    and gnd_info.get("solve_inside") is False
                    and not missing_vars
                    and port_z_ok
                    and rlc_z_ok
                    and colors_ok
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
                        "solids": solids,
                        "sheets": sheets,
                        "solid_checks": solid_checks,
                        "sheet_checks": sheet_checks,
                        "live_var_count": len(live_vars),
                        "expected_var_count": len(expected_vars),
                        "missing_vars": missing_vars,
                        "boundaries": boundaries,
                        "z_ranges_mm": {"SignalCopper": z_sc, "Ground": z_gnd, "Substrate": z_sub},
                        "port_z_ok": port_z_ok,
                        "rlc_z_ok": rlc_z_ok,
                        "colors_ok": colors_ok,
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
        "devices": records,
    }
    (out_dir / "audit_3d_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    res = run_3d_audit()
    compact = {
        "total": res["total"],
        "all_checks_passed": res["all_checks_passed"],
        "devices": [
            {
                "case_id": d["case_id"],
                "checks_passed": d["checks_passed"],
                "solids": d["solids"],
                "sheets": len(d["sheets"]),
                "vars": f"{d['live_var_count']}/{d['expected_var_count']}",
                "missing": d["missing_vars"],
                "port_z_ok": d["port_z_ok"],
                "rlc_z_ok": d["rlc_z_ok"],
                "colors_ok": d["colors_ok"],
            }
            for d in res["devices"]
        ],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
