"""PyAEDT 1.9.0 / HFSS 2026.1 STEP import & grounded B-Rep wave-port solver backend."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

from rf_agent.modeling.ir import CompiledModel


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def import_step_and_solve_hfss(
    compiled: CompiledModel,
    archive_dir: str | Path,
    *,
    freq_ghz: float,
    sweep_ghz: tuple[float, float, int],
    aedt_version: str = "2026.1",
    max_delta_s: float = 0.015,
    max_passes: int = 12,
    mesh_max_length_mm: float | None = None,
    audit_3d: bool = True,
) -> dict[str, Any]:
    """Import an OCCT-verified STEP solid into HFSS 2026.1, bind B-Rep wave ports, solve & audit."""
    from ansys.aedt.core import Hfss
    from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
    from rf_agent.devices_v4.unified_planar_builder import export_waveport_modes
    from rf_agent.devices_v4.waveguide_3d_builder import identify_waveguide_modes

    if compiled.kind != "solid_3d" or not compiled.step_path:
        raise ValueError("import_step_and_solve_hfss requires a compiled solid_3d model with step_path")
    step_src = Path(compiled.step_path).resolve()
    if not step_src.is_file():
        raise FileNotFoundError(f"STEP file not found: {step_src}")

    arch = Path(archive_dir).resolve()
    arch.mkdir(parents=True, exist_ok=True)
    case_name = str((compiled.legacy_layout or {}).get("name") or step_src.stem)

    tmp_work = Path(tempfile.mkdtemp(prefix="rfa_step_")).resolve()
    if not str(tmp_work).isascii() or len(str(tmp_work)) >= 200:
        raise ValueError(f"Unsafe temporary HFSS work directory: {tmp_work}")

    proj_path = tmp_work / f"{case_name}.aedt"
    f0_ghz = float(freq_ghz)
    f_lo, f_hi, n_pts = float(sweep_ghz[0]), float(sweep_ghz[1]), int(sweep_ghz[2])
    grounded_ports = list((compiled.brep_audit or {}).get("grounded_ports") or [])
    if not grounded_ports:
        raise ValueError("compiled.brep_audit missing grounded_ports for B-Rep face matching")

    app = Hfss(
        project=str(proj_path),
        design=case_name,
        solution_type="Modal",
        version=aedt_version,
        non_graphical=True,
        new_desktop=True,
    )
    n_modes_total = 0
    max_modes = 1
    wave_ports: list[str] = []
    vol_hfss = 0.0
    vol_occt = float((compiled.brep_audit or {}).get("volume_mm3") or 0.0)
    vol_rel_err = 0.0
    conv_text = ""
    wp_audit_summary: dict[str, Any] = {}
    ts_staged: Path | None = None

    try:
        app.modeler.model_units = "mm"
        staged_step = tmp_work / step_src.name
        shutil.copy2(step_src, staged_step)
        imported_ok = app.modeler.import_3d_cad(str(staged_step), input_file_unit="mm")
        if not imported_ok:
            raise RuntimeError(f"HFSS import_3d_cad failed for {staged_step}")

        solids = list(app.modeler.solid_objects)
        if not solids:
            raise RuntimeError("No 3D solids found after importing STEP")

        if len(solids) == 1 and str((compiled.legacy_layout or {}).get("material", "vacuum")) == "vacuum":
            try:
                solids[0].name = "WaveguideAir"
            except Exception:
                pass

        mat_name = str((compiled.legacy_layout or {}).get("material", "vacuum"))
        all_faces = []
        for s in solids:
            s.material_name = mat_name
            s.color = (160, 210, 255)
            s.transparency = 0.72
            vol_hfss += float(s.volume)
            all_faces.extend(list(s.faces))

        vol_rel_err = abs(vol_hfss - vol_occt) / max(vol_occt, 1e-9)
        if vol_rel_err > 1e-3:
            raise RuntimeError(f"Imported HFSS volume {vol_hfss:.5f} != OCCT volume {vol_occt:.5f} (rel_err={vol_rel_err:.5f})")

        # Bind wave ports strictly onto grounded planar B-Rep faces by centroid + area matching
        planar_faces: list[tuple[Any, list[float], float]] = []
        for fc in all_faces:
            try:
                is_pl = bool(getattr(fc, "is_planar", True))
                if not is_pl:
                    continue
                c = fc.center
                planar_faces.append((fc, [float(c[0]), float(c[1]), float(c[2])], float(fc.area)))
            except Exception:
                continue
        if not planar_faces:
            raise RuntimeError("No planar faces found on imported STEP solids for wave-port binding")

        for p in grounded_ports:
            pname = str(p["name"])
            fc_req = [float(v) for v in p["occt_face_center_mm"]]
            area_req = float(p["occt_face_area_mm2"])
            face, fc_xyz, _area = min(
                planar_faces,
                key=lambda item: (
                    (item[1][0] - fc_req[0]) ** 2
                    + (item[1][1] - fc_req[1]) ** 2
                    + (item[1][2] - fc_req[2]) ** 2
                    + 0.01 * abs(item[2] - area_req)
                ),
            )
            dist = math.sqrt(
                (fc_xyz[0] - fc_req[0]) ** 2
                + (fc_xyz[1] - fc_req[1]) ** 2
                + (fc_xyz[2] - fc_req[2]) ** 2
            )
            if dist > 0.2:
                raise RuntimeError(f"HFSS face match drift {dist:.3f} mm too large for port {pname}")

            ax = str(p.get("axis", "X")).upper()
            b_p = float(p.get("b_mm", 4.318))
            e_axis = str(p.get("e_field_axis", "Z" if ax in ("X", "Y") else "Y")).upper()
            cx, cy, cz = fc_req
            hb = 0.5 * b_p
            if e_axis == "Z":
                int_line = [[cx, cy, cz - hb], [cx, cy, cz + hb]]
            elif e_axis == "Y":
                int_line = [[cx, cy - hb, cz], [cx, cy + hb, cz]]
            else:
                int_line = [[cx - hb, cy, cz], [cx + hb, cy, cz]]

            n_modes = int(p.get("modes", 1))
            max_modes = max(max_modes, n_modes)
            n_modes_total += n_modes
            bnd = app.wave_port(
                face,
                integration_line=int_line,
                modes=n_modes,
                characteristic_impedance="Zpi",
                name=pname,
                renormalize=bool(p.get("renormalize", False)),
            )
            if not bnd or bnd.name != pname:
                raise RuntimeError(f"Failed to bind Wave Port {pname} onto imported STEP face")
            wave_ports.append(pname)

        if mesh_max_length_mm is not None and float(mesh_max_length_mm) > 0.0:
            app.mesh.assign_length_mesh(
                [s.name for s in solids],
                maximum_length=float(mesh_max_length_mm),
                name="Mesh_STEP",
            )

        setup = app.create_setup(name="Setup1")
        setup.props["Frequency"] = f"{f0_ghz}GHz"
        setup.props["MaximumPasses"] = int(max_passes)
        setup.props["MaxDeltaS"] = float(max_delta_s)
        setup.update()
        app.create_linear_count_sweep(
            setup="Setup1",
            unit="GHz",
            start_frequency=f_lo,
            stop_frequency=f_hi,
            num_of_freq_points=n_pts,
            name="Sweep1",
            sweep_type="Interpolating",
            save_fields=False,
        )

        if not app.analyze_setup("Setup1", blocking=True, cores=4, tasks=1):
            raise RuntimeError(f"HFSS Setup1 solve failed for {case_name}")

        conv_file = tmp_work / "convergence.prop"
        app.export_convergence("Setup1", output_file=str(conv_file))
        if conv_file.is_file():
            conv_text = conv_file.read_text(encoding="utf-8", errors="ignore")

        ext = f"s{max(n_modes_total, 2)}p"
        ts_staged = tmp_work / f"native.{ext}"
        if not app.export_touchstone(setup="Setup1", sweep="Sweep1", output_file=str(ts_staged)) or not ts_staged.is_file():
            raise RuntimeError("Failed to export Touchstone from STEP HFSS solve")

        ref_p = grounded_ports[0]
        if wave_ports and ref_p.get("a_mm"):
            wp_payload = export_waveport_modes(
                app,
                "Setup1 : Sweep1",
                wave_ports,
                n_modes=max_modes,
                out_path=tmp_work / "waveport_modes.json",
            )
            wp_audit_summary = identify_waveguide_modes(
                wp_payload,
                a_mm=ref_p.get("a_mm"),
                b_mm=ref_p.get("b_mm"),
                radius_mm=ref_p.get("radius_mm"),
                er=float((compiled.legacy_layout or {}).get("er", 1.0)),
                band_ghz=(f_lo, f_hi),
            )
        app.save_project()
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)

    # Archive STEP, .aedt, .sNp and optional waveport modes into archive_dir
    arch_aedt = arch / f"{case_name}.aedt"
    arch_ts = arch / ts_staged.name
    arch_step = arch / step_src.name
    shutil.copy2(proj_path, arch_aedt)
    shutil.copy2(ts_staged, arch_ts)
    if step_src != arch_step:
        shutil.copy2(step_src, arch_step)
    if (tmp_work / "waveport_modes.json").is_file():
        shutil.copy2(tmp_work / "waveport_modes.json", arch / "waveport_modes.json")
    if conv_text:
        (arch / "convergence.prop").write_text(conv_text, encoding="utf-8")

    audit3d_out: dict[str, Any] | None = None
    if audit_3d:
        audit3d_out = audit_and_render_aedt_3d(
            arch_aedt,
            arch / "audit3d",
            device_id=case_name,
            is_waveguide=bool(grounded_ports[0].get("a_mm")),
            work_root=tmp_work,
        )

    shutil.rmtree(tmp_work, ignore_errors=True)
    return {
        "solved": True,
        "case_name": case_name,
        "aedt": str(arch_aedt),
        "aedt_sha256": _sha256_file(arch_aedt),
        "touchstone": str(arch_ts),
        "touchstone_sha256": _sha256_file(arch_ts),
        "step": str(arch_step),
        "occt_volume_mm3": round(vol_occt, 6),
        "hfss_volume_mm3": round(vol_hfss, 6),
        "volume_rel_err": round(vol_rel_err, 6),
        "waveport_mode_audit": wp_audit_summary,
        "audit3d_checks_passed": audit3d_out.get("checks_passed") if audit3d_out else None,
        "multiview_grid_png": audit3d_out.get("multiview_grid_png") if audit3d_out else None,
    }
