"""Unit tests for v0.12.1 SMA clearance DRC, DXF/STEP/BOM fab export, and Tool #21 de-embedding."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import ezdxf
import numpy as np

from rf_agent import capabilities
from rf_agent.modeling import (
    build_hairpin_bpf_graph,
    build_siw_bpf_graph,
    build_wilkinson_1to4_graph,
    check_sma_port_clearance,
    compile_planar_graph,
)


def _s_to_t(s: np.ndarray) -> np.ndarray:
    s11, s12, s21, s22 = s[0, 0], s[0, 1], s[1, 0], s[1, 1]
    det = s11 * s22 - s12 * s21
    return (1.0 / s21) * np.array([[s12 * s21 - s11 * s22, s11], [-s22, 1.0]], dtype=complex)


def _t_to_s(t: np.ndarray) -> np.ndarray:
    t11, t12, t21, t22 = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    return (1.0 / t22) * np.array([[t12, t11 * t22 - t12 * t21], [1.0, -t21]], dtype=complex)


def test_sma_clearance_drc_blocks_collision_and_passes_fanouts():
    """check_sma_port_clearance catches <5.8 mm port overlap and accepts SMA-enabled templates."""
    bad_ports = [
        {"name": "P2", "type": "sma", "axis": "X", "x": 30.0, "y": 20.0, "width": 1.6},
        {"name": "P3", "type": "sma", "axis": "X", "x": 30.0, "y": 16.7, "width": 1.6},
    ]
    issues = check_sma_port_clearance(bad_ports, [0.0, 0.0, 30.0, 35.0])
    assert any("sma_port_collision" in msg for msg in issues)

    for g in (
        build_wilkinson_1to4_graph(attach_sma_connectors=True),
        build_hairpin_bpf_graph(attach_sma_connectors=True),
        build_siw_bpf_graph(L_cav_mm=9.3, L_mid_mm=9.9, y_io_mm=3.2, y_mid_mm=1.9, w_taper_end_mm=4.6, attach_sma_connectors=True),
    ):
        comp = compile_planar_graph(g)
        assert comp.drc_summary["passed"] is True, comp.drc_summary


def test_compile_topology_one_click_dxf_step_bom_export(tmp_path):
    """compile_topology(..., export_fab=True) generates valid DXF, mechanical STEP, and BOM files."""
    # 1. Planar 1-to-4 Wilkinson with 5x SMA barrels + 3x 0603 SMD resistors
    w4 = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wilkinson_1to4",
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "wilkinson_4way_sma",
                "output_dir": str(tmp_path / "w4"),
            },
        },
    )
    assert w4["passed"] is True
    fab_w4 = w4["fab_package"]
    doc_w4 = ezdxf.readfile(fab_w4["dxf_path"])
    assert {"BOARD_OUTLINE", "TOP_COPPER", "SMD_PADS", "PORTS_SILKSCREEN"}.issubset({l.dxf.name for l in doc_w4.layers})
    if fab_w4.get("step_status") == "exported":
        assert "ISO-10303-21" in Path(fab_w4["step_path"]).read_text(encoding="utf-8", errors="ignore")[:256]
    with Path(fab_w4["bom_csv_path"]).open("r", encoding="utf-8") as f:
        cats = {row["category"] for row in csv.DictReader(f)}
    assert {"PCB_LAMINATE", "SMD_RESISTOR", "RF_CONNECTOR"}.issubset(cats)

    # 2. SIW 2.5D BPF with SMA + expanded via fence drill circles
    siw = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "siw_bpf",
                "L_cav_mm": 9.3,
                "L_mid_mm": 9.9,
                "y_io_mm": 3.2,
                "y_mid_mm": 1.9,
                "w_taper_end_mm": 4.6,
                "siw_width_mm": 13.2,
                "attach_sma_connectors": True,
                "export_fab": True,
                "name": "siw_bpf_10g_sma",
                "output_dir": str(tmp_path / "siw"),
            },
        },
    )
    assert siw["passed"] is True
    fab_siw = siw["fab_package"]
    doc_siw = ezdxf.readfile(fab_siw["dxf_path"])
    circles = [e for e in doc_siw.modelspace() if e.dxftype() == "CIRCLE"]
    assert len(circles) >= 40
    assert fab_siw["via_drills"] == len(circles)

    # 3. 3D WR-34 H-plane Tee Solid3DIR STEP + BOM
    wg = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "compile_topology",
            "payload": {
                "template": "wr34_hplane_tee",
                "d_sep_mm": 5.0,
                "x_iris_mm": 11.4,
                "p_iris_mm": 1.1,
                "export_fab": True,
                "name": "wr34_tee_fab",
                "output_dir": str(tmp_path / "wg"),
            },
        },
    )
    assert wg["passed"] is True
    fab_wg = wg["fab_package"]
    assert fab_wg["step_status"] == "exported"
    assert "ISO-10303-21" in Path(fab_wg["step_path"]).read_text(encoding="utf-8", errors="ignore")[:256]
    bom_wg = json.loads(Path(fab_wg["bom_json_path"]).read_text(encoding="utf-8"))
    assert any(r["category"] == "WAVEGUIDE_FLANGE" and r["qty"] == 3 for r in bom_wg)


def test_tool21_fixture_deembedding_exact_synthetic_cascade(tmp_path, monkeypatch):
    """rf_design_assist(action='diagnose') Tool #21 de-embedding recovers exact intrinsic 2-port DUT."""
    freqs = np.linspace(9.5, 10.5, 11)

    def _write(path: Path, mats: np.ndarray) -> None:
        lines = ["! synthetic", "# GHz S RI R 50"]
        for f, m in zip(freqs, mats):
            lines.append(
                f"{float(f):.4f} {m[0,0].real:.8e} {m[0,0].imag:.8e} "
                f"{m[1,0].real:.8e} {m[1,0].imag:.8e} "
                f"{m[0,1].real:.8e} {m[0,1].imag:.8e} "
                f"{m[1,1].real:.8e} {m[1,1].imag:.8e}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s_fix_l = np.empty((len(freqs), 2, 2), dtype=complex)
    s_fix_r = np.empty((len(freqs), 2, 2), dtype=complex)
    s_dut_ref = np.empty((len(freqs), 2, 2), dtype=complex)
    s_meas = np.empty((len(freqs), 2, 2), dtype=complex)
    for idx, f in enumerate(freqs):
        # Asymmetric reciprocal fixture with insertion phase & mismatch
        phi = 0.8 * (f - 9.0)
        s11_f = 0.14 * np.exp(-1j * phi)
        s21_f = np.sqrt(1.0 - abs(s11_f) ** 2) * 0.98 * np.exp(-1j * (0.4 * phi + 0.5))
        s22_f = -np.conj(s11_f) * s21_f / np.conj(s21_f)
        sl = np.array([[s11_f, s21_f], [s21_f, s22_f]], dtype=complex)
        sr = np.array([[s22_f, s21_f], [s21_f, s11_f]], dtype=complex)
        # Synthetic BPF DUT (small realistic finite center mismatch so log10 doesn't probe numeric 0)
        det = 1.0 + 1j * 3.0 * (f - 10.0)
        s21_d = 0.84 / det
        s11_d = (0.06 + 1j * 1.4 * (f - 10.0)) / det
        sd = np.array([[s11_d, s21_d], [s21_d, s11_d]], dtype=complex)
        t_tot = _s_to_t(sl) @ _s_to_t(sd) @ _s_to_t(sr)
        s_fix_l[idx] = sl
        s_fix_r[idx] = sr
        s_dut_ref[idx] = sd
        s_meas[idx] = _t_to_s(t_tot)

    p_l = tmp_path / "fix_l.s2p"
    p_dut = tmp_path / "dut_ref.s2p"
    p_meas = tmp_path / "meas.s2p"
    p_out = tmp_path / "deembedded.s2p"
    _write(p_l, s_fix_l)
    _write(p_dut, s_dut_ref)
    _write(p_meas, s_meas)

    monkeypatch.setenv("RF_DIAGNOSE_ALLOWED_DIR", str(tmp_path))
    out = capabilities.invoke(
        "rf_design_assist",
        {
            "action": "diagnose",
            "payload": {
                "touchstone_path": "meas.s2p",
                "fixture_left_touchstone_path": "fix_l.s2p",
                "reference_dut_touchstone_path": "dut_ref.s2p",
                "passband_ghz": [9.8, 10.2],
                "output_s2p_path": "deembedded.s2p",
            },
        },
    )
    assert out["status"] == "HFSS_DEEMBEDDED"
    assert out["tool"] == "tool_21_deembed_2port"
    assert out["degenerate"] is False
    assert out["reference_dut"]["s21_rms_err_db"] < 1e-4
    assert out["reference_dut"]["s11_rms_err_db"] < 1e-4
    assert p_out.is_file()


def test_siw_sma_3d_integrity_no_false_positive_and_catches_thin_sub_short():
    """evaluate_3d_solid_integrity clears via-merged Ground with 0.762mm SIW+SMA yet catches 0.254mm pin-to-GND short."""
    from rf_agent.visual_self_check import evaluate_3d_solid_integrity

    def _solids_for(h_mm: float) -> dict[str, dict]:
        return {
            "Substrate": {"material": "ro4350b", "bounding_box": [0.0, 0.0, -h_mm, 40.0, 25.0, 0.0]},
            "Ground": {"material": "copper", "bounding_box": [0.0, 0.0, -h_mm - 0.035, 40.0, 25.0, 0.0]},
            "SignalCopper": {"material": "copper", "bounding_box": [0.0, 6.0, 0.0, 40.0, 19.0, 0.035]},
            "SMA_P1_Pin": {"material": "copper", "bounding_box": [-5.0, 11.965, -0.475, 1.6, 13.235, 0.795]},
            "SMA_P1_Body": {"material": "copper", "bounding_box": [-5.0, 9.85, -h_mm - 0.635, 2.0, 15.15, 2.81]},
            "SMA_P1_Cap": {"material": "copper", "bounding_box": [-5.5, 9.85, -2.49, -5.0, 15.15, 2.81]},
        }

    sheets = {"SMA_P1_PortSheet": {"bounding_box": [-5.0, 10.39, -1.95, -5.0, 14.61, 2.27]}}
    res_ok = evaluate_3d_solid_integrity(_solids_for(0.762), sheets, is_waveguide=False)
    assert res_ok["passed"] is True, res_ok

    res_short = evaluate_3d_solid_integrity(_solids_for(0.254), sheets, is_waveguide=False)
    assert res_short["passed"] is False
    assert "sma_pin_short_to_ground:SMA_P1_Pin" in res_short["short_circuit_defects"]
