"""Physics-grounded HFSS 2026.1 closed-loop optimization for 2 complex RF devices:
1) Ka-band 25 GHz WR34 H-plane power divider (OCCT/STEP + 0.35 mm CNC fillets)
2) X-band 10 GHz 2-cavity SIW inductive-post BPF (56 vias + PyEDB + 0.1 mm grid)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import _validate_layout, make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.modeling import (
    ComponentInstanceIR,
    ConnectionIR,
    ExternalPortBindIR,
    PlanarGraphIR,
    Solid3DIR,
    Solid3DOpIR,
    SubstrateSpecIR,
    compile_planar_graph,
    compile_solid_3d,
    export_compiled_to_edb,
    import_step_and_solve_hfss,
)

OUT_ROOT = ROOT / "runs" / "rf_agent" / "modeling_v010_closed_loop"
BASE_SHOWCASE_ROOT = ROOT / "runs" / "rf_agent" / "modeling_v010_complex_showcase"
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(name="RO4350B", er=3.66, tand=0.0037, height_mm=0.762, copper_thickness_mm=0.035)

WR34_A = 8.636
WR34_B = 4.318
WR34_FC_TE10 = 17.3571
C_MM_GHZ = 299.792458


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db_arr(z: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-12))


def _db(x: complex) -> float:
    return round(20.0 * math.log10(max(abs(x), 1e-12)), 3)


def _snap01(v: float) -> float:
    return round(round(float(v) / 0.1) * 0.1, 1)


# ---------------------------------------------------------------------------
# Device 1: Ka-band 25 GHz WR34 H-plane Waveguide Divider (OCCT/STEP)
# ---------------------------------------------------------------------------

def build_wr34_tee_ir(
    *,
    d_sep: float,
    x_iris: float,
    p_iris: float,
    w_sep: float = 1.2,
    t_iris: float = 1.2,
    fillet_mm: float = 0.35,
    name: str = "wr34_hplane_tee",
) -> Solid3DIR:
    ops: list[Solid3DOpIR] = [
        Solid3DOpIR(
            name="InputArm",
            op="union",
            shape="box",
            origin_mm=[0.0, -WR34_A / 2.0, 0.0],
            size_mm=[14.0 + WR34_A, WR34_A, WR34_B],
        ),
        Solid3DOpIR(
            name="OutputArms",
            op="union",
            shape="box",
            origin_mm=[14.0, -(12.0 + WR34_A / 2.0), 0.0],
            size_mm=[WR34_A, 24.0 + WR34_A, WR34_B],
        ),
    ]
    if d_sep > 0.05:
        ops.append(
            Solid3DOpIR(
                name="MatchSeptum",
                op="subtract",
                shape="box",
                origin_mm=[round(22.636 - d_sep, 4), -w_sep / 2.0, 0.0],
                size_mm=[round(d_sep, 4), w_sep, WR34_B],
            )
        )
    if p_iris > 0.05:
        ops.extend([
            Solid3DOpIR(
                name="IrisTop",
                op="subtract",
                shape="box",
                origin_mm=[round(x_iris, 4), round(WR34_A / 2.0 - p_iris, 4), 0.0],
                size_mm=[t_iris, round(p_iris, 4), WR34_B],
            ),
            Solid3DOpIR(
                name="IrisBot",
                op="subtract",
                shape="box",
                origin_mm=[round(x_iris, 4), -WR34_A / 2.0, 0.0],
                size_mm=[t_iris, round(p_iris, 4), WR34_B],
            ),
        ])
    return Solid3DIR(
        name=name,
        material="vacuum",
        er=1.0,
        fillet_edges_mm=fillet_mm,
        ops=ops,
        ports=[
            {"name": "P1", "axis": "X", "coord_mm": 0.0, "center_mm": [0.0, 0.0, WR34_B / 2.0], "a_mm": WR34_A, "b_mm": WR34_B, "e_field_axis": "Z", "modes": 2},
            {"name": "P2", "axis": "Y", "coord_mm": 16.318, "center_mm": [18.318, 16.318, WR34_B / 2.0], "a_mm": WR34_A, "b_mm": WR34_B, "e_field_axis": "Z", "modes": 2},
            {"name": "P3", "axis": "Y", "coord_mm": -16.318, "center_mm": [18.318, -16.318, WR34_B / 2.0], "a_mm": WR34_A, "b_mm": WR34_B, "e_field_axis": "Z", "modes": 2},
        ],
    )


def evaluate_wr34_gates(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=6)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    mask = (freqs >= 24.5 - 1e-6) & (freqs <= 25.5 + 1e-6)

    s11_all = _db_arr(S[:, 0, 0])
    s11_band = s11_all[mask]
    s21_band = _db_arr(S[:, 2, 0])[mask]
    s31_band = _db_arr(S[:, 4, 0])[mask]
    s32_band = _db_arr(S[:, 4, 2])[mask]
    imb_band = np.abs(s21_band - s31_band)

    i25 = int(np.argmin(np.abs(freqs - 25.0)))
    i_notch = int(np.argmin(np.abs(S[:, 0, 0])))

    max_s11 = round(float(np.max(s11_band)), 3)
    min_s21 = round(float(np.min(s21_band)), 3)
    min_s31 = round(float(np.min(s31_band)), 3)
    max_imb = round(float(np.max(imb_band)), 4)

    gates = {
        "max_s11_24p5_25p5_le_neg20": max_s11 <= -20.0,
        "min_s21_24p5_25p5_ge_neg3p15": min_s21 >= -3.15,
        "min_s31_24p5_25p5_ge_neg3p15": min_s31 >= -3.15,
        "max_imbalance_le_0p05": max_imb <= 0.05,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": {
            "s11_margin_db": round(-20.0 - max_s11, 3),
            "s21_margin_db": round(min_s21 - (-3.15), 3),
            "s31_margin_db": round(min_s31 - (-3.15), 3),
            "imb_margin_db": round(0.05 - max_imb, 4),
        },
        "metrics": {
            "max_s11_band_db": max_s11,
            "min_s21_band_db": min_s21,
            "min_s31_band_db": min_s31,
            "max_imbalance_db": max_imb,
            "s11_at_24p5_db": round(float(s21 := _db_arr(S[:, 0, 0])[mask][0]), 3),
            "s11_at_25p5_db": round(float(_db_arr(S[:, 0, 0])[mask][-1]), 3),
            "s11_25ghz_db": _db(S[i25, 0, 0]),
            "s11_25ghz_complex": [round(float(S[i25, 0, 0].real), 6), round(float(S[i25, 0, 0].imag), 6)],
            "s21_25ghz_db": _db(S[i25, 2, 0]),
            "s31_25ghz_db": _db(S[i25, 4, 0]),
            "s32_25ghz_db": _db(S[i25, 4, 2]),
            "min_s32_band_db": round(float(np.max(s32_band)), 3),
            "f_notch_ghz": round(float(freqs[i_notch]), 3),
            "s11_notch_db": round(float(s11_all[i_notch]), 3),
        },
    }


def _smith_iris_initial_candidate(s11_25: complex) -> dict[str, Any]:
    """Analytical Smith-chart initial candidate (unverified by HFSS) for WR34 H-plane inductive iris."""
    lam_g = C_MM_GHZ / (25.0 * math.sqrt(1.0 - (WR34_FC_TE10 / 25.0) ** 2))
    beta = 2.0 * math.pi / lam_g
    best_x = None
    best_b = None
    best_score = 1e9
    for xc in np.linspace(3.0, 12.2, 185):
        gamma_x = s11_25 * np.exp(2j * beta * xc)
        if abs(1.0 + gamma_x) < 1e-6:
            continue
        y = (1.0 - gamma_x) / (1.0 + gamma_x)
        g, b = float(y.real), float(y.imag)
        if b > 0.05:
            err = abs(g - 1.0)
            if err < best_score:
                best_score = err
                best_x = float(xc)
                best_b = b
    if best_x is None or best_b is None:
        return {"x_iris": 7.4, "p_iris": 1.3, "note": "fallback; candidate only"}

    # Marcuvitz symmetric H-plane inductive iris: |B/Y0| ~ (lam_g/a) * cot^2(pi*(a - 2p)/(2a))
    cot_val = math.sqrt(max(best_b * WR34_A / lam_g, 1e-4))
    theta = math.atan(1.0 / cot_val)  # pi * (a - 2p) / (2a)
    p_est = 0.5 * WR34_A * (1.0 - 2.0 * theta / math.pi)
    p_iris = float(np.clip(round(p_est, 2), 0.5, 2.8))
    x_iris = float(np.clip(round(best_x - 0.6, 2), 2.0, 11.8))
    return {
        "disclaimer": "Analytical Smith-chart + Marcuvitz initial candidate only; unverified until HFSS solves",
        "lam_g_mm": round(lam_g, 4),
        "x_center_mm": round(best_x, 3),
        "norm_y_at_x": [1.0, round(best_b, 4)],
        "x_iris": x_iris,
        "p_iris": p_iris,
    }


def run_wr34_closed_loop(max_rounds: int = 5) -> dict[str, Any]:
    dev_root = OUT_ROOT / "wr34_hplane_tee_closed_loop"
    dev_root.mkdir(parents=True, exist_ok=True)
    r0_ts = BASE_SHOWCASE_ROOT / "complex_wr34_hplane_tee_step" / "native.s6p"
    r0_eval = evaluate_wr34_gates(r0_ts) if r0_ts.is_file() else None

    history: list[dict[str, Any]] = []
    d_sep, x_iris, p_iris = 4.2, 8.0, 0.0
    t_iris = 1.2
    fillet_mm = 0.35
    prev_p_iris: float | None = None
    prev_s11_at_25: complex | None = None

    for rnd in range(1, max_rounds + 1):
        rdir = dev_root / f"r{rnd}"
        if rdir.exists():
            shutil.rmtree(rdir, ignore_errors=True)
        rdir.mkdir(parents=True, exist_ok=True)

        ir = build_wr34_tee_ir(
            d_sep=d_sep,
            x_iris=x_iris,
            p_iris=p_iris,
            w_sep=1.2,
            t_iris=t_iris,
            fillet_mm=fillet_mm,
            name=f"wr34_tee_r{rnd}",
        )
        step_path = rdir / f"wr34_tee_r{rnd}.step"
        compiled = compile_solid_3d(ir, step_path)
        solve_res = import_step_and_solve_hfss(
            compiled,
            rdir,
            freq_ghz=25.0,
            sweep_ghz=(22.0, 28.0, 61),
            aedt_version="2026.1",
            max_delta_s=0.015,
            max_passes=14,
            mesh_max_length_mm=0.85,
            audit_3d=False,
        )
        ev = evaluate_wr34_gates(Path(solve_res["touchstone"]))
        wp_ok = bool((solve_res.get("waveport_mode_audit") or {}).get("passed"))
        vol_ok = float(solve_res.get("volume_rel_err", 1.0)) < 1e-3

        rec = {
            "round": rnd,
            "params": {"d_sep_mm": round(d_sep, 3), "x_iris_mm": round(x_iris, 3), "p_iris_mm": round(p_iris, 3), "fillet_mm": fillet_mm},
            "aedt": solve_res["aedt"],
            "aedt_sha256": solve_res["aedt_sha256"],
            "touchstone": solve_res["touchstone"],
            "touchstone_sha256": solve_res["touchstone_sha256"],
            "step": solve_res["step"],
            "volume_rel_err": solve_res["volume_rel_err"],
            "waveport_mode_audit_passed": wp_ok,
            "eval": ev,
        }
        history.append(rec)
        print(f"WR34 R{rnd} params={rec['params']} maxS11={ev['metrics']['max_s11_band_db']} "
              f"f_notch={ev['metrics']['f_notch_ghz']}({ev['metrics']['s11_notch_db']}) "
              f"passed={ev['passed'] and wp_ok and vol_ok}")

        if ev["passed"] and wp_ok and vol_ok:
            # Run full 3D visual audit on passing round
            a3 = audit_and_render_aedt_3d(
                Path(solve_res["aedt"]),
                rdir / "audit3d",
                device_id=f"wr34_tee_r{rnd}",
                is_waveguide=True,
                work_root=Path(r"C:\hfss_v4_work\v010_cl\wr34_aud"),
            )
            rec["audit3d_checks_passed"] = a3.get("checks_passed")
            rec["multiview_grid_png"] = a3.get("multiview_grid_png")
            break

        # Physics-grounded update for next round
        s11_c = complex(*ev["metrics"]["s11_25ghz_complex"])
        if rnd == 1:
            cand = _smith_iris_initial_candidate(s11_c)
            rec["smith_candidate"] = cand
            x_iris = cand["x_iris"]
            p_iris = cand["p_iris"]
            prev_p_iris = 0.0
            prev_s11_at_25 = s11_c
            continue

        # Refine from R2+ using HFSS notch location + de-embedded admittance + tilt
        lam_g = C_MM_GHZ / (25.0 * math.sqrt(1.0 - (WR34_FC_TE10 / 25.0) ** 2))
        beta = 2.0 * math.pi / lam_g
        f_notch = float(ev["metrics"]["f_notch_ghz"])
        s11_notch = float(ev["metrics"]["s11_notch_db"])

        # Adjust iris position to center notch on 25.0 GHz: larger x_iris -> shorter line to T -> higher f_notch
        dx = float(np.clip(-0.45 * (f_notch - 25.0), -1.0, 1.0))

        # Check de-embedded g(x_center) at iris center to adjust p_iris / d_sep
        x_center = x_iris + 0.5 * t_iris
        gamma_c = s11_c * np.exp(2j * beta * x_center)
        y_c = (1.0 - gamma_c) / (1.0 + gamma_c) if abs(1.0 + gamma_c) > 1e-6 else 1.0 + 0j
        g_c, b_c = float(y_c.real), float(y_c.imag)

        dp = 0.0
        dd = 0.0
        if s11_notch > -24.0:
            # Notch depth insufficient: use admittance residual at center or step p_iris toward g=1
            # In inductive iris, larger p_iris adds more -jB (lowers b_c) and slightly raises g seen if mismatched
            if abs(b_c) > 0.08:
                dp = float(np.clip(0.35 * b_c, -0.35, 0.35))
            if g_c < 0.85:
                dd = 0.35
            elif g_c > 1.15:
                dd = -0.35
            elif abs(dp) < 0.08:
                # Notch shallow near right center: step p_iris using sign of b_c or alternating probe
                dp = 0.25 if prev_p_iris is None or p_iris >= prev_p_iris else -0.20
        else:
            # Deep notch exists, check bandwidth edges vs center
            if abs(f_notch - 25.0) < 0.25 and ev["metrics"]["max_s11_band_db"] > -20.0:
                # Narrower than +-0.5 GHz around 25 GHz: slightly open matching section
                dd = -0.35
                dp = float(np.clip(0.25 * b_c, -0.25, 0.25))

        prev_p_iris = p_iris
        prev_s11_at_25 = s11_c
        d_sep = float(np.clip(round(d_sep + dd, 2), 1.5, 6.2))
        x_iris = float(np.clip(round(x_iris + dx, 2), 2.0, 11.8))
        p_iris = float(np.clip(round(p_iris + dp, 2), 0.4, 2.9))
        if abs(dx) < 0.02 and abs(dp) < 0.02 and abs(dd) < 0.02:
            # Ensure non-degenerate step when gates remain unmet
            s_lo = float(ev["metrics"]["s11_at_24p5_db"])
            s_hi = float(ev["metrics"]["s11_at_25p5_db"])
            x_iris = float(np.clip(round(x_iris + (0.25 if s_hi < s_lo else -0.25), 2), 2.0, 11.8))

    final_rec = history[-1]
    if "audit3d_checks_passed" not in final_rec:
        a3 = audit_and_render_aedt_3d(
            Path(final_rec["aedt"]),
            Path(final_rec["aedt"]).parent / "audit3d",
            device_id=f"wr34_tee_r{final_rec['round']}",
            is_waveguide=True,
            work_root=Path(r"C:\hfss_v4_work\v010_cl\wr34_aud"),
        )
        final_rec["audit3d_checks_passed"] = a3.get("checks_passed")
        final_rec["multiview_grid_png"] = a3.get("multiview_grid_png")

    plot_path = dev_root / "wr34_tee_closed_loop.png"
    _plot_wr34_comparison(r0_ts, [Path(h["touchstone"]) for h in history], history, plot_path)

    return {
        "device_id": "wr34_hplane_tee_closed_loop",
        "baseline_r0": {"touchstone": str(r0_ts), "eval": r0_eval} if r0_eval else None,
        "rounds_count": len(history),
        "final_passed": bool(final_rec["eval"]["passed"] and final_rec["waveport_mode_audit_passed"] and final_rec["volume_rel_err"] < 1e-3 and final_rec.get("audit3d_checks_passed")),
        "history": history,
        "comparison_plot_png": str(plot_path),
    }


def _plot_wr34_comparison(r0_ts: Path | None, round_ts: list[Path], history: list[dict[str, Any]], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    if r0_ts is not None and r0_ts.is_file():
        ts0 = parse_touchstone(r0_ts, n_ports=6)
        f0, S0 = np.array(ts0["freqs_ghz"]), np.array(ts0["S"])
        ax1.plot(f0, _db_arr(S0[:, 0, 0]), "--", color="#8c969e", lw=1.6, label="R0 baseline (post+septum)")
        ax2.plot(f0, _db_arr(S0[:, 2, 0]), "--", color="#8c969e", lw=1.6, label="R0 S21(TE10)")

    colors = ["#4c72b0", "#dd8452", "#c44e52", "#8172b3", "#1b7837"]
    for idx, (tsp, rec) in enumerate(zip(round_ts, history)):
        ts = parse_touchstone(tsp, n_ports=6)
        f, S = np.array(ts["freqs_ghz"]), np.array(ts["S"])
        is_last = idx == len(history) - 1
        col = "#0f766e" if is_last else colors[idx % len(colors)]
        lw = 2.4 if is_last else 1.3
        lbl = f"R{rec['round']} ({'PASS' if rec['eval']['passed'] else 'tune'})"
        ax1.plot(f, _db_arr(S[:, 0, 0]), color=col, lw=lw, label=lbl)
        ax2.plot(f, _db_arr(S[:, 2, 0]), color=col, lw=lw, label=f"R{rec['round']} S21")
        if is_last:
            ax2.plot(f, _db_arr(S[:, 4, 0]), ":", color="#b45309", lw=1.8, label=f"R{rec['round']} S31")

    ax1.axvspan(24.5, 25.5, color="#e6f4f1", alpha=0.6)
    ax1.axhline(-20.0, color="#b91c1c", ls=":", lw=1.3, label="Gate S11 <= -20 dB")
    ax1.set_title("WR34 H-Plane Divider |S11| (HFSS 2026.1)")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("|S11| (dB)")
    ax1.set_ylim(-42, 0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    ax2.axvspan(24.5, 25.5, color="#e6f4f1", alpha=0.6)
    ax2.axhline(-3.15, color="#b91c1c", ls=":", lw=1.3, label="Gate S21/S31 >= -3.15 dB")
    ax2.set_title("WR34 TE10 Transmission S21 / S31 (HFSS 2026.1)")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("|S21|, |S31| (dB)")
    ax2.set_ylim(-10, -2.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Device 2: X-Band 10 GHz 2-Cavity SIW Inductive-Post BPF (0.1 mm Grid)
# ---------------------------------------------------------------------------

def build_siw_bpf(
    *,
    L_cav_mm: float,
    y_io_mm: float,
    y_mid_mm: float,
    w_taper_end_mm: float,
    n_cavities: int = 2,
    L_mid_mm: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    L_end = _snap01(L_cav_mm)
    L_mid = _snap01(L_mid_mm) if L_mid_mm is not None else L_end
    y_io = _snap01(y_io_mm)
    y_mid_iris = _snap01(y_mid_mm)
    w_tap = _snap01(w_taper_end_mm)
    ncav = max(2, int(n_cavities))

    cav_lengths = [L_end, L_end] if ncav == 2 else [L_end] + [L_mid] * (ncav - 2) + [L_end]
    feed_l = 4.0
    tap_l = 4.0
    siw_l = _snap01(4.0 + sum(cav_lengths))
    siw_w = 12.6

    ir = PlanarGraphIR(
        board_margin_mm=6.0,
        grid_mm=0.1,
        auto_fill_corners=True,
        substrate=SubstrateSpecIR(**SUB_DICT),
        components=[
            ComponentInstanceIR(id="f1", pcell="straight", params={"length_mm": feed_l, "width_mm": 1.6}, anchor={"x": 0.0, "y": 0.0, "angle_deg": 0.0}),
            ComponentInstanceIR(id="t1", pcell="taper", params={"length_mm": tap_l, "w1_mm": 1.6, "w2_mm": w_tap}),
            ComponentInstanceIR(id="siw", pcell="straight", params={"length_mm": siw_l, "width_mm": siw_w}),
            ComponentInstanceIR(id="t2", pcell="taper", params={"length_mm": tap_l, "w1_mm": w_tap, "w2_mm": 1.6}),
            ComponentInstanceIR(id="f2", pcell="straight", params={"length_mm": feed_l, "width_mm": 1.6}),
        ],
        connections=[
            ConnectionIR(src="f1.o2", dst="t1.o1"),
            ConnectionIR(src="t1.o2", dst="siw.o1"),
            ConnectionIR(src="siw.o2", dst="t2.o1"),
            ConnectionIR(src="t2.o2", dst="f2.o1"),
        ],
        ports=[
            ExternalPortBindIR(name="P1", target="f1.o1", port_type="lumped", extend_to_board_edge=True),
            ExternalPortBindIR(name="P2", target="f2.o2", port_type="lumped", extend_to_board_edge=True),
        ],
    )
    compiled = compile_planar_graph(ir)
    p1 = next(p for p in compiled.port_anchors if p.name == "P1")
    x_siw0 = _snap01(float(p1.x) + feed_l + tap_l)
    x_siw1 = _snap01(x_siw0 + siw_l)
    yc = _snap01(float(p1.y))

    compiled.legacy_layout["via_fences"] = [
        {
            "name": "SIW_Wall_Bot",
            "role": "siw_wall",
            "points": [[_snap01(x_siw0 + 0.8), _snap01(yc - 5.6)], [_snap01(x_siw1 - 0.8), _snap01(yc - 5.6)]],
            "pitch_mm": 0.95,
            "drill_mm": 0.5,
            "solid": True,
            "siw_max_freq_ghz": 12.0,
            "er": 3.66,
        },
        {
            "name": "SIW_Wall_Top",
            "role": "siw_wall",
            "points": [[_snap01(x_siw0 + 0.8), _snap01(yc + 5.6)], [_snap01(x_siw1 - 0.8), _snap01(yc + 5.6)]],
            "pitch_mm": 0.95,
            "drill_mm": 0.5,
            "solid": True,
            "siw_max_freq_ghz": 12.0,
            "er": 3.66,
        },
    ]
    vias_list: list[dict[str, Any]] = []
    x_cur = _snap01(x_siw0 + 2.0)
    for k in range(ncav + 1):
        xk = _snap01(x_cur)
        is_outer = k == 0 or k == ncav
        yk = y_io if is_outer else y_mid_iris
        tag = "In" if k == 0 else ("Out" if k == ncav else (f"Mid{k}" if ncav > 2 else "Mid"))
        vias_list.append({"name": f"Iris_{tag}_Bot", "x": xk, "y": _snap01(yc - yk), "drill_mm": 0.6, "solid": True})
        vias_list.append({"name": f"Iris_{tag}_Top", "x": xk, "y": _snap01(yc + yk), "drill_mm": 0.6, "solid": True})
        if k < ncav:
            x_cur = _snap01(x_cur + cav_lengths[k])
    compiled.legacy_layout["vias"] = vias_list
    vinfo = _validate_layout(compiled.legacy_layout)
    return compiled, vinfo


def evaluate_siw_gates(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=2)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    s11 = _db_arr(S[:, 0, 0])
    s21 = _db_arr(S[:, 1, 0])

    m_pass = (freqs >= 9.80 - 1e-6) & (freqs <= 10.20 + 1e-6)
    m_sb_lo = (freqs >= 7.00 - 1e-6) & (freqs <= 8.80 + 1e-6)
    m_sb_hi = (freqs >= 11.20 - 1e-6) & (freqs <= 13.00 + 1e-6)
    i10 = int(np.argmin(np.abs(freqs - 10.0)))

    max_s11_pb = round(float(np.max(s11[m_pass])), 3)
    min_s21_pb = round(float(np.min(s21[m_pass])), 3)
    s21_10g = round(float(s21[i10]), 3)
    max_s21_lo = round(float(np.max(s21[m_sb_lo])), 3)
    max_s21_hi = round(float(np.max(s21[m_sb_hi])), 3)

    # Identify reflection poles in 9.0–11.2 GHz
    m_srch = (freqs >= 9.2) & (freqs <= 11.0)
    f_srch, s11_srch = freqs[m_srch], s11[m_srch]
    poles: list[float] = []
    for k in range(1, len(s11_srch) - 1):
        if s11_srch[k] < s11_srch[k - 1] and s11_srch[k] <= s11_srch[k + 1] and s11_srch[k] < -7.0:
            poles.append(round(float(f_srch[k]), 3))
    if len(poles) >= 2:
        f_center = round(0.5 * (poles[0] + poles[-1]), 3)
        bw_poles = round(poles[-1] - poles[0], 3)
    elif len(poles) == 1:
        f_center = poles[0]
        bw_poles = 0.0
    else:
        f_center = round(float(f_srch[int(np.argmin(s11_srch))]), 3)
        bw_poles = 0.0

    gates = {
        "max_s11_pb_le_neg15": max_s11_pb <= -15.0,
        "min_s21_pb_ge_neg2p0": min_s21_pb >= -2.0,
        "s21_10ghz_ge_neg1p7": s21_10g >= -1.7,
        "sb_lo_le_neg28": max_s21_lo <= -28.0,
        "sb_hi_le_neg18": max_s21_hi <= -18.0,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": {
            "s11_pb_margin_db": round(-15.0 - max_s11_pb, 3),
            "s21_pb_margin_db": round(min_s21_pb - (-2.0), 3),
            "s21_10g_margin_db": round(s21_10g - (-1.7), 3),
            "sb_lo_margin_db": round(-28.0 - max_s21_lo, 3),
            "sb_hi_margin_db": round(-18.0 - max_s21_hi, 3),
        },
        "metrics": {
            "max_s11_pb_db": max_s11_pb,
            "s11_9p8_db": round(float(s11[m_pass][0]), 3),
            "s11_10p0_db": round(float(s11[i10]), 3),
            "s11_10p2_db": round(float(s11[m_pass][-1]), 3),
            "min_s21_pb_db": min_s21_pb,
            "s21_10ghz_db": s21_10g,
            "max_s21_lo_sb_db": max_s21_lo,
            "max_s21_hi_sb_db": max_s21_hi,
            "poles_ghz": poles,
            "f_center_est_ghz": f_center,
            "pole_span_ghz": bw_poles,
        },
    }


def run_siw_closed_loop(max_rounds: int = 5) -> dict[str, Any]:
    dev_root = OUT_ROOT / "siw_bpf_10g_closed_loop"
    dev_root.mkdir(parents=True, exist_ok=True)
    r0_ts = BASE_SHOWCASE_ROOT / "complex_siw_bpf_10g" / "native.s2p"
    r0_eval = evaluate_siw_gates(r0_ts) if r0_ts.is_file() else None

    history: list[dict[str, Any]] = []
    # R1 physics step from R0 (L_cav=10.0, y_io=2.8, y_mid=2.2, w_tap=3.6)
    L_cav, y_io, y_mid, w_tap = 9.9, 3.0, 2.1, 3.8
    seen_params: set[tuple[float, float, float, float]] = set()

    for rnd in range(1, max_rounds + 1):
        seen_params.add((L_cav, y_io, y_mid, w_tap))
        cid = f"siw_bpf_r{rnd}"
        work_root = Path(rf"C:\hfss_v4_work\v010_cl\siw_r{rnd}")
        work_root.mkdir(parents=True, exist_ok=True)
        old_arch = dev_root / cid
        if old_arch.exists():
            shutil.rmtree(old_arch, ignore_errors=True)

        compiled, vinfo = build_siw_bpf(L_cav_mm=L_cav, y_io_mm=y_io, y_mid_mm=y_mid, w_taper_end_mm=w_tap)
        assert compiled.drc_summary["passed"] is True, compiled.drc_summary
        assert all(fa["siw_leakage_ok"] for fa in vinfo["fence_audits"]), vinfo["fence_audits"]

        meta = {
            "case_id": cid,
            "family_id": "cl_siw_bpf",
            "topology": "cl_siw_bpf",
            "n_ports": 2,
            "center_ghz": 10.0,
            "start_ghz": 7.0,
            "stop_ghz": 13.0,
            "points": 121,
            "airbox_margin_xy_mm": 35.0,
            "airbox_margin_z_mm": 35.0,
        }
        case_dir = build_and_solve_parametric_v4(
            layout_fn=None,
            params={},
            var_meta={},
            meta=meta,
            substrate=SUB_SPEC,
            grid_mm=None,
            max_delta_s=0.02,
            max_passes=18,
            sweep_type="Interpolating",
            custom_3d_builder=make_unified_builder(compiled.legacy_layout),
            archive_root=dev_root,
            work_root=work_root,
            force_resolve=True,
        )
        aedt_path = case_dir / f"{cid}.aedt"
        ts_path = case_dir / "native.s2p"
        ev = evaluate_siw_gates(ts_path)

        rec: dict[str, Any] = {
            "round": rnd,
            "params": {"L_cav_mm": L_cav, "y_io_mm": y_io, "y_mid_mm": y_mid, "w_taper_end_mm": w_tap},
            "aedt": str(aedt_path),
            "aedt_sha256": _sha256(aedt_path),
            "touchstone": str(ts_path),
            "touchstone_sha256": _sha256(ts_path),
            "fence_audits": vinfo["fence_audits"],
            "eval": ev,
        }
        history.append(rec)
        print(f"SIW R{rnd} params={rec['params']} maxS11_pb={ev['metrics']['max_s11_pb_db']} "
              f"S21_10={ev['metrics']['s21_10ghz_db']} f_c={ev['metrics']['f_center_est_ghz']} "
              f"passed={ev['passed']}")

        if ev["passed"]:
            a3 = audit_and_render_aedt_3d(
                aedt_path,
                case_dir / "audit3d",
                device_id=cid,
                work_root=work_root,
                layout_args={**compiled.legacy_layout, "substrate": SUB_DICT},
            )
            edb_res = export_compiled_to_edb(compiled, dev_root / f"{cid}.aedb", edb_version="2026.1")
            rec["audit3d_checks_passed"] = a3.get("checks_passed")
            rec["multiview_grid_png"] = a3.get("multiview_grid_png")
            rec["roi_zoom_png"] = (a3.get("visual_self_check") or {}).get("roi_zoom_png")
            rec["aedb_export"] = edb_res
            break

        # Coupled-resonator HFSS-grounded update rule on 0.1 mm grid
        m = ev["metrics"]
        f_c = float(m["f_center_est_ghz"])
        s_lo_e, s_mid_e, s_hi_e = float(m["s11_9p8_db"]), float(m["s11_10p0_db"]), float(m["s11_10p2_db"])

        dL = 0.0
        if f_c < 9.97:
            dL = -0.1
        elif f_c > 10.03:
            dL = +0.1

        dy_mid, dy_io = 0.0, 0.0
        if s_mid_e > max(s_lo_e, s_hi_e) and s_mid_e > -15.0:
            # Center hump over-coupled -> tighten k12 (smaller y_mid) and/or widen y_io
            dy_mid = -0.1
            if s_mid_e > -12.0:
                dy_io = +0.1
        elif max(s_lo_e, s_hi_e) > -15.0:
            # Band edges rolling off
            if s_mid_e <= -17.0:
                # Under-coupled / narrow bandwidth -> widen y_mid and y_io
                dy_mid = +0.1
                dy_io = +0.1
            elif s_hi_e > s_lo_e + 3.0 and dL == 0.0:
                dL = -0.1
            elif s_lo_e > s_hi_e + 3.0 and dL == 0.0:
                dL = +0.1
            else:
                dy_io = +0.1
        elif not ev["gates"]["sb_hi_le_neg18"]:
            dy_mid = -0.1

        L_cand = float(np.clip(_snap01(L_cav + dL), 9.4, 10.4))
        ym_cand = float(np.clip(_snap01(y_mid + dy_mid), 1.6, 2.5))
        yio_cand = float(np.clip(_snap01(y_io + dy_io), 2.6, 3.6))
        if (L_cand, yio_cand, ym_cand, w_tap) in seen_params:
            ym_cand = float(np.clip(_snap01(ym_cand - 0.1), 1.6, 2.5))
            if (L_cand, yio_cand, ym_cand, w_tap) in seen_params:
                yio_cand = float(np.clip(_snap01(yio_cand + 0.1), 2.6, 3.6))
        L_cav, y_io, y_mid = L_cand, yio_cand, ym_cand

    final_rec = history[-1]
    if "audit3d_checks_passed" not in final_rec:
        compiled, _ = build_siw_bpf(**{
            "L_cav_mm": final_rec["params"]["L_cav_mm"],
            "y_io_mm": final_rec["params"]["y_io_mm"],
            "y_mid_mm": final_rec["params"]["y_mid_mm"],
            "w_taper_end_mm": final_rec["params"]["w_taper_end_mm"],
        })
        a3 = audit_and_render_aedt_3d(
            Path(final_rec["aedt"]),
            Path(final_rec["aedt"]).parent / "audit3d",
            device_id=f"siw_bpf_r{final_rec['round']}",
            work_root=Path(rf"C:\hfss_v4_work\v010_cl\siw_aud"),
            layout_args={**compiled.legacy_layout, "substrate": SUB_DICT},
        )
        edb_res = export_compiled_to_edb(compiled, dev_root / f"siw_bpf_r{final_rec['round']}.aedb", edb_version="2026.1")
        final_rec["audit3d_checks_passed"] = a3.get("checks_passed")
        final_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
        final_rec["roi_zoom_png"] = (a3.get("visual_self_check") or {}).get("roi_zoom_png")
        final_rec["aedb_export"] = edb_res

    plot_path = dev_root / "siw_bpf_closed_loop.png"
    _plot_siw_comparison(r0_ts, [Path(h["touchstone"]) for h in history], history, plot_path)

    return {
        "device_id": "siw_bpf_10g_closed_loop",
        "baseline_r0": {"touchstone": str(r0_ts), "eval": r0_eval} if r0_eval else None,
        "rounds_count": len(history),
        "final_passed": bool(final_rec["eval"]["passed"] and final_rec.get("audit3d_checks_passed")),
        "history": history,
        "comparison_plot_png": str(plot_path),
    }


def _plot_siw_comparison(r0_ts: Path | None, round_ts: list[Path], history: list[dict[str, Any]], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    if r0_ts is not None and r0_ts.is_file():
        ts0 = parse_touchstone(r0_ts, n_ports=2)
        f0, S0 = np.array(ts0["freqs_ghz"]), np.array(ts0["S"])
        ax1.plot(f0, _db_arr(S0[:, 0, 0]), "--", color="#8c969e", lw=1.6, label="R0 baseline (10.0/2.8/2.2)")
        ax2.plot(f0, _db_arr(S0[:, 1, 0]), "--", color="#8c969e", lw=1.6, label="R0 |S21|")

    colors = ["#4c72b0", "#dd8452", "#c44e52", "#8172b3", "#1b7837"]
    for idx, (tsp, rec) in enumerate(zip(round_ts, history)):
        ts = parse_touchstone(tsp, n_ports=2)
        f, S = np.array(ts["freqs_ghz"]), np.array(ts["S"])
        is_last = idx == len(history) - 1
        col = "#0f766e" if is_last else colors[idx % len(colors)]
        lw = 2.4 if is_last else 1.3
        lbl = f"R{rec['round']} ({'PASS' if rec['eval']['passed'] else 'tune'})"
        ax1.plot(f, _db_arr(S[:, 0, 0]), color=col, lw=lw, label=lbl)
        ax2.plot(f, _db_arr(S[:, 1, 0]), color=col, lw=lw, label=lbl)

    ax1.axvspan(9.80, 10.20, color="#e6f4f1", alpha=0.6)
    ax1.plot([9.80, 10.20], [-15.0, -15.0], color="#b91c1c", ls=":", lw=1.5, label="Gate <= -15 dB")
    ax1.set_title("X-Band SIW BPF |S11| (HFSS 2026.1)")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("|S11| (dB)")
    ax1.set_xlim(9.0, 11.2)
    ax1.set_ylim(-35, 0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    ax2.axvspan(9.80, 10.20, color="#e6f4f1", alpha=0.6)
    ax2.plot([7.0, 8.8], [-28.0, -28.0], color="#b91c1c", ls=":", lw=1.5, label="SB gates (-28 / -18 dB)")
    ax2.plot([11.2, 13.0], [-18.0, -18.0], color="#b91c1c", ls=":", lw=1.5)
    ax2.plot([9.8, 10.2], [-2.0, -2.0], color="#0369a1", ls=":", lw=1.5, label="PB gate >= -2.0 dB")
    ax2.set_title("X-Band SIW BPF |S21| (HFSS 2026.1)")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("|S21| (dB)")
    ax2.set_xlim(7.0, 13.0)
    ax2.set_ylim(-50, 0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _measure_siw_crossing_center(ts_path: Path) -> float:
    """Measure passband center from -15 dB (fallback -12 dB) S11 crossings in Touchstone."""
    ts = parse_touchstone(ts_path, n_ports=2)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    s11 = _db_arr(np.array(ts["S"], dtype=complex)[:, 0, 0])
    for thresh in (-15.0, -12.0, -10.0):
        m = (freqs >= 9.3) & (freqs <= 10.7) & (s11 <= thresh)
        if np.any(m):
            f_sub = freqs[m]
            return round(0.5 * float(f_sub[0] + f_sub[-1]), 4)
    return float(freqs[int(np.argmin(s11))])


def _run_siw_single_round(
    *,
    rnd: int,
    L_cav: float,
    y_io: float,
    y_mid: float,
    w_tap: float,
    n_cavities: int,
    dev_root: Path,
    L_mid: float | None = None,
) -> tuple[dict[str, Any], Any]:
    cid = f"siw_bpf_r{rnd}"
    work_root = Path(rf"C:\hfss_v4_work\v010_cl\siw_r{rnd}")
    work_root.mkdir(parents=True, exist_ok=True)
    old_arch = dev_root / cid
    if old_arch.exists():
        shutil.rmtree(old_arch, ignore_errors=True)

    compiled, vinfo = build_siw_bpf(
        L_cav_mm=L_cav,
        y_io_mm=y_io,
        y_mid_mm=y_mid,
        w_taper_end_mm=w_tap,
        n_cavities=n_cavities,
        L_mid_mm=L_mid,
    )
    assert compiled.drc_summary["passed"] is True, compiled.drc_summary
    assert all(fa["siw_leakage_ok"] for fa in vinfo["fence_audits"]), vinfo["fence_audits"]

    meta = {
        "case_id": cid,
        "family_id": "cl_siw_bpf",
        "topology": "cl_siw_bpf",
        "n_ports": 2,
        "center_ghz": 10.0,
        "start_ghz": 7.0,
        "stop_ghz": 13.0,
        "points": 121,
        "airbox_margin_xy_mm": 35.0,
        "airbox_margin_z_mm": 35.0,
    }
    case_dir = build_and_solve_parametric_v4(
        layout_fn=None,
        params={},
        var_meta={},
        meta=meta,
        substrate=SUB_SPEC,
        grid_mm=None,
        max_delta_s=0.02,
        max_passes=18,
        sweep_type="Interpolating",
        custom_3d_builder=make_unified_builder(compiled.legacy_layout),
        archive_root=dev_root,
        work_root=work_root,
        force_resolve=True,
    )
    aedt_path = case_dir / f"{cid}.aedt"
    ts_path = case_dir / "native.s2p"
    ev = evaluate_siw_gates(ts_path)
    ev["metrics"]["f_center_crossing_ghz"] = _measure_siw_crossing_center(ts_path)

    rec: dict[str, Any] = {
        "round": rnd,
        "params": {
            "n_cavities": n_cavities,
            "L_cav_mm": L_cav,
            "L_mid_mm": L_mid if L_mid is not None else L_cav,
            "y_io_mm": y_io,
            "y_mid_mm": y_mid,
            "w_taper_end_mm": w_tap,
        },
        "aedt": str(aedt_path),
        "aedt_sha256": _sha256(aedt_path),
        "touchstone": str(ts_path),
        "touchstone_sha256": _sha256(ts_path),
        "fence_audits": vinfo["fence_audits"],
        "eval": ev,
    }
    print(
        f"SIW R{rnd} params={rec['params']} maxS11_pb={ev['metrics']['max_s11_pb_db']} "
        f"S21_10={ev['metrics']['s21_10ghz_db']} SB_hi={ev['metrics']['max_s21_hi_sb_db']} "
        f"f_cross={ev['metrics']['f_center_crossing_ghz']} passed={ev['passed']}"
    )
    return rec, compiled


def run_siw_recovery() -> dict[str, Any]:
    """Preserve WR34 R4 pass + SIW R1-R5 history; run targeted R6-R8 recovery on 0.1 mm grid."""
    summary_file = OUT_ROOT / "closed_loop_summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    siw_entry = summary["siw_bpf_10g_closed_loop"]
    dev_root = OUT_ROOT / "siw_bpf_10g_closed_loop"
    r0_ts = BASE_SHOWCASE_ROOT / "complex_siw_bpf_10g" / "native.s2p"

    # Keep R1..R5 untouched for full traceability; clear prior recovery rounds >= 6 if re-running
    base_history = [h for h in siw_entry["history"] if int(h["round"]) <= 5]
    rec_history: list[dict[str, Any]] = []

    # R6: N=2 controlled step from R1 (shorten L_cav 9.9->9.8 to center onto 10.0 GHz, tighten y_io 3.0->2.9)
    rec6, comp6 = _run_siw_single_round(
        rnd=6, L_cav=9.8, y_io=2.9, y_mid=2.1, w_tap=3.6, n_cavities=2, dev_root=dev_root
    )
    rec_history.append(rec6)
    final_rec, final_comp = rec6, comp6

    if not rec6["eval"]["passed"]:
        m6 = rec6["eval"]["metrics"]
        g6 = rec6["eval"]["gates"]
        fc6 = float(m6["f_center_crossing_ghz"])
        dL = -0.1 if fc6 < 9.97 else (+0.1 if fc6 > 10.03 else 0.0)
        L7 = float(np.clip(_snap01(9.8 + dL), 9.4, 10.2))
        s10 = float(m6["s11_10p0_db"])
        s98, s102 = float(m6["s11_9p8_db"]), float(m6["s11_10p2_db"])

        if s10 <= -17.0 and max(s98, s102) > -15.0:
            y_io7, y_mid7 = 2.9, 2.2
        elif s10 > -15.0:
            y_mid7 = 2.0
            y_io7 = 3.0 if float(m6["max_s21_hi_sb_db"]) <= -19.5 else 2.9
        elif (not g6["sb_hi_le_neg18"]) and g6["max_s11_pb_le_neg15"]:
            y_io7, y_mid7 = 2.8, 2.1
        else:
            y_io7, y_mid7 = 2.8, 2.2

        rec7, comp7 = _run_siw_single_round(
            rnd=7, L_cav=L7, y_io=y_io7, y_mid=y_mid7, w_tap=3.6, n_cavities=2, dev_root=dev_root
        )
        rec_history.append(rec7)
        final_rec, final_comp = rec7, comp7

        if not rec7["eval"]["passed"]:
            # R8: 3-cavity SIW BPF fallback on 0.1 mm grid for sharper stopband + wider flat passband
            rec8, comp8 = _run_siw_single_round(
                rnd=8, L_cav=9.8, y_io=3.0, y_mid=2.2, w_tap=3.6, n_cavities=3, dev_root=dev_root
            )
            rec_history.append(rec8)
            final_rec, final_comp = rec8, comp8

    rnd_fin = int(final_rec["round"])
    aedt_fin = Path(final_rec["aedt"])
    a3 = audit_and_render_aedt_3d(
        aedt_fin,
        aedt_fin.parent / "audit3d",
        device_id=f"siw_bpf_r{rnd_fin}",
        work_root=Path(rf"C:\hfss_v4_work\v010_cl\siw_aud_r{rnd_fin}"),
        layout_args={**final_comp.legacy_layout, "substrate": SUB_DICT},
    )
    edb_res = export_compiled_to_edb(final_comp, dev_root / f"siw_bpf_r{rnd_fin}.aedb", edb_version="2026.1")
    final_rec["audit3d_checks_passed"] = a3.get("checks_passed")
    final_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
    final_rec["roi_zoom_png"] = (a3.get("visual_self_check") or {}).get("roi_zoom_png")
    final_rec["aedb_export"] = edb_res

    plot_items = [base_history[0]] + rec_history  # Plot R0, R1, and R6..final for clarity
    plot_path = dev_root / "siw_bpf_closed_loop.png"
    _plot_siw_comparison(r0_ts, [Path(h["touchstone"]) for h in plot_items], plot_items, plot_path)

    full_hist = base_history + rec_history
    siw_entry["history"] = full_hist
    siw_entry["rounds_count"] = len(full_hist)
    siw_entry["final_passed"] = bool(final_rec["eval"]["passed"] and final_rec.get("audit3d_checks_passed"))
    siw_entry["comparison_plot_png"] = str(plot_path)
    summary["siw_bpf_10g_closed_loop"] = siw_entry
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SIW RECOVERY WRITTEN:", summary_file, "final_passed=", siw_entry["final_passed"])
    return summary


def _next_siw_n3_params(
    rec: dict[str, Any],
    seen: set[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    """Propose next Cohn-compensated N=3 parameter tuple on 0.1 mm grid from HFSS metrics."""
    p = rec["params"]
    L_end = float(p["L_cav_mm"])
    L_mid = float(p["L_mid_mm"])
    y_io = float(p["y_io_mm"])
    y_mid = float(p["y_mid_mm"])
    m = rec["eval"]["metrics"]

    fc = float(m["f_center_crossing_ghz"])
    dL_all = -0.1 if fc < 9.96 else (+0.1 if fc > 10.04 else 0.0)
    dL_mid_extra = 0.0
    dy_io = 0.0
    dy_mid = 0.0

    poles = list(m.get("poles_ghz") or [])
    s98, s100, s102 = float(m["s11_9p8_db"]), float(m["s11_10p0_db"]), float(m["s11_10p2_db"])
    sb_hi = float(m["max_s21_hi_sb_db"])
    pole_span = float(m.get("pole_span_ghz", 0.0))

    if len(poles) >= 2 and s100 > -15.0:
        if max(poles) > 10.25:
            dL_mid_extra = +0.1
            if pole_span > 0.45:
                dy_mid = -0.1
        elif min(poles) < 9.75:
            dL_mid_extra = -0.1
        else:
            if sb_hi <= -20.5 and y_io < 3.4:
                dy_io = +0.1
            else:
                dy_mid = -0.1
    elif max(s98, s102) > -15.0 and s100 <= -16.0:
        if s102 > s98 + 3.0:
            dL_all = -0.1
        elif s98 > s102 + 3.0:
            dL_all = +0.1
        else:
            dy_mid = +0.1
            if sb_hi <= -21.0:
                dy_io = +0.1
    elif not rec["eval"]["gates"]["s21_10ghz_ge_neg1p7"] or not rec["eval"]["gates"]["min_s21_pb_ge_neg2p0"]:
        dy_io = +0.1
        dy_mid = +0.1

    L_end_n = float(np.clip(_snap01(L_end + dL_all), 9.4, 10.4))
    L_mid_n = float(np.clip(_snap01(L_mid + dL_all + dL_mid_extra), 10.0, 11.2))
    y_io_n = float(np.clip(_snap01(y_io + dy_io), 2.8, 3.5))
    y_mid_n = float(np.clip(_snap01(y_mid + dy_mid), 1.8, 2.4))

    if (L_end_n, L_mid_n, y_io_n, y_mid_n) in seen:
        L_mid_n = float(np.clip(_snap01(L_mid_n + 0.1), 10.0, 11.2))
        if (L_end_n, L_mid_n, y_io_n, y_mid_n) in seen:
            y_io_n = float(np.clip(_snap01(y_io_n + 0.1), 2.8, 3.5))
    return L_end_n, L_mid_n, y_io_n, y_mid_n


def run_siw_n3_tuning() -> dict[str, Any]:
    """Preserve WR34 R4 pass + SIW R1-R8 history; run Cohn-compensated N=3 R9-R11 rounds."""
    summary_file = OUT_ROOT / "closed_loop_summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    siw_entry = summary["siw_bpf_10g_closed_loop"]
    dev_root = OUT_ROOT / "siw_bpf_10g_closed_loop"
    r0_ts = BASE_SHOWCASE_ROOT / "complex_siw_bpf_10g" / "native.s2p"

    base_history = [h for h in siw_entry["history"] if int(h["round"]) <= 8]
    n3_history: list[dict[str, Any]] = []
    seen: set[tuple[float, float, float, float]] = set()

    L_end, L_mid, y_io, y_mid, w_tap = 9.9, 10.6, 3.1, 2.1, 3.8
    final_rec: dict[str, Any] | None = None
    final_comp: Any = None

    for rnd in (9, 10, 11):
        seen.add((L_end, L_mid, y_io, y_mid))
        rec, comp = _run_siw_single_round(
            rnd=rnd,
            L_cav=L_end,
            L_mid=L_mid,
            y_io=y_io,
            y_mid=y_mid,
            w_tap=w_tap,
            n_cavities=3,
            dev_root=dev_root,
        )
        n3_history.append(rec)
        final_rec, final_comp = rec, comp
        if rec["eval"]["passed"]:
            break
        L_end, L_mid, y_io, y_mid = _next_siw_n3_params(rec, seen)

    assert final_rec is not None and final_comp is not None
    rnd_fin = int(final_rec["round"])
    aedt_fin = Path(final_rec["aedt"])
    a3 = audit_and_render_aedt_3d(
        aedt_fin,
        aedt_fin.parent / "audit3d",
        device_id=f"siw_bpf_r{rnd_fin}",
        work_root=Path(rf"C:\hfss_v4_work\v010_cl\siw_aud_r{rnd_fin}"),
        layout_args={**final_comp.legacy_layout, "substrate": SUB_DICT},
    )
    edb_res = export_compiled_to_edb(final_comp, dev_root / f"siw_bpf_r{rnd_fin}.aedb", edb_version="2026.1")
    final_rec["audit3d_checks_passed"] = a3.get("checks_passed")
    final_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
    final_rec["roi_zoom_png"] = (a3.get("visual_self_check") or {}).get("roi_zoom_png")
    final_rec["aedb_export"] = edb_res

    # Plot R0 baseline, R6 (best N=2), R8 (uncompensated N=3), and R9..final cleanly
    by_round = {int(h["round"]): h for h in base_history}
    plot_items = [h for r in (6, 8) if (h := by_round.get(r)) is not None] + n3_history
    plot_path = dev_root / "siw_bpf_closed_loop.png"
    _plot_siw_comparison(r0_ts, [Path(h["touchstone"]) for h in plot_items], plot_items, plot_path)

    full_hist = base_history + n3_history
    siw_entry["history"] = full_hist
    siw_entry["rounds_count"] = len(full_hist)
    siw_entry["final_passed"] = bool(final_rec["eval"]["passed"] and final_rec.get("audit3d_checks_passed"))
    siw_entry["comparison_plot_png"] = str(plot_path)
    summary["siw_bpf_10g_closed_loop"] = siw_entry
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SIW N3 TUNING WRITTEN:", summary_file, "final_passed=", siw_entry["final_passed"])
    return summary


def run_dry_run() -> dict[str, Any]:
    dry_dir = OUT_ROOT / "_dry_run"
    if dry_dir.exists():
        shutil.rmtree(dry_dir, ignore_errors=True)
    dry_dir.mkdir(parents=True, exist_ok=True)

    c_r1 = compile_solid_3d(build_wr34_tee_ir(d_sep=4.2, x_iris=8.0, p_iris=0.0, fillet_mm=0.35), dry_dir / "wr34_r1.step")
    c_r2 = compile_solid_3d(build_wr34_tee_ir(d_sep=4.2, x_iris=8.0, p_iris=1.4, fillet_mm=0.35), dry_dir / "wr34_r2.step")
    c_siw2, vinfo2 = build_siw_bpf(L_cav_mm=9.8, y_io_mm=2.9, y_mid_mm=2.1, w_taper_end_mm=3.6, n_cavities=2)
    assert c_siw2.drc_summary["passed"] is True, c_siw2.drc_summary
    edb_siw2 = export_compiled_to_edb(c_siw2, dry_dir / "siw_r6_n2.aedb", edb_version="2026.1")

    c_siw3, vinfo3 = build_siw_bpf(
        L_cav_mm=9.9, L_mid_mm=10.6, y_io_mm=3.1, y_mid_mm=2.1, w_taper_end_mm=3.8, n_cavities=3
    )
    assert c_siw3.drc_summary["passed"] is True, c_siw3.drc_summary
    edb_siw3 = export_compiled_to_edb(c_siw3, dry_dir / "siw_r9_n3.aedb", edb_version="2026.1")

    res = {
        "wr34_r1_septum": {"vol": c_r1.brep_audit["volume_mm3"], "faces": c_r1.brep_audit["faces_count"], "valid": c_r1.brep_audit["is_valid"]},
        "wr34_r2_septum_iris": {"vol": c_r2.brep_audit["volume_mm3"], "faces": c_r2.brep_audit["faces_count"], "valid": c_r2.brep_audit["is_valid"]},
        "siw_r6_n2": {"vias": len(vinfo2["vias"]), "fence_audits": vinfo2["fence_audits"], "edb_vias": edb_siw2["vias_created"], "edb_ports": edb_siw2["ports_created"]},
        "siw_r9_n3": {"board_mm": c_siw3.board_mm, "vias": len(vinfo3["vias"]), "fence_audits": vinfo3["fence_audits"], "edb_vias": edb_siw3["vias_created"], "edb_ports": edb_siw3["ports_created"]},
    }
    print("CLOSED_LOOP_DRY_RUN_OK:", json.dumps(res, indent=2))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["all", "wr34", "siw"], default="all")
    ap.add_argument("--siw-recover", action="store_true")
    ap.add_argument("--siw-n3", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        run_dry_run()
        return 0
    if args.siw_recover:
        run_siw_recovery()
        return 0
    if args.siw_n3:
        run_siw_n3_tuning()
        return 0

    summary: dict[str, Any] = {}
    if args.only in ("all", "wr34"):
        summary["wr34_hplane_tee_closed_loop"] = run_wr34_closed_loop(max_rounds=5)
    if args.only in ("all", "siw"):
        summary["siw_bpf_10g_closed_loop"] = run_siw_closed_loop(max_rounds=5)

    out_file = OUT_ROOT / "closed_loop_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("CLOSED LOOP SUMMARY WRITTEN:", out_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
