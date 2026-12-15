"""Turn 6 post: direct comparison of two HFSS 2026.1 full-wave S2P files (no cascade).
  board-edge plane : tapeout_resistor_3d_127ohm/native.s2p          (lumped ports at x=0/78)
  coax SMA plane   : tapeout_c3_127_smakep08_full/native_sma.s2p    (coax wave ports at x=-9.5/87.5)
Writes comparison_board_vs_sma.json/png and audit_report_t6.md into tapeout_c3_127_smakep08_full/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402
import tapeout_resistor_3d_post as t2  # noqa: E402  (direct_metrics / strip / edges: same metric definitions as Turn 2)

BASE = ROOT / "runs/rf_agent/research_exp/task_b_dual_bypass"
OUT = BASE / "tapeout_c3_127_smakep08_full"
BRD = {"label": "board-edge plane (lumped P1/P2 at x=0/78)", "aedt": BASE / "tapeout_resistor_3d_127ohm/c3_v4_dStub2_127ohm_0805.aedt",
       "s2p": BASE / "tapeout_resistor_3d_127ohm/native.s2p", "evidence": BASE / "tapeout_resistor_3d_127ohm/evidence.json"}
SMA = {"label": "coax SMA plane (wave P1_SMA/P2_SMA at x=-9.5/87.5)", "aedt": OUT / "c3_127_smakep08_full.aedt",
       "s2p": OUT / "native_sma.s2p", "evidence": OUT / "evidence.json"}


def load(d):
    ts = parse_touchstone(d["s2p"], n_ports=2)
    f = np.asarray(ts["freqs_ghz"] if "freqs_ghz" in ts else ts["freq_ghz"], float)
    S = np.asarray(ts["s"] if "s" in ts else ts["S"])
    ev = json.loads(Path(d["evidence"]).read_text(encoding="utf-8"))
    return f, S, ts, ev


def checks(sb, pl, pu):
    c = {"SB max|S11| <= -15 dB": sb["max_s11_db"] <= -15, "SB max|S22| <= -15 dB": sb["max_s22_db"] <= -15,
         "SB max|S21| <= -20 dB": sb["max_s21_db"] <= -20, "SB min A1 >= 95 %": sb["min_a1_pct"] >= 95, "SB min A2 >= 95 %": sb["min_a2_pct"] >= 95}
    margin = min(sb["margin_s11_vs_-15dB"], sb["margin_s22_vs_-15dB"], sb["margin_s21_vs_-20dB"], sb["margin_a_vs_95pct"])
    return c, {"n_pass_of_5": sum(c.values()), "min_margin_db_or_pp": round(margin, 3), "tapeout_margin_3dB_3pp": margin >= 3,
               "pb_max_il_lt_1dB_both": max(pl["max_il_db"], pu["max_il_db"]) < 1.0}


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    db = t2.db
    for name, (f, S), sty in zip(("board-edge (lumped, x=0/78)", "SMA coax plane (x=-9.5/87.5)"), curves, ("-", "--")):
        axs[0, 0].plot(f, db(S[:, 1, 0]), sty, label=f"{name} S21")
        axs[0, 1].plot(f, db(S[:, 0, 0]), sty, label=f"{name} S11")
        axs[0, 1].plot(f, db(S[:, 1, 1]), sty, lw=0.8, alpha=0.6, label=f"{name} S22")
        a1 = 100 * (1 - abs(S[:, 0, 0]) ** 2 - abs(S[:, 1, 0]) ** 2)
        a2 = 100 * (1 - abs(S[:, 1, 1]) ** 2 - abs(S[:, 0, 1]) ** 2)
        axs[1, 0].plot(f, a1, sty, label=f"{name} A1"); axs[1, 0].plot(f, a2, sty, lw=0.8, alpha=0.6, label=f"{name} A2")
        axs[1, 1].plot(f, -db(S[:, 1, 0]), sty, label=f"{name} IL")
    for ax in axs.flat:
        ax.axvspan(3.3, 3.7, color="r", alpha=0.08); ax.axvspan(2.0, 2.8, color="g", alpha=0.05); ax.axvspan(4.2, 5.0, color="g", alpha=0.05)
        ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_xlabel("GHz")
    axs[0, 0].axhline(-20, color="k", ls=":"); axs[0, 0].set_ylabel("dB"); axs[0, 0].set_title("|S21|")
    axs[0, 1].axhline(-15, color="k", ls=":"); axs[0, 1].set_title("|S11|, |S22|")
    axs[1, 0].axhline(95, color="k", ls=":"); axs[1, 0].set_ylim(0, 100); axs[1, 0].set_title("A = 1-|S11|^2-|S21|^2 (%)")
    axs[1, 1].set_ylim(0, 3); axs[1, 1].axhline(1.0, color="k", ls=":"); axs[1, 1].axhline(0.5, color="k", ls=":"); axs[1, 1].set_title("passband IL (dB)")
    fig.suptitle("Direct HFSS 2026.1 full-wave S2P: board-edge plane vs coax SMA plane (SMAKEP-TB 0.8 mm, extrapolated drawing)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main() -> int:
    res, curves = {}, []
    for key, d in (("board_edge", BRD), ("sma_plane", SMA)):
        f, S, ts, ev = load(d)
        mt = t2.direct_metrics(f, S)
        sb, pl, pu = mt["stopband_3p3_3p7"], mt["passband_lower_2p0_2p8"], mt["passband_upper_4p2_5p0"]
        c, summ = checks(sb, pl, pu)
        gate = bool(ev.get("gate_passed"))
        res[key] = {"label": d["label"], "aedt": str(d["aedt"]), "aedt_sha256": sha256_file(d["aedt"]), "s2p": str(d["s2p"]),
                    "s2p_sha256": sha256_file(d["s2p"]), "port_names": ts["port_names"], "n_freq": int(len(f)),
                    "f_range_ghz": [float(f[0]), float(f[-1])], "model_gate_passed": gate,
                    "convergence": {k: ev.get("convergence", {}).get(k) for k in ("converged", "passes", "delta_s", "consecutive")},
                    "physical_validity": ev.get("physical_validity"),
                    "metrics": t2.strip(mt), "spec_checks": c, "summary": summ,
                    "spec_status": ("PASS" if summ["n_pass_of_5"] == 5 else "FAIL") if gate else "UNKNOWN (model gate failed)"}
        curves.append((f, S))
    if not np.allclose(curves[0][0], curves[1][0]):
        raise RuntimeError("frequency grids differ")
    def dlt(a, b):
        return {k: (round(b[k] - a[k], 3) if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) else None)
                for k in a if not k.endswith("_freq_ghz")}
    mb, ms = res["board_edge"]["metrics"], res["sma_plane"]["metrics"]
    res["delta_sma_minus_board"] = {k: dlt(mb[k], ms[k]) for k in ("stopband_3p3_3p7", "passband_lower_2p0_2p8", "passband_upper_4p2_5p0")}
    res["method"] = "Both columns are direct HFSS 2026.1 full-wave Touchstone files on the same 301-pt 2-5 GHz grid; no cascade/de-embedding."
    res["part"] = "QYMW SMAKEP-TB (0.8 mm narrow-slot variant extrapolated from 1.6 mm datasheet drawing; confirm official 0.8 mm vendor drawing before Gerber release)"
    (OUT / "comparison_board_vs_sma.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    plot(curves, OUT / "comparison_board_vs_sma.png")
    write_report(res)
    print(json.dumps({k: {"spec_status": res[k]["spec_status"], "summary": res[k]["summary"], "stop": res[k]["metrics"]["stopband_3p3_3p7"],
                          "pl": res[k]["metrics"]["passband_lower_2p0_2p8"], "pu": res[k]["metrics"]["passband_upper_4p2_5p0"]}
                      for k in ("board_edge", "sma_plane")}, indent=1, default=str))
    return 0


def write_report(res):
    ev = json.loads((OUT / "evidence.json").read_text(encoding="utf-8"))
    b, s = res["board_edge"], res["sma_plane"]
    rows = [("SB 3.3-3.7 max|S11| (dB)", "stopband_3p3_3p7", "max_s11_db"), ("SB 3.3-3.7 max|S22| (dB)", "stopband_3p3_3p7", "max_s22_db"),
            ("SB 3.3-3.7 max|S21| (dB)", "stopband_3p3_3p7", "max_s21_db"), ("SB 3.3-3.7 min A1 (%)", "stopband_3p3_3p7", "min_a1_pct"),
            ("SB 3.3-3.7 min A2 (%)", "stopband_3p3_3p7", "min_a2_pct"),
            ("PB 2.0-2.8 max IL (dB)", "passband_lower_2p0_2p8", "max_il_db"), ("PB 2.0-2.8 mean IL (dB)", "passband_lower_2p0_2p8", "mean_il_db"),
            ("PB 2.0-2.8 max|S11| (dB)", "passband_lower_2p0_2p8", "max_s11_db"), ("PB lower 1 dB edge (GHz)", "passband_lower_2p0_2p8", "edge_1dB_ghz"),
            ("PB lower 0.5 dB edge (GHz)", "passband_lower_2p0_2p8", "edge_0.5dB_ghz"),
            ("PB 4.2-5.0 max IL (dB)", "passband_upper_4p2_5p0", "max_il_db"), ("PB 4.2-5.0 mean IL (dB)", "passband_upper_4p2_5p0", "mean_il_db"),
            ("PB 4.2-5.0 max|S11| (dB)", "passband_upper_4p2_5p0", "max_s11_db"), ("PB upper 1 dB edge (GHz)", "passband_upper_4p2_5p0", "edge_1dB_ghz"),
            ("PB upper 0.5 dB edge (GHz)", "passband_upper_4p2_5p0", "edge_0.5dB_ghz")]
    L = ["# Turn 6 audit: full-board HFSS (c3_v4_dStub2 + 3D 0805 127 ohm + 2x SMAKEP-TB 0.8 mm)", "",
         f"- Part: {res['part']}", "- Method: " + res["method"], "",
         "## Model validity (model_validity)", "",
         f"- SMA-plane model: `{s['aedt']}` (SHA-256 `{s['aedt_sha256']}`)", f"- SMA-plane data: `{s['s2p']}` (SHA-256 `{s['s2p_sha256']}`)",
         f"- Board-edge model: `{b['aedt']}` (SHA-256 `{b['aedt_sha256']}`)", f"- Board-edge data: `{b['s2p']}` (SHA-256 `{b['s2p_sha256']}`)",
         f"- Convergence (SMA): {s['convergence']}; tets {ev.get('mesh', {}).get('total_tets')}",
         f"- Wave ports: {json.dumps({k: {kk: v.get(kk) for kk in ('eps_eff_P1_SMA', 'eps_eff_P2_SMA', 'ok')} for k, v in (ev.get('wave_port_solve_check') or {}).get('at_adaptive_freqs', {}).items()})}",
         f"- audit_3d: {ev.get('audit_3d_status')}; failed checks: {[k for k, v in (ev.get('audit_3d_checks') or {}).items() if not v]}",
         f"- Frozen archives unchanged: {ev.get('frozen_archive_verification', {}).get('unchanged')}",
         f"- Model gate (SMA): {s['model_gate_passed']}; (board-edge): {b['model_gate_passed']}", "",
         "## Physical consistency (physical_consistency)", "",
         f"- SMA passivity/reciprocity: {s['physical_validity']}", f"- Board-edge passivity/reciprocity: {b['physical_validity']}", "",
         "## Spec compliance (spec_compliance), direct HFSS only", "",
         "| Metric | Board-edge plane | SMA coax plane | SMA - board |", "|---|---|---|---|"]
    for lab, sec, k in rows:
        L.append(f"| {lab} | {b['metrics'][sec].get(k)} | {s['metrics'][sec].get(k)} | {res['delta_sma_minus_board'][sec].get(k)} |")
    L += ["", f"- Board-edge: {b['summary']['n_pass_of_5']}/5 stopband checks, min margin {b['summary']['min_margin_db_or_pp']} -> {b['spec_status']}",
          f"- SMA plane: {s['summary']['n_pass_of_5']}/5 stopband checks, min margin {s['summary']['min_margin_db_or_pp']} (tape-out >= 3: "
          f"{s['summary']['tapeout_margin_3dB_3pp']}) -> {s['spec_status']}",
          f"- SMA spec checks: {s['spec_checks']}", "",
          "## Open items", "", "- The 0.8 mm SMAKEP-TB geometry is extrapolated from the 1.6 mm drawing; confirm the official vendor drawing before Gerber release.",
          "- Gerbers not exported in this turn (by instruction).", ""]
    (OUT / "audit_report_t6.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
