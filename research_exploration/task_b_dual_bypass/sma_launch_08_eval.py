"""Turn 5 Step 2: direct HFSS launch evaluation of smakep_08_launch.s2p (QYMW SMAKEP-TB 0.8 mm narrow-slot variant, extrapolated).
Reads ONLY the archived HFSS Touchstone. Writes launch_metrics.json / launch_metrics.png / audit_report_t5.md."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rf_agent.evidence_reliability import parse_touchstone, sha256_file  # noqa: E402

OUT = ROOT / "runs" / "rf_agent" / "research_exp" / "task_b_dual_bypass" / "tapeout_smakep_08_launch"
S2P, AEDT = OUT / "smakep_08_launch.s2p", OUT / "smakep_08_launch.aedt"
PART = ("QYMW SMAKEP-TB (0.8 mm narrow-slot variant extrapolated from 1.6 mm datasheet drawing; "
        "confirm official 0.8 mm vendor drawing before Gerber release)")
TARGET_DB = -20.0
BANDS = {"full_2.0_5.0": (2.0, 5.0), "pass_lo_2.0_2.8": (2.0, 2.8), "stop_3.3_3.7": (3.3, 3.7), "pass_hi_4.2_5.0": (4.2, 5.0)}
COAX_L_MM, PTFE_ER = 9.5, 2.1
C0 = 299.792458  # mm/ns


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-15))


def main() -> int:
    ts = parse_touchstone(S2P, n_ports=2)
    f = np.asarray(ts["freqs_ghz"], float)
    S = np.asarray(ts["S"])
    s11, s21, s12, s22 = S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1]
    il = -db(s21)
    bands = {}
    for k, (a, b) in BANDS.items():
        msk = (f >= a - 1e-9) & (f <= b + 1e-9)
        i11, i22, iil = np.argmax(db(s11[msk])), np.argmax(db(s22[msk])), np.argmax(il[msk])
        bands[k] = {"range_ghz": [a, b], "n_points": int(msk.sum()),
                    "max_S11_db": float(db(s11[msk])[i11]), "f_max_S11_ghz": float(f[msk][i11]),
                    "max_S22_db": float(db(s22[msk])[i22]), "f_max_S22_ghz": float(f[msk][i22]),
                    "max_IL_db": float(il[msk][iil]), "f_max_IL_ghz": float(f[msk][iil]), "min_IL_db": float(il[msk].min())}
    i35 = int(np.argmin(np.abs(f - 3.5)))
    at35 = {"f_ghz": float(f[i35]), "S11_db": float(db(s11[i35])), "S22_db": float(db(s22[i35])), "IL_db": float(il[i35]),
            "S11_phase_deg": float(np.degrees(np.angle(s11[i35]))), "S21_phase_deg": float(np.degrees(np.angle(s21[i35])))}
    worst = bands["full_2.0_5.0"]["max_S11_db"]
    passed = worst <= TARGET_DB
    zin = 50 * (1 + s11) / (1 - s11)
    zin2 = 50 * (1 + s22) / (1 - s22)
    # Reference-plane rotation of P1 data to the coax/board interface x=0 (removes 9.5 mm PTFE line phase).
    # Labelled: circuit-level post-processing (ideal TEM line, er=2.1), NOT an HFSS result.
    beta = 2 * np.pi * f * math.sqrt(PTFE_ER) / C0
    s11_x0 = s11 * np.exp(2j * beta * COAX_L_MM)
    zin_x0 = 50 * (1 + s11_x0) / (1 - s11_x0)
    pick = [2.0, 2.4, 2.8, 3.0, 3.3, 3.5, 3.7, 4.0, 4.2, 4.6, 5.0]
    table = []
    for fp in pick:
        i = int(np.argmin(np.abs(f - fp)))
        table.append({"f_ghz": float(f[i]), "S11_db": float(db(s11[i])), "S11_deg": float(np.degrees(np.angle(s11[i]))),
                      "Zin_P1_ohm": [float(zin[i].real), float(zin[i].imag)], "S22_db": float(db(s22[i])),
                      "S22_deg": float(np.degrees(np.angle(s22[i]))), "Zin_P2_ohm": [float(zin2[i].real), float(zin2[i].imag)],
                      "Zin_x0_rotated_ohm_circuit_level": [float(zin_x0[i].real), float(zin_x0[i].imag)]})
    # Group delay of S11 (HFSS data, unwrapped)
    ph = np.unwrap(np.angle(s11))
    gd = -np.gradient(ph, 2 * np.pi * f) * 1e3  # ps
    diag = {}
    if not passed:
        im2 = zin2.imag
        frac_cap_p2 = float(np.mean(im2 < 0))
        im0 = zin_x0.imag
        frac_cap_x0 = float(np.mean(im0 < 0))
        slope = float(np.polyfit(f, db(s11), 1)[0])
        verdict = "capacitive" if frac_cap_p2 > 0.5 else "inductive"
        diag = {"evidence": "HFSS S22 at P2_uStrip reference plane x=5.0 mm (1.0 mm past pin tip) -> Zin_P2 looking into launch",
                "fraction_freqs_Im_Zin_P2_negative": frac_cap_p2, "mean_Re_Zin_P2_ohm": float(zin2.real.mean()),
                "mean_Im_Zin_P2_ohm": float(zin2.imag.mean()),
                "fraction_freqs_Im_Zin_x0_negative_circuit_level": frac_cap_x0,
                "S11_db_vs_f_slope_db_per_ghz": slope,
                "launch_reactance_character": verdict,
                "note": ("Zin_P2 is direct HFSS data at the microstrip reference plane; it includes the 9.5 mm coax + launch terminated in 50 ohm. "
                         "Zin_x0 rotation is circuit-level post-processing, not verified by HFSS.")}
        if verdict == "capacitive":
            diag["proposal"] = {"status": "hypothesis, pending HFSS verification", "variable": "pad_y0 (CPW ground pad inner edge)",
                                "change": "keep w50=1.7; widen CPW gap by moving pad_y0 2.35 -> 2.6 mm (gap 1.5 -> 1.75 mm) "
                                          "OR narrow trace under pin: w_launch 1.7 -> 1.3 mm over x in [0, 4.0]",
                                "single_variable_first_trial": "w_launch = 1.3 mm under the 4.0 mm pin (x in [0, 4.0]); pin+pad excess C is "
                                                               "reduced by raising local trace impedance",
                                "rationale": "net capacitive launch (Im Zin < 0): pin (0.9 mm dia over 1.7 mm trace) and flange/legs add shunt C"}
        else:
            diag["proposal"] = {"status": "hypothesis, pending HFSS verification", "variable": "w_launch (trace width under the pin)",
                                "change": "widen trace under the pin w_launch 1.7 -> 2.1 mm over x in [0, 4.0] to add shunt C",
                                "single_variable_first_trial": "w_launch = 2.1 mm (x in [0, 4.0]), pad_y0 kept at 2.35 mm",
                                "rationale": "net inductive launch (Im Zin > 0): series L of the pin/ground return through legs and vias"}
    res = {"case_id": "smakep_08_launch", "part": PART, "evidence": "direct full-wave HFSS 2-port (P1_SMA coax wave port, P2_uStrip microstrip wave port, deembed 7.0 mm)",
           "model_path": str(AEDT), "model_sha256": sha256_file(AEDT), "touchstone_path": str(S2P), "touchstone_sha256": sha256_file(S2P),
           "port_names": ts["port_names"], "n_freq": int(len(f)), "f_range_ghz": [float(f[0]), float(f[-1])],
           "bands": bands, "at_3p5_ghz": at35,
           "target": {"criterion": "max|S11| <= -20 dB over 2.0-5.0 GHz", "worst_S11_db": worst,
                      "f_worst_ghz": bands["full_2.0_5.0"]["f_max_S11_ghz"], "margin_db": TARGET_DB - worst, "status": "PASS" if passed else "FAIL"},
           "max_reciprocity_err": float(np.max(np.abs(s21 - s12))), "S11_group_delay_ps_range": [float(gd.min()), float(gd.max())],
           "impedance_table": table, "diagnosis": diag}
    (OUT / "launch_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].plot(f, db(s11), label="|S11| (P1_SMA)")
    ax[0].plot(f, db(s22), label="|S22| (P2_uStrip)")
    ax[0].axhline(TARGET_DB, color="r", ls="--", label="-20 dB target")
    for a, b in ((3.3, 3.7),):
        ax[0].axvspan(a, b, color="0.9")
    ax[0].set_xlabel("GHz"); ax[0].set_ylabel("dB"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
    ax[0].set_title(f"Return loss, worst |S11| {worst:.2f} dB @ {bands['full_2.0_5.0']['f_max_S11_ghz']:.2f} GHz", fontsize=9)
    ax[1].plot(f, il); ax[1].set_xlabel("GHz"); ax[1].set_ylabel("IL = -|S21| dB"); ax[1].grid(alpha=.3)
    ax[1].set_title("Insertion loss (coax 9.5 mm + launch + 1 mm uStrip)", fontsize=9)
    ax[2].plot(f, zin2.real, label="Re Zin_P2"); ax[2].plot(f, zin2.imag, label="Im Zin_P2")
    ax[2].plot(f, zin.real, "--", label="Re Zin_P1"); ax[2].plot(f, zin.imag, "--", label="Im Zin_P1")
    ax[2].axhline(50, color="k", lw=.6); ax[2].axhline(0, color="k", lw=.6)
    ax[2].set_xlabel("GHz"); ax[2].set_ylabel("ohm"); ax[2].grid(alpha=.3); ax[2].legend(fontsize=8)
    ax[2].set_title("HFSS port input impedance (other port 50 ohm)", fontsize=9)
    fig.suptitle(f"smakep_08_launch direct HFSS  |  {PART}", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "launch_metrics.png", dpi=140); plt.close(fig)
    print(json.dumps({"target": res["target"], "bands": bands, "at35": at35, "diag": diag}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())