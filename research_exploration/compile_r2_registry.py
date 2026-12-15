"""Compile and validate the experimental M5/M6 ResearchIdeaCard registry + Round 2 HFSS budget ledger."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent.m5_m6_research import ResearchIdeaCard


def main() -> int:
    rexp = ROOT / "runs" / "rf_agent" / "research_exp"
    scr_b = json.loads((rexp / "task_b_r2" / "task_b_r2_screening.json").read_text(encoding="utf-8-sig"))
    hfss_b = json.loads((rexp / "task_b_r2" / "task_b_r2_hfss_summary.json").read_text(encoding="utf-8-sig"))
    pbal_fr = json.loads((rexp / "task_b_r2" / "power_balance_frozen.json").read_text(encoding="utf-8-sig"))

    scr_c = json.loads((rexp / "task_c_r2" / "task_c_r2_screening.json").read_text(encoding="utf-8-sig"))
    hfss_c = json.loads((rexp / "task_c_r2" / "task_c_r2_hfss_summary.json").read_text(encoding="utf-8-sig"))

    syn_a = json.loads((rexp / "task_a_r2" / "task_a_r2_synthesis.json").read_text(encoding="utf-8-sig"))
    hfss_a = json.loads((rexp / "task_a_r2" / "task_a_r2_hfss_summary.json").read_text(encoding="utf-8-sig"))

    b_by_id = {r["case_id"]: r for r in hfss_b["runs"]}
    c_by_id = {r["case_id"]: r for r in hfss_c["runs"]}
    a_by_id = {r["case_id"]: r for r in hfss_a["runs"]}

    cards_out: list[dict[str, Any]] = []

    # --- Task B M5 cards ---
    b_map = {
        "B_r2_sv_causal": ("hfss_tested", b_by_id["b4_r2_sv_ls"], "Single-variable ls_mm 14.1->13.8 improved PVS 0.238->0.299 and made 3.3-3.7 GHz absorption >=95% PASS both directions; edge S11 (-13.63 dB) & passband skirt IL (1.51 dB) remain."),
        "B1_r2_sir_absorber": ("hfss_tested", b_by_id["b5_r2_b1_sir"], "SIR stepped-impedance stubs lowered 2.4 GHz IL to 0.303 dB and centered notch at 3.51 GHz, but upper skirt IL@4.6G=1.091 dB and stopband S11=-11.23 dB underperformed b4_r2_sv_ls."),
        "B2_r2_stagger_arms": ("falsified", b_by_id["b6_r2_b2_stagger"], "FALSIFIED for bidirectional spec: staggered asymmetric arms yielded P1 S11=-13.91 dB (A1=95.93%) at 3.5 GHz while degrading reverse P2 S22=-10.20 dB (A2=90.45%), worst S22=-10.07 dB."),
        "B3_r2_coupled_assist": ("falsified", {"circuit_eval": scr_b["candidates"]["B3_r2_coupled_assist"]["eval"]}, "FALSIFIED in R4-R6/R2 circuit screening: minimum realizable gap >=0.2 mm on 0.762 mm RO4350B gave weak stopband coupling (S11=-1.73 dB, A=32.43%); zero HFSS budget spent."),
    }
    for raw in scr_b["m5_idea_cards"]:
        st, obs, note = b_map[raw["idea_id"]]
        raw["status"] = st
        raw["post_sim_comparison"] = {
            "observed_metrics": obs.get("summary_metrics") or obs.get("circuit_eval"),
            "observed_pvs": obs.get("pvs"),
            "aedt_path": obs.get("aedt_path"),
            "touchstone_path": obs.get("touchstone_path"),
            "summary": note,
        }
        cards_out.append(ResearchIdeaCard(**raw).to_dict())

    # --- Task C M5/M6 cards ---
    c_map = {
        "C4_r2_multipath_bridge": ("falsified", c_by_id["c_r2_c4_multipath"], "FALSIFIED in HFSS despite #1 M6 circuit reachability (0.344): internal 0.4 mm vertical bridge over-coupled odd mode in 3D EM (dA=4.034 dB, dP=22.445 deg, pvs=1e-5)."),
        "C2_r2_port_phase_comp": ("hfss_tested", c_by_id["c_r2_sr_sv1"], "Best Round 2 single-ring M6 topology (c_r2_sr_sv1, pvs=0.03857, 22.8x vs R1): phase error dropped 13.485->5.675 deg (2.873 deg in 3.2-3.8 GHz), S11=-12.955 dB; normalized fixed-freq J_tilde condition number improved 16.2->9.11 (angle 63.16 deg). Unchanged 3.0-4.0 GHz targets still failed."),
        "C5_r2_sir_ring": ("hfss_tested", c_by_id["c_r2_c5_sir_ring"], "Lowest HFSS full-band amplitude imbalance (0.882 dB across 3.0-4.0 GHz; 0.533 dB in 3.2-3.8 GHz), limited by 18.622 deg phase drift at 3.0 GHz without port dispersion compensation."),
        "C6_r2_two_section_ctrl": ("hfss_tested", c_by_id["c_r2_c6_2sec_v1"], "2-section extended benchmark control achieved 4.32 deg phase error and -14.36 dB S41 at pvs=0.00510 (3D audit PASS), behind single-ring c_r2_sr_sv1; scaled revision v2 detuned off-band."),
        "C1_r2_even_odd_stubs": ("screened_circuit", {"circuit_eval": scr_c["candidates"]["C1_r2_even_odd_stubs"]["eval"]}, "Not selected for HFSS (circuit dA=1.302 dB, pvs=0.0043 < C2/C3/C4/C5)."),
        "C3_r2_corner_cap_load": ("screened_circuit", {"circuit_eval": scr_c["candidates"]["C3_r2_corner_cap_load"]["eval"]}, "Ranked below C2/C4/C5 for HFSS budget allocation (circuit dP=5.16 deg, pvs=0.1958)."),
    }
    for raw in scr_c["m5_idea_cards"]:
        st, obs, note = c_map[raw["idea_id"]]
        raw["status"] = st
        if st in ("hfss_tested", "falsified"):
            raw["post_sim_comparison"] = {
                "observed_metrics_3p0_4p0": obs.get("summary_3p0_4p0"),
                "observed_pvs": obs.get("pvs"),
                "aedt_path": obs.get("aedt_path"),
                "touchstone_path": obs.get("touchstone_path"),
                "summary": note,
            }
        cards_out.append(ResearchIdeaCard(**raw).to_dict())

    # --- Task A M5 cards ---
    a_map = {
        "A1_r2_2sec_asym_xfmr": ("hfss_tested", a_by_id["a5_r2_rev3"], "Analytical LSQ initial + 3 HFSS revisions (a5_r2_rev3, pvs=0.01612, 3D audit PASS): achieved 2.4 GHz S11=-20.51 dB & exIL=0.375 dB (PASS) and 5.8 GHz 1:3.23 split (a1 achieved 1:2.94, split_err=0.089 dB); 3D bend dispersion shifted 2.4 GHz split ratio to 1:1.90 (circuit predicted 1:1.03) and 5.8 GHz P2 reflection to -2.47 dB."),
        "A2_r2_t_pi_stub_arms": ("falsified", a_by_id["a2_r2_t_pi"], "FALSIFIED in HFSS (pvs=0.0): open-stub T-junctions & meander cross-coupling severely detuned both bands (S11=-2.33/-3.82 dB, ratio 1:2.15 & 1:0.22)."),
        "A4_r2_freq_sel_iso": ("screened_circuit", {"circuit_eval": syn_a["candidates"]["A4_r2_freq_sel_iso"]["eval"]}, "Top analytical dual-band synthesis circuit prediction (2.4G 1:0.996, Iso=38.8 dB; 5.8G 1:3.008, Iso=28.1 dB; PVS=0.9474); uses 2 resistors + 2 stubs, deferred to stay inside 5-solve budget."),
        "A3_r2_asym_coupled": ("screened_circuit", {"circuit_eval": syn_a["candidates"]["A3_r2_asym_coupled"]["eval"]}, "Circuit synthesis only (f24 Iso=13.05 dB < 20 dB, f58 ratio=1:2.58)."),
        "A5_r2_resonator_split": ("screened_circuit", {"circuit_eval": syn_a["candidates"]["A5_r2_resonator_split"]["eval"]}, "Circuit synthesis only (f24 Iso=15.59 dB, f58 exIL=0.544 dB)."),
    }
    for raw in syn_a["m5_idea_cards"]:
        st, obs, note = a_map[raw["idea_id"]]
        raw["status"] = st
        if st in ("hfss_tested", "falsified"):
            raw["post_sim_comparison"] = {
                "observed_extra": obs.get("extra"),
                "observed_pvs": obs.get("pvs"),
                "aedt_path": obs.get("aedt_path"),
                "touchstone_path": obs.get("touchstone_path"),
                "summary": note,
            }
        cards_out.append(ResearchIdeaCard(**raw).to_dict())

    registry = {
        "experimental_disclaimer": "M5 and M6 are EXPERIMENTAL protocols evaluated via pilot cases only; comparative ablation vs LLM-direct/numerical baselines is future work.",
        "round2_solve_budget_ledger": {
            "task_b_absf": {"cap": 5, "new_hfss_solves": hfss_b["new_hfss_solves_count"], "zero_solve_audits": ["power_balance_frozen (b3_absf_v3, b_ctrl_open_resistor)"], "audit_3d_best": hfss_b["audit_3d_best"]["status"]},
            "task_c_blc": {"cap": 8, "new_hfss_solves": hfss_c["new_hfss_solves_count"], "zero_solve_reanalysis": ["r1_c0_to_c4_normalized_J_tilde"], "audit_3d_single_ring": hfss_c["audit_3d_single_ring"]["status"], "audit_3d_c6_control": hfss_c["audit_3d_c6_control"]["status"]},
            "task_a_divider": {"cap": 5, "new_hfss_solves": hfss_a["new_hfss_solves_count"], "audit_3d_best": hfss_a["audit_3d_best"]["status"]},
            "total_new_hfss_solves": hfss_b["new_hfss_solves_count"] + hfss_c["new_hfss_solves_count"] + hfss_a["new_hfss_solves_count"],
            "total_budget_cap": 18,
        },
        "novelty_summary": {
            "existing_method": [c["idea_id"] for c in cards_out if c["novelty_classification"] == "existing_method"],
            "method_transfer": [c["idea_id"] for c in cards_out if c["novelty_classification"] == "method_transfer"],
            "structural_improvement": [c["idea_id"] for c in cards_out if c["novelty_classification"] == "structural_improvement"],
            "candidate_novel": [c["idea_id"] for c in cards_out if c["novelty_classification"] == "candidate_novel"],
        },
        "m5_m6_cards": cards_out,
    }
    out_path = rexp / "r2_m5_m6_registry.json"
    out_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("REGISTRY OK ->", out_path)
    print("Budget:", json.dumps(registry["round2_solve_budget_ledger"]))
    print("Novelty:", json.dumps(registry["novelty_summary"]))
    # Also print full C & A SHA-256 details for accurate reporting
    print("--- TASK C DETAILS ---")
    for r in hfss_c["runs"]:
        print(r["case_id"], "pvs=", round(r["pvs"], 5), "conv=", (r["convergence"]["passes"], r["convergence"]["delta_s"]), "aedt_sha=", r["aedt_sha256"][:12], "ts_sha=", r["touchstone_sha256"][:12])
    print("Audit C SR:", hfss_c["audit_3d_single_ring"]["status"], "C6:", hfss_c["audit_3d_c6_control"]["status"])
    print("Audit A:", hfss_a["audit_3d_best"]["status"], "views=", len(hfss_a["audit_3d_best"]["views"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
