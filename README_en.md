<p align="center"><b>English</b> · <a href="README.md">简体中文</a></p>
<h1 align="center">📡 SimRF-Agent</h1>
<p align="center"><strong>Describe an RF design. See what each revision changes in HFSS.</strong></p>

<p align="center"><img alt="Platform" src="https://img.shields.io/badge/platform-Windows-blue"> <img alt="HFSS" src="https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange"> <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-green"> <a href="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml/badge.svg"></a> <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></p>

<p align="center">
  <a href="#start">🚀 Try it</a> · <a href="#connect">Connect an LLM</a> · <a href="#results">Blind tests</a> · <a href="#preprint">📄 Preprint & RAG</a> · <a href="#workflow">Architecture</a> · <a href="#tools-22">🧰 Tools #1–#22</a> · <a href="#devices">Components</a>
</p>

### The passband shifted. What would you change on the next solve?

![Repair replay of a 28 GHz SIW bandpass filter](docs/assets/hfss_siw_repair_replay.gif)

**Watch the passband** relative to the target frequency before and after the edit. This replay follows a 28 GHz substrate integrated waveguide (SIW) bandpass filter. Can the models choose a useful edit on a different device? [Explore the blind tests →](#results)

<details>
<summary><strong>Try another design · Build a Wilkinson divider</strong></summary>

> Design a 3.5 GHz equal-split Wilkinson divider on RO4350B. Show the candidate dimensions and explain how you sized the two arms. Wait for my confirmation before starting HFSS. Allow at most two revisions.

| Ask the agent | Check the evidence |
| --- | --- |
| Are the arms symmetric? | Open the `.aedt` project and compare arm widths, lengths and port positions. |
| Where is output isolation weakest? | Check convergence, then inspect S23 across the band in the `.s3p` from that solve. |
| Did the edit help? | Compare both solves over the same band with the same port definitions. Check for regressions in other metrics. |

</details>

<a id="start"></a>

## 🚀 Quick Start

```powershell
# 1. Install (Python 3.10+; the DSH plugin also needs Node.js 20+)
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"        # use ".[dev,engineering,hfss]" to drive a local HFSS 2026.1

# 2. List tools and components
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 3. Sizing
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json

```

**Ready to run HFSS?** Install `.[dev,engineering,hfss]` and confirm your license before running this block. The dimensions above are circuit-level predictions, unverified by HFSS.

```powershell
# 4. Standalone HFSS closed loop
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"                  # short ASCII path
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2  # exit 0 pass / 2 off spec / 1 error

```

**Run tests separately**

```powershell
# 5. Core solver-free tests & DSH plugin checks (pass on a fresh clone)
pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_rag_portable.py tests/test_rf_capabilities.py tests/test_rf_open_dialogue.py -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

More CLI usage: [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md).

<a id="connect"></a>

## 🔌 Connect an LLM

**MCP**: point your client at [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd).

```json
{
  "mcpServers": {
    "rf": {
      "command": "cmd.exe",
      "args": ["/d", "/c", "call", "<repo path>\\RF-Agent-MCP.cmd"],
      "env": {
        "RF_BACKEND_PYTHON": "<repo path>\\.venv\\Scripts\\python.exe",
        "RF_SOLVER_WORK_DIR": "C:\\hfss_work\\rfa",
        "RF_TOOL_WRITE_SCOPE": "study-01",
        "RF_TOOL_SOLVE_BUDGET": "6"
      }
    }
  }
}
```

| Variable | Purpose |
| --- | --- |
| `RF_BACKEND_PYTHON` | Python with dependencies installed (including `pyaedt`) |
| `RF_SOLVER_WORK_DIR` | HFSS scratch project directory |
| `RF_TOOL_WRITE_SCOPE` | Solve/write scope; read-only if unset |
| `RF_TOOL_SOLVE_BUDGET` | Maximum HFSS solves within the scope |

<details>
<summary>Typical call sequence</summary>

1. `rf_m4_list_devices` / `rf_size_device`: component templates and candidate dimensions
2. `rf_validate_geometry`: geometry conflict check before submitting
3. `rf_submit_design` / `rf_m4_submit_trial`: submit an asynchronous solve with a `request_id`
4. `rf_trial_digest`: job status, review verdict, worst metric and next step
5. `rf_m1_physics_reduce` / `rf_m2_diagnose`: extract physical symptoms and state a hypothesis before the next change

</details>

**DSH**:

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui
```

Choose the "RF 设计" (RF design) preset in a new session and describe the requirement in natural language. Headless CLI and permissions: [DSH_INSTALL.md](DSH_INSTALL.md).

<a id="results"></a>

## 📈 Blind-Test Results

- **Tasks**: 28 GHz SIW bandpass filter, 28 GHz SIW short-slot coupler, wideband 1:4 Wilkinson divider, tri-band microstrip branch-line coupler, 3D-printed CP stacked antenna
- **Models**: `claude-opus-5.5`, `gpt-6.2-sol`, `glm-5.3-flash`, `deepseek-v4.1-flash`
- **Budget**: at most 3 new HFSS solves per task (HFSS 2026.1); the model receives only the specification and the detuned baseline
- **Pass**: PVS = 1.000 (PVS is a 0–1 compliance score over all band and port constraints of the task)
- **Conditions**: with tools (10 M1–M4 tools, a version earlier than `v0.5.0`) vs without tools (submit solve and query result only)

![Blind test comparison](docs/assets/blind_scores_anim.gif)

| Model | With tools pass | With tools PVS | With tools solves | Without tools pass | Without tools PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 | 0.479 |
| **Total** | **14 / 20** | **0.949** | **2.30** | **2 / 20** | **0.410** |

<details>
<summary>By component</summary>

| Task | Component | Initial PVS | With tools pass / PVS | Without tools pass / PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW bandpass filter | 0.0022 | 4 / 4 · 1.000 | 1 / 4 · 0.635 |
| `case_f` | 28 GHz SIW short-slot coupler | 0.0000 | 2 / 4 · 0.990 | 1 / 4 · 0.533 |
| `case_g` | Wideband 1:4 Wilkinson divider | 0.4813 | 4 / 4 · 1.000 | 0 / 4 · 0.638 |
| `case_e` | Tri-band microstrip branch-line coupler | 0.0005 | 3 / 4 · 0.936 | 0 / 4 · 0.047 |
| `case_h` | 3D-printed CP stacked antenna | 0.0285 | 1 / 4 · 0.821 | 0 / 4 · 0.196 |

Unsolved: `case_d`, a 25 GHz WR34 fifth-order, four-zero waveguide filter with offset tuning screws (initial PVS 0.0000); best within 3 solves is 0.002.

</details>

<a id="preprint"></a>

## 📄 RFDesignBench Preprint, Benchmark & 4-Layer RAG (`v0.9.1` – `v0.12.3`)

- **Preprint & Facts Ledger**: Full technical report in [`paper/preprint_arxiv/main.pdf`](paper/preprint_arxiv/main.pdf) ([LaTeX source](paper/preprint_arxiv/main.tex) · [`preprint_facts_v091.json`](runs/rf_agent/bench_v080/preprint_facts_v091.json) · [`phase_b_summary.json`](runs/rf_agent/modeling_v0111_phase_b_verify/phase_b_summary.json) · `v0.12.0–v0.12.2` verification ledgers [`verify_v0120`](runs/rf_agent/verify_v0120_phase_a/verify_v0120_summary.json) / [`DSH v0.12.0`](runs/rf_agent/bench_v0120_fullstack_dsh/summary.json) / [`verify_v0121`](runs/rf_agent/verify_v0121_phase_b/verify_v0121_summary.json) / [`verify_v0122`](runs/rf_agent/verify_v0122_phase_c/verify_v0122_summary.json)).
- **Tier-2 Full-Wave HFSS Closed-Loop Benchmark ($n=24$ paired / 74 trajectories / 237 HFSS 2026.1 solves)**: `Arm D v0.9.1` raises Pass@4 from `7/24 (29.2%)` to **`12/24 (50.0%)`**, cuts preflight-blocked rounds from `14` to **`0`**, and improves median worst normalized margin from `-0.3083` to **`+0.2013`** ([`tier2_n24_report.md`](runs/rf_agent/bench_v080/tier2_n24_report.md)).
- **`RF-Agent v0.9.2–v0.9.7` (Visual Self-Check, T5 Closure & WR-34 Recovery)**: `v0.9.2` reached `5/5` on `T3_opus_d092` (`+0.2478`); `v0.9.3–v0.9.5` added compressed tool telemetry, Set-of-Mark multiview visual checks, and analytical dual-band synthesis closing T5 **`8/8 PASS`** on **`t5_synth_r1`** (`0.1 mm` grid, 12 passes, margin `+0.0806`); `v0.9.6` verified 3-layer 48-via stripline `p2_stripline_viafence_v1`; and `v0.9.7` recovered blind `case_d` from `0/5` (`PVS 6.9e-13`) to **`4/5 (PVS 0.6096)`** on `p3_case_d_r3`.
- **`RF-Agent v0.10.0–v0.11.1` (Declarative 2D/2.5D/3D Modeling, DFM Guards & 3D SMA Launch)**:
  - `compile_topology` unifies port-snapping `PlanarGraphIR`, Deslandes–Wu 2.5D SIW via fences, and `build123d` OCCT/STEP 3D solid modeling across **9 parametric templates** (`wilkinson`, `wilkinson_1to4`, `wilkinson_unequal`, `branchline`, `siw_bpf`, `coupled_line_bpf`, `hairpin_bpf`, `wr34_hplane_tee`, `waveguide_iris_filter`);
  - On Stock DSH benchmarks ([`v0.10.1`](runs/rf_agent/bench_v0101_dsh_e2e/summary.json) · [`v0.10.2 DFM`](runs/rf_agent/bench_v0102_dfm_check/dfm_reaudit_v0101.json) · [`v0.11.0 2.5D/3D`](runs/rf_agent/bench_v0110_fullstack_dsh/summary.json)), `compile_topology` + EIA `0402–1206` SMD / $50\,\Omega$ launch-width / via / SIW DFM guards raised planar **DFM-realizable Pass@4 from `0/6 (0.0%)` to `5/6 (83.3%)`** (cutting geometry blocks `18→7`) and tripled full-stack 2.5D/3D first-try valid geometry from **`1/4 (25.0%)` to `3/4 (75.0%)`**;
  - `v0.11.1` adds `attach_sma_connectors=True` automatic 3D coax edge-launch SMA hardware assembly (`Zo = 49.996 / 50.030 Ω`, `1–10 GHz S11 ≤ -28.43 dB` on `b1_thru_sma`), alongside HFSS-verified `b2a_wilkinson_1to4` (`0.117 dB` spread at `3.5 GHz`) and `b2b_hairpin_bpf` (peak `S21 = -1.214 dB @ 4.19 GHz`), all passing `audit3d` ([`phase_b_summary.json`](runs/rf_agent/modeling_v0111_phase_b_verify/phase_b_summary.json)).
- **`RF-Agent v0.12.0` (2.5D SIW & 3D Waveguide Physics Closure + DSH 100% Pass@4)**:
  - Adds 3-pole asynchronous coupling-matrix extraction and Marcuvitz thick-iris waveguide ABCD de-embedding/minimax synthesis, closing HFSS 2026.1 in 2 rounds on both `M1_siw_bpf_10g` (`9.8–10.2 GHz` margin `+0.482`, `max_s11 = -16.21 dB`, `min_s21 = -2.018 dB`, [`verify_v0120_summary.json`](runs/rf_agent/verify_v0120_phase_a/verify_v0120_summary.json)) and `M2_wr34_tee_25g` (`24.5–25.5 GHz` margin `+0.03`, `max_s11 = -21.473 dB`, imbalance `0.0202 dB`);
  - Stock DSH Full-Stack Benchmark `Arm C` (`auto/deepseek-v4.1-flash` and `auto/glm-5.3-flash`) reaches **`4/4 (100.0%) Pass@4`** with 4/4 first-try valid geometry and 0 preflight blocks ([`bench_v0120_fullstack_dsh/summary.json`](runs/rf_agent/bench_v0120_fullstack_dsh/summary.json)).
- **`RF-Agent v0.12.1` (SMA Clearance DRC, 1-Click DXF/STEP/BOM Fab Package & Tool #21 De-Embedding)**:
  - Adds 3D edge-launch SMA pitch/collision DRC (`check_sma_port_clearance`), `export_fab=True` 6-layer DXF + OCCT STEP + BOM CSV/JSON export, and Tool #21 (`deembed_two_port_fixtures`);
  - HFSS 2026.1 verification: `sma_2x_thru` de-embedded `9.8–10.2 GHz` `s21_center = -0.15 dB` (`max_s11 = -22.996 dB`), dual-SMA `siw_bpf_10g_sma` (76-via DXF/STEP/BOM) matches the intrinsic filter within `s21_rms_err = 0.37057 dB`, and 5-port coax-fed `wilkinson_1to4_sma` achieves `2.8–3.2 GHz` `max_s11 = -14.906 dB` (`-18.612 dB @ 3 GHz`) with `0.091 dB` split imbalance ([`verify_v0121_summary.json`](runs/rf_agent/verify_v0121_phase_b/verify_v0121_summary.json)).
- **`RF-Agent v0.12.2–v0.12.3` (`rat_race`, `patch_array_2x2`, `siw_coupler` Templates, `f0_ghz` Auto-Synthesis & Hardening)**:
  - Adds `rat_race` (180° hybrid), `patch_array_2x2` (1-port H-tree corporate-fed inset patch array), and `siw_coupler` (Riblet short-slot SIW coupler, best 3 dB balance at `10.5 GHz`: `S21 = -3.805 dB`, `S31 = -3.989 dB`, `S41 = -17.15 dB`, `quad = -89.39°`), plus `f0_ghz` auto-sizing on `wilkinson_1to4`, `coupled_line_bpf`, and `hairpin_bpf`, all solved cleanly on first compile in HFSS 2026.1 with DXF/STEP/BOM export ([`verify_v0122_summary.json`](runs/rf_agent/verify_v0122_phase_c/verify_v0122_summary.json)), followed by `v0.12.3` optimization hardening (hollow-ring STEP export, 2.5D SIW+SMA 3D audit accuracy with `siw_bpf_10g_sma` `checks_passed=true`, lazy imports `1.088s -> 0.310s`, `-35.3%` MCP schema slimming, and worker queue fixes).
- **4-Layer Offline RAG ([`hub/rag/`](hub/rag/README.md))**: Ships 465 L1–L4 cards locked across 10,056 sources with a portable read-only SQLite FTS5 index ([`rf_knowledge.sqlite3`](hub/rag/rf_knowledge.sqlite3), ~5.4 MB), verifiable via `pytest tests/test_rag_portable.py -q` and searchable via `.\hub\rag\rag.ps1 search`.

<a id="workflow"></a>

## 🔄 Workflow

![Design inputs, HFSS solve, validity checks, a single-variable revision and evidence audit](docs/assets/workflow_en.gif)

**Why solve again?** If a valid, converged model misses a target, the agent proposes a physical explanation. With budget remaining, it changes one variable and runs HFSS again to test that prediction.

<details><summary>View the static architecture and M1–M4 tools</summary>

![SimRF-Agent architecture](docs/assets/architecture_en.png)

The tools are organized in four layers by role, covering modeling, solving, diagnosis and audit:

| Layer | Role | Representative tools |
| --- | --- | --- |
| **M1** Review layer | Model and convergence checks; reduce S-parameters to physical quantities (SVD, characteristic modes, group delay, …) without spending solves | `rf_m1_validity_gate`, `rf_trial_digest` |
| **M2** Diagnosis | State a physical hypothesis and expected direction of change, then run a single-variable trial | `rf_m2_diagnose` |
| **M3** Audit | Verify each conclusion traces to an `.aedt` / `.sNp` file | `rf_m3_eval_audit` |
| **M4** Modeling and queue | Sizing, geometry conflict checks, solve submission, async job tracking | `rf_size_device`, `rf_submit_design` |

46 tools in total (including the zero-mandate optional assistant `rf_design_assist`). See [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md).

</details>

<a id="tools-22"></a>

<details open>
<summary><strong>🧰 Physics &amp; Diagnostic Toolbox (#1–#22)</strong></summary>

| # &amp; Tool Name | Code Entry | When to Use | Core Capability |
| --- | --- | --- | --- |
| #1 Dissipation Matrix SVD | `m1: dissipation_svd` | High insertion loss, suspected mesh error, or power-loss attribution | Compute eigenvalues &amp; loss eigenmodes of $D = I - S^H S$ to verify passivity and separate radiation/dielectric/reflection loss |
| #2 Even–Odd / C4 Eigenmodes | `m1: symmetry_eigenmodes` | Symmetric multi-port couplers, dividers, and CP arrays | Decompose S-matrix in even–odd or C4 bases to decouple ports and locate imbalance sources |
| #3 Coupled Array Cascade | `m1: srf_cascade` | Feed network driving coupled antennas or multi-port loads | Solve exact coupled cascade of feed &amp; array `.sNp` instead of neglecting mutual coupling |
| #4 Group-Delay Dispersion | `m1: group_delay_dispersion` | Wideband filters, phase shifters, or feed phase distortion checks | Quantify passband group-delay mean, slope, and peak-to-peak ripple to flag high-$Q$ dispersion |
| #5 Bode–Fano Limit | `m1: bode_fano` | Bandwidth stalls after repeated tuning near suspected physical limits | Estimate theoretical maximum matching bandwidth from resonator $Q$ to decide tuning vs. topology change |
| #6 Normalized Impedance &amp; Notches | `m1: impedance_and_notch` | Return loss miss, center frequency shift, or unclear $L/C$ direction | Extract normalized $z=r+jx$ quadrant, slope, and notch minima to guide inductive/capacitive &amp; length scaling |
| #7 TDR Impulse Localization | `m1: tdr_impulse` | Large broadband reflections from unknown pad, bend, or port mismatch | Apply IFFT to reflection sweep to pinpoint physical discontinuities by electrical length |
| #8 AR / XPD Analytical Upper Bounds | `m1: symmetry_eigenmodes` | Circularly polarized antenna or quad-feed axial ratio (AR) failures | Derive AR and XPD upper bounds from C4 port modal ratios without running full far-field sweeps every iteration |
| #9 Sensitivity Jacobian SVD | `m3: jacobian_svd` | Many coupled geometry parameters with unclear tuning priority | Run SVD on historical geometry-vs-metric Jacobians to extract dominant sensitivity directions |
| #10 M2 Causal Diagnosis &amp; Falsification | `m2: rf_m2_diagnose` | Counter-intuitive edits, metric conflicts, or oscillating rounds | Build L4→L1 signed causal chains, check conflicts, and rank minimal discriminating tests by EIG |
| #11 Fast External Port Matching | `m3: port_extension` | Core board solved; external matching or phase-shift section needed | Freeze solved core `.sNp` and screen external matching/phase networks in milliseconds (G2 candidate) |
| #12 Space Mapping Calibration | `m3: space_mapping` / `da: calibrate` | Systematic offset between 1D/2.5D coarse model and 3D HFSS | Align coarse surrogate with solved HFSS samples and map optimal steps back to 3D (G2 candidate) |
| #13 Internal-Port Sub-Block Partitioning | `m3: internal_port` | Large feed/divider needing localized matching adjustment only | Split fixed sub-blocks from mutable sections via internal ports for local tuning before HFSS re-verification (G2 candidate) |
| #14 Simplified Real Frequency Technique (SRFT) | `m3: srft` | Broadband matching of complex antenna/load impedance without a preset circuit | Synthesize initial broadband matching parameters directly from complex load `.sNp` (G2 candidate) |
| #15 Characteristic Mode Analysis (CMA) | `m1: cma` | Bandwidth bottleneck on wideband/multimode patches or slots | Extract characteristic angles &amp; modal significance (MS) to identify excitable modes and feed/slot placement |
| #16 Vector Fitting (VF) | `m1: vector_fitting` | Parasitic spurious modes or loaded-$Q$ extraction in filters/resonators | Fit rational pole-residue models to broadband `.sNp` to read resonance frequencies, loaded $Q$, and spurious poles |
| #17 Coupling-Matrix Synthesis Summary | `m1: coupling_matrix` | Passband ripple or asymmetric skirts in multi-cavity/coupled-line filters | Extract resonator detuning &amp; inter-stage coupling strengths to locate over-/under-coupled sections |
| #18 Co-Kriging Surrogate | `m3: co_kriging` | Expensive parameter spaces needing high-value next HFSS sample selection | Combine coarse evaluations and sparse HFSS solves into a GP surrogate ranked by EI &amp; uncertainty (G2 candidate) |
| #19 Active Scan Reflection / TARC | `m1: active_tarc` | Phased-array wide-angle scan blindness or coupling-induced mismatch | Synthesize active $S$ and TARC across beam scan angles and excitation weights |
| #20 Kramers–Kronig Causality Check | `m1: kramers_kronig` | Suspect interpolating sweeps or non-physical high-frequency ripple | Test real/imaginary Hilbert consistency to reject unconverged interpolations or non-causal artifacts |
| #21 Two-Port Fixture De-Embedding | `physics_reduction.py: deembed_two_port_fixtures` | Long feedlines or SMA launch fixtures masking intrinsic DUT performance | Invert left/right fixture $T$-matrices to recover intrinsic DUT S-parameters for staged gating |
| #22 Rollett Stability Factor $K$ | `m1: rollett_stability` | Stability audit for active phase-shifter or amplifier chains | Compute unconditional stability $K$, $B_1$, MSG/MAG, and stability circles across the band |

Note: Outputs from surrogates/extrapolations marked **G2 candidate** are strictly *circuit-level predictions, unverified by HFSS*, used solely to screen candidates; converged HFSS 2026.1 solves and exported Touchstone files remain the sole authority on electrical performance.

</details>

<a id="devices"></a>

## 🧩 Supported Components

- **Planar & array microstrip**: branch-line coupler, Wilkinson divider (`wilkinson_1to4`, `wilkinson_unequal`), 180° rat-race hybrid (`rat_race`), 2×2 inset patch array (`patch_array_2x2`), hairpin/coupled-line BPF, quarter-wave transformer, single-stub match
- **2.5D / 3D / fabrication package**: 2.5D SIW BPF & Riblet short-slot coupler (`siw_coupler`), WR-34 H-plane tee & iris BPF, 3D edge-launch SMA assembly, and one-click DXF/STEP/BOM export

```powershell
.\RF-Agent.cmd devices                          # basic microstrip families
.\RF-Agent.cmd tools call rf_m4_list_devices    # parameterized complex / mmWave / paper templates
```

<a id="limits"></a>

## ⚠️ Limitations

- Verified only on Windows + Ansys HFSS 2026.1
- Development-stage benchmark coverage continues to expand
- Blind `case_d` (5-pole WR-34 filter) recovered from `0/5` to `4/5` (`PVS 0.6096`) in `v0.9.7` with `-7.58 dB` upper-band return loss still open; 4-round autonomous EM specification pass on 2.5D/3D full-stack tasks remains an open frontier
- Numerical simulation only; no board-level measurements

<a id="citation"></a>

## 📝 Citation

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

[Changelog](AGENT_CHANGELOG.md) · [Design conventions](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) · [MIT License](LICENSE)
