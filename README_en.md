<p align="center"><b>English</b> · <a href="README.md">简体中文</a></p>
<h1 align="center">📡 SimRF-Agent</h1>
<p align="center"><strong>Describe an RF design. See what each revision changes in HFSS.</strong></p>

<p align="center"><img alt="Platform" src="https://img.shields.io/badge/platform-Windows-blue"> <img alt="HFSS" src="https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange"> <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-green"> <a href="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml/badge.svg"></a> <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></p>

<p align="center">
  <a href="#start">🚀 Try it</a> · <a href="#connect">Connect an LLM</a> · <a href="#results">Blind tests</a> · <a href="#preprint">📄 Preprint & RAG</a> · <a href="#workflow">Architecture</a> · <a href="#devices">Components</a>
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

## 📄 RFDesignBench Preprint, Benchmark & 4-Layer RAG (`v0.9.1` / `v0.9.2`)

- **Preprint & Facts Ledger**: Full technical report in [`paper/preprint_arxiv/main.pdf`](paper/preprint_arxiv/main.pdf) ([LaTeX source](paper/preprint_arxiv/main.tex) · [`preprint_facts_v091.json`](runs/rf_agent/bench_v080/preprint_facts_v091.json)).
- **Tier-1 ($N=162$, $R=3$) & Tier-2 ($n=24$ paired / 74 trajectories / 237 HFSS 2026.1 solves)**: Exposing optional `rf_design_assist` lifts voluntary tool adoption from `30/54 (55.6%)` to `47/54 (87.0%)` ($p=0.000242$, $\text{OR}=8.286$; [`tier1_v081_summary.json`](runs/rf_agent/bench_v080/tier1_v081_summary.json)). In full-wave closed-loop evaluation, `Arm D v0.9.1` raises Tier-2 Pass@4 from `7/24 (29.2%)` to **`12/24 (50.0%)`**, cuts preflight-blocked rounds from `14` to **`0`**, and improves median worst normalized margin from `-0.3083` to **`+0.2013`** ([`tier2_n24_report.md`](runs/rf_agent/bench_v080/tier2_n24_report.md)).
- **`RF-Agent v0.9.2` (`2026-12-15`)**: Adds bounded built-in 2.5D layout optimization and multi-branch/dual-band calibration inside `rf_design_assist` (outputs explicitly tagged as *circuit-level predictions, unverified by HFSS*). In an isolated real-HFSS 2026.1 probe ([`summary.json`](runs/rf_agent/bench_v080/tier2_v092_probe/summary.json), separate from the frozen `v0.9.1` $n=24$ main benchmark), `T3_opus_d092` passed `5/5` gates with worst normalized margin `+0.2478` in 3 `prescreen` calls (`runs/rf_agent/bench_v080/tier2_v092_probe/hfss_archives/t3_opus_d092_r4c/t3_opus_d092_r4c.aedt` and `native.s3p`).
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

<a id="devices"></a>

## 🧩 Supported Components

- **Planar microstrip**: branch-line coupler, Wilkinson divider, 180° rat-race coupler, quarter-wave transformer, single-stub match
- **Parameterized templates**: multi-port, SIW, waveguide and antenna

```powershell
.\RF-Agent.cmd devices                          # basic microstrip families
.\RF-Agent.cmd tools call rf_m4_list_devices    # parameterized complex / mmWave / paper templates
```

<a id="limits"></a>

## ⚠️ Limitations

- Verified only on Windows + Ansys HFSS 2026.1
- Small test (20 pairs), development-stage results
- High-order multi-screw waveguide filter tuning on a small budget (`case_d`) is unsolved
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
