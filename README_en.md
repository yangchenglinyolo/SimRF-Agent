# SimRF-Agent

![Platform](https://img.shields.io/badge/platform-Windows-blue) ![HFSS](https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange) ![Python](https://img.shields.io/badge/python-3.10%2B-green) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**English** · [中文](README.md)

> 🛰️ Give it a design specification: SimRF-Agent plans the design, builds and simulates it in HFSS, and keeps optimizing until the spec is met.
>
> 🔌 MCP-native: works with any stdio MCP client and DSH Desktop / CLI.

![Repair replay of a 28 GHz SIW bandpass filter](docs/assets/hfss_siw_repair_replay.gif)

*`case_a`, 28 GHz SIW bandpass filter: initial PVS 0.0022; after 1 new solve the center frequency returns to 28.0 GHz, PVS 1.000.*

## Contents

1. [Core Capability](#1--core-capability)
2. [Quick Start](#2--quick-start)
3. [Connect an LLM](#3--connect-an-llm)
4. [Blind-Test Results](#4--blind-test-results)
5. [Workflow](#5--workflow)
6. [Supported Components](#6--supported-components)
7. [Limitations](#7-️-limitations)
8. [Citation](#8--citation)

---

## 1. 🎯 Core Capability

From a design specification, SimRF-Agent closes the loop of planning, modeling, solving and optimization:

**Specification → planning (topology selection and dimension synthesis) → parametric modeling → HFSS solve → review layer → diagnosis and optimization ↺ until on spec**

```text
> Equal-split Wilkinson divider at 3.5 GHz on RO4350B: return loss ≥ 10 dB, isolation ≥ 15 dB, excess insertion loss ≤ 1 dB over 3.325–3.675 GHz
  ← plan: topology and candidate dimensions
  ← HFSS solve → review → locate failing metrics → revise → re-solve
  ← delivery: spec verdict, .aedt project and Touchstone archive
```

LLMs driving full-wave simulation directly tend to draw conclusions from unconverged results, sweep parameters blindly, or substitute general experience for evidence about the current design. SimRF-Agent passes every solve through a review layer and requires each revision to rest on an explicit physical hypothesis.

On 5 component tasks × 4 models with at most 3 new solves per task, enabling the tools raised full-band passes **2/20 → 14/20** and mean PVS **0.410 → 0.949**; without a solve limit, all 5 tasks reach spec, using fewer solves than without tools (development-stage results; see [Section 4](#4--blind-test-results)).

## 2. 🚀 Quick Start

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

# 4. Standalone HFSS closed loop
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"                  # short ASCII path
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2  # exit 0 pass / 2 off spec / 1 error

# 5. Tests
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

More CLI usage: [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md).

## 3. 🔌 Connect an LLM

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

## 4. 📈 Blind-Test Results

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

## 5. 🔄 Workflow

![SimRF-Agent architecture](docs/assets/architecture_en.png)

The tools are organized in four layers by role, covering modeling, solving, diagnosis and audit:

| Layer | Role | Representative tools |
| --- | --- | --- |
| **M1** Review layer | Model and convergence checks; reduce S-parameters to physical quantities (SVD, characteristic modes, group delay, …) without spending solves | `rf_m1_validity_gate`, `rf_trial_digest` |
| **M2** Diagnosis | State a physical hypothesis and expected direction of change, then run a single-variable trial | `rf_m2_diagnose` |
| **M3** Audit | Verify each conclusion traces to an `.aedt` / `.sNp` file | `rf_m3_eval_audit` |
| **M4** Modeling and queue | Sizing, geometry conflict checks, solve submission, async job tracking | `rf_size_device`, `rf_submit_design` |

42 tools in total: 30 read-only by default, plus 12 solve and staged-submission tools once a write scope and solve budget are set. See [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md).

## 6. 🧩 Supported Components

- **Planar microstrip**: branch-line coupler, Wilkinson divider, 180° rat-race coupler, quarter-wave transformer, single-stub match
- **Parameterized templates**: multi-port, SIW, waveguide and antenna

```powershell
.\RF-Agent.cmd devices                          # basic microstrip families
.\RF-Agent.cmd tools call rf_m4_list_devices    # parameterized complex / mmWave / paper templates
```

## 7. ⚠️ Limitations

- Verified only on Windows + Ansys HFSS 2026.1
- Small test (20 pairs), development-stage results
- High-order multi-screw waveguide filter tuning on a small budget (`case_d`) is unsolved
- Numerical simulation only; no board-level measurements

## 8. 📝 Citation

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

[Changelog](AGENT_CHANGELOG.md) · [Design conventions](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) · [MIT License](LICENSE)
