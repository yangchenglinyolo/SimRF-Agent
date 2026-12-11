# SimRF-Agent

![Platform](https://img.shields.io/badge/platform-Windows-blue) ![HFSS](https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange) ![Python](https://img.shields.io/badge/python-3.10%2B-green) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**English** · [中文](README.md)

**Fewer blind trials and fewer unsupported conclusions when an LLM drives HFSS.** SimRF-Agent is a set of RF engineering tools for LLMs. With it, a model can estimate component dimensions, check whether a simulation result can be trusted, state and test physical hypotheses, and bring a detuned design back on spec within a limited number of HFSS solves. It works with any standard MCP client and with DSH, or directly from the command line without an LLM.

[In 30 seconds](#in-30-seconds) · [What it can do](#what-it-can-do) · [5-minute start](#5-minute-start-no-hfss-needed) · [Connect your LLM](#connect-your-llm) · [Blind-test results](#blind-test-results) · [How it works](#how-it-works) · [Glossary](#glossary) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

---

## In 30 seconds

**The problem.** When an LLM drives full-wave EM simulation directly, three mistakes are common: drawing conclusions from unconverged results, tweaking parameters at random when a metric fails, and treating "what the textbook says" as "what happened in this design". Every HFSS solve is expensive, so a few wasted trials exhaust the budget.

**The approach.** The tools follow the order an RF engineer debugs in: first decide whether this simulation **can be trusted**, then compress the S-parameters into a few physically meaningful quantities, then require the model to **write down a hypothesis and the expected direction of change** before editing anything, and finally verify that every conclusion traces back to an HFSS solution file.

**The effect.** On 5 component tasks × 4 models (20 paired runs), with at most 3 new HFSS solves per task, enabling the tools raised full-band passes from **2/20 (10%) to 14/20 (70%)** and mean PVS (a 0–1 compliance score, see the [glossary](#glossary)) from **0.410 to 0.949**. The sample is still small; see [blind-test results](#blind-test-results).

![Repair replay of a 28 GHz SIW bandpass filter](docs/assets/hfss_siw_repair_replay.gif)

*Above: a real HFSS solve replay of a 28 GHz SIW bandpass filter (`case_a`). The starting design is detuned (PVS 0.0022). Using the tools to locate the frequency offset and adjust the cavity dimensions, the model needed only 1 new HFSS solve to bring the center frequency back to 28.0 GHz with every band specification met (PVS 1.000).*

## What it can do

| Your setup | You can |
| --- | --- |
| **Python only** (no HFSS) | Estimate candidate dimensions (labeled "not verified by HFSS"); check whether existing Touchstone results are trustworthy; reduce S-parameters to physical quantities; query the debugging knowledge base; run all offline tests |
| **Python + Ansys HFSS 2026.1** | Everything above, plus: let the model submit HFSS solves, read results, and repair the design within a budget; run standalone closed-loop modeling and repair from the CLI |

> Electrical performance claims rely only on actual HFSS solutions. Analytical formulas and circuit-level estimates are used to screen candidates and are never reported as final performance.

## 5-minute start (no HFSS needed)

Requires Python 3.10+. The DSH plugin and its tests also need Node.js 20+ (built-in `node:test`, no `npm install`).

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent
python -m venv .venv
# If PowerShell blocks the script: Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"
```

Then try three commands:

```powershell
# 1. List tools and components
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 2. Size a 3.5 GHz Wilkinson divider (RO4350B: εr = 3.66, 0.762 mm thick)
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json

# 3. Or describe it in natural language (the parser currently expects Chinese prompts)
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"
```

Steps 2 and 3 do not start HFSS; the candidate dimensions are labeled as circuit-level predictions not verified by HFSS.

**With HFSS installed** (`pip install -e ".[dev,engineering,hfss]"`, i.e. pyaedt==1.9.0):

```powershell
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"   # short ASCII path, avoids the Windows 260-char limit
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2
```

`standalone` exit codes: `0` full-band pass, `2` solved but off spec, `1` error. More CLI usage (calling tools by name, background queue) is in [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md).

## Connect your LLM

### Option 1: any standard stdio MCP client

Point your client at [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd) in the repository root:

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

**Read-only by default; nothing is solved.** Without `RF_TOOL_WRITE_SCOPE` and `RF_TOOL_SOLVE_BUDGET` the model can only analyze and size. With them, it can submit HFSS solves, up to the budget.

| Variable | Purpose | Example |
| --- | --- | --- |
| `RF_BACKEND_PYTHON` | Python with dependencies installed (including `pyaedt`) | `<repo>\.venv\Scripts\python.exe` |
| `RF_SOLVER_WORK_DIR` | HFSS scratch project directory; use a short ASCII path | `C:\hfss_work\rfa` |
| `RF_TOOL_WRITE_SCOPE` | Scope name that enables solving and writing; read-only if unset | `study-01` |
| `RF_TOOL_SOLVE_BUDGET` | Maximum HFSS solves within that scope | `6` |

<details>
<summary>Typical call sequence once solving is enabled</summary>

1. `rf_m4_list_devices` / `rf_size_device`: browse component templates or estimate candidate dimensions.
2. `rf_validate_geometry`: catch out-of-range dimensions, overlaps and other conflicts before submitting.
3. `rf_submit_design` (or `rf_m4_submit_trial` for complex components): submit an asynchronous HFSS solve with a unique `request_id`.
4. `rf_trial_digest`: get job status, the trust check verdict, the metric furthest from spec and a suggested next step in one call.
5. `rf_m1_physics_reduce` / `rf_m2_diagnose`: if still off spec, extract physical symptoms and write a hypothesis without spending a solve, then change the next set of parameters.

</details>

### Option 2: DSH Desktop / DSH CLI

If you use Dataelem [DSH Desktop](https://github.com/dataelement/dsh-desktop):

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui
```

Pick the "RF 设计" (RF design) preset in a new session. Headless DSH CLI, write permissions and allow-lists are covered in [DSH_INSTALL.md](DSH_INSTALL.md) (Chinese).

## Blind-test results

**Setup** (Ansys HFSS 2026.1):

- **Tasks**: 5 detuned designs or paper-reproduction tasks — a 28 GHz SIW bandpass filter, a 28 GHz SIW short-slot coupler, a wideband 1:4 Wilkinson divider, a tri-band microstrip branch-line coupler, and a 3D-printed circularly polarized stacked antenna.
- **Models**: `claude-opus-5.5`, `gpt-6.2-sol`, `glm-5.3-flash`, `deepseek-v4.1-flash`.
- **Budget**: at most 3 new HFSS solves per task (the detuned baseline shipped with the task does not count).
- **Information**: the model receives only the specification and the baseline archive, never ground-truth answers.
- **Pass**: `PVS = 1.000`, i.e. every band and port specification is met.
- **Conditions**:
  - **With tools**: all trust-check, diagnosis, audit and modeling tools enabled.
  - **Without tools**: only the two basic interfaces, "submit solve" and "query result".

![Blind test: without tools vs with tools](docs/assets/blind_scores_anim.gif)

| Model | With tools: pass | With tools: mean PVS | With tools: mean solves | Without tools: pass | Without tools: mean PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 | 0.479¹ |
| **Total (20 pairs)** | **14 / 20 (70%)** | **0.949** | **2.30** | **2 / 20 (10%)** | **0.410¹** |

¹ In the without-tools condition, `deepseek-v4.1-flash` called non-permitted tools twice (`case_a`, `case_f`). The table counts those runs as recorded, which favors the without-tools side, so it is the conservative figure. Scoring those two runs at their initial PVS gives 0.211 for this model and 0.343 for the without-tools total.

<details>
<summary>By component</summary>

| Task | Component | Initial PVS | With tools: pass / mean PVS | Without tools: pass / mean PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW bandpass filter | 0.0022 | 4 / 4 · 1.000 | 1 / 4 · 0.635 |
| `case_f` | 28 GHz SIW short-slot coupler | 0.0000 | 2 / 4 · 0.990 | 1 / 4 · 0.533 |
| `case_g` | Wideband 1:4 Wilkinson divider | 0.4813 | 4 / 4 · 1.000 | 0 / 4 · 0.638 |
| `case_e` | Tri-band microstrip branch-line coupler | 0.0005 | 3 / 4 · 0.936 | 0 / 4 · 0.047 |
| `case_h` | 3D-printed CP stacked antenna | 0.0285 | 1 / 4 · 0.821 | 0 / 4 · 0.196 |

**Open problem** `case_d`: a 25 GHz WR34 fifth-order, four-zero waveguide filter with offset tuning screws (initial PVS 0.0000). Within 3 solves, even `claude-opus-5.5` reached only 0.002 with tools and 0.001 without.

</details>

**How to read this.** Each model × component pair ran once, 20 pairs in total. Treat the results as preliminary evidence, not a conclusion. The raw `.aedt` archives are tens of GB and are not in the repository; the tables are compiled from Touchstone and far-field data exported after HFSS convergence.

## How it works

![SimRF-Agent architecture](docs/assets/architecture.png)

The tools are organized in four layers that mirror how an RF engineer debugs a design:

| Layer | In plain words | What it does | Representative tools |
| --- | --- | --- | --- |
| **M1** | Can I trust this simulation? | Checks the model and convergence; reduces S-parameters to a few physical quantities (SVD, characteristic modes, group delay, …); costs no solves | `rf_m1_validity_gate`, `rf_trial_digest` |
| **M2** | Why is it off spec? | States a physical hypothesis and the expected direction of change before trying it | `rf_m2_diagnose` |
| **M3** | Is the claim backed by evidence? | Verifies that each conclusion comes from an `.aedt` / `.sNp` file | `rf_m3_eval_audit` |
| **M4** | Modeling and queue | Sizes components, checks geometry conflicts, submits solves, tracks asynchronous jobs | `rf_size_device`, `rf_submit_design` |

An offline **knowledge base** (`rf_query_knowledge`, `rf_find_cases`) provides debugging notes and past cases; retrieved content only assists judgment and never replaces HFSS.

**42** tools in total: **30** read-only by default, plus **12** solve and staged-submission tools once a write scope and solve budget are set. Arguments, return fields and chaining examples for every tool are in [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md) (Chinese).

## Supported components

- **Planar microstrip passives**: branch-line coupler, Wilkinson divider, 180° rat-race coupler, quarter-wave transformer, single-stub match.
- **Parameterized templates**: a subset of multi-port, SIW, waveguide and antenna templates (including all 5 blind-test components).

Full catalog and port definitions:

```powershell
.\RF-Agent.cmd devices                          # basic microstrip families
.\RF-Agent.cmd tools call rf_m4_list_devices    # parameterized complex / mmWave / paper templates
```

## Glossary

| Term | Meaning |
| --- | --- |
| **HFSS** | Ansys 3D full-wave EM solver; the only accepted source of performance evidence here |
| **Touchstone (.sNp)** | S-parameter file exported from a solve; N is the port count |
| **PVS** | This project's 0–1 compliance score for one HFSS result, combining every band and port constraint of the task. `1.000` means all met; just below 1 usually means one port or band edge is slightly off, which is not a pass |
| **M1–M4** | The four tool layers: trust check, diagnosis, audit, modeling and queue (see [How it works](#how-it-works)) |
| **With / without tools** | The two blind-test conditions; internal IDs `full_m1_m4` and `bare_no_m1_m3` (the latter is a legacy name) |
| **Write scope / solve budget** | `RF_TOOL_WRITE_SCOPE` / `RF_TOOL_SOLVE_BUDGET`: unset means read-only; set means solving is allowed, with a cap |
| **MCP** | Model Context Protocol, the standard way LLM clients call external tools |
| **DSH** | Dataelem's desktop / CLI agent client |

## Tests

No HFSS license required:

```powershell
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

## Limitations

- Verified only on Windows + Ansys HFSS 2026.1; Linux and open-source EM solvers are not yet supported.
- The blind test is small (20 pairs, one run each); results are preliminary.
- Tuning high-order multi-screw waveguide filters on a small budget (such as `case_d`) is not solved yet.
- All results are numerical simulations; there are no board-level measurements.
- Some component templates and documentation are still being organized; most docs are in Chinese.

## Citation

A paper is in preparation. Until then, please cite the repository:

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

## More

- [Changelog](AGENT_CHANGELOG.md) (current `v0.5.0`, with file SHA-256 for each version)
- [Design conventions](AGENTS.md)
- Questions and ideas: [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

## License

[MIT](LICENSE)
