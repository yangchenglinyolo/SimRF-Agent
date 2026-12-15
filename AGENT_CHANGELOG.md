# RF-Agent Version & Change Log

> Auto-managed by `scripts/agent_version.py`. Every version stores verified SHA-256 snapshots under `runs/rf_agent/agent_versions/<version>/` for deterministic rollback.

## v0.9.2 - 2.5D Built-in Optimization, Multi-Branch/Dual-Band Space Mapping, Builder & RAG Portability Fixes (2026-12-15T03:34:58.052793+00:00)

- **Summary**: Added built-in bounded 2.5D coordinate optimization in prescreen(geometry=...), trace-split multi-branch (up to 5 core groups + 4 resistors) and balanced multi-band scoring in prescreen & calibrate, fixed SubstrateSpec height_mm/copper_thickness_mm lookup in unified_planar_builder.py, added portable index-only RAG verification, and preserved native .aedtresults guard compatibility.
- **Verification**: pytest 17-file core suite: 162 passed (0 failed); node --test plugin.test.mjs: 6/6 passed (tools.size=46); offline T5_opus_d091 r3 cal -0.2819->+0.4013 & T3_ds_d091 r2 cal -0.4214->+0.2338
- **Rollback**: `python scripts/agent_version.py rollback v0.9.2`
- **Files**:
  - `rf_agent/VERSION` (`sha256:f34248c2449a`, 6 bytes)
  - `rf_agent/layout_circuit_25d.py` (`sha256:17c5185222d4`, 53268 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:a8fa8fa59617`, 73263 bytes)
  - `rf_agent/capabilities.py` (`sha256:b1cec3cecb20`, 175760 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:8b66b6e488a8`, 22457 bytes)
  - `rf_agent/knowledge.py` (`sha256:0c2c1d00044a`, 8668 bytes)
  - `rf_agent/feedback_loop.py` (`sha256:ff42749ea3ab`, 24167 bytes)
  - `hub/rag/rag.py` (`sha256:d049b478020e`, 13926 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:795c1aa6620e`, 38336 bytes)
  - `tests/test_unified_planar_builder.py` (`sha256:d6075a034ef7`, 10390 bytes)
  - `tests/test_rag_portable.py` (`sha256:16a4464f0263`, 2692 bytes)

## v0.9.1 - Fix Kirschning-Jansen 10x Unit Bug, Multi-Resistor Space Mapping, and Lumped Copper-Overlap Physics (2026-12-14T04:00:20.596776+00:00)

- **Summary**: Fixed KJ fn=freq_ghz*(h_mm/10) 10x dispersion unit bug in general_rf_tools.py and layout_circuit_25d.py, fixed multi-resistor override clobbering in Space Mapping calibration, added RESISTOR_COPPER_OVERLAP non-blocking warning and R_eff exposed-fraction scaling when exposed_frac<0.65
- **Verification**: pytest: 23 passed; node --test plugin.test.mjs: 6/6 passed (tools.size=46); verified offline against 6 HFSS Touchstone archives (T2 rms 0.106, T3 rms 0.108->0.047, T5 m_opt > m_cur, T1 overlap R1:0.6 flagged)
- **Rollback**: `python scripts/agent_version.py rollback v0.9.1`
- **Files**:
  - `rf_agent/general_rf_tools.py` (`sha256:b745d4022e87`, 73198 bytes)
  - `rf_agent/layout_circuit_25d.py` (`sha256:f87eb2532383`, 45840 bytes)
  - `rf_agent/VERSION` (`sha256:179a5390966e`, 6 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:11342eec4e06`, 32509 bytes)

## v0.9.0 - 2.5D Layout Circuit Extraction and HFSS-Calibrated Space Mapping (2026-12-14T02:50:33.842752+00:00)

- **Summary**: Added layout_circuit_25d.py (segment/junction extraction, bend/tee/step/open discontinuities, Goldfarb-Pucel vias, pad inductance, KJ dispersion, Aggressive Space Mapping), wired into rf_design_assist prescreen and calibrate actions, verified offline against HFSS Touchstones
- **Verification**: pytest test_general_rf_tools+test_unified_planar_builder+test_p0_optional: 22 passed; node --test plugin.test.mjs: 6 passed (tools.size=46)
- **Rollback**: `python scripts/agent_version.py rollback v0.9.0`
- **Files**:
  - `rf_agent/layout_circuit_25d.py` (`sha256:1240a3cb57f3`, 44025 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:f8d95aa87ff6`, 72263 bytes)
  - `rf_agent/capabilities.py` (`sha256:7a9169288963`, 175733 bytes)
  - `rf_agent/VERSION` (`sha256:9d8c94f1ad3e`, 6 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:beb7c7e37d84`, 28009 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:854d0b26531a`, 11000 bytes)

## v0.8.2 - General-purpose rf_design_assist v0.8.2 (diagnose alerts/dips, preflight connectivity, prescreen optimize) (2026-12-13T17:03:48.025377+00:00)

- **Summary**: Upgraded rf_design_assist in general_rf_tools.py and capabilities.py: diagnose isolation dips (S32/S41) + band transmission summaries + general physical_alerts (phase/ratio sign swap, extreme IL); preflight 1e-4 float tolerance + grid-snapped pad hints + EM-aware port connectivity; prescreen bounded multi-var coordinate optimize.
- **Verification**: pytest: 20 passed; node --test plugin.test.mjs: 6 passed (tools.size=46)
- **Rollback**: `python scripts/agent_version.py rollback v0.8.2`
- **Files**:
  - `rf_agent/VERSION` (`sha256:ceb9b2c03afb`, 6 bytes)
  - `rf_agent/rf_metrics.py` (`sha256:d0d7db99415c`, 11976 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:acd31f77ca84`, 70621 bytes)
  - `rf_agent/capabilities.py` (`sha256:bc4a09dacce7`, 175510 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:9a8bd1e6e17d`, 23923 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:6cf95864bbd0`, 10987 bytes)

## v0.8.1 - Fix Wilkinson 1-island pad-bridging lumped resistor check in layout_preflight (2026-12-13T04:16:01.743722+00:00)

- **Summary**: Replaced distinct-island count check in layout_preflight with geometric multi-pad bridging + substrate-gap + >=0.05 mm overlap length checks so valid 1-island Wilkinson dividers pass while continuous-copper shorts still fail.
- **Verification**: pytest: 17 passed; node --test plugin.test.mjs: 6 passed (tools.size=46)
- **Rollback**: `python scripts/agent_version.py rollback v0.8.1`
- **Files**:
  - `rf_agent/VERSION` (`sha256:aaf6721dc37c`, 6 bytes)
  - `rf_agent/rf_metrics.py` (`sha256:d0d7db99415c`, 11976 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:30eb977eb6b8`, 54294 bytes)
  - `rf_agent/capabilities.py` (`sha256:15b01d1f3013`, 175401 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:ae5a386e1b32`, 15858 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:6cf95864bbd0`, 10987 bytes)

## v0.8.0 - General-purpose RF assist v0.8.0: shared metrics, KJ dispersion, fix_hints, and isolated HFSS diagnose (2026-12-13T03:41:26.684404+00:00)

- **Summary**: Added shared rf_metrics.py evaluator, Kirschning-Jansen dispersion + KJK open-end + multi-freq stub table in microstrip, deterministic fix_hints in preflight, 1D sweep + parity metrics in prescreen, fail-closed Windows-isolated HFSS Touchstone diagnose with G1 measured/extrapolated separation.
- **Verification**: pytest (test_general_rf_tools, test_unified_planar_builder, test_p0_optional): 16 passed; node --test plugin.test.mjs: 6 passed
- **Rollback**: `python scripts/agent_version.py rollback v0.8.0`
- **Files**:
  - `rf_agent/VERSION` (`sha256:a66780da2310`, 6 bytes)
  - `rf_agent/rf_metrics.py` (`sha256:d0d7db99415c`, 11976 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:aeae465feb5e`, 54000 bytes)
  - `rf_agent/capabilities.py` (`sha256:15b01d1f3013`, 175401 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:ee955d503b84`, 14108 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:6cf95864bbd0`, 10987 bytes)

## v0.7.7 - Fix rf_design_assist schema hints, batch microstrip, and error reporting (2026-12-12T10:40:38.083047+00:00)

- **Summary**: Added payload field descriptions, batch z0_ohm/widths_mm + t_mm compatibility in microstrip, and friendly ValueError hints mapped to RF_INPUT_OR_EVIDENCE_REJECTED
- **Verification**: pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_p0_optional.py: 13 passed; node plugin.test.mjs: 6 passed
- **Rollback**: `python scripts/agent_version.py rollback v0.7.7`
- **Files**:
  - `rf_agent/general_rf_tools.py` (`sha256:6de06b3d5260`, 25171 bytes)
  - `rf_agent/capabilities.py` (`sha256:104061fe81e4`, 175286 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:11f7e7cf3a52`, 6347 bytes)

## v0.7.6 - Baseline before rf_design_assist schema & error-hint fix (2026-12-12T10:39:18.345801+00:00)

- **Summary**: Snapshot prior to adding payload schema hints, batch microstrip support, and clear input error messages
- **Verification**: Pre-edit baseline snapshot
- **Rollback**: `python scripts/agent_version.py rollback v0.7.6`
- **Files**:
  - `rf_agent/general_rf_tools.py` (`sha256:c74a3e85699e`, 22337 bytes)
  - `rf_agent/capabilities.py` (`sha256:efa8f8482b1f`, 174889 bytes)

## v0.7.5 - Preserve loop interior holes and via pads in unified_planar_builder (2026-12-12T09:39:40.030918+00:00)

- **Summary**: Fixed _extract_polygons in unified_planar_builder.py to preserve interior loop holes when converting traces and include via pad_mm discs
- **Verification**: pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_p0_optional.py: 12 passed
- **Rollback**: `python scripts/agent_version.py rollback v0.7.5`
- **Files**:
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:b0f880e4c543`, 22382 bytes)
  - `tests/test_unified_planar_builder.py` (`sha256:6316c3c449d5`, 7723 bytes)

## v0.7.4 - Unified planar builder and fused rf_design_assist tool (2026-12-12T09:22:29.555813+00:00)

- **Summary**: Consolidated window/plated/LC/waveport 3D builder into unified_planar_builder.py, fused microstrip/preflight/prescreen into single rf_design_assist entry, and ignored hub/rag/worker.lock
- **Verification**: pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_p0_optional.py: 11 passed; node --test plugin.test.mjs: 6 passed
- **Rollback**: `python scripts/agent_version.py rollback v0.7.4`
- **Files**:
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:e345637f0218`, 21576 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:c74a3e85699e`, 22337 bytes)
  - `rf_agent/capabilities.py` (`sha256:efa8f8482b1f`, 174889 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:136fa7889cd6`, 10838 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:83f7533650d2`, 5420 bytes)
  - `tests/test_unified_planar_builder.py` (`sha256:d7d5433a4303`, 6556 bytes)
  - `.gitignore` (`sha256:764900e6beeb`, 273 bytes)

## v0.7.3 - Baseline before unified planar builder and preflight compatibility (2026-12-12T09:14:14.913728+00:00)

- **Summary**: Snapshot baseline prior to consolidating window/plated/LC builders and upgrading rf_layout_preflight
- **Verification**: Pre-edit baseline snapshot
- **Rollback**: `python scripts/agent_version.py rollback v0.7.3`
- **Files**:
  - `rf_agent/general_rf_tools.py` (`sha256:07c33d5064b2`, 20499 bytes)
  - `rf_agent/devices_v4/parametric_hfss_v4.py` (`sha256:a2c98fa9368d`, 49596 bytes)

## v0.7.2 - Add general-purpose optional RF tools (2026-12-12T08:56:15.242131+00:00)

- **Summary**: Added rf_microstrip_calc, rf_layout_preflight, and rf_circuit_prescreen as low-friction optional read-only tools and updated DSH plugin tests
- **Verification**: pytest tests/test_general_rf_tools.py tests/test_p0_optional.py: 8 passed; node --test plugin.test.mjs: 6 passed
- **Rollback**: `python scripts/agent_version.py rollback v0.7.2`
- **Files**:
  - `rf_agent/general_rf_tools.py` (`sha256:07c33d5064b2`, 20499 bytes)
  - `rf_agent/capabilities.py` (`sha256:f52a2223748d`, 177333 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:dd48e55bfe23`, 10887 bytes)
  - `tests/test_general_rf_tools.py` (`sha256:2cc64680fd9e`, 3859 bytes)

## v0.7.1 - Baseline before general-purpose optional RF tools (2026-12-12T08:53:17.131165+00:00)

- **Summary**: Snapshot baseline before adding rf_microstrip_calc, rf_layout_preflight, and rf_circuit_prescreen
- **Verification**: Pre-edit baseline snapshot
- **Rollback**: `python scripts/agent_version.py rollback v0.7.1`
- **Files**:
  - `rf_agent/capabilities.py` (`sha256:6ec78eb790d4`, 174227 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:c8dbe3ad8e8e`, 10813 bytes)

## v0.7.0 - Optional trial memory and experiment ranking (2026-12-12T03:46:17.707580+00:00)

- **Summary**: Compare explicitly named M4 archives, report local signed margins and lost constraints, rank supplied hypotheses within budget. No dispatch or scoring changes.
- **Verification**: 129 pytest passed plus 26 subtests. Two failures: default ma_baf9f59f5f23_r2 missing native results and dual35-loaded-common-feed.json cloud read error. Node 6 passed. Historical case_a plus three trials, one controlled pair. Opus zero-budget diagnosis p0_diagnostic_20261212_114520, no repair benchmark.
- **Rollback**: `python scripts/agent_version.py rollback v0.7.0`
- **Files**:
  - `rf_agent/capabilities.py` (`sha256:6ec78eb790d4`, 174227 bytes)
  - `rf_agent/jobs.py` (`sha256:666097642b38`, 45873 bytes)
  - `rf_agent/field_sampling.py` (`sha256:bfbf8abb2ff3`, 10689 bytes)
  - `rf_agent/field_job.py` (`sha256:a8fa1130677b`, 3540 bytes)
  - `rf_agent/field_diagnostics.py` (`sha256:c464e7d62739`, 6402 bytes)
  - `tests/test_field_sampling.py` (`sha256:58814e3a80e1`, 5476 bytes)
  - `tests/test_field_diagnostics.py` (`sha256:167d67e92bc0`, 3401 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:c8dbe3ad8e8e`, 10813 bytes)
  - `tests/test_p0_optional.py` (`sha256:23ff2b317faf`, 1159 bytes)
  - `scripts/direct_blind_eval.py` (`sha256:51064a1621be`, 69124 bytes)
  - `scripts/p0_replay.py` (`sha256:e9e35478aba1`, 3384 bytes)
  - `rf_agent/trial_advice.py` (`sha256:63e60584d2ce`, 6237 bytes)
  - `tests/test_trial_advice.py` (`sha256:a72e0af34b8c`, 2829 bytes)
  - `tests/test_advice_rank.py` (`sha256:2912391dac15`, 1974 bytes)
  - `docs/optional_rf_tools.md` (`sha256:90e81ea03ddd`, 2807 bytes)

## v0.6.0 - Opt-in HFSS field sampling and comparisons (2026-12-12T03:39:13.588996+00:00)

- **Summary**: Optional zero-solve export using a private copy, bounded field comparisons, matched phase and magnitude plots. No change to gate scores or blind allowlists.
- **Verification**: 50 pytest, 6 node passed. HFSS 2026.1 saved LastAdaptive E/H/Jsurf export on copies of j_012839db5a6642baa2; explicit P1 Jsurf output runs/rf_agent/j_850aeff99b2f4ab385/field_samples.json verified by reader, no new solves.
- **Rollback**: `python scripts/agent_version.py rollback v0.6.0`
- **Files**:
  - `rf_agent/capabilities.py` (`sha256:f85760f25017`, 172736 bytes)
  - `rf_agent/jobs.py` (`sha256:666097642b38`, 45873 bytes)
  - `rf_agent/field_sampling.py` (`sha256:bfbf8abb2ff3`, 10689 bytes)
  - `rf_agent/field_job.py` (`sha256:a8fa1130677b`, 3540 bytes)
  - `rf_agent/field_diagnostics.py` (`sha256:c464e7d62739`, 6402 bytes)
  - `tests/test_field_sampling.py` (`sha256:58814e3a80e1`, 5476 bytes)
  - `tests/test_field_diagnostics.py` (`sha256:167d67e92bc0`, 3401 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:d6d14f8df907`, 10794 bytes)
  - `tests/test_p0_optional.py` (`sha256:23ff2b317faf`, 1159 bytes)
  - `scripts/direct_blind_eval.py` (`sha256:51064a1621be`, 69124 bytes)
  - `scripts/p0_replay.py` (`sha256:e9e35478aba1`, 3384 bytes)

## v0.5.1 - Optional post-solve guidance (2026-12-12T03:32:18.177499+00:00)

- **Summary**: Expose choices on request only, relax full blind prompt planning preferences, add historical usage replay.
- **Verification**: 41 pytest passed across 6 modules. Historical usage replay 21 full + 19 bare eligible. M1 digest recomputed on 6 archived HFSS baselines with options off/on: identical verdicts. No fresh model trials.
- **Rollback**: `python scripts/agent_version.py rollback v0.5.1`
- **Files**:
  - `rf_agent/capabilities.py` (`sha256:ef168a12a968`, 170718 bytes)
  - `scripts/direct_blind_eval.py` (`sha256:51064a1621be`, 69124 bytes)
  - `scripts/p0_replay.py` (`sha256:e9e35478aba1`, 3384 bytes)
  - `tests/test_p0_optional.py` (`sha256:23ff2b317faf`, 1159 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:6f60cf775c87`, 10736 bytes)

## v0.5.0 - Agent-ergonomics & safety upgrade (42 tools) (2026-12-11T10:58:30.902047+00:00)

- **Summary**: Generic M1 gate (custom_spec), rf_trial_digest, array stage gates (mutual_coupling_db/active_reflection_db), staged derived_from handoff verification, rf_stage_gate_template, M4 trial changelog, DSH 12KB render cap & telemetry & RF_BACKEND_TIMEOUT, job agent_version DB stamping, and hardened agent_version.py CLI.
- **Verification**: 10-module pytest: 82 passed, 26 subtests passed (10.47s); full unfiltered node plugin.test.mjs: 6 pass, 0 fail.
- **Rollback**: `python scripts/agent_version.py rollback v0.5.0`
- **Files**:
  - `rf_agent/m1_m4_tools.py` (`sha256:f8d05cfad817`, 190567 bytes)
  - `rf_agent/stage_gates.py` (`sha256:2d6f838bbedc`, 14138 bytes)
  - `rf_agent/staged_build.py` (`sha256:080a7fa2df33`, 38159 bytes)
  - `rf_agent/capabilities.py` (`sha256:ae4ab0cc9040`, 169809 bytes)
  - `rf_agent/jobs.py` (`sha256:23367fa74c77`, 45626 bytes)
  - `rf_agent/integrations/dsh/rf-agent.mjs` (`sha256:7819e387a4a3`, 13388 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:6f60cf775c87`, 10736 bytes)
  - `scripts/agent_version.py` (`sha256:489e22ae09d3`, 14045 bytes)
  - `tests/test_v050_agent_ergonomics.py` (`sha256:16f8600b24d3`, 16578 bytes)

## v0.4.4 - Pre-v0.5.0 baseline snapshot (2026-12-11T10:51:29.079269+00:00)

- **Summary**: Baseline snapshot of all files before v0.5.0 agent-ergonomics and safety upgrades (including stage_gates.py and rf-agent.mjs).
- **Verification**: Pre-v0.5.0 baseline snapshot; v0.4.3 verified 76 pytest passed + 5/5 node plugin.test.mjs passed
- **Rollback**: `python scripts/agent_version.py rollback v0.4.4`
- **Files**:
  - `rf_agent/m1_m4_tools.py` (`sha256:e0ebeef1bec4`, 187848 bytes)
  - `rf_agent/stage_gates.py` (`sha256:6cc7e8b45cbd`, 11365 bytes)
  - `rf_agent/staged_build.py` (`sha256:34102fccbff9`, 33690 bytes)
  - `rf_agent/capabilities.py` (`sha256:a9a29b7d252a`, 155575 bytes)
  - `rf_agent/jobs.py` (`sha256:3a37837b1a5e`, 41012 bytes)
  - `rf_agent/integrations/dsh/rf-agent.mjs` (`sha256:074ce09a5a72`, 8848 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:d445aaed40ab`, 7726 bytes)
  - `scripts/agent_version.py` (`sha256:b03d209d8396`, 9669 bytes)

## v0.4.3 - Unified HFSS cache auto-prune & full DSH plugin.test.mjs green (2026-12-11T10:36:04.151875+00:00)

- **Summary**: Added _prune_job_caches across planar_candidate, NATIVE_DEVICE_JOBS (wilkinson/rat_race/etc.), and failed/timed-out _drain jobs; updated DSH plugin.test.mjs counts (40 tools, 9 M4 devices).
- **Verification**: 9-module pytest: 76 passed, 26 subtests passed in 10.24s; full Node plugin.test.mjs: 5 pass, 0 fail
- **Rollback**: `python scripts/agent_version.py rollback v0.4.3`
- **Files**:
  - `rf_agent/jobs.py` (`sha256:3a37837b1a5e`, 41012 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:d445aaed40ab`, 7726 bytes)
  - `tests/test_rf_jobs.py` (`sha256:9d1daca2d090`, 18931 bytes)

## v0.4.2 - Muntoni coupled-resonator CP physics & float-threshold fix (2026-12-11T09:11:55.140632+00:00)

- **Summary**: Bidirectional hb_mm coupling control (only increase on over-coupled saddle > 2.3 dB; tighten coupling & strengthen driven-patch cut lc1/lp1~0.38 on single/under-split AR valleys) plus float-safe 0.08/0.15 GHz shift thresholds in Case 4.
- **Verification**: 9-module pytest: 75 passed, 26 subtests passed in 10.12s; HFSS case_h full_m1_m4: claude-opus-5.5 PVS 1.000000 vs bare 0.252558 (+0.747442, 2 solves, 3D PASS, runs/rf_agent/m4_t/h_claude_171203/case_h_t2_hb14p5/case_h_t2_hb14p5.aedt / native.s1p), auto/glm-5.3-flash PVS 0.962269 vs bare 0.109992 (+0.852277, 3 solves, 3D PASS, runs/rf_agent/m4_t/h_glm_172114/t2_hb_arbw/t2_hb_arbw.aedt / native.s1p), auto/deepseek-v4.1-flash PVS 0.853292 vs bare 0.318381 (+0.534911, 3 solves, 3D PASS, runs/rf_agent/m4_t/h_ds_174636/T2_ar_deepen_dualvalley/T2_ar_deepen_dualvalley.aedt / native.s1p)
- **Rollback**: `python scripts/agent_version.py rollback v0.4.2`
- **Files**:
  - `rf_agent/m1_m4_tools.py` (`sha256:e0ebeef1bec4`, 187848 bytes)
  - `tests/test_m1_m4_tools.py` (`sha256:bbd222948c77`, 62918 bytes)

## v0.4.1 - m2_diagnose joint-hint + Muntoni case_h rules + bottom-up staged workflow audit (2026-12-11T07:46:42.778922+00:00)

- **Summary**: Wired budget_aware_joint_hint into m2_diagnose, blended S11+AR scaling and under-split valley widening for case_h, added bottom-up antenna stages (antenna_unit -> antenna_unit_mod -> antenna_array), per-design design_changelog.jsonl/DESIGN_CHANGELOG.md, and rf_stage_workflow_audit.
- **Verification**: 9-module pytest: 75 passed, 26 subtests passed in 10.26s; HFSS case_h full_m1_m4: auto/glm-5.3-flash PVS 0.853292 vs bare 0.109992 (+0.743300, t3_split_widen_arbw.aedt / native.s1p), auto/deepseek-v4.1-flash PVS 0.527597 vs bare 0.318381 (+0.209216, t1_scale_cp_hb.aedt / native.s1p), claude-opus-5.5 PVS 0.853292 vs bare 0.252558 (+0.600734, T2 hit 3600s timeout, case_h_T3_hb15_lpscale2.aedt / native.s1p)
- **Rollback**: `python scripts/agent_version.py rollback v0.4.1`
- **Files**:
  - `rf_agent/m1_m4_tools.py` (`sha256:8a407e0f4f51`, 186963 bytes)
  - `rf_agent/m1_m4_closed_loop.py` (`sha256:1ff4c9e8afb2`, 36178 bytes)
  - `rf_agent/staged_build.py` (`sha256:34102fccbff9`, 33690 bytes)
  - `rf_agent/capabilities.py` (`sha256:a9a29b7d252a`, 155575 bytes)
  - `docs/staged_build.md` (`sha256:5914b634a964`, 7478 bytes)
  - `AGENTS.md` (`sha256:637167093602`, 6440 bytes)
  - `scripts/agent_version.py` (`sha256:b03d209d8396`, 9669 bytes)
  - `tests/test_m1_m4_tools.py` (`sha256:5d9387f78e10`, 61555 bytes)
  - `tests/test_agent_version_and_staged_audit.py` (`sha256:d3ba614a22af`, 7359 bytes)

## v0.4.0 - Baseline before m2_diagnose joint-hint & staged workflow audit (2026-12-11T07:42:32.540376+00:00)

- **Summary**: Snapshot baseline prior to Direction 1 (m2_diagnose + case_h) and bottom-up staged structural changelog audit.
- **Verification**: Pre-edit baseline recorded; prior 7-module pytest 63 passed, 26 subtests passed
- **Rollback**: `python scripts/agent_version.py rollback v0.4.0`
- **Files**:
  - `rf_agent/m1_m4_tools.py` (`sha256:6d552e7daf44`, 182805 bytes)
  - `rf_agent/staged_build.py` (`sha256:92711049f746`, 20151 bytes)
  - `rf_agent/capabilities.py` (`sha256:9a70f2fe4b04`, 153820 bytes)
  - `AGENTS.md` (`sha256:498fe5d0d349`, 4913 bytes)
  - `docs/staged_build.md` (`sha256:9206db570424`, 5747 bytes)
