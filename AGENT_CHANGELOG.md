# RF-Agent Version & Change Log

> Auto-managed by `scripts/agent_version.py`. Every version stores verified SHA-256 snapshots under `runs/rf_agent/agent_versions/<version>/` for deterministic rollback.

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
