# RF-Agent Version & Change Log

> Auto-managed by `scripts/agent_version.py`. Every version stores verified SHA-256 snapshots under `runs/rf_agent/agent_versions/<version>/` for deterministic rollback.

## v0.12.3 - Batch 1-3 Optimization Hardening: Hollow STEP, SIW+SMA Audit, SIW Physics, Jobs & DSH Ergonomics (2026-12-18T03:18:14.111202+00:00)

- **Summary**: Fixed fab_export hollow-ring copper STEP drop via OCCT Face+Wire.make_polygon; fixed 2.5D SIW+SMA ground-short false positive and added thin-substrate pin clearance check; fixed multilayer SMA substrate span and AirBox expansion; updated pyproject packaging to include rf_agent and base numpy/shapely deps; tuned build_siw_coupler_graph aperture and fringing compensation; vectorized 3-pole coupling matrix solver and fixed waveguide_siw_physics unbracketed -3 dB edge finder, y_io clamp order, anti-cycle loop reset, scaled tolerances, and bare excepts; vectorized dissipation_eigenmodes and bounded Bode-Fano out-of-band; eliminated worker busy-polling, silent changelog loss, and unsafe prune paths in jobs.py; lazy-imported capabilities.py (-71.5% cold import), cached JSON schema validators, and slimmed MCP schemas (-35.3%); fixed DSH plugin pattern hints, dynamic rf_job_status timeouts, AbortError handling, and temp screenshot inlining; removed hardcoded Desktop paths and synced README_en.md.
- **Verification**: CI 22 pytest suites: 191 passed, 26 subtests passed, 0 failed; test_physics_reduction.py: 13 passed; DSH plugin node --test: 6 passed, 0 failed; siw_bpf_10g_sma audit3d checks_passed=True (0 defects); rat_race_3p5g STEP MANIFOLD_SOLID_BREP=3; HFSS 2026.1 siw_coupler_10g re-solve best balance shifted 11.5->10.5 GHz (S11=-16.22 dB, S21=-3.805 dB, S31=-3.989 dB, S41=-17.15 dB, quad=-89.39 deg, audit3d=True); capabilities cold import 1.088s->0.310s, MCP schema 73474->47547 chars.
- **Rollback**: `python scripts/agent_version.py rollback v0.12.3`
- **Files**:
  - `pyproject.toml` (`sha256:77b61e0aac6e`, 1094 bytes)
  - `README.md` (`sha256:021d13bb218b`, 22731 bytes)
  - `README_en.md` (`sha256:67fc1e457f9b`, 22126 bytes)
  - `rf_agent/capabilities.py` (`sha256:4ec9151a6711`, 172651 bytes)
  - `rf_agent/devices_v4/parametric_hfss_v4.py` (`sha256:31708a33f322`, 52482 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:e02fc45fac14`, 65594 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:d274be9585cd`, 123085 bytes)
  - `rf_agent/integrations/dsh/rf-agent.mjs` (`sha256:de6c15a10bed`, 15226 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:e95f88f65117`, 11126 bytes)
  - `rf_agent/jobs.py` (`sha256:2d033b36bef6`, 47162 bytes)
  - `rf_agent/m1_m4_tools.py` (`sha256:83cd763a1476`, 183906 bytes)
  - `rf_agent/modeling/fab_export.py` (`sha256:0253098db4db`, 19666 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:5f8aeebce571`, 74473 bytes)
  - `rf_agent/modeling/sma_launch.py` (`sha256:0d757325e267`, 14106 bytes)
  - `rf_agent/physics_reduction.py` (`sha256:7c23010756f4`, 101021 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:f4037d4c5ec5`, 69942 bytes)
  - `rf_agent/waveguide_siw_physics.py` (`sha256:6c242f32d176`, 47107 bytes)
  - `scripts/verify_v0122_phase_c_hfss.py` (`sha256:d1854abaa54f`, 9080 bytes)
  - `tests/test_physics_reduction.py` (`sha256:8080f0af0a26`, 63221 bytes)
  - `tests/test_rf_jobs.py` (`sha256:6d14548b8a69`, 18930 bytes)
  - `tests/test_v0121_sma_fab_deembed.py` (`sha256:ac56376b9a4c`, 9125 bytes)
  - `tests/test_v0122_templates_f0_autosynth.py` (`sha256:fb6f7a061c71`, 6295 bytes)
  - `tests/test_waveguide_siw_physics.py` (`sha256:911ec77b33c7`, 10329 bytes)

## v0.12.2 - New templates rat_race/patch_array_2x2/siw_coupler + f0_ghz auto-synthesis (2026-12-17T18:42:49.933368+00:00)

- **Summary**: Added rat_race (180-deg hybrid), patch_array_2x2 (1-port H-tree corporate-fed inset patch array), and siw_coupler (Riblet short-slot SIW coupler with separator fence DRC) to compile_topology; added f0_ghz auto-synthesis to wilkinson_1to4, coupled_line_bpf, and hairpin_bpf; updated CI and packaging (pyproject.toml ezdxf/version 0.12.2, ci.yml, .gitignore).
- **Verification**: Full CI pytest 22 suites: 189 passed, 26 subtests passed, 0 failed; DSH plugin node --test: 6 passed, 0 failed; HFSS 2026.1 Phase C verify_v0122_summary.json: rat_race_3p5g (3.5 GHz S11=-21.687 dB, S21=-3.108 dB, S41=-3.234 dB, S31_iso=-40.546 dB, diff_p1=-167.84 deg, audit3d=True, DXF/STEP/BOM exported), patch_array_2x2_5p8g (f_res=5.75 GHz, min_s11=-23.471 dB, s11_5p8ghz=-12.817 dB, audit3d=True, DXF/STEP/BOM exported), siw_coupler_10g (10 GHz S11=-12.239 dB, S21=-3.648 dB, S31=-4.697 dB, S41=-13.051 dB, quad=-94.62 deg; 11.5 GHz S11=-23.857 dB, S21=-3.592 dB, S31=-3.934 dB, S41=-25.721 dB, quad=-90.14 deg, 66 vias, audit3d=True, DXF/STEP/BOM exported).
- **Rollback**: `python scripts/agent_version.py rollback v0.12.2`
- **Files**:
  - `rf_agent/modeling/pcells.py` (`sha256:0286472846c8`, 74313 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:05f80aa237b2`, 3026 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:177ec1268892`, 122898 bytes)
  - `rf_agent/capabilities.py` (`sha256:3184534dfbe3`, 177459 bytes)
  - `tests/test_v0122_templates_f0_autosynth.py` (`sha256:6065ae69bef0`, 6028 bytes)
  - `scripts/verify_v0122_phase_c_hfss.py` (`sha256:7e88330652a6`, 9050 bytes)
  - `pyproject.toml` (`sha256:cfc81656453b`, 939 bytes)
  - `.github/workflows/ci.yml` (`sha256:6d2790a854e2`, 1557 bytes)
  - `.gitignore` (`sha256:018725947af8`, 3811 bytes)

## v0.12.1 - 3D SMA Launch Co-Simulation, Tool #21 Fixture De-Embedding & One-Click DXF/STEP/BOM Fab Export (2026-12-17T18:14:54.132494+00:00)

- **Summary**: Added check_sma_port_clearance DRC + corner checks, equal-length 5-port 1-to-4 Wilkinson SMA fanout, attach_sma_connectors wiring for siw_bpf, one-click export_manufacturing_package (DXF + OCCT STEP + BOM CSV/JSON via export_fab=true), and Tool #21 2-port fixture de-embedding inside rf_design_assist(diagnose).
- **Verification**: pytest core 6 suites: 50 passed, 10 subtests passed; DSH plugin test: 6 passed; HFSS 2026.1 verify_v0121_phase_b: sma_2x_thru de-embedded max_s11=-22.996 dB, min_s21=-0.156 dB; siw_bpf_10g_sma passed loaded (max_s11=-14.55 dB, min_s21=-2.246 dB) and Tool #21 de-embedded s21_rms_err=0.371 dB vs m1_r2; wilkinson_1to4_sma (5x 3D SMA waveports, 3x 0603 SMD) s11@3GHz=-18.612 dB, 2.8-3.2 GHz imbalance=0.091 dB; all audit3d + DXF/STEP/BOM verified.
- **Rollback**: `python scripts/agent_version.py rollback v0.12.1`
- **Files**:
  - `rf_agent/modeling/sma_launch.py` (`sha256:e8ca6d466c5e`, 13826 bytes)
  - `rf_agent/modeling/fab_export.py` (`sha256:2fa818c8a614`, 19517 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:b6008aaacef6`, 2844 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:155493cfcdb9`, 32473 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:ca7a51d25186`, 51046 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:0c4ab1243d5d`, 118717 bytes)
  - `tests/test_v0121_sma_fab_deembed.py` (`sha256:f0b3c76341bc`, 7683 bytes)
  - `scripts/verify_v0121_phase_b_hfss.py` (`sha256:d78c25f7c826`, 10724 bytes)

## v0.12.0 - 2.5D SIW Coupling-Matrix & 3D Thick-Iris Waveguide Physics Synthesis/Diagnostics (4/4 DSH Pass@4) (2026-12-17T17:56:30.831227+00:00)

- **Summary**: Implemented first-principles SIW Chebyshev BPF & WR-34 H-plane Tee initial synthesis (
f_design_assist prescreen(synthesize=...)) plus HFSS Touchstone diagnostics (diagnose(...) with 3-pole coupling-matrix extraction + thick-iris Marcuvitz waveguide section ABCD de-embedding & broadband minimax solver). Lifted full-stack M1+M2 Stock DSH Arm C Pass@4 from 0/4 (v0.11.0) to 4/4 (100%, 2 HFSS rounds per trial, 0 geom blocks).
- **Verification**: pytest core 5 suites: 47 passed, 10 subtests passed; DSH plugin test: 6 passed; verify_v0120_phase_a M1 passed R2 (margin +0.482, m1_r2.aedt/native.s2p) & M2 passed R2 (margin +1.473, max_s11=-21.473 dB, m2_r2.aedt/native.s6p); Stock DSH bench_v0120_fullstack_dsh Arm C: 4/4 Pass@4 (deepseek-v4.1-flash & glm-5.3-flash both pass M1 in 2 rounds [margin +0.482] and M2 in 2 rounds [max_s11=-21.473 dB, imb=0.0202 dB], 0 geom blocks, all audit3d passed).
- **Rollback**: `python scripts/agent_version.py rollback v0.12.0`
- **Files**:
  - `rf_agent/waveguide_siw_physics.py` (`sha256:1a4573f4ce1d`, 45132 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:660700393043`, 111176 bytes)
  - `rf_agent/capabilities.py` (`sha256:b2212ad45d93`, 177568 bytes)
  - `tests/test_waveguide_siw_physics.py` (`sha256:a8da781ab4d3`, 9849 bytes)
  - `scripts/verify_v0120_phase_a_hfss.py` (`sha256:78448d99b999`, 9719 bytes)
  - `scripts/run_v0120_fullstack_dsh_bench.py` (`sha256:119e0c519bae`, 22079 bytes)

## v0.11.1 - Phase B: 3D SMA Edge-Launch Auto-Assembly, 4 Expanded PCell Templates & Via/SIW Visual DFM Audit (2026-12-17T15:16:45.027066+00:00)

- **Summary**: Implemented 3D coax edge-launch SMA builder (sma_launch.py), added allow_em_coupling & 4 PCell templates (wilkinson_1to4, wilkinson_unequal, coupled_line_bpf, hairpin_bpf), fixed Shapely precision polygon union, added via annular-ring/clearance/SIW leakage guards in layout_preflight, and added via/stackup/SMA visual overlays in visual_self_check.py.
- **Verification**: 11-suite pytest: 86 passed, 10 subtests passed in 15.98s; DSH plugin test: 6 passed; HFSS 2026.1 verify_v0111_phase_b_hfss.py: b1_thru_sma converged 7 passes (delta_s=0.011142, P1 Zo=49.996 ohm, P2 Zo=50.030 ohm, 1-10GHz S11<=-28.432 dB, audit3d=True), b2a_wilkinson_1to4 converged 8 passes (delta_s=0.01481, spread=0.117 dB @ 3.5GHz, audit3d=True), b2b_hairpin_bpf converged 20 passes (delta_s=0.016783, peak S21=-1.214 dB @ 4.19GHz, audit3d=True).
- **Rollback**: `python scripts/agent_version.py rollback v0.11.1`
- **Files**:
  - `rf_agent/VERSION` (`sha256:fe8b23410c0d`, 7 bytes)
  - `rf_agent/modeling/sma_launch.py` (`sha256:2129f672b517`, 11766 bytes)
  - `rf_agent/modeling/ir.py` (`sha256:be5e7e273b9e`, 10556 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:53137f009db8`, 31766 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:5b25f9ea8d24`, 48697 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:b4ae3e054614`, 2320 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:d847b92c27e0`, 64786 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:3feb710b9ecd`, 106696 bytes)
  - `rf_agent/capabilities.py` (`sha256:af2689304e30`, 177574 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:2186a65a3d63`, 69471 bytes)
  - `tests/test_modeling_refactor.py` (`sha256:5f96f3d15265`, 24299 bytes)
  - `scripts/verify_v0111_phase_b_hfss.py` (`sha256:71d06e6b4d6b`, 10163 bytes)

## v0.11.0 - Modeling v0.11.0: 2.5D SIW BPF & 3D OCCT/STEP waveguide templates in rf_design_assist and full-stack DSH benchmark (2026-12-17T14:40:27.923061+00:00)

- **Summary**: Exposed 2.5D multilayer/SIW (build_siw_bpf_graph, siw_leakage_violation check, aligned shift for vias/via_fences/ground_windows_mm) and 3D OCCT/STEP (build_wr34_hplane_tee_ir, build_waveguide_iris_filter_ir, Solid3DIR) directly inside rf_design_assist(action='compile_topology') and capabilities schema; benchmarked Stock DSH Arm A vs Arm C across 2 models x 2 complex 2.5D/3D tasks (M1_siw_bpf_10g, M2_wr34_tee_25g) in HFSS 2026.1.
- **Verification**: pytest 11-suite: 85 passed, 10 subtests passed in 11.32s; node --test plugin.test.mjs: 6 passed; complex showcase dry-run: 4/4 drc_passed=true; Full-stack DSH 8-trial benchmark (runs/rf_agent/bench_v0110_fullstack_dsh/summary.json): Arm C 1st-Try Valid Geom = 75.0% (3/4, 11 HFSS solves, ds=100% 2/2) vs Arm A = 25.0% (1/4, 8 HFSS solves, caught SIW open/landing fail, non-manifold TopoDS_Builder::Add, and OCCT fillet fail); all 3D WR34 solves volume_rel_err=0.0 & waveport_mode_audit_passed=true; best M1_siw_bpf_10g__C__dsf R4 IL=-1.914dB/RL=-9.694dB (vs Arm A -34.66dB); 0/8 passed strict 4-round EM gates revealing small-model coupling-tuning limit and motivating Phase B synthesis/SMA/DFM upgrades.
- **Rollback**: `python scripts/agent_version.py rollback v0.11.0`
- **Files**:
  - `rf_agent/VERSION` (`sha256:795d6bc79574`, 7 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:84d5cfaeedd5`, 1814 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:aa7122f3f4e8`, 24856 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:799731d56caa`, 31100 bytes)
  - `rf_agent/modeling/compiler_3d.py` (`sha256:20abebea3c12`, 16110 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:354444951d89`, 96765 bytes)
  - `rf_agent/capabilities.py` (`sha256:ceacad579c78`, 177459 bytes)
  - `tests/test_modeling_refactor.py` (`sha256:0e62c9b5b1e7`, 19759 bytes)
  - `scripts/run_v0110_fullstack_dsh_bench.py` (`sha256:5985c5c8b53f`, 39102 bytes)

## v0.10.2 - Modeling v0.10.2: EIA SMD resistor footprint (0201-1206), edge-clearance, and port-impedance width DFM guards (2026-12-17T08:16:49.042105+00:00)

- **Summary**: Fixed unmanufacturable oversized/slender resistor strips (e.g. 5.0x0.6 mm at board edge) and mismatched high-Z port widths passing preflight: (1) added SMD_PACKAGES (0201-1206), validate_smd_footprint, and ResistorBindIR.smd_package in rf_agent/modeling/ir.py & compiler_2d.py; (2) updated build_wilkinson_graph in pcells.py with package-matched shunt pads and auto-fit EIA footprint; (3) added LUMPED_UNREALISTIC_FOOTPRINT, LUMPED_EDGE_CLEARANCE, and PORT_IMPEDANCE_WIDTH_MISMATCH guards in general_rf_tools.py (layout_preflight + compile_topology schema); (4) added resistor_unrealistic_size mark in visual_self_check.py; (5) re-audited v0.10.1 12-trial benchmark (catching B2__A__dsf while all 5 Arm C passes stay 100% DFM-clean) and verified live B2_wilkinson_2p45g in HFSS 2026.1 with generous timeouts.
- **Verification**: pytest 11-suite: 84 passed, 10 subtests passed in 10.28s; node --test plugin.test.mjs: 6 passed; showcase dry-run: 4/4 drc_passed=true; DFM re-audit catches v0.10.1 B2__A__dsf (LUMPED_UNREALISTIC_FOOTPRINT, PORT_IMPEDANCE_WIDTH_MISMATCH, resistor_unrealistic_size:R1) while 5/5 Arm C passes remain DFM-clean; live B2_wilkinson_2p45g v0.10.2 dsf check: Arm A repaired & passed R3 (margin +0.199, runs/rf_agent/bench_v0102_dfm_check/trials/B2_wilkinson_2p45g__A__dsf/B2_wilkinson_2p45g__A__dsf_r3/native.s3p), Arm C R1 first-try pass (margin +0.299, maxS11=-17.551dB, maxS32=-18.868dB, imb=0.001dB, native.s3p sha256:f348d417580d).
- **Rollback**: `python scripts/agent_version.py rollback v0.10.2`
- **Files**:
  - `rf_agent/VERSION` (`sha256:22b338099aa2`, 7 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:fa3156789ecc`, 1613 bytes)
  - `rf_agent/modeling/ir.py` (`sha256:d4e7cb70826d`, 10473 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:db1d494d6ac9`, 28953 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:57751e36ecd6`, 20577 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:acbe3258cd4e`, 90642 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:47f2ed00de89`, 58880 bytes)
  - `tests/test_modeling_refactor.py` (`sha256:a3129b180747`, 15399 bytes)
  - `tests/test_p1_2_visual_self_check.py` (`sha256:4d959816ebcb`, 16372 bytes)
  - `scripts/run_v0101_dsh_e2e_bench.py` (`sha256:c8711fc5f203`, 43172 bytes)

## v0.10.1 - Modeling v0.10.1: non-adjacent PCell short guard, compile_topology schema discovery, and complex closed-loop verification (2026-12-17T05:24:57.707677+00:00)

- **Summary**: Hardened v0.10 modeling & DSH usability: (1) added unintended_pcell_short and pcell_clearance_violation topological guards in compiler_2d.compile_planar_graph + unified pass verdict in compile_topology_tool; (2) added compile_topology({'describe_schema': true}) self-discovery and full PCell/template error hints in general_rf_tools.py; (3) added literal resistance_ohm fallback in unified_planar_builder._assign_lumped_boundaries; (4) verified 4 complex HFSS 2026.1 models (1-to-4 Wilkinson, 2x2 Patch Array, X-band SIW BPF, Ka-band CNC-filleted WR34 Tee) and closed-loop full-wave passes for WR34 H-plane divider (R4: maxS11=-21.313 dB, S21=-3.045 dB, S31=-3.041 dB, imb=0.0049 dB) and Cohn-compensated N=3 X-band SIW BPF (R11: maxS11=-17.426 dB, S21@10GHz=-1.632 dB, SB_lo=-45.148 dB, SB_hi=-25.297 dB).
- **Verification**: pytest 11-suite regression: 83 passed, 10 subtests passed in 12.08s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6 passed, 0 failed; complex showcase dry-run passed 4/4; WR34 closed-loop R4 (runs/rf_agent/modeling_v010_closed_loop/wr34_hplane_tee_closed_loop/r4/wr34_tee_r4.aedt sha256:948700849ede, native.s6p sha256:505f16876a3d); SIW N=3 closed-loop R11 (runs/rf_agent/modeling_v010_closed_loop/siw_bpf_10g_closed_loop/siw_bpf_r11/siw_bpf_r11.aedt sha256:e1abde106414, native.s2p sha256:c7ec54edaa00, siw_bpf_r11.aedb 78 vias).
- **Rollback**: `python scripts/agent_version.py rollback v0.10.1`
- **Files**:
  - `rf_agent/VERSION` (`sha256:f4d439e0b523`, 7 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:048ef8398b13`, 28667 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:da2a67a3c964`, 86171 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:63c7407d9fab`, 63253 bytes)
  - `tests/test_modeling_refactor.py` (`sha256:8cbfbe7ddc65`, 12518 bytes)
  - `scripts/run_modeling_showcase_self_and_dsf.py` (`sha256:c329d07cd4e9`, 24469 bytes)
  - `scripts/run_complex_modeling_showcase.py` (`sha256:4acbeed07fdc`, 39922 bytes)
  - `scripts/run_complex_closed_loop.py` (`sha256:fe4aba8d3239`, 48125 bytes)

## v0.10.0 - Modeling architecture refactor: unified rf_agent/modeling/ IR, Port-Snapping PCells, PyEDB & build123d OCCT/STEP backends (2026-12-17T03:27:00.699459+00:00)

- **Summary**: Refactored modeling into clean 4-layer rf_agent/modeling/ architecture: (1) strongly-typed Pydantic v2 IR (ir.py: PlanarGraphIR, Solid3DIR, PortAnchor, CompiledModel); (2) Port-Snapping PCell library (pcells.py: 9 RF PCells + build_branchline_graph / build_wilkinson_graph); (3) Single-Source-of-Truth 2D compiler (compiler_2d.py with _split_holey_polygon hollow-ring splitter) delegating unified_planar_builder.py & visual_self_check.py and adding rf_design_assist(action='compile_topology'); (4) Headless PyEDB 0.85.0 multilayer exporter & Hfss3dLayout solver backend (backends/pyedb_backend.py); (5) build123d 0.14.0 OCCT watertight B-Rep 3D compiler + safe interior Plane-Plane CNC filleting + B-Rep face port grounding + STEP->HFSS backend (compiler_3d.py, backends/hfss_step_backend.py).
- **Verification**: pytest 23-suite regression: 164 passed, 26 subtests passed in 20.55s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6 passed, 0 failed; HFSS 2026.1 Verify 1 (p1_branchline_graph from zero-coordinate Port-Snapping PCells): 3.5 GHz S11=-15.516 dB, S21=-3.687 dB, S31=-3.106 dB, S41=-16.585 dB, phase=88.89 deg, audit3d_checks_passed=true, aedt=runs/rf_agent/modeling_v010_verify/p1_branchline_graph/p1_branchline_graph.aedt (sha256=3c11316cbd92397402b2896c39750229327b5ca33b878414f6520ba4be15e4fd), s4p=runs/rf_agent/modeling_v010_verify/p1_branchline_graph/native.s4p (sha256=09dfc1c8b35593b9b8728de013b48abdd819e3ded0453c608f3e6f1b9faa3303); AEDT 2026.1 Verify 2 (p2_stripline_edb headless pyedb->Hfss3dLayout, 42 fence vias, 2 wave ports, 2-12 GHz): s11_max_db=-41.98 dB, s21=[-0.259,-0.064] dB, aedt=runs/rf_agent/modeling_v010_verify/p2_stripline_edb/p2_stripline_edb.aedt (sha256=22bf222601b6f0e13e27d82f0206f5527aea55eef4e785857bcf0deadb1f4c66), s2p=runs/rf_agent/modeling_v010_verify/p2_stripline_edb/native.s2p (sha256=56a30020c2c5b295840dac6f9370b01563efc616a9b9978a6ad47ac0af4e4c59); HFSS 2026.1 Verify 3 (p3_wr34_step build123d OCCT 0.2mm CNC-filleted iris STEP->HFSS, 22-28 GHz): OCCT=1376.956897 mm3 vs HFSS=1376.956897 mm3 (rel_err=0.0), waveport_mode_audit passed=true (TE10=17.3572 GHz err=0.001%, TE01/TE20 evanescent min_alpha=430.08 Np/m), audit3d_checks_passed=true, aedt=runs/rf_agent/modeling_v010_verify/p3_wr34_step/p3_wr34_step.aedt (sha256=2d612a66468bb052f50436351c6949e58e3a6f0d19db8620b4ee8c1c2281a170), s6p=runs/rf_agent/modeling_v010_verify/p3_wr34_step/native.s6p (sha256=84b45bc57332288d2af148134692868c1ec3aa95f4df1c9734a629093bac6358).
- **Rollback**: `python scripts/agent_version.py rollback v0.10.0`
- **Files**:
  - `rf_agent/VERSION` (`sha256:79370f5fc166`, 8 bytes)
  - `rf_agent/modeling/__init__.py` (`sha256:8f74cafcdfa8`, 1517 bytes)
  - `rf_agent/modeling/ir.py` (`sha256:c8590dfe87ca`, 7294 bytes)
  - `rf_agent/modeling/pcells.py` (`sha256:2eee77bfe389`, 19466 bytes)
  - `rf_agent/modeling/compiler_2d.py` (`sha256:f85e7c35a66f`, 24599 bytes)
  - `rf_agent/modeling/compiler_3d.py` (`sha256:1fb37b520cea`, 11235 bytes)
  - `rf_agent/modeling/backends/__init__.py` (`sha256:6124c8503b25`, 320 bytes)
  - `rf_agent/modeling/backends/pyedb_backend.py` (`sha256:34daff0fe0c5`, 15556 bytes)
  - `rf_agent/modeling/backends/hfss_step_backend.py` (`sha256:5191f044a874`, 10441 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:eba5958b6b1e`, 63078 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:1a1e7ee8ef09`, 57779 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:48a52457523e`, 82506 bytes)
  - `rf_agent/capabilities.py` (`sha256:5af5b6c860f0`, 177353 bytes)
  - `scripts/verify_modeling_v010_hfss.py` (`sha256:497ce17c87cb`, 8795 bytes)
  - `tests/test_modeling_refactor.py` (`sha256:a9f4d4a77d48`, 9436 bytes)
  - `tests/test_p1_3_dualband_synthesis.py` (`sha256:911850866679`, 7303 bytes)
  - `rf_agent/integrations/dsh/plugin.test.mjs` (`sha256:85da278f5dbd`, 11020 bytes)

## v0.9.8 - Audit fixes (orthogonal corner fill, P3 repeat-compensation guard) & v0.9.8 SoM/ROI 2D+3D visual self-check (2026-12-17T02:48:59.822847+00:00)

- **Summary**: Fixed orthogonal flat-cap outer corner step notches in unified_planar_builder.py (_auto_fill_orthogonal_corners); fixed repeat end-cavity Marcuvitz over-compensation guard in waveguide_3d_builder.py; upgraded visual_self_check.py with 6-class 2D polygon topology audit (corner_notch, trace_disconnection, clearance_violation, port_contact_defect, resistor_disconnected, resistor_over_buried), dynamic Set-of-Mark (SoM) ROI high-zoom contact sheets (clip_on=True, blind_mode), and anti-sycophancy per-mark prompting; removed all external VLM API key/endpoint forwarding (host-native + Stock DSH read_image handoff only); synced rf_design_assist(preflight, render_3d=True) top-level pass/issues and wired roi_zoom_png through audit_3d_aedt_v4.py, mcp_server.py, and rf-agent.mjs.
- **Verification**: pytest 22-suite regression: 159 passed, 26 subtests passed in 15.93s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6 passed, 0 failed; HFSS 2026.1 t5_synth_r1_cornerfix: 8/8 gates PASS (worst_norm_margin=+0.2298 vs notched +0.0806), low(2.4-2.5GHz) RL=-20.842 dB S32=-24.813 dB ex=0.206 dB, high(5.15-5.35GHz) RL=-20.200 dB S32=-27.978 dB ex=0.436 dB, audit3d_checks_passed=true, aedt=runs/rf_agent/p1_3_t5_solve/t5_synth_r1_cornerfix/t5_synth_r1_cornerfix.aedt (sha256=c0e556a68f644646b6a1a1ac78af96e0afcaf12e50c3d6db7873967b676f9690), s3p=runs/rf_agent/p1_3_t5_solve/t5_synth_r1_cornerfix/native.s3p (sha256=01182652f6bdac68d189047cd4550036ffdd51d61aa3d5e5e1aaf8a87c2e3979); v0.9.8 benchmark (runs/rf_agent/v098_visual_eval/report.md): 12-case deterministic Legacy TPR=1/6 FPR=0/6 -> v0.9.8 TPR=6/6 FPR=0/6; Stock DSH dsf (auto/deepseek-v4.1-flash) blind pure-vision arm1 parsed=6/6 Acc=5/6 TPR=3/4 FPR=0/2, arm2 parsed=3/6 Acc=2/6 TPR=2/4 FPR=1/2 (3 idle timeouts); dsf closed-loop hybrid self-repair 3/3 PASS (D2, D4, D5 each fixed in 2 tool calls, remaining=[]).
- **Rollback**: `python scripts/agent_version.py rollback v0.9.8`
- **Files**:
  - `rf_agent/VERSION` (`sha256:a82b8f8e47c5`, 7 bytes)
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:624cc39a7aea`, 66691 bytes)
  - `rf_agent/devices_v4/waveguide_3d_builder.py` (`sha256:2318fd27f0d7`, 42500 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:4dd2d03848a7`, 59687 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:3a4fcc6888e6`, 78076 bytes)
  - `rf_agent/devices_v4/audit_3d_aedt_v4.py` (`sha256:2ce6edacb71a`, 22681 bytes)
  - `rf_agent/m1_m4_tools.py` (`sha256:79b40341cd08`, 183924 bytes)
  - `rf_agent/mcp_server.py` (`sha256:f8a01fd1d41f`, 3348 bytes)
  - `rf_agent/integrations/dsh/rf-agent.mjs` (`sha256:ad8bd738184f`, 14366 bytes)
  - `scripts/run_t5_cornerfix_hfss.py` (`sha256:a8d502015d4a`, 4823 bytes)
  - `scripts/eval_v098_visual_self_check.py` (`sha256:7d47e802d0b5`, 24531 bytes)
  - `tests/test_p1_2_visual_self_check.py` (`sha256:d951e848c5ff`, 14713 bytes)
  - `tests/test_unified_planar_builder.py` (`sha256:f4e9ebb28293`, 11350 bytes)
  - `tests/test_p3_waveguide_3d_builder.py` (`sha256:0aaf5d1e58a3`, 12152 bytes)

## v0.9.7 - P3: 3D Waveguide Boolean Cavity/Screw Builder, Higher-Order Mode ID and WR34 FDC Multi-Round Closed-Loop (2026-12-16T15:46:52.326617+00:00)

- **Summary**: Added rf_agent/devices_v4/waveguide_3d_builder.py implementing analytical rectangular/circular waveguide cutoff mode spectrum computation (compute_waveguide_mode_cutoffs), empirical Gamma(f)-based mode identification and higher-order propagation detection (identify_waveguide_modes), general declarative 3D multi-cavity Boolean union and iris/post/screw subtraction builder with exact Z-slab air-volume conservation and multi-mode face wave ports (validate_waveguide_3d_spec, make_waveguide_3d_builder), WR34 TMTT 2025 5-pole 4-TZ filter adapter (build_wr34_fdc_filter_spec), and closed-loop dispersive TE10 / Marcuvitz end-cavity post-phase / FDC screw secant tuning (diagnose_and_propose_wr34_tuning with prominence-based TZ extraction). Wired waveguide mode identification into parametric_hfss_v4.py and added unit tests in tests/test_p3_waveguide_3d_builder.py.
- **Verification**: pytest 17-suite run: 182 passed, 10 subtests passed in 11.18s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6/6 passed (0 fail); HFSS 2026.1 Verification A (p3_wr34_cavity_3mode_v1, 3-mode WR34 cavity + 4 box irises + 2 screws, 22-28 GHz): aedt=runs/rf_agent/p3_waveguide_verify/p3_wr34_cavity_3mode_v1/p3_wr34_cavity_3mode_v1.aedt (sha256=f9c639a1f9fa4bfbd7d14f13ead17e1a77d20f28ee887634d917dde34ac88698), s6p=runs/rf_agent/p3_waveguide_verify/p3_wr34_cavity_3mode_v1/native.s6p (sha256=0fb1c078640b7799a6f45fda73377b4f3fc7198a792e6cb834b1b6c60c6a1fae), volume rel_err=1e-6 (passed=true), waveport_mode_audit passed=true (TE10=17.3571 GHz err=0.0%, TE01/TE20=34.7143 GHz min_alpha=430.08 Np/m), audit3d checks_passed=true; HFSS 2026.1 Verification B multi-round WR34 5-pole 4-TZ recovery from broken blind case_d (0/5, PVS=6.9e-13) -> p3_case_d_r1 (2/5, aedt=runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/p3_case_d_r1.aedt, s4p=runs/rf_agent/p3_waveguide_verify/p3_case_d_r1/native.s4p) -> p3_case_d_r2 (3/5, PVS=0.0257, BW_3dB=315 MHz, 4/4 TZs, aedt=runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/p3_case_d_r2.aedt, s4p=runs/rf_agent/p3_waveguide_verify/p3_case_d_r2/native.s4p) -> p3_case_d_r3 (4/5 passed matching v4_paper 4/5, PVS=0.6096, BW_3dB=335 MHz, passband_worst_s21_db=-0.834 dB, center_25g_s11_db=-25.24 dB, lower_tz=2 [24.55, 24.715 GHz], upper_tz=2 [25.325, 25.49 GHz], stopband_worst=-45.152 dB, converged 9 passes MaxDeltaS=0.00550, volume rel_err=2e-6, waveport_mode_audit passed=true, audit3d checks_passed=true, aedt=runs/rf_agent/p3_waveguide_verify/p3_case_d_r3/p3_case_d_r3.aedt [sha256=93160a8038f7f175b776286af391acbacefbc6434f9f2e13e52848f02f5b75a5], s4p=runs/rf_agent/p3_waveguide_verify/p3_case_d_r3/native.s4p [sha256=d7872eb475d0723436c9399888cff7b191814fad7d76300d6a15a9c37f442b5a]).
- **Rollback**: `python scripts/agent_version.py rollback v0.9.7`
- **Files**:
  - `rf_agent/devices_v4/waveguide_3d_builder.py` (`sha256:79f75a2327c8`, 41638 bytes)
  - `rf_agent/devices_v4/parametric_hfss_v4.py` (`sha256:3c8c87ba7f5d`, 52509 bytes)
  - `tests/test_p3_waveguide_3d_builder.py` (`sha256:8126cf4c9858`, 11072 bytes)

## v0.9.6 - P2: Multilayer Stripline, Via Fences, Per-Layer Volume Conservation and Wave-Port Mode Audit (2026-12-16T14:52:21.795723+00:00)

- **Summary**: Extended rf_agent/devices_v4/unified_planar_builder.py to declarative multi-layer stripline/SIW stackups, expand_via_fences (polyline and perimeter_margin_mm with pitch/drill/clearance/lambda_g audit), antipad ground clearances, strict per-layer dielectric/copper/via volume conservation verification, and stripline/microstrip wave-port framing plus audit_waveport_modes (fixing PyAEDT 1.9.0 primary_sweep_values ndarray and get_expression_data(formula='real')). Added flush_planes support to hfss_common.create_airbox, wired multi-mode waveport audit/Touchstone handling into parametric_hfss_v4.py, and updated visual_self_check.py and audit_3d_aedt_v4.py for multilayer grounds.
- **Verification**: pytest 16-suite run: 178 passed (10 subtests) in 10.96s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6/6 passed (tools.size=46); HFSS 2026.1 3-layer via-fenced 50ohm stripline p2_stripline_viafence_v1 (RO4350B h0=h1=0.508mm, W=0.5mm, 48 fence vias, 2x 2-mode wave ports, 2-12 GHz): converged 5 passes MaxDeltaS=0.005101; aedt=runs/rf_agent/p2_multilayer_verify/p2_stripline_viafence_v1/p2_stripline_viafence_v1.aedt (sha256=d4a88d50274cd2c9844a6541e0e1186732ad1b994d8c9658329fd1ee2f827233), s4p=runs/rf_agent/p2_multilayer_verify/p2_stripline_viafence_v1/native.s4p (sha256=55b4f08799432bee27f1f9358f55ec0ac91821a2d3d00d36ff8d40bf6bbe7378); per-layer volume conservation PASSED across all 6 solids (max rel_err=1.6e-5); waveport_mode_audit PASSED (P1:1 Zo=50.77ohm err=1.63%, P2:1 Zo=50.88ohm err=1.84%, Mode 2 evanescent min_alpha=567.8 Np/m); S11_max=-31.34dB, S22_max=-31.40dB, S21=[-0.240,-0.062]dB, audit3d checks_passed=true (runs/rf_agent/p2_multilayer_verify/p2_stripline_viafence_v1/audit3d/multiview_grid.png).
- **Rollback**: `python scripts/agent_version.py rollback v0.9.6`
- **Files**:
  - `rf_agent/devices_v4/unified_planar_builder.py` (`sha256:50ff9064f970`, 63978 bytes)
  - `rf_agent/devices_v4/parametric_hfss_v4.py` (`sha256:84b8161826a7`, 51652 bytes)
  - `rf_agent/visual_self_check.py` (`sha256:12298f44b45b`, 27339 bytes)
  - `rf_agent/devices_v4/audit_3d_aedt_v4.py` (`sha256:0fd7136664d0`, 20175 bytes)
  - `tools/hfss/hfss_common.py` (`sha256:e6cad281acc9`, 28389 bytes)
  - `tests/test_p2_multilayer_siw_builder.py` (`sha256:6e71b48f95ab`, 12287 bytes)

## v0.9.5 - P1-3: Dual-Band Unequal-Split Topology Synthesis and HFSS 2026.1 T5 Closure (2026-12-16T14:33:42.189860+00:00)

- **Summary**: Added rf_agent/dual_band_divider_synthesis.py implementing analytical Monzon (2003) two-section dual-band transformer synthesis, closed-form odd-mode two-resistor (R1, R2) isolation synthesis, and open-stub-loaded T-section synthesis with 0.1 mm grid snapping, exposed_frac resistor compensation, and clean preflight-ready planar layouts (no_out2_scaled, direct, scaled_junction). Wired synthesis dispatch into rf_design_assist(action='prescreen') inside general_rf_tools.py and documented it in capabilities.py (preserving tools.size=46 and action.enum) while enforcing <=3880-char compact output.
- **Verification**: pytest 14-suite run: 164 passed (10 subtests) in 11.68s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6/6 passed (tools.size=46); T5 R4 root-cause diagnosis archived in runs/rf_agent/p1_3_t5_solve/t5_r4_diagnosis.json; HFSS 2026.1 T5 closure PASSED 8/8 gates on 0.1 mm grid on first synthesized round t5_synth_r1 (aedt=runs/rf_agent/p1_3_t5_solve/t5_synth_r1/t5_synth_r1.aedt sha256=7983b753db662e95e0bf339bb0050f9e63b4312737f3fee90fb5d957e29aed64, s3p=runs/rf_agent/p1_3_t5_solve/t5_synth_r1/native.s3p sha256=f1a860af2da61d25176d1d59ebd54650c86fafc1eadbc664eefb30729309eb6e, worst_norm_margin=+0.0806, low RL=-22.42dB S32=-25.81dB ex=0.190dB ratio=[-2.918,-2.910]dB, high RL=-19.55dB S32=-26.63dB ex=0.422dB ratio=[-3.470,-3.374]dB, audit3d checks_passed=true grid=runs/rf_agent/p1_3_t5_solve/t5_synth_r1/audit3d/multiview_grid.png); ablation t5_synth_r2_sj (scaled_junction) also solved in HFSS 2026.1 (7/8 gates, worst_norm_margin=-0.3555, s3p sha256=6762e596fe9dce9a82d15c5922459750a8e0601e73969d97515f646f26ad2c5d, audit3d checks_passed=true).
- **Rollback**: `python scripts/agent_version.py rollback v0.9.5`
- **Files**:
  - `rf_agent/dual_band_divider_synthesis.py` (`sha256:a12b46b2e392`, 37969 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:0f47b41d5967`, 77186 bytes)
  - `rf_agent/capabilities.py` (`sha256:c4a88bed5f19`, 177064 bytes)
  - `tests/test_p1_3_dualband_synthesis.py` (`sha256:aebd10322dd3`, 7275 bytes)

## v0.9.4 - P1-2: 3D Multi-View Rendering and Multimodal Visual Self-Check (2026-12-16T14:08:27.495477+00:00)

- **Summary**: Added rf_agent/visual_self_check.py (evaluate_3d_solid_integrity, stitch_multiview_contact_sheet with border cropping, render_preflight_multiview, build_multimodal_inspection_payload, run_vision_self_check). Upgraded audit_3d_aedt_v4.py (audit_and_render_aedt_3d capturing iso/top/side/front views + multiview_grid.png + deterministic & optional VLM check) and generalized m4_audit_3d_device / rf_m4_submit_audit_3d / m1_validity_gate to support arbitrary archive_dir (.aedt) audits without requiring M4 device_id. Wired pre-submit render_3d=true in rf_design_assist(preflight), ImageContent attachment in rf_agent/mcp_server.py, and opt-in image rendering in dsh/rf-agent.mjs (preserving tools.size=46).
- **Verification**: pytest 11-suite run: 110 passed in 8.62s; node --test rf_agent/integrations/dsh/plugin.test.mjs: 6/6 passed (tools.size=46); live HFSS 2026.1 4-view (iso/top/side/front) + stitched multiview_grid.png verified via visual inspection on t5_r4_audit3d (aedt_sha256=e0a8e03e323241fa0d5a96bd0f8b26fa06af408a3597860050a4238706bec778, img_sha256=daaae501abe65fead9fed452eec25696913a653930a84f69ee4ca6491c113e81, checks_passed=true) and case_g_audit3d (aedt_sha256=bb1f579ac9c8dbf8eaab5463a99a0200c8ac9408b40f94ced663fa8f5ee6a306, img_sha256=2148911af5f221b398df78df6bf36aa6a2bc69126d2c4524f13a552328916567, checks_passed=true); preflight_fault visual check caught floating stub, XY island, and disconnected/elevated port.
- **Rollback**: `python scripts/agent_version.py rollback v0.9.4`
- **Files**:
  - `rf_agent/visual_self_check.py` (`sha256:222a8560757d`, 27161 bytes)
  - `rf_agent/devices_v4/audit_3d_aedt_v4.py` (`sha256:2d666d2092b0`, 20026 bytes)
  - `rf_agent/m1_m4_tools.py` (`sha256:03433571da46`, 183802 bytes)
  - `rf_agent/capabilities.py` (`sha256:e926c94ce9a1`, 176850 bytes)
  - `rf_agent/jobs.py` (`sha256:d258a252067e`, 46096 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:bcf3fd562882`, 76955 bytes)
  - `rf_agent/mcp_server.py` (`sha256:23a4b20cdfa9`, 3095 bytes)
  - `rf_agent/integrations/dsh/rf-agent.mjs` (`sha256:3e1e9cfbd28e`, 14206 bytes)
  - `tests/test_p1_2_visual_self_check.py` (`sha256:d8e79abd93d4`, 8619 bytes)

## v0.9.3 - P1-1: Tool 1-22 Symptom-to-Action Compression and Stagnation Field Auto-Linkage (2026-12-16T13:58:45.618555+00:00)

- **Summary**: Compressed Tools 1-22 (CMA/VF/CouplingMatrix/BodeFano/Rollett/TARC/KK/TDR/Impedance) into symptom_to_action + compressed_summary (include_raw_tools=False default on rf_m1_physics_reduce, saving 37.4-40.7% on blind cases). Added archive_dir mode, GetBodyNamesByPosition inward copper probe placement, and export_paired_archive_fields to field_job.py; added current_path_diagnosis summary to field_diagnostics.py; wired AGENTS.md Sec 6 two-round stagnation auto-trigger to rf_field_export/rf_field_compare in m3_coopt_and_routing.py and general_rf_tools.py.
- **Verification**: pytest 99+4=103 passed; DSH plugin.test.mjs 6/6 passed (tools.size=46); blind compression case_g 6571->3900B (40.65%), case_a 5969->3735B (37.43%), case_e 7525->4547B (39.57%); 2 real zero-solve HFSS 2026.1 Jsurf exports (P1:1 @ 3.8GHz, 25/25 finite non-zero) on t5_r3_jsurf (t5_opus_d092_r3.aedt, native.s3p, sha 7a7b1b24b4416d0fa4ae5758b754c972bee3d73cc2e71056fd00ab9ee25ab428) vs t5_r4_jsurf (t5_opus_d092_r4.aedt, native.s3p, sha d6fc05ed4c270dcee4c2a9420506b30628a19ad203a77ddf16c4679ac590b541), peak 121.70->142.04 A/m, max_delta 22.97 A/m at [17.95, 31.95, 0.0] mm.
- **Rollback**: `python scripts/agent_version.py rollback v0.9.3`
- **Files**:
  - `rf_agent/physics_reduction.py` (`sha256:64de2f8f5c98`, 100382 bytes)
  - `rf_agent/m1_m4_tools.py` (`sha256:75631417b652`, 190807 bytes)
  - `rf_agent/m1_m4_closed_loop.py` (`sha256:bd91e226f817`, 36883 bytes)
  - `rf_agent/m3_coopt_and_routing.py` (`sha256:a61181c3e5b9`, 87631 bytes)
  - `rf_agent/field_job.py` (`sha256:42c305376c09`, 33890 bytes)
  - `rf_agent/field_diagnostics.py` (`sha256:626cd3585efe`, 9393 bytes)
  - `rf_agent/jobs.py` (`sha256:7c8929f74395`, 46092 bytes)
  - `rf_agent/capabilities.py` (`sha256:c88001b22c10`, 176321 bytes)
  - `rf_agent/general_rf_tools.py` (`sha256:952f17bc2d99`, 75081 bytes)
  - `tests/test_p1_compression_and_stagnation.py` (`sha256:fa6ba58ac5e3`, 11243 bytes)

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
