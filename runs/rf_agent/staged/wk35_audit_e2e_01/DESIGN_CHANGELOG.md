# 设计版本与结构更改记录：3.5 GHz Wilkinson on RO4350B 0.762 mm, staged (`wk35_audit_e2e_01`)

- **创建时间**：`2026-12-11T10:08:21.598750+00:00`
- **求解预算**：`6` 次

| 版本 | 阶段 (`kind`) | 变更类型 | 结构修改说明 | 修改依据 / 原因 | 参数差异 | 状态与 HFSS 证据 |
|---|---|---|---|---|---|---|
| v1 | `line50` (`line`) | `baseline_unit` | Baseline 50 ohm straight microstrip feed line (w=1.7 mm, L=30.0 mm) on RO4350B h=0.762 mm | Verify 50 ohm characteristic impedance Z0 and effective permittivity eps_eff via HFSS before arm and divider stages | `—` | PASS (j_654ee14f6ada4a9a83_line50.aedt, native.s2p) |
| v2 | `line_arm` (`line`) | `baseline_unit` | Narrowed microstrip trace width from 1.7 mm to 0.9 mm (L=30.0 mm) for 70.7 ohm Wilkinson quarter-wave branch arm | Measure HFSS Z0 (~70.7 ohm) and eps_eff of quarter-wave arm trace after line50 handoff | `—` | PASS (j_9b3f1ca7d9374077ba_line_arm.aedt, native.s2p) |
| v3 | `unit` (`unit`) | `structural_revision` | Assembled 3-port Wilkinson divider combining verified 50 ohm feed (1.7 mm) and symmetric 70.7 ohm quarter-wave arms (0.9 mm); Added 100 ohm lumped isolation resistor across P2/P3 output ports | Assemble and gate complete 3.5 GHz Wilkinson divider unit after line50 and line_arm passed HFSS gates | `—` | PASS (divider.aedt, divider.s3p) |
