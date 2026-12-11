# 分阶段构建：每一步先验证，再进入下一步

一个射频器件不是一次建成的。先验证 50 Ω 线，再验证单元，再验证整件；带连接器时先单独验证 SMA 接口；多层结构先单独验证层间过渡，再把上下两层接上。`rf_agent/staged_build.py` 把这个顺序固化成一张计划：**前一级的 HFSS 结果过了验证门，后一级才打开。**

## 阶段类型和顺序

| 阶段 `kind` | 含义 | 必须排在它前面的阶段 |
|---|---|---|
| `line` | 直通微带线（50 Ω 馈线、支路线等） | 无 |
| `unit` | 单元器件（如功分器核心） | `line` |
| `sma_launch` | SMA 接口单独验证（接口 + 一段线） | `line` |
| `transition` | 层间过渡单独验证 | `line` |
| `device` | 完整器件 | `unit` |
| `device_with_sma` | 带连接器的整件 | `device` 和 `sma_launch` |
| `stacked_device` | 接上两层后的叠层器件 | `unit` 和 `transition` |
| `antenna_unit` | 天线辐射单元（从头验证单体） | 无 |
| `antenna_unit_mod` | 单元结构修改迭代（切角/开槽/寄生贴片等） | `antenna_unit` |
| `antenna_array` | 天线阵列（基于已验证单元扩阵） | `antenna_unit` |

> 天线默认门辅助函数：`staged_build.antenna_unit_gate(band_ghz, return_loss_db=10.0)`；功分器/耦合器从 `line -> unit -> device`，天线从 `antenna_unit -> antenna_unit_mod -> antenna_array`，计划创建阶段即校验祖先依赖图。

计划创建时就检查这张表：缺少前置阶段的计划会被拒绝，并提示要补哪一级。

## 验证门

每个阶段有一个门：一个频带加若干检查项。检查只取导出的采样点，频带两端必须是导出点，不插值，也不在窗口里挑最好的频点。

| 检查项 | 含义 |
|---|---|
| `reflection_db` | 指定端口反射的最差值（`max`） |
| `transmission_db` | 指定通路传输的最差值（`min`） |
| `isolation_db` | 一对端口间隔离的最差值（`max`） |
| `imbalance_db` | 两个输出的幅度差（`max`） |
| `phase_difference_deg` | 两个输出相位差相对 `target` 的偏差（`max`） |
| `excess_loss_db` | −10·log10(Σ\|S\|²) 的最差值（`max`） |
| `line_z0_ohm` | 由 S 参数提取的线特性阻抗相对目标的偏差（`max_deviation_pct`） |
| `line_eps_eff` | 提取的等效介电常数 |

| `multiline_eps_eff` | 两条只差长度的线，用较短线作参考求等效介电常数，端口寄生抵消（`reference_stage`、`delta_length_mm`） |

`staged_build.line_gate`、`through_gate`、`divider_gate` 给出常用默认门。

线的提取用 ABCD 矩阵：Zc = √(B/C)，cosh(γl) = (A+D)/2。βl 接近 π 的整数倍时 Zc 病态，这些采样点不进门。参考面在端口，端口寄生包含在结果里。

单条线的 εeff 会被端口寄生拉偏。例子：两端各 0.08 pF 的接口电容就能让 30 mm 线读出 44.6 Ω、εeff≈3.0。需要准确的导波波长时，再做一条只长出 ΔL 的同宽线，用 `multiline_eps_eff`：两条线级联矩阵 T_long·T_short⁻¹ 的特征值是 exp(±γΔL)，接口项相消。`handoff` 会在 `guided_wavelength_basis` 标明波长来自两长度法还是单线。

### 实测例子（RO4350B 0.762 mm，3.4–3.6 GHz）

| 阶段 | 结果 | 工程与数据 |
|---|---|---|
| 1.7 mm 线，30 mm | S11 ≤ −30.7 dB；单线提取 Z0 48.1 Ω、εeff 3.011 | `runs/rf_agent/planar_candidates/j_15b225e645fb4f09be_line50/` |
| 1.7 mm 线，50 mm | S11 ≤ −31.4 dB；两长度法 εeff 2.909，λg(3.5 GHz) = 50.2 mm | `runs/rf_agent/planar_candidates/j_23712200228b456382_line50_long/` |
| 0.9 mm 线，30 mm | 单线提取 Z0 69.6 Ω（目标 70.7 Ω）、εeff 2.865 | `runs/rf_agent/planar_candidates/j_3b9893abe59645ff91_line_arm/` |

单线与两长度法的 εeff 差 0.10，对应 3.5 GHz 四分之一波长约 0.2 mm，已超过 0.1 mm 栅格。

## 求解从哪里来

- **走队列**：`submit_stage` 提交一次 HFSS 求解，支持模型给出的平面走线候选（`planar_candidate`，提交前先过几何预检）和原生器件（`wilkinson`、`rat_race`、`wilkinson_1to4`、`quarter_wave_transformer`）。作业完成后用 `settle_stage` 结算。
- **外部工程**：SMA 接口和层间过渡目前没有内置建模器。用自己的脚本求解后，用 `register_external` 登记 `.aedt`、`.sNp` 和 HFSS 收敛导出，三个文件会被哈希并过同一道门。

两种来源都要通过：工程与 S 参数哈希一致、HFSS 收敛记录达标、S 参数无源且互易，然后才评门。证据不可用记为该阶段失败，不会算通过，也不会被丢弃。

## 重做上游会让下游失效

某一级重新提交后，所有依赖它的、已经做过的阶段变成 `stale`，必须重新验证才能继续往下走。

## 把结果交给下一级

通过的线阶段可以用 `handoff` 取出实测的 Z0、等效介电常数和导波波长，以及它们来自哪个工程和哪份 S 参数。下一级的尺寸用这些量，而不是闭式公式的估计。

## 工具入口

通过 `RF-Agent.cmd tools call` 或 MCP：

| 工具 | 作用 |
|---|---|
| `rf_stage_plan_create` | 冻结一张分阶段计划 |
| `rf_stage_status` | 各阶段状态、被谁挡住、已用求解次数、下一步动作 |
| `rf_stage_submit` | 为已打开的阶段提交一次求解；前置未通过时返回 `STAGE_LOCKED` |
| `rf_stage_settle` | 作业完成后核对证据并评门 |
| `rf_stage_register_external` | 登记外部求解的工程并评门 |
| `rf_stage_handoff` | 读取已通过阶段交给下游的量 |
| `rf_stage_workflow_audit` | 审计从头构建顺序、每轮版本与结构更改记录、以及 HFSS 证据完整性 |

## 设计版本、结构修改记录与工作流审计

每次调用 `rf_stage_submit` 或 `rf_stage_register_external` 提交试算时，系统会同步写入 `runs/rf_agent/staged/<plan_id>/design_changelog.jsonl` 与可读 Markdown 表 `DESIGN_CHANGELOG.md`（也可手动调用 `staged_build.record_design_change`）。建议在每次结构迭代中显式传入 `structural_change`（例如 `["加入上下贴片对角切角", "介质总高从 13.5 增至 14.5 mm"]`）与 `change_rationale`：

- `rf_stage_workflow_audit(plan_id)` 会逐项检查：
  1. 是否严格满足自底向上先修图（如 `line -> unit`、`antenna_unit -> antenna_unit_mod -> antenna_array`）；
  2. 回放 `journal.jsonl`，确认没有任何下游阶段在前置未 `passed` 时提前提交；
  3. 每个阶段每次试算是否均已记录设计版本号；
  4. 所有增量/复合阶段（`unit`、`antenna_unit_mod`、`antenna_array`、`device` 等）是否均写明了结构修改与修改原因；
  5. 每个 `passed` 阶段是否均绑定通过校验的 `.aedt`、`.sNp` 哈希与门结果。

只读工具（`rf_stage_status`、`rf_stage_handoff`）始终可用；其余需要宿主设置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET`。

## 例子

`scripts/staged_wilkinson_ladder.py` 是一条 3.5 GHz Wilkinson 的链路：1.7 mm 的 50 Ω 线 → 0.9 mm 的支路线 → 功分器单元。

```powershell
python -B scripts/staged_wilkinson_ladder.py create
python -B scripts/staged_wilkinson_ladder.py submit line50
python -B scripts/staged_wilkinson_ladder.py settle line50
python -B scripts/staged_wilkinson_ladder.py status
```

计划和流水保存在 `runs/rf_agent/staged/<plan_id>/plan.json` 与 `journal.jsonl`。
