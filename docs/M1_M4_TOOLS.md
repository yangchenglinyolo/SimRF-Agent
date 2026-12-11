# M1–M4 工具详细说明

`rf_agent` 把射频设计闭环里的门禁检查、物理降维、因果诊断、候选审计和 HFSS 建模队列拆成 M1 到 M4 四组工具。所有只读工具都不消耗 HFSS 求解次数；提交求解或 3D 审计的写操作默认关闭，需要显式设置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET`，并且每次提交都要带唯一幂等键 `request_id`。

## 模块分工

- **M1（门禁与零成本物理降维）**：核查已有 HFSS 归档的模型有效性、物理一致性与指标达标情况，并用一阶物理/数学工具提取失配或寄生原因。
- **M2（因果诊断与预算规划）**：在动求解器之前强制先提出可证伪假设并登记预期变化符号，再用已求解试算做对照核验、规划下一步动作。
- **M3（声明审计与协同建议）**：核对因果结论是否有 `.aedt` / `.sNp` 证据支撑；提供电路级/代理模型候选建议，以及求解前的可实现性预检。
- **M4（建模、HFSS 队列与 3D 审计）**：管理器件目录、几何校验、分阶段交接，以及提交参数化 HFSS 求解、单次改参试算和独立 3D 模型审计。

---

## M1：门禁与零成本物理降维

### 1. `rf_m1_validity_gate`

把「模型本身有没有算对」、「结果符不符合基本物理定律」和「电性能指标过没过」拆成三层独立结论，每条结论都带编号锚点 `fact_id`；外部传入的知识笔记只放在解释字段里，不能篡改物理判据。

`v0.5.0` 起不再强制要求 `device_id`：未登记的新拓扑或自底向上分阶段归档（如 `runs/archives/staged/...`）可直接传 `archive_dir` + `custom_spec` 做通用三层门禁；如果未传 `device_id` 与 `custom_spec` 且目录无 `metrics.json`，第三层严格保持 `UNKNOWN`（不会误判通过）。

- 可选入参：`device_id`、`archive_dir`、`custom_spec`、`max_delta_s`、`knowledge_notes`
- 主要返回：`gate_verdict`、`ready_for_acceptance`、`model_validity`、`physical_consistency`、`spec_compliance`、`evidence_facts`

```powershell
'{"device_id":"mmw_28g_siw_bpf_v4","archive_dir":"<归档目录路径>"}' | .\RF-Agent.cmd tools call rf_m1_validity_gate
```

### 2. `rf_trial_digest`（v0.5.0 新增）

一次调用聚合 `rf_job_status` 与 `rf_m1_validity_gate`：等待或读取作业结果并立刻完成三层门禁核查，返回 `< 3 KB` 紧凑摘要、`tightest_metric`、SHA-256 证据路径、绑定 `agent_version` 与 `next_action`。

- 必填入参：`job_id`
- 可选入参：`wait_seconds`、`device_id`、`custom_spec`、`max_delta_s`
- 主要返回：`job_state`、`gate_verdict`、`tightest_metric`、`evidence_paths`、`next_action`

### 2. `rf_m1_physics_reduce`（M1 物理降维）

对 Touchstone 数据和几何参数做零成本第一性原理降维分析，涵盖耗散矩阵 D-matrix SVD、C4/U2 特征模、群时延色散、Bode-Fano 匹配界限、阻抗象限与陷波斜率、TDR IFFT、特征模（CMA）、Vector Fitting、耦合矩阵提取、有源 TARC、Kramers-Kronig 以及 Rollett K 稳定性因子。

- 可选入参：`device_id`、`archive_dir`、`array_archive_dir`、`eps_eff`、`s11_limit_db`
- 主要返回：`first_principle_symptoms`、`dissipation_svd`、`bode_fano`、`impedance_and_notch`、`group_delay_dispersion`、`cma`、`vector_fitting`、`coupling_matrix`、`active_tarc`、`kramers_kronig`、`rollett_stability`

```powershell
'{"device_id":"mmw_28g_siw_bpf_v4","archive_dir":"<归档目录路径>"}' | .\RF-Agent.cmd tools call rf_m1_physics_reduce
```

### 3. 配套零成本分析工具

- **`rf_tier1_card`**：每次 HFSS 求解后的默认体检卡（需 `archive_dir`、`band_ghz`、`center_ghz`）。计算无源性/互易性、连续匹配带宽、最差端口归一化阻抗 `z = r + jx`，并给出是否应该继续调用 TDR / Jacobian SVD / Bode-Fano 等二级工具。
- **`rf_radiation_brief`**：从导出的 HFSS 单频远场 CSV（`far_field_csv`）计算 -3 dB / -10 dB 波束宽度、波束峰值与中心偏斜、E/H 面对称性、30° 后瓣锥前后比、辐射效率以及可选反射面照射/溢出效率。
- **`rf_frequency_scaling`**：受约束的麦克斯韦频率缩放（需 `archive_dir`、`target_center_ghz`、`parameters`、`locked`）。按观测频偏比例缩放未锁定尺寸（避开 `locked` 里的板厚、50 Ω 线宽、接头或螺钉位置等），返回仅作候选的缩放几何。

---

## M2：因果诊断与预算规划

### 1. `rf_m2_diagnose`

执行四步 Predict-Then-Test 诊断循环：**提出假设 → 登记预期符号 → 确定性核验 → 在剩余预算内筛选最具区分度的试验**。传入 `trial_archive_dirs` 时，会自动读取对应归档并与基线 `archive_dir` 比对参数改动和 S 参数实际变化；若预算耗尽仍存在未解决假设，会显式列在 `unresolved_hypotheses` 中。

- 必填入参：`device_id`
- 可选入参：`archive_dir`、`solve_budget`、`solves_used`、`controlled_comparisons`、`trial_archive_dirs`、`causal_chains`、`expected_signs`、`zero_cost_actions`
- 主要返回：`m1_gate_verdict`、`hypotheses`、`registered_predictions`、`deterministic_verification`、`surviving_hypotheses`、`unresolved_hypotheses`、`uniqueness_proven`、`discriminating_test_selection`、`budget`、`archive_comparisons`、`m4_routing`

### 2. `rf_task_decompose_plan_loop`

把 M1 门禁和物理降维发现的问题拆解成按优先级排序的子任务（先修有效性问题，再处理正交/耦合调参），输出带预算的阶段计划、PVS 轨迹以及连续迭代停滞检测结果。

- 必填入参：`device_id`
- 可选入参：`archive_dir`、`trial_archive_dirs`、`solve_budget`、`solves_used`、`objective`
- 主要返回：`m1_gate_verdict`、`physics_status`、`hfss_evidence_grounded`、`advisory_only`、`decomposition`、`plan`、`loop`

---

## M3：声明审计、协同优化建议与求解前预检

### 1. `rf_m3_eval_audit`

审查模型提出的原子因果声明（`claims`），将其与 M1 的 `fact_id` 事实、可选的 `trial_archive_dirs` 对照记录以及 `.aedt` / `.sNp` 文件溯源逐条核对，判定每条声明为 `Supported`、`Contradicted` 或 `Not Addressed`，同时检查是否超出了求解预算。

- 必填入参：`device_id`、`claims`
- 可选入参：`archive_dir`、`solve_budget`、`solves_used`、`require_provenance`、`trial_archive_dirs`
- 主要返回：`bounded_revision_check`、`total_claims`、`label_counts`、`claims`、`archive_comparisons`

### 2. `rf_m3_coopt_propose`

基于电路或代理模型给出快速改参建议，所有输出统一带 `circuit_level_prediction_unverified_by_hfss` 标记。按 `method` 区分必需前置参数：

| `method` | 必需入参 | 用途 |
| --- | --- | --- |
| `port_extension` / `srft` | `archive_dir` | 端口参考面延伸或实频技术匹配估算 |
| `jacobian_svd` | `device_id`、`archive_dir`、`trial_archive_dirs` | 基于已求解试验集计算局部灵敏度 Jacobian SVD |
| `space_mapping` | `space_mapping_args`（含粗/细模型历史与粗模型最优解） | 空间映射参数步进建议 |
| `internal_port` | `archive_dir`、`internal_port_args` | 内端口端接扫描建议 |
| `co_kriging` | `gp_args`（含高精样本与候选点） | 多保真度高斯过程代理模型筛选候选 |

### 3. `rf_m4_realizability_gate`

提交新 HFSS 求解前的 L4 可实现性预检门禁：检查最小线宽/线距 DFM 约束、有限 Q 估算插损、蒙特卡洛容差良率、Bode-Fano 理论界限、Shapely 几何约束图不变量，以及预检 EM 公式（Hammerstad-Jensen 线宽、端口截止频率、四分之一波长空气盒、过孔间距等）。该工具仅作提交前参考，不会否决已经求解收敛的 HFSS 归档。

- 可选入参：`device_id`、`archive_dir`、`params`、`lumped_elements`、`presolve_checks`、`constraint_graph`、`min_trace_mm`、`min_gap_mm`、`q_eff`、`tol_pct`
- 主要返回：`allow_hfss_outer_loop`、`l4_realizability`

---

## M4：建模、HFSS 异步队列与独立 3D 审计

### 1. 只读与分阶段查询工具

- **`rf_m4_list_devices`** / **`rf_list_devices`**：分别列出参数化复杂/毫米波/论文器件模板目录与基础原生微带器件族（端口定义、支持操作与频带）。
- **`rf_size_device`** / **`rf_validate_geometry`**：计算候选几何尺寸（支持传入自然语言 `task` 或显式频率/介电常数/板厚参数），并在提交前静态校验 Geometry IR。
- **`rf_stage_status`** / **`rf_stage_handoff`** / **`rf_stage_gate_template`** / **`rf_stage_workflow_audit`**：查看自底向上分阶段设计进度与阻塞条件；从已通过阶段提取向下游交接的实测提取量（`Z0`、`εeff`、`λg` 等）；获取 `line` / `through` / `divider` / `antenna_unit` / `antenna_array` 标准门禁模板（阵列模板包含 `mutual_coupling_db` 与 `active_reflection_db`）；审计完整分阶段与 `derived_from` 溯源台账。
- **`rf_job_status`** / **`rf_get_run`**：无副作用查询异步队列作业状态（可传 `wait_seconds` 最多阻塞等待 45 秒，返回附带 `agent_version`），作业完成后用 `rf_get_run` 读取 `.aedt`、`.sNp` 和全频带指标判定。

### 2. 写权限提交工具（需开启 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET`）

- **`rf_m4_submit_reproduce`**：对 `rf_m4_list_devices` 中的参数化器件发起原生 HFSS 2026.1 复现求解并生成 M1 证据归档（必传 `device_id`、`request_id`）。
- **`rf_m4_submit_trial`**：从已有基线归档出发，按 `parameter_overrides` 覆写参数、做 Shapely 几何预检并排队提交 1 次真实 HFSS 求解（必传 `device_id`、`trial_name`、`parameter_overrides`；可选传 `structural_change` 与 `change_rationale` 记录进 `design_changelog.jsonl` / `DESIGN_CHANGELOG.md`）。
- **`rf_m4_submit_audit_3d`**：在不消耗新求解的前提下，拉起独立 HFSS 实例打开已归档工程检查 3D 几何、铜体 `solve_inside=False`、材料、变量绑定与网格重叠，并导出三视图截图。
- **分阶段流程控制**：`rf_stage_plan_create`（创建分阶段计划）、`rf_stage_submit`（提交阶段试算，支持 `derived_from` 上游交接溯源校验）、`rf_stage_settle`（结算门禁结果）、`rf_stage_register_external`（登记外部仿真结果并核验 `derived_from`）。
- **基础原生器件提交**：`rf_submit_design`（综合或按指定 `geometry` 闭环建模与修正）、`rf_submit_build`（单次建模板求解）、`rf_submit_repair`（从已验证归档定向修正）、`rf_submit_model_audit`（原生几何独立审计）、`rf_submit_a_short_match`（短桩匹配单次求解）。

---

## 一次完整排障与改参的串联顺序

以某个已经跑过一次 HFSS、但指标没过的器件归档为例，典型调用流程如下：

1. **先体检**：调 `rf_m1_validity_gate` 和 `rf_m1_physics_reduce`，确认工程本身没有端口/收敛/无源性错误，同时读取中心频偏或端口失配症状。
2. **做任务规划**：调 `rf_task_decompose_plan_loop`，明确当前先改哪个正交/耦合参数，确认剩余预算。
3. **登记假设**：调 `rf_m2_diagnose`，写入物理假设与预期符号（例如调大某耦合长度会让谐振中心下移）。
4. **提交前预检**：把准备尝试的新参数喂给 `rf_m4_realizability_gate`，确认没有线距/碰撞等 DFM 问题。
5. **提交试算并等结果**：调 `rf_m4_submit_trial` 拿到 `job_id`，再用 `rf_job_status`（设 `wait_seconds=30`）等到求解完成。
6. **回验与审计**：把新试算目录传入 `rf_m2_diagnose`（`trial_archive_dirs`）验证预期符号是否成立，必要时调 `rf_m3_eval_audit` 核对证据链并用 `rf_m4_submit_audit_3d` 做 3D 模型审计。
