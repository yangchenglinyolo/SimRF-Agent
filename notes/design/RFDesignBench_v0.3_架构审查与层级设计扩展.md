# RFDesignBench v0.3：架构审查、层级系统设计与 PVDA 研究扩展

版本：建议稿（2026-10-29）  
依据：用户提供的《RFDesignBench 整体架构方案》v0.2，以及文末核查的公开论文、项目和官方文档。  
状态说明：**本文件仅为审查和拟议设计；未修改项目代码，未运行 ADS/HFSS，未复核历史报告。** 文中新增字段、判据、公式、实验数量均未视为项目现行冻结协议。原有 `pvda_v0_1.json` 与 A–E 基线的 hard/soft 定义不得自动更改。

## 0. 执行摘要

**最重要的架构缺口**：v0.2 可以描述“单个器件的设计—仿真—诊断—修复”，却尚不能闭环实现“整机需求→递归分解→指标预算→子模块设计→接口过渡设计→电路/全波融合→分级集成→跨层故障归因→定向修复→整机独立验收”。相控阵不是一个放大的 Wilkinson 任务；其设计关系既包含树形装配，也包含带循环的物理依赖和空间耦合。

决定：保留 v0.2 的确定性求解器、身份哈希、原始证据追加、状态机、独立验收、硬约束和预算设计；增量加入 `SystemSpec`、`ModuleSpec`、`ConnectionSpec`、`InterfaceDesignSpec`、`AssemblySpec`、`RequirementBudget`、`CouplingRegion`、`IntegrationManifest` 和版本传播引擎。不要另起一套 RFStudio 或 PVDA 运行时。

研究定位：不要把多 Agent、RAG、数值检查、物理反馈循环或 Physics Validity Score 本身宣称为全新。更具辨识度的科学问题是 **“层级物理契约与可证伪的接口级干预，能否在相同工具预算下提高复杂 RF 设计的有效修复率、故障定位率和整机独立验收成功率？”** 这一贡献仍须通过对照实验证明，而不是由架构描述保证。

## 1. 对 v0.2 的技术审查

| 审查项 | 现有优点 | 缺陷及风险 | 建议动作 |
|---|---|---|---|
| 设计身份 | 区分语义设计、后端映射、配置和文件哈希 | 父级装配更换子组件时旧 S 参数可能被复用 | 增加接口、父级拓扑、邻域和依赖锁定哈希 |
| 执行与求解 | 工作流服务、预算、worker、broker 设想明确 | 多级并发、子任务重试与整机暂停可能造成资源死锁、免费重复求解 | DAG 就绪队列、阶段预算、幂等提交、租约对账 |
| 数据与有效性 | PASS/FAIL/UNKNOWN/NA、独立验收均合理 | 部分参数合法无法证明多端口连接合法；局部 PASS 容易被误用作整机 PASS | 引入接口契约验证及分级证据强度 |
| 物理检查 | 无源性/互易性前提已强调 | 电路模型、全波模型和端口定义可能不能直接级联；缺少阵列 AEP、主动反射检查 | 引入跨后端端口/参考面规范及集成模型有效域 |
| PVDA | 症状、竞争假设、干预、修复是合理思路 | 根因多解、测试干预不可区分时可能产生伪归因 | 预注册预测、差异化干预、`INCONCLUSIVE`、成本统计 |
| Benchmark | 三轨道、等预算、公私标签隔离已设计 | 第三轨系统设计仍是抽象任务，没有拆解正确性和接口级失败指标 | 增加层级与跨模块测试集及缺陷注入 |
| Studio | 共享证据与设计版本 | 层级系统的可视化、局部冻结及回溯影响分析缺失 | 层级树+连接图+状态热图+版本差分 |
| 可发表性 | 可信验证与诊断比普通助手更可检验 | 同领域已有质量门禁与多求解器平台，单靠平台新颖性不足 | 以可证伪任务分解与定向诊断为方法核心 |

**不可过度声称**：v0.2 中 Wilkinson v3 历史 `VALID_PASS` 仅证明特定单设计在报告条件下获得对应证据，不是本轮复跑、不是完整 PVDA 验收，也不是跨器件系统级可用性。

### 1.1 失败模式优先级

P0（阻断系统级实施）：端口语义不匹配；参考面误用；接口未建模却级联；子组件更新后的装配缓存不失效；隐含的互耦跨越网络切面；整机成功与局部成功混淆；验收数据被用于策略搜索。  
P1（高风险）：局部求解器模型精度不一致；跨服务许可证竞争；相同物理区域被两个组件重复建模；数组端口顺序错配；含未知结论被 PVS 高分掩盖；多代理失控增加费用。  
P2（质量与扩展）：知识库适用域不足；元器件族模板版本漂移；多个设计器之间的参数命名和单位不一致；可视化声称已经验证。

## 2. 相控阵设计实例：递归分解和横向耦合

示例系统：一套具备可控波束的 PCB 相控阵；具体频段、阵元数、功率与制造技术由系统任务冻结。示例结构**不是强制 BOM**，有源 T/R 架构、无源馈电、芯片集成等可以形成不同候选拓扑。

```mermaid
flowchart TD
  S[System: Phased Array] --> BF[Beamforming / Phase Control]
  S --> FD[Feed Network]
  S --> AR[Array / Radiator]
  S --> IN[Stackup and Interconnect]
  S --> CTRL[Bias, Thermal, Control, Calibration]
  BF --> PS[Per-channel Phase Shifters]
  FD --> P14[1-to-4 Feed]
  P14 --> P12a[1-to-2 Divider A]
  P14 --> P12b[1-to-2 Divider B]
  P14 --> P12c[1-to-2 Divider C]
  AR --> CELL[Single Radiator]
  AR --> TILE[2x2 Tile]
  IN --> VIA[Vertical Via Transition]
  IN --> AP[Layer-to-layer Coupled Transition]
  IN --> CONN[SMA / Board Connector]
  FD -.port mismatch.-> BF
  BF -.load effect.-> AR
  AR -.mutual coupling.-> AR
  IN -.phase/loss.-> FD
```

采用三种互补图：

- `HierarchyGraph`：树或有向无环装配图，表示 `part-of`，支持复用模块模板与实例。
- `ConnectivityGraph`：端口连接、馈电、控制、偏置、接地和几何连接；边带物理契约，接口过渡可被升级为单独节点。
- `DependencyCouplingGraph`：端口互载、近场互耦、热变形、共享地、电源耦合等关系，可含循环；用于依赖失效与联仿分区。

必须区分“同一器件模板”与“不同安装实例”：同样的 1-to-2 功分器在支路 A/B 上可能有不同布局、邻域与参考面，故其实例级有效性不能共享到所有情形。

### 2.1 Interface 是一等对象

`ConnectionSpec` 验证拓扑上的端口相接是否允许；`InterfaceDesignSpec` 是可构建/可求解的实体，例如微带-带状线过渡、层间过孔、耦合孔径、SMA 接头、接地回流结构、弯折或桥接。

一个接口契约至少包含：`from_port/to_port`、port mode、正负端与极性、reference impedance及波定义、reference plane、频率与工况域、方向/安装位置、堆叠层、几何边界/区域所有权、允许工艺与容差、最大损耗、反射、相位偏差、隔离、额外耦合邻居、测量与仿真证据。频率依赖的模式与阻抗必须被正确处理。

严禁两个子模块都把同一个过孔、焊盘或回流路径纳入自己的 EM S 参数，然后在集成时再次串联过孔。给每个物理区域一个唯一的 `geometry_owner`，其余模块通过合同引用；共享边界有单独模型所有者。

### 2.2 接口模型的三类求解策略

1. **弱耦合/可分离网络**：端口模态、参考面、阻抗一致时，子模块多端口 S 数据通过网络方程组合；快速集成和优化。
2. **局部强耦合**：跨切面存在近场耦合、共享回流或非 TEM 模式时，把连接双方与过渡打包为 `CouplingRegion`，局部 HFSS 联合求解并抽取等效端口。
3. **整机电磁效应**：阵列互耦、辐射、扫描匹配或大结构电流路径影响全局目标时，必须进行阵列/整机高保真验收。不能因为每个 isolated element 和独立过孔都 PASS 就宣称阵列 PASS。

为避免错误组合，接口保存 `model_scope={isolated,neighbor_aware,subarray,full_assembly}` 与 `validity_domain`，每个装配阶段明确需升级到哪个级别。

## 3. 递归任务规划与约束分解

### 3.1 分解不是按名字罗列器件

输入 `SystemSpec`: 工作频带、频率网格、波束扫描范围、功率、增益/EIRP、SLL、极化与轴比、带宽、效率、层数、热/电流限制、面积、制造规则、可用求解器与总预算。输出必须是**可检验的分解计划**：

1. 候选系统拓扑（可不止一种），明确核心选择依据和不可行条件。
2. 子模块与接口实例及其依赖关系。
3. 全局性能约束到子模块的预算分配及冗余裕量。
4. 每个节点的可观察输出、验证级别、仿真工具和门禁。
5. 不确定及高耦合关系，列入优先联合仿真队列。
6. 停止/回滚/重新分解条件。

只有验证器确认 `coverage_of_requirements`, `no_dangling_ports`, `unit_correctness`, `dependency_consistency`, `interface_ownership`, `feasibility_screen` 后才放行任务。

### 3.2 约束传播与预算分配

设模块参数为 \(x=(x_1,\ldots,x_n,x_I)\)，其中 \(x_I\) 为接口参数。整机问题为

\[
\min_x\; F_{\rm sys}(x;f,\theta,\mathbf{c})+\lambda C_{\rm solve}(x)
\]

\[
\text{s.t.}\quad g_{\rm sys,j}(x)\le 0,\;g_{\rm module,i}(x)\le 0,\;g_{\rm int,k}(x)\le0,\quad x\in\mathcal D_{\rm DFM}.
\]

参数 \(\mathbf c\) 是温度、扫描角、装配/工艺等条件。中间模型不一定可微；`allocate` 可使用解析约束、区间界、灵敏度估计与预算搜索，并用实际联仿检查修正。单模块的局部损耗预算可以作为初始松弛约束，但不能假定匹配不佳的级联插损可直接用 dB 相加。

按全局目标的灵敏度与不确定度分配求解预算：\(B_i\propto (\hat s_i\hat u_i)/c_i\) 仅作为启发式；其中 \(\hat s_i\) 是预先规定的归一灵敏度估计、\(\hat u_i\) 是不确定度、\(c_i\) 是单次成本。最后必须留出整机联合仿真和独立验收预算。

### 3.3 多端口网络集成

对端口分成外部 \(e\) 与内部 \(i\)，令

\[
\begin{bmatrix}b_e\\b_i\end{bmatrix}=\begin{bmatrix}S_{ee}&S_{ei}\\S_{ie}&S_{ii}\end{bmatrix}\begin{bmatrix}a_e\\a_i\end{bmatrix},\qquad a_i=C b_i,
\]

在 \(I-S_{ii}C\) 可逆且端口/波定义一致时，

\[
S_{\rm eff}=S_{ee}+S_{ei}C(I-S_{ii}C)^{-1}S_{ie}.
\]

这属于多端口网络连接消元，和 Redheffer star product 相关；不是自动保证强耦合结构的准确性。实现时应检测条件数、频带插值、参考阻抗与端口顺序；如果边界处模态不匹配或近场耦合跨越切面，则切换局部/全波仿真。

阵列不能只用 isolated-element pattern × array factor 代替所有仿真，需考虑耦合环境下的 embedded element patterns。对匹配的归一端口激励可用

\[\Gamma_m^{\rm active}(f)=\frac{\sum_n S_{mn}(f)a_n(f)}{a_m(f)}\qquad(a_m\ne 0)\]

评价指定扫描状态的有源反射。\(E(\Omega)\) 应从一致激励/终端定义下的 embedded-element fields 合成，并在需要时验证交叉极化、扫描增益和轴比。正确的物理归一化不得遗漏。

## 4. v0.3 契约与数据结构

以下为建议性示意 JSON，不是当前运行时协议，不得用缺失字段的默认值默默通过检查。

```json
{
  "schema": "rfdesignbench.system.v0.3.proposal",
  "system_id": "phased_array_demo",
  "task_hash": "<freeze-at-publication>",
  "requirements": {
    "frequency_hz": {"min": 5500000000, "max": 6100000000},
    "array_geometry": {"rows": 2, "cols": 2},
    "scan_conditions": [{"az_deg": 0, "el_deg": 0}],
    "metric_policy_ref": "<independent-frozen-policy>"
  },
  "architecture_variants": ["four_channel_phase_control"],
  "modules": [
    {"id": "feed_1to4", "type": "feed_network", "parent": "system"},
    {"id": "ps_0", "type": "phase_shifter", "parent": "system"},
    {"id": "antenna_tile", "type": "array_tile", "parent": "system"}
  ],
  "connections": [
    {"id": "feed_to_ps_0", "from": "feed_1to4.out0", "to": "ps_0.in",
     "interface_ref": "transition_0"}
  ],
  "interfaces": [
    {"id": "transition_0", "kind": "vertical_via_transition",
     "geometry_owner": "transition_0", "reference_plane_policy": "explicit",
     "model_scope": "neighbor_aware", "port_modes": ["quasi_TEM", "quasi_TEM"],
     "evidence_status": "UNKNOWN"}
  ],
  "assembly": {"members": ["feed_1to4", "ps_0", "antenna_tile", "transition_0"],
               "validation_level": "subsystem"},
  "budget_policy_ref": "<published-budget>",
  "design_version": 1
}
```

**建议的数据契约清单**：

| 新契约 | 核心字段和不可变量 |
|---|---|
| `SystemSpec` | 顶层需求、环境、工艺、架构候选、系统限制、冻结任务哈希 |
| `ModuleSpec` | 模块模板版本、实例 ID、父节点、端口、参数范围、局部需求及验证域 |
| `ConnectionSpec` | 端口两端、模式、极性、参考面、阻抗、连接合法性 |
| `InterfaceDesignSpec` | 物理几何、层叠、参考面、区域所有权、EM 验证范围、误差预算 |
| `AssemblySpec` | 组合成员及精确版本、网络与几何关系、被复用模型的有效域 |
| `RequirementBudget` | 系统指标分配、裕量、假设、风险、来源、重新分配日志 |
| `CouplingRegion` | 必须联合求解的邻域、空间范围、端口切面、缓存失效影响集 |
| `IntegrationManifest` | 模块/接口哈希、组装方法、端口映射、S/场数据、检查与残差 |
| `DiagnosisCase` | 症状、可区分的竞争假设、拟议干预、预测、成本与结论 |

### 4.1 缓存与版本传播

定义 `assembly_hash = H(system_spec, topology, ordered_module_instance_hashes, interface_hashes, stackup_hash, coupling_region_hashes, builder_rev, EM_scope)`。对更新模块做下游依赖传播：受影响接口、邻域联合 EM 区、集成 S 网络、全局指标和整机报告必须失效；仅在输入、求解器配置、物理邻域、端口规范与证据级别完全相容时复用结果。

**绝不把同一物理设计的理想 ADS S 参数等同于含辐射、铜厚、接地过孔和寄生的 HFSS 结果。** 每份证据绑定 `model_fidelity`、`context`、`port_reference`、`artifact_hash` 与求解日志。

## 5. 状态机与执行算法

外层 `SystemWorkflow`：`SPEC_BOUND -> ARCHITECTURE_PLANNED -> REQUIREMENTS_ALLOCATED -> TASK_GRAPH_VALIDATED -> MODULES_RUNNING -> READY_TO_INTEGRATE -> INTEGRATING -> CROSS_LEVEL_DIAGNOSIS -> SYSTEM_FROZEN -> SYSTEM_ACCEPTING -> COMPLETED`。模块内部复用 v0.2 的 `RECEIVED -> ... -> ACCEPTING` 状态机。任何不确定观测转入 `EVIDENCE_RECOVERY`，不允许直接视为“参数不佳”。

```python
# Architecture pseudocode; not executable project code.
def solve_system(system_spec, total_budget):
    alternatives = planner.propose_architectures(system_spec)
    graphs = verifier.check_decomposition(alternatives, system_spec)
    graph = choose_feasible_graph(graphs)
    budgets = allocator.allocate(system_spec, graph, total_budget)

    while budgets.can_continue():
        ready = graph.ready_nodes()
        for node in ready:
            if not evidence_cache.is_valid(node, graph.context(node)):
                run_existing_module_workflow(node, budgets[node.id])
        integration = assemble_with_verified_connections(graph)
        system_obs = evaluate_at_required_fidelity(integration)
        if system_obs.is_credible_and_search_success():
            break
        hypotheses = pvda.propose_competing_causes(system_obs, graph)
        action = select_pre_registered_intervention(hypotheses, budgets)
        if action is None:
            break
        response = execute_and_record(action)
        update_hypothesis_status(hypotheses, response)
        invalidate_affected_nodes(graph, action)

    candidate = freeze_exact_assembly(graph)
    return independent_system_acceptance(candidate, system_spec, total_budget)
```

上述伪代码中，所有 `check`、`is_valid`、`freeze`、`acceptance` 由确定性服务控制；模型只生成提案。预算不足、取消、未支持、模型不可信等应输出独立状态，不允许返回成功。

### 5.1 角色与职责

- `SystemPlanner`: 整机架构候选、拆解与子任务依赖；其输出必须经过静态检查。
- `RequirementAllocator`: 硬约束下的初始指标预算和重新分配候选；不能改变最终冻结验收门限。
- `ModuleDesigner`: 调用原有单器件 Agent 工作流，不自行创建未经授权的参数。
- `InterfaceDesigner`: 负责过孔、层间耦合、传输线转接、连接器和电磁边界模型。
- `IntegrationEngine`: 端口合同校验、网络组合、近场耦合域升级及联合求解。
- `PVDA Diagnostician`: 竞争根因、可证伪预测和有预算的主动干预。
- `Repair Coordinator`: 控制修改集合、回滚和缓存失效。
- `Independent Evaluator`: 读取冻结设计与私有条件独立验收。

不必实现八个并发 LLM。角色是职责；单模型切换角色、工具式 supervisor、多 Agent 等应当作为等预算消融比较。

## 6. PVDA 与 Physics Validity Score

### 6.1 物理有效性不可被一个平均分替代

对每个适用检查 \(i\)，定义四值状态 `PASS/FAIL/UNKNOWN/NOT_APPLICABLE`。`UNKNOWN` 是缺证据，`NOT_APPLICABLE` 必须有理由，硬 `FAIL` 则阻断验收。对有可计算违反度 \(g_i\le0\) 的项定义

\[r_i=\max(0,g_i)/s_i,\qquad q_i=\exp(-r_i),\quad s_i>0.\]

将适用检查总权重归一后，用 `coverage` 和 **分数区间** 而不是一个可能隐藏缺证据的分数：

\[
PVS_{L}=\frac{\sum_{i\in K}w_i q_i}{\sum_{i\in A}w_i},\qquad
PVS_{U}=PVS_L+\frac{\sum_{i\in U}w_i}{\sum_{i\in A}w_i},\quad
C=\frac{\sum_{i\in K}w_i}{\sum_{i\in A}w_i}.
\]

其中 \(A\) 为适用项、\(K\) 为有有效证据项、\(U\) 为证据不足项。`PVS_L/PVS_U` 是提议的报告辅助量而非 v0.2 现行标准；它的权重、归一尺度与统计区分度均需验证，**不得作为正式 leaderboard 主分**。有硬 FAIL 的设计不通过，即便分数接近 1；有必需 UNKNOWN 的设计也不通过。与 v0.2 的 `execution_status`、`data_status`、`performance_status`、`engineering_gate_status` 和 `acceptance_status` 并列报告。

可能的检查：多端口无源性 \(\sigma_{\max}(S)\le1+\epsilon\)（在一致的功率波定义和参考阻抗下）；有前提的互易性；数据完整性；网格收敛/频率加密；原生几何合法性；端口与接口一致性；制造约束；整机指标的正确工况覆盖。辐射损耗和欧姆损耗不应被误判为“能量不守恒”。

### 6.2 可证伪物理诊断

根因推断面临非唯一性。选择干预 \(u\) 前，每个假设 \(H_k\) 必须给出带方向/量纲/工况/误差区间的预测 \(p(y\mid H_k,u)\)。推荐目标是单位成本的预期信息增益：

\[u^*=\arg\max_{u\in\mathcal U_{\rm allowed}}
\frac{I(H;Y\mid u,D)}{\mathbb E[c(u)]}\]

其中该式是方法设计方向：只有在预测分布经校准、证据不重复计数及干预合法时才有可操作意义。没有概率模型时采用预测可区分度与成本比，也需预注册。两个假设响应高度重叠时必须返回 `INCONCLUSIVE`，而非强行选择最高置信根因。

**针对接口的示例**：整机 5.8 GHz 处损耗上升，原因可能是 (H1) via 回流寄生、(H2) 移相器负载失配、(H3) 错误参考面、(H4) 网格未收敛。先核对端口和收敛日志，再检查各级模块/接口 S 矩阵；使用 `via antipad` 小扰动和局部 EM 重新求解，以及固定几何的端口去嵌入测试，比较预注册的 `|S11|`, `|S21|` 和相位残差。若多个机制可解释同一响应，继续区分或报告未判明。修改介质常数、材料、端口或冻结阈值必须遵守任务允许动作与显式审计。

### 6.3 分级证据

- `A0` 解析/理想电路；`A1` 真实电路求解；`A2` 局部高保真 EM；`A3` 邻域联合 EM；`A4` 系统全波/受控等价高保真；`A5` 实验测量。
- A0–A5 是**证据种类/覆盖范围示例**，不是保证后一个自动比前一个可靠，也不是 v0.2 当前标签。
- `VERIFIED_PASS` 仍由冻结协议定义：不能把局部电桥 A2 的 PASS 提升为相控阵系统 A4 的 PASS。

## 7. Benchmark 设计：六维难度 + 两个结构性轴

沿用用户项目参考的六维：**量化计算、鲁棒性、规模跨度、组合复杂度、操作精度、指令模糊性**。不能只报总分，必须分维度并明确每项任务的可测操作化定义。额外提供两个独立轴：`hierarchy_depth`、`cross_module_coupling`，否则系统设计的关键难点被“规模”或“组合复杂度”掩盖。

| 难度维度 | 可控任务参数 | 度量示例 |
|---|---|---|
| 量化计算 | 频点数、离散状态、公式推导链、容差数量 | 数值误差、公式单位错误、约束保持率 |
| 鲁棒性 | 工艺偏差、温度、材料变化、配置扰动 | worst-case margin、扰动后验收率 |
| 规模跨度 | 器件数、端口数、参数数、阵元数 | 随规模变化的成功率/成本曲线 |
| 组合复杂度 | 拓扑候选数、接口种类、依赖边 | 可行拓扑率、组合验收成功率 |
| 操作精度 | 微小结构、过孔/避空、布局网格、极性 | DFM 合规、端口错配率、几何失败率 |
| 指令模糊性 | 明确/缺省/矛盾/多目标需求 | 识别缺项、合法澄清或保守假设率 |
| 附加：层级深度 | 1–4 层递归设计、实例复用 | 正确拆解率、任务覆盖率 |
| 附加：跨模块耦合 | 无耦合/匹配级联/接口邻域/阵列互耦 | 故障定位、局部→整机性能落差 |

**推荐四级任务**：`L0: 单器件`（Wilkinson、电桥）；`L1: 双模块 + 接口`（功分器 + 垂直过孔）；`L2: 子系统`（1→4 馈电 + 相移 + 2×2 天线）；`L3: 跨层系统`（多层 4×4 及扫描/互耦）；这里 L0–L3 为建议性的 Benchmark 难度层级，与前述系统模块层级编号不同。

任务轨道在原有三条轨道的基础上细化：

1. `Design`: 冻结拓扑的模块参数优化。
2. `Diagnose`: 单故障/多故障/未知根因，要求预测干预及修复。
3. `Decompose`: 从系统需求生成层级图、端口/接口合同和分配预算。
4. `Integrate`: 给定验证过的组件，决定在哪些位置需要过渡、局部联仿与重设计。
5. `End-to-end`: 完整分解—设计—集成—归因—整机验收；未具备全波闭环前只能列探索结果。

**注意**：这是扩展任务分类，不改写 v0.2 已有三轨道与 A–E 名称；用 `experiment_id` 和新的 schema 映射历史，不能后验提高旧分数。

### 7.1 任务包、公私隔离

公开 `task_visible.json` 提供需求、材料、允许工具、接口合同、运行预算、初始工程（若有）。私有 `evaluator_private.json` 提供注入原因、隐藏检查频点、留出工况、独立门限、已知非唯一/不可区分原因。任务发布清单包含数据来源、版本、实例/扰动家族、是否泄漏、求解器版本、预注册失败/基础设施排除条件。

不可按随机行切分同一原生模型的参数扰动；按工程族/拓扑/故障机制/接口类别划分训练、开发、封闭测试。采用 `paired seeds`、配对成功率置信区间、每组统一资源预算。若预算不足，减少研究范围而非减少无效或失败案例的分母。

### 7.2 主结果、额外结果和分母

**主结果**：系统/模块 `Verified Success Rate`；`False Acceptance Rate`（无效结果被判断可验收）；`Root Cause Identification`（仅对已知可判别标签）；`Repair Success Rate`（修后独立验收）；`Cost-to-Verified-Success` 与到首次可信解决的调用数/求解时间。另报 `Coverage`、`UNKNOWN Rate`、拓扑拆解正确率、接口错配率、局部/整机泛化落差、成对系统性能。

所有符合预注册资格的运行进入分母：成功、硬失败、无效、未知、预算耗尽和真实执行失败；基础设施停摆的排除要预先规定并单列。区分整体可用率与在已支持任务上的条件成功率。

## 8. 基线与消融

| 方法 | 功能 | 匹配资源 |
|---|---|---|
| Deterministic | 公式初值 + SciPy/CMA-ES/其他优化器 + 验证 | 同一允许动作与求解预算 |
| Flat Agent | 不做层级分解，一次性产出或直接调参 | 相同可见需求和接口工具 |
| Hierarchical Planner | 层级拆解与模块设计，但无物理诊断 | 同一算力预算 |
| Feedback Agent | 使用性能指标反馈但不检查证据有效性 | 同一预算 |
| Validity-gated Agent | 物理有效性门禁，无主动干预 | 同一预算 |
| Reflexion | 记录失败并反思重试，非实验性根因判别 | 同一预算 |
| Full Hierarchical PVDA | 分解、接口合同、有效性、竞争假设、干预、协同修复 | 同一预算，包括干预和验收 |

逐项消融：(a) 去掉 `InterfaceDesignSpec`；(b) 去掉邻域联合 EM；(c) 去掉可证伪干预，改为直接修改；(d) 去掉依赖版本传播；(e) 固定均等预算替代灵敏度预算；(f) 单 Agent vs 多角色；(g) 有/无 RAG，在同知识可见范围下比较；(h) 只用最终整机反馈 vs 分级证据。禁止仅将 full method 对比完全不使用工具的纯文本模型。

三条应直接检验的研究假设：

- H1：在系统级任务下，结构化层级规划与接口契约，相比同预算平面规划，提高端口合法率和整机验收成功率。
- H2：受控干预相较普通性能反馈能降低无效修正与错误接受，并提高已知可判别故障的定位准确率。
- H3：基于依赖/耦合图的局部复用与联合求解选择，在系统级目标质量相近的前提下降低真实求解成本。

负结果也应保留：若单 Agent、普通优化器或直接反馈表现相当，说明附加规划/诊断没有被证明有净收益。

## 9. 工程路线与论文路线分离

### 工程交付路线（平台）

1. `E0` 保持 v0.2 能跑的单器件入口、现有证据及版本语义不变；建立集成测试。
2. `E1` 实现新的图与接口 schema、端口连接验证、单位/参考面检查和版本传播；先用 fake backend + 手工 Touchstone 测试，不占许可证。
3. `E2` 选择 1→2 和 1→4 功分网络，以 2 端口垂直过渡作为独立接口；使用 ADS 组合与局部 HFSS 验证。提供正例与有意错误连接反例。
4. `E3` 在固定材料和明确扫描工况下，增加 2×2 阵列单元、阵列邻域和 AEP 数据；建立局部到系统的映射。
5. `E4` 新增 PVDA 的根因假设、预注册干预、证据绑定、故障定位及版本失效；跑完整对照。
6. `E5` 扩到多层 4×4；支持共享地、叠层过渡、热/偏置等，逐步升级全波验收。若全波成本过高应控制在迁移/工程演示，而非混入已发布基准成功率。

### SRW 研究路线（可发表）

**建议论文主线**：`Hierarchical Physics-Grounded Diagnosis for RF Design Agents: Interface-Aware Planning and Falsifiable Repair`（暂定）。

可主张的贡献需由实验支持：

1. 一套明确任务协议：系统层级/接口物理合同 + 冻结验收；具备可测的分解、集成及故障修复任务。
2. 一个可检验的方法：带层级依赖与接口假设的诊断与受控干预策略。
3. 配对实验：相同模型、求解器、动作、初值和成本下的系统成功率、根因准确率、错误接受和调用成本。

不宜把“设计一个相控阵”作为 SRW 截止前必须完成的全部任务。首稿更稳妥地聚焦双模块+过渡和 1→4 馈电小系统，同时把复杂阵列作为迁移展示或后续完整平台工作。NAACL SRW 的相关性必须落在 LLM 规划、推理、工具使用、反馈驱动修复和可解释的评测；电磁工程本身不足以自动满足 NLP 会议的贡献要求。

截至 2026-10-29，NAACL 2027 SRW 官方日期：2026-11-16 申请导师指导，2027-01-11 投稿；研究论文可以是有初步结果的进行中工作，长稿最多 8 页正文，短稿最多 4 页正文（不含参考文献/附录）。见 https://2027.naacl.org/calls/srw/ 。

## 10. 建议的目录增量与具体测试

```text
src/emdesignarena/
  contracts/             # 保留现有类型，增量加 system/module/interface/assembly
  validity.py            # 原 v0.2 设想的物理门禁
  system_graph.py        # 图结构和端口/实例合法性验证
  network_compose.py     # 多端口 S 网络消元、参考面与索引检查
  array_metrics.py      # embedded element / active reflection / beam metrics

tools/
  devices/               # 复用原单器件 workflow
  interfaces/            # via, microstrip transition, interlayer coupling
  system_planner/        # requirement allocation + graph checker
  integration/           # composition, coupling regions, adaptive fidelity
  agent/                 # 扩展 diagnosis / intervention / repair
  evidence/              # 版本图及跨级结果绑定
  evaluation/            # 模块与系统独立验收

benchmarks/
  hierarchy/             # public graph tasks + private labels
  interfaces/            # interface perturbations, fault injection
  integrated_systems/    # paired tasks & independent system acceptance
```

第一批必须通过的自动化测试：

- 同一模块拓扑、不同实例/安装邻域，不发生证据身份混用。
- 改变 via 的 antipad 时，关联端口、集成网络和整机指标缓存正确失效，其他不相关模块仍能复用。
- 故意把输入端接输出端、端口次序反转、ref impedance 不匹配、参考面双重去嵌入，应该拒绝或要求显式变换。
- S 参数组合和单一等价电路在可分离弱耦合样例下数值一致；跨边界强耦合样例自动升级局部联仿。
- 已解决的 isolated patch 不会自动冒充 2×2 或 4×4 阵列扫描验收。
- 接口缺失、求解网格未收敛、S 参数缺行均为 UNKNOWN 或对应无效状态，永不报告 VERIFIED_PASS。
- 同一设计的两个竞争根因无法区分时，返回 INCONCLUSIVE。
- 服务重启、中断、失败回调与多 Agent 并发不导致重复真实求解、跨任务污染或验收预算绕过。
- 评测器无写权限更改提交候选；封闭测试隐私标签不进入 Agent 检索。

## 11. 相关工作与差异化（初步核查，非系统性文献综述）

1. [rfauto](https://github.com/geer1895/rfauto)：作者宣称多求解器、参数化模板、确定性物理计算、质量门禁、优化/MCP；仓库 GPL-3.0。它已经覆盖多项 v0.2 平台特征，不得把这些基础功能本身宣称为首创。相关架构应以可复用思想或遵守许可的代码方式借鉴。
2. [RF-Agent: A Practical Framework for Building Language Agents for RFIC Design](https://arxiv.org/abs/2607.18772) 与 [代码和数据](https://github.com/Nina-nina123/RF-Agent)：教材推导型 RF 推理语料、QTSA、RAG/SFT、选择题评测；主要不是多组件 EM 系统集成测试。其 `LICENSE-DATASET` 标称 CC BY 4.0，但另行排除第三方有版权摘录，不可忽略这个例外。
3. [RFChipAgent](https://arxiv.org/abs/2610.10858)：多 Agent RFIC 拓扑、测试台、RAG 和闭环尺寸优化，对“多 Agent+射频”创新点造成直接重叠；应重点阅读其适用域和实验证据。
4. [From Prompt to Prototype](https://arxiv.org/abs/2608.31006)：LLM 跨 CST/ADS/KiCad 设计包含天线、预滤波与放大器的 GNSS 板级原型，对“完整项目自动设计”首创性构成挑战。
5. [BuildArena, ICML 2026](https://proceedings.mlr.press/v306/xia26d.html)：物理约束下互动工程构建 Benchmark，可借鉴难度分层与基于执行结果的评测；RF 任务需独立定义。
6. [Physics-in-the-Loop, IJCAI 2026](https://ijcai.org/proceedings/2026/714)：物理验证驱动的 CAD 生成与修复，与泛化的“仿真反馈”有重叠。
7. [gdsfactory](https://github.com/gdsfactory/gdsfactory)：端口、参数化组件、层级 netlist、物理/版图验证的工程模式可参考，不代表可直接代替 HFSS 射频验证。
8. [PyAEDT](https://github.com/ansys/pyaedt)：AEDT/EDB/HFSS 及电路自动化接口；注意 Python、软件版本、授权和 worker 资源控制。
9. [Ansys Dynamic Links](https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v261/en/Subsystems/HFSS3DLayout/Content/Circuit/DynamicLinksandSolverOnDemand.htm)：官方电路与全波协同仿真机制；建议用于验证系统接口/子模块融合，不能无条件等同整机全波。
10. [Ansys Port De-embedding](https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v261/en/Subsystems/HFSS/Content/HFSS/PortPostProcessingTabModalSolutions.htm)：参考面和端口归一化不是可忽略的后处理细节。
11. [MathWorks Embedded Element Pattern](https://www.mathworks.com/help/phased/ug/modeling-mutual-coupling-in-large-arrays-using-embedded-element-pattern.html)：阵列互耦与 embedded element 物理验证示例。
12. [Radiation Optimization with Active Reflection Constraints](https://ieeexplore.ieee.org/abstract/document/9908444/)：阵列扫描匹配、互耦和波束约束的参考。
13. [Design Structure Matrix for Coupled Systems](https://link.springer.com/article/10.1007/s00158-016-1397-2)：多子系统耦合关系可视化和拆解的理论工具。
14. [Redheffer generalized scattering cascade](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-map.2014.0167)：多端口散射网络连接时端口模式匹配的前提。

## 12. 开工前的决策与门槛

- 保留现行 v0.2 的 task/pvda 协议，不将本 v0.3 的新阈值或权重追溯回填旧实验。
- 先用假求解器、合成多端口网络和真实局部过渡验证接口层，**再**投入许可证和复杂整机全波。
- 论文首次投稿优先完成“一个系统级拆解任务 + 一个接口级受控诊断任务 + 一套等预算配对实验”，而不是追求支持全部器件。
- 不让模型更改物理结果、门禁判据或封闭验收标签。审查者应能从最终报告追溯每一条整机结论至冻结规范、模块/接口版本、求解器设置及原始证据。

**v0.3 的验收问题**：当“2×2 子阵馈电的某个过孔回流路径导致带内损耗或幅相异常”时，平台能否 (1) 列出受影响的层级/接口，(2) 排除数据与端口问题，(3) 提出可证伪且资源受控的干预，(4) 定向修复而不是盲调无关模块，(5) 在整机冻结设置下通过独立验收，并清楚报告每一步成本、证据与未解决歧义。若能在多类可区分故障上稳定完成，才构成系统级 PVDA 的有力研究证据。
