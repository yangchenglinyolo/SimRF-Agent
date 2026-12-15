# PVDA：物理有效性、证据诊断与反馈修正系统

> 2026-10-30 定位更新：PVDA / CL-PVDA 作为[双闭环核心架构](RFDesignBench_双闭环核心架构.md)中的物理反馈闭环，与 PGGS 建模闭环共用规划、候选、预算和验收。本文早期研究题目保留作历史；当前研究题目以双闭环文档为准。下述有效性、诊断及干预约束继续适用。

版本：设计稿 v0.1｜写入日期：2026-10-28｜状态：已纳入项目设计，尚未完成运行时接入。

## 1. 研究定位与总结

英文题目：**Physics-Grounded RF Design: A Validity-Aware Diagnosis and Feedback Framework for LLM Agents**。

中文题目：**面向射频器件自动设计的物理有效性评估、失效诊断与反馈驱动修正框架**。

系统简称 PVDA（Physics Validity, Diagnosis and Adaptation），是本项目拟议名称。RFDesignBench 保留为项目与评测框架名称。主贡献从多 Agent 协作生成设计，转向物理约束如何帮助 LLM 识别失效、检验原因、选择修正并可靠验收。P/D/R/G/B 与六维难度体系作为承载方法和验证收益的框架。

核心研究问题：显式物理约束与证据支持的诊断，能否让 LLM Agent 比仅接收性能反馈的系统更可靠、更高效地修正 RF 设计？

三项拟议贡献：

1. 分层、可追溯、显式处理未知证据的物理有效性评估。
2. 通过竞争假设、受控干预及响应验证进行的诊断与定向修正。
3. 同时包含注入故障、自然错误及独立验收的 RF 诊断修正 Benchmark。

待验证假设：完整诊断在相同预算下提高独立验收成功率、降低误接受率；干预试验比仅文本解释提供更可靠的根因证据；其收益可在留出的器件家族上保留。上述是实验目标，不是当前结果。

## 2. 与当前项目的关系

| 当前组件 | 可复用能力 | PVDA 新增职责 |
| --- | --- | --- |
| `src/emdesignarena/metrics.py`、`touchstone.py` | S 参数解析、性能评价 | 性能结果保持独立；增加有效性证据输入适配 |
| `tools/agent/feedback.py`、`protocol.py` | observation、文件哈希、端口与反馈记录 | 增量引用 validity / diagnosis / intervention / repair 报告 |
| `tools/agent/loop.py` | ADS 搜索、HFSS 确认、ADS 回验证、预算 | 增加诊断试验状态及独立验收；当前主要针对 Wilkinson |
| `tools/agent/policy.py`、`prompts.py` | 参数白名单、步长与 LLM 动作 | 有证据的假设排序、竞争假设试验、动作引用和回滚 |
| `tools/manufacturing/dfm.py`、`tools/design_preview/vcc.py` | 制造规则、预览审查门禁 | 作为工程证据接入，保留原门禁语义 |
| `tools/agent/physics_workspace.py` | 真实仿真证据与反馈展示 | 展示约束残差、证据缺口、假设状态和干预前后响应 |
| `validation/`、`tests/` | 独立指标复核、回归 | 增加有效性、诊断及反事实验收用例 |

本次交付包括本设计、`benchmarks/protocol/pvda_v0_1.json` 机器可读设计契约、原始调研资料归档及 README 入口。没有修改现有运行时判据，没有启动 ADS/HFSS，也没有将拟议功能标为已完成。协议文件当前供开发和评审使用，现有循环不会自动加载它。

教材知识库作为 PVDA 的独立证据来源层已建立于 `hub/knowledge_base/`：覆盖本地教材中可识别的传输线/波导、匹配、谐振器、功分耦合、滤波、微波模块与天线器件族。每条记录标注设计关系、假设、候选诊断、可证伪扰动、约束检查和成熟度。目录定位不是逐页引文，根因仍须由受控仿真或测量确认。

## 3. 有效性与性能分离

| 维度 | 核心检查 | 必要证据 |
| --- | --- | --- |
| L1 物理一致性 | 无源性、适用时的互易性、解析模型前提 | 完整复数 S、端口映射、功率波及参考阻抗定义、材料假设 |
| L2 仿真可信性 | 求解状态、端口、数据完整性、网格及扫频可信度 | 求解日志、自适应历史、独立加密网格或离散频点复核 |
| L3 工程可实现性 | 尺寸、间距、材料、过孔、装配及公差 | 几何与材料清单、工艺规则版本、DFM 报告 |
| 独立性能 | 匹配、插损、隔离、幅相、带宽 | 冻结任务、频率网格、端口角色及评价程序 |

每项检查记录 `PASS / FAIL / UNKNOWN / NOT_APPLICABLE`。NOT_APPLICABLE 必须附适用性理由；缺失数据是 UNKNOWN。总有效性在任一适用硬约束 FAIL 时为 FAIL；否则存在必需检查 UNKNOWN 时为 UNKNOWN；所有必需检查 PASS 才为 PASS。硬约束失败不能被加权分数抵消。多层状态和性能状态分别保留。

现有 `status=INVALID` 表示仿真或数据不可用于当前指标计算，现有 `FAIL` 表示性能未达标；不要直接把旧 FAIL 映射为物理 FAIL。通过新增 `validity.status` 表达有效性，保留旧字段供兼容读取。未来总验收要求 validity=PASS、performance=PASS、独立高保真验证=PASS，以及任务要求的门禁通过。

### 3.1 残差、评分与覆盖率

在线性无源网络、兼容功率波归一化等前提满足时：

$$S^H(f)S(f)\preceq I,\qquad r_p=\max_f[\sigma_{\max}^2(S(f))-1-\epsilon_p]_+.$$

满足互易条件且端口定义兼容时：

$$r_r=\max_f\frac{\|S(f)-S^T(f)\|_F}{\|S(f)\|_F+\epsilon}.$$

互易检查的阈值单独固定；复数参考阻抗或不一致波定义必须先采用经验证的转换，否则返回 UNKNOWN。禁止补零重建未测得的 S 项。单列功率和不超过 1 只是必要条件，不能代替完整矩阵的最大奇异值检验；对部分已知输出，功率和超过 1 可以在前提成立时证明违反必要条件，小于 1 不能证明全网络无源。

对已验证且适用的集合 V：

$$\mathrm{PVS}_{observed}=100\exp(-\sum_{k\in V}w_k\hat r_k).$$

归一化违规量为 `max(0, raw_residual-tolerance)/scale`，若原始残差已扣容差，不重复扣除。权重、尺度、数值容差只在开发集标定并版本冻结；当前协议不提供未经标定的默认数值。安全裕量单独保留，例如无源性 `1+epsilon_p-max_sigma_squared`，不截为零。

当无可计算检查时分数为 null；检查不全时只能报告 observed 分数，正式 `pvs` 为 null，避免高分暗示完整有效。覆盖率采用已验证的适用必需检查数/适用必需检查数，同时报告未知适用性数量；未知适用性阻止总 PASS。分数不能用于跨不同检查集合的直接排名。

### 3.2 必须包含的报告字段

`schema_version, task_id, design_hash, solver_config_hash, data_sha256, frequency_grid, port_map, wave_definition, reference_impedance, validity, performance, checks, coverage, pvs, pvs_observed, calibration_version`。

每个 check 包含 `id, layer, applicable, applicability_reason, hard, status, raw_residual, tolerance, scale, normalized_residual, signed_margin, evidence_refs, reason`。证据应有文件路径、哈希、频点/端口或日志位置。非有限数和维度错误不可默认为零；检查器异常返回 UNKNOWN 并记录错误。

## 4. 物理约束—证据图 PCEG

节点类型：Constraint、Symptom、Hypothesis、Evidence、Intervention、RepairAction。边类型：violates、supports、contradicts、tests、targets、verified_by。每个节点/边记录来源、适用器件、适用前提、设计版本与证据引用。

物理、数值/数据、工程、性能四类问题可以共存。先检查证据链和数值可信性，再决定是否进行性能参数优化。S11 差只是症状，不能直接标成“线宽错误”。图中的规则提供候选假设，不能替代仿真验证。

诊断步骤：

1. 验证数据、设计哈希、端口、归一化和频率一致性；建立可用证据集合。
2. 提取违约项及相关响应，提出至少一个可检验假设；有歧义时列出竞争原因。
3. 用解析趋势、等效电路、已有证据和局部敏感性排序。初期采用可审计加权支持分数，不冒充校准概率。
4. 选择能区分竞争假设的试验，写下参数、幅度、预期响应、容差及否定条件。
5. 固定其它变量运行扰动，更新 supported / contradicted / inconclusive 状态。
6. 对有证据支持的假设提出边界内修正；独立验证并记录有害修正，必要时回滚。

`diagnosis.json` 至少包含 `hypothesis_id, cause_class, affected_constraints, supporting_evidence, contradicting_evidence, rank_score, confidence_kind, competing_hypotheses, proposed_tests, verification_state`。允许“不足以归因”；未知真实故障不强制归入已知模板。

## 5. 干预与定向修正

参数 p 的局部敏感性可用中心差分 `(y(p+delta)-y(p-delta))/(2*delta)`。delta 由参数尺度、DFM 边界、网格分辨率和噪声决定，不采用跨器件统一步长。保存基线和正负扰动的完整设计、求解设置、输出和预算。

例：怀疑耦合线间距过大时，在适用拓扑及模态前提下预测减小间距增强耦合，先以正负扰动测量，再决定修正方向。不要将该规律直接套到所有分支线电桥。对电长度偏差，可预测局部谐振位置随长度变化；对归一化错误，应改变数据导出/端口设置进行检查，不能通过调几何掩盖异常。

仅观察到预期趋势不等于证实唯一根因；若竞争假设具有相同预测，试验仍不具区分性。多原因任务允许局部联合扰动，但必须记录混杂变量、交互项及未消除的歧义。ADS 可筛选试验，高保真结论由对应 HFSS 证据确认；低保真反证不直接作为高保真真值。

动作包含 `action_id, hypothesis_ids, evidence_refs, type, parameter_patch, solver_patch, expected_effect, acceptance_test, cost_estimate, rollback_revision`。type 为 `acquire_evidence / repair_solver / repair_geometry / propose_topology / stop`。使用白名单、单位、上下界和步长校验；拓扑改变建立新版本，不能伪装成普通参数修正。

## 6. 系统流程与角色

```mermaid
flowchart TD
    A[需求与冻结任务] --> P[Planner：约束和预算]
    P --> D[Drafter：初始设计]
    D --> B[Builder：DFM/VCC 与 ADS/HFSS]
    B --> V[确定性 Validity Analyzer 与独立性能评测]
    V --> R[Reviewer：证据审查及候选诊断]
    R --> G[Guidance：选择干预或修正]
    G --> B
    V --> F[冻结设计的独立高保真验收]
    F --> O[有效性、性能、诊断与成本报告]
```

P 管理约束、试验计划与预算；D 生成可追溯拓扑和尺寸；R 审查检查结果和竞争假设；G 根据证据选择试验与修正；B 执行工具与版本管理。PVS 是确定性组件，LLM 不生成最终数值验收结论。多角色可先由一个 Agent 顺序承担，再以相同预算研究协作收益。

拟议状态：`EVIDENCE_CHECK → VALIDITY_CHECK → DIAGNOSE → PLAN_INTERVENTION → EXECUTE_INTERVENTION → UPDATE_HYPOTHESES → TARGETED_REPAIR → INDEPENDENT_VERIFY`。缺证据进入 acquire_evidence；预算耗尽或求解不可恢复时输出未解决状态。只有达到独立验收要求才输出 VERIFIED_PASS。每轮保留设计版本与回滚点。

预算独立记录 HFSS 启动次数、成功次数、失败次数、自适应 passes、求解时间、ADS 次数、LLM tokens/费用及总耗时。干预与最终验收都占预算；不得把失败求解或诊断调用排除在外。

## 7. Benchmark 与评价协议

阶段一使用 Wilkinson 与 3 dB 分支线电桥；阶段二引入 SMA—微带过渡；阶段三将三频耦合器作为复杂性及迁移研究。既有滤波器等任务保留历史协议，不因研究收敛而删除。

每个任务包含需求、初始设计、证据清单、适用性、冻结阈值、原因集合、允许动作、独立验收设置、故障来源、六维难度向量。原因标签与注入脚本只供 evaluator 读取，Agent 输入必须剔除。注入故障和自然错误分别统计；自然错误由独立复核标注，无法确认根因的样本不纳入确定性根因准确率。

六维难度：量化计算、噪声/缺失数据鲁棒性、端口/频带规模、耦合原因数量、操作精度、指令模糊性。向量分别保存，避免只用 easy/hard 掩盖差异。

按拓扑来源、设计种子、故障机制及器件家族分组划分开发/测试集；同一基线及其扰动样本不可跨集合。阈值、权重、提示词与诊断规则在测试前冻结。对跨器件迁移明确区分零样本、少样本及规则已覆盖的情形。

| 比较系统 | 接收信息 |
| --- | --- |
| CMA-ES/TPE | 与任务一致的评价目标和动作空间 |
| 单 Agent + 仿真 | 原始/结构化性能反馈 |
| Agent + PVS | 额外的有效性状态与分数 |
| Agent + PVS + 文本反馈 | 同一物理证据的解释，无主动干预策略 |
| 完整 PVDA | 假设排序、竞争试验与定向修正 |

额外消融：去掉干预、去掉证据图、单角色与 P/D/R/G/B。所有方法共享求解器、初始设计、频点、验收、HFSS 总预算；额外报告时间与 LLM 成本。若基线需要无效输入惩罚，统一采用冻结的违规约束处理，禁止给完整方法额外免费试验。

主要指标及分母：

- 根因 Top-1/Top-3：对已确认的单因样本统计；多因样本另报集合 precision/recall、exact match，不用命中任意一个原因代替全因正确。
- False Acceptance Rate：真值为无效的样本中被接受的比例；另报证据不足样本的错误接受率、已接受结果中的无效比例及拒答覆盖率。
- Verified Repair Success Rate：全部修正任务中通过独立高保真与性能验收的比例；不可求解、超预算及 UNKNOWN 不计成功。
- 修正效率：全部任务的调用量/时间分布、固定预算成功曲线及成功任务成本；避免只报告成功样本。
- 有害修正率：修正后新增硬约束失败或性能显著恶化的动作比例，显著性阈值预先固定。
- Counterfactual Diagnosis Test：试验可执行率、竞争假设区分率、预注册方向/幅度预测符合率；无法区分或变化落在噪声内记 inconclusive。

使用相同任务/种子配对比较并给出置信区间；预先定义主指标和最小有意义改进，不依据测试结果选择评分权重。

## 8. 两个最低验收示例

二端口同频功率波数据 S11=-7 dB、S21=-0.1 dB，其第一列已知功率和约 1.177>1。在前提和数值精度确认后，必要无源条件失败：先检查归一化、导出、数据混用与求解可信度，不直接归因到几何。

若 S21=-1.3 dB，第一列功率和约 0.941，仅表示该必要条件未失败。缺少其它列或收敛证据时总体仍可 UNKNOWN；匹配不达标单独记 performance=FAIL。

附加回归集合必须覆盖：完整合法矩阵、列功率和合法但奇异值超限的矩阵、不完整四端口、非互易材料、参考阻抗未知、非有限数、网格未收敛、DFM 失败、多个耦合根因，以及干预后趋势相反的反证。

## 9. 实施顺序与完成标准

| 阶段 | 交付 | 完成标准 |
| --- | --- | --- |
| M0，本次 | 系统设计、协议契约、资料归档 | 可从 README 找到，JSON 可解析，现有行为保留 |
| M1 | `validity` 确定性检查器与证据适配 | 缺失/不适用/硬失败区分正确；通过上述关键回归，真实数据可追溯 |
| M2 | 诊断图、候选假设、扰动执行与回滚 | 两类器件上复现单因与耦合因；保存预测、反证及完整预算 |
| M3 | 隔离标签的任务集、五基线、独立 evaluator | 冻结分割与预算，形成配对比较和消融结果 |
| M4 | SMA/三频迁移、论文与复现实验包 | 明确外推边界，所有结论能追溯到独立验收证据 |

建议按 M1→M2→M3 优先形成最小可验证研究，不先扩展 Agent 数量。模块路径建议为 `src/emdesignarena/validity.py`、`tools/agent/diagnosis.py`、`intervention.py`、`repair.py`；这些是待开发路径，本次未创建实现。

## 10. 资料边界

原始用户调研保存在 `docs/research/Physics_Grounded_RF_调研原文_20261028.txt`，仅作为来源归档，其中外链、文献描述、图片及时间信息尚未逐项核验。本文没有将其中的竞争工作功能或 NAACL 2027 SRW 日期作为已经确认的事实；投稿前须核验官方 CFP、论文原文、代码版本和许可，再形成 related-work 对照表。rfauto 作为待评估适配候选，不是当前新增依赖，也不代表已继承其功能。
