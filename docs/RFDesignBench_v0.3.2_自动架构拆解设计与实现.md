# RFDesignBench v0.3.2：自动架构拆解设计与首批实现

日期：2026-10-29。PC-HAP（Physics-Constrained Hierarchical Architecture Planning）为内部方法名称，尚无性能优越性结论。本模块增量建立在 v0.3.1 契约和失效机制上；不改写现有 `system_graph.py`、任务卡、A–E、PVDA 阈值或 Studio 求解路径。

## 1. 输入与交付范围

用户建议的核心链路为“需求 → 多候选 → 有界递归分解 → 接口与耦合 → 指标/资源分配 → 三图与执行 DAG → 分级求解 → 整机验收”。本轮完成其中规划与静态编译部分，并提供保守自然语言提取、可选模型候选选择、失效后的任务重排示例。

真实层间过渡、移相器和阵列的通用构建/求解适配器尚不存在，不能把规划器输出伪装成已可求解的工程。本轮候选因此保持 NEEDS_EVIDENCE，execution_feasibility 为 UNSUPPORTED；未调用真实 API、ADS 或 HFSS。阶段 5 的真实局部求解、网络集成和故障修复仍待接入，合成版本修改只验证重排控制逻辑。

用户粘贴稿含损坏的 Mermaid CSS 和未指向具体论文的 HTN 引用，本实现采用清洁流程与经定位的参考；不把这些排版噪声放入运行时输入或提示词。

## 2. 流程与职责

```mermaid
flowchart TD
  A[自然语言简报或结构化需求] --> B[规范化与缺项/冲突记录]
  B --> C[枚举架构与过渡候选]
  C --> D[控制粒度和理想阵列必要条件初筛]
  D --> E[有界二叉馈网递归展开]
  E --> F[实例化端口、路由、接口和耦合域]
  F --> G[v0.3.1 SystemSpec 静态验证]
  G --> H[独立任务 DAG、资源预留、需求追踪]
  H --> I[能力域匹配与缺失适配器记录]
  I --> J[规则报告或可选单次模型偏好]
  J --> K[NEEDS_EVIDENCE / UNSUPPORTED / 拒绝原因]
  K -.后续适配器.-> L[实际求解、互载分析、PVDA 和独立验收]
```

| 程序 | 责任 |
| --- | --- |
| `contracts/architecture_proposal.py` | ArrayRequirements、PlanLimits、PlanningCapability 和版本标识 |
| `planning/requirement_parser.py` | 中文/英文明确模式提取、原文、提取片段、冲突和未知字段 |
| `planning/architecture_generator.py` | 有界候选管线、失败保留、能力匹配、可序列化 ArchitectureProposal JSON |
| `planning/decomposition_rules.py` | 二叉馈网、相位分组、阵元实例、路由/接口与规则轨迹 |
| `planning/physical_precheck.py` | 控制粒度和主平面理想栅瓣界必要条件；未知性能明确保留 |
| `planning/interface_planner.py` | DIRECT / TRANSITION_REQUIRED / JOINT_EM_REQUIRED / INVALID |
| `planning/budget_allocator.py` | 单次尝试调用预留、验收保留、示意路径损耗分配与需求追踪 |
| `planning/graph_compiler.py` | 静态系统编译成独立设计/联合 EM/集成/冻结/验收任务 DAG |
| `planning/task_scheduler.py` | DAG 合法性、拓扑批次、依赖闭合状态、ready 集与失效后重排；不执行任务 |
| `tools/agent/architecture_policy.py` | 可选单次模型候选偏好，需求哈希与候选白名单校验 |
| `tools/agent/system_planner.py` | CLI、严格 JSON 读取、独占新输出文件、规则或 hybrid 模式 |

本轮没有引入 OpenMDAO、NetworkX、scikit-rf 或新的优化依赖；核心依赖标准库，复用既有模型客户端作为可选工具层。

## 3. 需求契约与自然语言边界

输入 schema 为 `rfdesignbench.array_requirements.v0.1`，独立于 v0.3.1 SystemSpec。除 schema/system_id 必须显式存在，其他缺字段规范化为 null，并进入 unresolved_requirements；不能变成默认硬指标。

字段包括 rows/cols、frequency_hz、scan_max_deg（相对 broadside）、scan_axis、phase_bits、control_granularity、layers、feed_layer、radiator_layer、stackup_revision、reference_impedance_ohm、spacing_m、max_excess_loss_db、return_loss_db、sidelobe_limit_db、budget_ads/budget_hfss。未知字段、非有限数、非法层号、布尔整数、错误频带或负预算拒绝。

自然语言入口仅提取 `4×4`、`3.4–3.6 GHz`、`±30°`、`2-bit移相器`、明确参考阻抗和馈电/天线层等限定语法；保留完整原文及识别片段。多种维度/频段冲突不自动选择“最后一个”，而是保留未解决状态。否定的阵元独立控制不转成正向硬约束。

该提取器不是完整自然语言理解：尺寸描述可能与阵列数量混淆，任意损耗/工艺/尺寸限制不会全被识别。因此始终标记 requires_semantic_review=true，不声称自然语言已冻结；复杂简报需人工核对为结构化契约。后续 LLM 语义提案也必须接受相同字段与来源校验，不能跳过确定性门禁。

核心几何编译要求数量、频带、相位位数、层清单、馈电/天线层、叠层版本和参考阻抗明确。缺叠层时仍输出候选的 UNRESOLVED_REQUIREMENT 和原因，但不填造一个“Rogers 叠层”以凑出图。未给损耗、副瓣或扫描轴时可保留拓扑草案，不能冻结验收。

## 4. 候选、规则与终止

跨层输入枚举四个候选：阵元级/子阵级控制 × 过孔/孔径耦合。相同层只枚举两个控制架构，同时建立显式路由；没有物理距离证据时不把同层自动当作理想 DIRECT。

当前规则限定 N=rows×cols 为至少 2 的二次幂等分馈网，避免用未支持的非等分器件或悬空端口拼接非二次幂输出。企业式 N 路馈网包含 N−1 个二路功分器，每个具体输出继续接路由、子馈网或相位通道。子阵采用明确的连续矩形分组，成员记录在 rule_trace；这只是候选拓扑，不代表扫描性能已达标。

默认上限：4 个候选、深度 8、模块 512、阵元 64、任务 1024；均为算法资源保护，不是用户 RF 指标。候选截断显式记录 truncated；递归深度、模块数、阵元数或任务数超限保留 LIMIT_EXCEEDED，未知架构/非二次幂保留 UNSUPPORTED。

候选 FAIL 不丢弃：REJECTED、UNSUPPORTED、UNRESOLVED_REQUIREMENT、LIMIT_EXCEEDED、STRUCTURAL_INVALID 和 BUDGET_EXCEEDED 均保留原因。未仿真架构只有 NEEDS_EVIDENCE；必要条件 PASS 不提升整机状态。

## 5. 接口、端口与身份

拓扑规则是 `*_contract` 类型模板，不是可求解物理器件库。ModuleSpec 的 design_revision 明确为 unparameterized-concept-v1；铜厚、线宽、移相器电路、过孔避空等尚未综合，geometry_regions 仅为规划所有权 ID。

每一段分支显式实例化 routed_line_contract。跨层插入两端口 interface 模块；当前过孔/孔径耦合都是待设计候选，选择它们不表示有可用原生构建器。每个阵元为一个 RF 端口，与自身接口和阵列邻域联合任务关联；内部辐射端口连接后不再额外当成外部匹配终端。

所有直接边使用显式的 planned_shared_boundary 标签，表示“待实现的共同设计边界”，不是对已经导出的 S 参数自动重标参考面。物理模式、坐标、回流及去嵌入仍需后端审计。所有端口覆盖由原 v0.3.1 验证器核对；整机唯一外露端口为 RF 输入。

compiled SystemSpec 的 task_revision 绑定完整需求哈希。预算或目标改变可能使计划上下文保守地整体失效；局部修复则在相同冻结任务中创建新模块设计版本，沿已有 DependencyIndex 传播。首批不进行自动 PCB 布线、CAD 相交或邻域探测。

## 6. 物理预筛选和分配

主平面理想均匀阵列采用最高频率的自由空间波长：

\[
d_{bound}=\frac{c_0/f_{max}}{1+|\sin\theta_{max}|},\qquad c_0=299792458\;m/s.
\]

在 3.6 GHz、30° 下约为 55.52 mm。没有用户 spacing_m 时，提供最高频率半波长约 41.64 mm 的初始位置建议，并标记来源为 half_wavelength_proposal，不改变输入需求。为避免把掠射可见域边界当可靠通过，等于边界返回 UNKNOWN，超过界返回 FAIL；二维扫描、有限阵列、单元方向图和相位量化仍为 UNKNOWN。[MathWorks 官方说明](https://www.mathworks.com/help/antenna/ug/grating-lobes.html)

明确要求逐阵元独立控制时，子阵级控制候选直接 REJECTED；仅要求整机扫描时可保留，但必须通过波束和互载证据。子阵固定内部相位会改变离轴图形，不以较少控制通道自动判其更优。[官方子阵示例](https://www.mathworks.com/help/phased/ug/subarrays-in-phased-array-antennas.html)

均分理想输出份额为 1/N，对应 `−10 log10(N)` dB，与额外耗散预算分开。输入给出额外损耗上限时，用 feed/phase/interface/routing/reserve=25/30/15/15/15% 生成**可追溯示意分配**；这是待校准策略，不是约束优化器结果或用户已冻结的局部门限。匹配近似下逐完整路径/频率/状态成立才可使用，最终以复数网络互载分析验收。

资源预算按每设计/联合/验收任务一次实际尝试预留；失败、重试和自适应新增尝试需额外预算。验收单独保留一次 HFSS 额度，不能被搜索挤占。不知道求解时间则输出 null，不虚构秒数、损耗、集成风险或硬件费用。当前没有时间/token/费用优化器。

全部用户需求字段都追踪到具体模块/容器和验证任务，区分 ALLOCATED_NOT_VERIFIED 与 UNRESOLVED_REQUIREMENT。Requirement Coverage 只表示追踪链接覆盖，不等于要求已满足。

## 7. DAG、能力和重规划

任务流为布局 → 各叶模块设计 → 邻域/有限阵列联合 EM → 网络集成 → 系统 EM → 冻结 → 独立验收。集成依赖全部叶任务和所有联合域，验收必须依赖冻结。物理耦合环不进入调度 DAG；显式联合域作为有完整前置依赖的任务。

ready_tasks 只接受依赖闭合的 completed/running 标记，拒绝未知 ID、重复依赖和 DAG 环。它只计算就绪集合，不启动进程、不持有许可证。实际 worker 必须从真实证据写入完成标记，不能由模型随意声明任务完成。

PlanningCapability 逐字段匹配 task_kind/backend、频带覆盖、叠层版本、模板、证据 scope，以及移相任务的位数。当前 CLI 默认能力表为空，所有实际任务因此 UNSUPPORTED；不把已有固定 3.5 GHz Wilkinson 入口当成任意二路器件模板，更不会用“已安装 HFSS”代替阵列构建器存在。即使调用者提供声明，覆盖状态也仅为 DECLARED_SUPPORT_NOT_VERIFIED；实际适配器和证据加载仍待接入。

replan_tasks 接收 v0.3.1 的 dirty_keys，失效目标任务及所有 DAG 消费者，保留未受影响的已完成任务。布局是上游输入，不因每个系统性能变化全部重跑；如果改变架构、位置、分组或叠层，必须重新生成计划，不能沿局部数值修复路径复用旧布局。

合成示例修改 transition_000 的设计版本，已有耦合闭包传播至阵列与相关接口，重排联合分析、系统验证和独立验收；独立移相器与馈网设计记录可保留。该演示使用显式标注的合成完成快照，不声称已进行真实故障诊断或修复。

## 8. LLM 混合模式

默认 rules 是用于对照实验的确定性基线。可选 hybrid 仅调用既有兼容 API 客户端一次，让模型在结构有效且未超预算的候选白名单中表达偏好；本轮没有实现 LLM 自由生成新拓扑或通用语义提取。

模型必须返回 requirements_hash、preferred_candidate_id、rationale，任一字段错误、未知/拒绝候选或错误需求哈希都会失败。成功只标记 PREFERENCE_VALIDATED，架构依然 NEEDS_EVIDENCE。原始请求、响应、模型、用量和错误保存到报告；无合格候选不调用，失败不进行无界修复，也不伪装成模型成功。

模型调用上限为一次逻辑调用、输出最多 1024 token；这不是服务商账单硬上限。自然语言原文作为待解析数据而非系统指令。模型偏好不修改图、冻结指标、证据、预算或最终验收结果。

## 9. CLI 与可复核示例

按项目说明选择真实 Python 并 `python -m pip install -e .`，随后可运行：

```powershell
python -m tools.agent.system_planner --requirements benchmarks/planning/examples/array_2x2.json --output my_array_plan.json
python -m tools.agent.system_planner --requirements benchmarks/planning/examples/array_4x4.json --output my_4x4_plan.json
python -m tools.agent.system_planner --brief benchmarks/planning/examples/brief_4x4.txt --output my_brief_plan.json
python -m pytest tests/test_system_planner.py tests/test_system_graph.py -q
```

输出路径必须是已有目录下的新文件，不覆盖输入或既有报告。退出码 0 只表示至少一个候选完成静态编译；缺关键需求、输入错误或模型失败返回 2，同时正常规划中的未解决候选仍会保存。0 不表示任务可执行或性能通过。

显式配置自己的兼容 API 后，可选择 `--strategy hybrid --model <明确模型名>`；使用已有 OPENAI_API_KEY/OPENAI_BASE_URL。默认不读取凭据发请求，本轮未使用真实模型。

| 示例与控制 | 功分器 | 移相通道 | 跨层接口 | 总规划模块 | 任务数 |
| --- | --- | --- | --- | --- | --- |
| 2×2 阵元级 | 3 | 4 | 4 | 33 | 35 |
| 2×2 子阵级 | 3 | 2 | 4 | 29 | 31 |
| 4×4 阵元级 | 15 | 16 | 16 | 129 | 131 |
| 4×4 子阵级 | 15 | 4 | 16 | 105 | 107 |

过孔/孔径耦合候选在拓扑数量上相同，实际损耗和可制造性未知。示例中的损耗/副瓣门限与叠层名字是**合成测试输入**，不表示用户已选择该硬件规格或叠层已完成 CAD。

已保存的规则输出、独立 SystemSpec 和合成重排见 `audit/planning_v032/`；现有 `tools.validate_system` 可独立检查其中 compiled_system_2x2.json。所有产物注明 physics_verified=false。

## 10. 验证、研究与后续门槛

测试覆盖自然语言冲突/否定、未知保留、非法输入、四候选、2×2/4×4 数量、控制粒度拒绝、栅瓣边界、预算、递归上限、同层路由、需求追踪、严格能力匹配、DAG 环与状态、依赖重排、CLI 和单次模型偏好合约。测试不衡量真实模型架构能力或电磁成功率。

下一步先实现三个受控执行适配器：可参数化二路馈电/路由、选定移相器方案、明确叠层下的接口与辐射单元；绑定真实设计参数和原生工程，再实现复数网络组合及受控加载。真实任务完成标记、资源 broker 和隔离 evaluator 接入后，才能运行用户建议阶段 5。

研究应比较规则基线、直接模型生成和受约束混合策略，分别统计 Requirement Coverage、Structural Validity、必要条件覆盖、实际 Execution Feasibility、Downstream Verified Success 及成本。当前只验证前端程序控制，不能从测试通过推断 LLM 有净收益。

## 11. 参考机制与核查边界

以下用于设计参考，未引入其源码或依赖，也未声称符合完整 SysML/HTN 标准：

- [HTN Planning: Complexity and Expressivity](https://aaai.org/papers/01123-aaai94-173-htn-planning-complexity-and-expressivity/)：明确任务分解的研究背景；本实现是受限规则展开，非通用 HTN 求解器。
- [OMG SysML v2](https://www.omg.org/sysml/sysmlv2/)：需求—结构—验证追踪；本轮不是 SysML 导入/导出器。
- [gdsfactory hierarchy](https://gdsfactory.github.io/gdsfactory/notebooks/04_components_hierarchy/)：参数化组件组合与实例化；不代替 RF EM 验证。
- [scikit-rf Circuit](https://scikit-rf-official.readthedocs.io/en/latest/api/circuit.html)：任意拓扑 N-port 组合的后续候选；本轮未实现该数值能力。
- [OpenMDAO 官方文档](https://openmdao.org/newdocs/versions/latest/)：耦合学科及优化参考；本轮示意预算不是 OpenMDAO 优化结果。
- [NetworkX DAG 文档](https://networkx.org/documentation/stable/reference/algorithms/dag.html)：无环任务依赖与拓扑排序参考；本轮使用标准库实现。

上述资料及主平面栅瓣/子阵资料于 2026-10-29 查询官方页面/原始论文元数据；不构成对外部项目数值算法或论文实验的复现。
