# RFDesignBench v0.3.2：指标分配与跨模块协同优化

日期：2026-10-29。模块名：Requirement-Aware Hierarchical Co-Optimization。它与自动架构拆解互补：前者提出结构，本模块在冻结结构和工况内分配局部合同、计算系统响应并提出有证据的预算修订。局部合同可协商，整机硬门限不变。

## 1. 本轮交付及边界

| 建议任务 | 实际交付 | 尚未完成 |
| --- | --- | --- |
| B1 指标契约 | 独立 RequirementBudgetSpec、OperatingCondition、MetricRequirement、LocalAllocation、AllocationRevision；冻结哈希与版本链 | 通用外部 JSON 导入界面、与 Studio 协议的运行时接线 |
| B2 传播 | 显式端口流的有限路径枚举、真实路径/条件覆盖、非可加指标的系统检查项、与架构规划器连接 | 一般含反馈网络的路径预算建模、自动选取局部归一策略 |
| B3 Pareto/灵敏度 | 同上下文有限候选的非支配集合、带证据与控制上下文的有限差分 | 自动 ADS/HFSS 局部搜索、统计校准与置信区间 |
| B4 集成 | NumPy 复数多端口消元、匹配终端、内部行波和负载功率、幅相/损耗/隔离诊断、冻结条件的数值检查 | 原生联合 HFSS 执行、联合 EM 区域等效模型替换、完整方向图/实现增益验收 |
| B5 协商 | 全工况裕量约束、逐路径重验、版本化局部合同转移，不改系统阈值与预留 | 自动多目标全局最优协商、真实资源 worker 的提交/恢复 |
| B6 协调 | 补证据/局部修复/预算重分配/架构重规划/冻结验收的有限决策路由 | 竞争根因推理、主动试验执行与可信物理诊断闭环 |

本轮不是完整整机自主优化器。数值部分可运行且有解析/合成对照；没有运行真实 API、ADS 或 HFSS。所有输出保留 physics_verified=false，独立验收为 NOT_RUN。原有任务卡、A–E、旧 PVDA 和自动规划器的示意分配策略保持不变，新增引擎需显式调用。

## 2. 总体流程

```mermaid
flowchart TD
  A[冻结 SystemSpec 与工况/系统指标] --> B[RequirementBudgetSpec]
  A --> C[显式流规则与实际信号路径]
  B --> D[加权路径合同与预留]
  C --> D
  D --> L[局部设计与带版本观测]
  L --> I[完整复数网络求解 / 必需联合 EM]
  I --> M[系统幅相、损耗、隔离与功率]
  M --> G[冻结条件的数值约束检查]
  G --> X[补证据 / 局部修复 / 预算协商 / 架构重规划]
  X --> D
  G --> F[证据完整后冻结并独立验收]
```

数值系统求解不等于物理有效性，更不等于独立验收。存在声明的耦合域且缺联合模型时，默认返回 NEEDS_JOINT_EM；显式启用近似诊断也只能输出 NUMERICALLY_SOLVED_APPROXIMATION。

## 3. 指标与分配契约

`contracts/requirement_budget.py` 与几何参数单位系统独立，dB 不加入旧 ParameterSpec。各指标固定允许的 unit/operator/aggregation：

| 指标 | 单位及方向 | 分配方式 |
| --- | --- | --- |
| excess_path_loss | dB，<= | matched_path_bound，匹配近似下逐路径预算 |
| additional_phase_error | deg，<= | absolute_error_bound，附加误差绝对上界 |
| relative_amplitude_error | dB，<= | system_only |
| isolation / return_loss | dB，>= | system_only |
| sidelobe_level | dB，<= | system_only，等待方向图证据 |
| board_width / board_height | mm，<= | geometry_only |

RequirementBudgetSpec 包含系统 ID、task_hash、完整 system_hash、冻结 paths_hash、工况集合、指标集合及分配策略版本。OperatingCondition 明确 frequency_hz、离散 control_state、scan_deg 与材料/制造 corner_revision，不能只提供一个中心频率掩盖状态缺失。

MetricRequirement 保存 hard/soft、端口范围、定义及归一口径。LocalAllocation 绑定 requirement_id、module_id、完整 module_hash、condition_id、上界、单位和局部定义。AllocationRevision 保存 parent_hash、独立修订号、逐指标/工况预留、原因和证据引用；初版无父节点，后续必须指向前版身份。系统预算对象冻结，协商只创建新局部分配。

这些是 Python 不可变契约，可通过 dataclasses.asdict 导出；本轮没有承诺接受用户粘贴稿的简略 JSON 为正式运行输入。未知指标、非有限数、错误单位/方向、重复工况、漏路径/漏分配、旧模块哈希与错误任务身份都不放行。

## 4. 路径传播及非平均分配

trace_signal_paths 接受显式 `(入口,出口)` 流规则、源端与指定终点。无源 RF 端口的 input/output 名字不是一般方向证明；只有已知拓扑规则或调用者显式流合同允许前向预算追踪。路径计数、跳数和展开数均有上限；含重复模块的反馈路径不作为可加合同，需改用完整网络模型。

planning_bridge 对上一版的 equal_divider、phase、routing、via/aperture 和 radiator 类型契约提供受限映射。4×4 架构生成 16 条源到馈点的路径，每条包含 4 个功分器、1 个移相器、1 个过渡以及具体路由。到达 radiator.in 即停止，不把天线辐射损耗记入馈电链路额外插损。

初始分配需要调用者明确给出每个实例的工程权重及局部指标定义，没有偷偷套一个平均模块列表。当前确定性基线为：

\[
b_{i,c}=(L_{max}-r_c)\frac{w_i}{\max_p\sum_{j\in p}w_j}.
\]

这样每条已冻结路径的合同与预留之和均不超过系统界；共享模块在同工况只有一个合同。它是保守可行分配，短路径可能保留额外裕量，不宣称最小成本或全局最优。相位绝对误差界可用相同结构；隔离、方向图和几何不使用这条可加公式。

check_allocation 同时核对完整路径哈希、所有适用工况、端口范围、模块身份、单位和显式预留。结果最多为 PLANNING_FEASIBLE，不产生系统 PASS。soft 超界单列，hard 超界阻止合同提交。

## 5. 多端口网络 Integration Evaluator

`network_compose.py` 仅在调用求解时加载 NumPy，使用项目已有 engineering 依赖；不改变标准库指标核心。输入每个物理实例的 NetworkModel 和完整复数 NetworkSample。

NetworkModel 绑定模块身份、完整端口顺序和 PortSpec、所有频率/离散码/扫描/制造工况、求解配置、来源类别及证据引用。真实 circuit/hfss 类来源必须给可读取源文件及 SHA256，求解前核对内容；哈希一致只证明文件未改变，不证明物理设置正确或收敛。合成源明确标 synthetic。

首批函数不会自动解析该源文件并将其 S 参数逐点核对到传入矩阵；这一步仍由后续真实导出适配器负责。因此仅填写 circuit/hfss 来源标签和文件路径，不能建立可信物理证据或解除独立验收要求。

首批限定同一有序离散工况网格、正实常数参考阻抗、兼容 power wave 和已对齐模式/参考面；不自动插值、重归一化或去嵌入。每个叶模块恰好一个完整网络，缺项或端口次序不同拒绝。局部完整矩阵最大奇异值超过无源界时拒绝；该检查不是完整的仿真可信性认证。

对内部端口设置 `a_i=C b_i`，每条显式直接边在 C 中互相交换行波；显式匹配终端的入射波为 0。求解：

\[
(I-S_{ii}C)b_i=S_{ie}a_e,
\qquad S_{eff}=S_{ee}+S_{ei}C(I-S_{ii}C)^{-1}S_{ie}.
\]

实现使用 numpy.linalg.solve，不显式求逆；检查条件数和方程残差，奇异/病态不采用伪逆回退。还输出从外端口入射波到每个内部端口 a/b 的传递算子，因此可计算实际负载下的阵元入射激励和净输入功率。

分离模块模型缺少已声明共享地/近场耦合时，默认阻断求解。当前不能把一个联合 EM 网络自动替换为多个实例的等效块，需后续建立精确区域所有权、外部切面和模型替换契约；不能靠将 evidence_kind 写成 hfss 绕过该缺口。

## 6. 系统指标、量化和场

外端口响应以指定输入端单位入射、其他外端口匹配为前提，输出：理想功率份额扣除后的每路 extra loss、输入反射幅度、明确 `(to,from)` 端口的隔离，以及相对离散目标激励的幅相误差。均分 1→16 的 −12.0412 dB 是理想分配，不能算成额外耗散。

相位归一采用“圆周最短覆盖弧的中心”，得到去共同相位后的 minimax 附加误差；幅度采用 log 比值最小/最大值中点作为共同幅度参考，分别输出 common_path_loss 与 max_relative_amplitude_error。该共同损耗是冻结归一约定下的诊断量，不等同任意非均匀网络的总耗散。零/近零激励不制造相位值，返回 UNKNOWN。

目标相位可以逐 condition_id 给出，必须对应理想离散状态。2-bit 的步进为 90°、最近邻最坏量化误差为 45°；它与“附加误差 <=12°”是不同合同，不能相互扣除后假定波束合格。

evaluate_internal_excitation 使用已加载网络的实际 a/b，明确区分 `|a|²` 与 `|a|²−|b|²`。前者可用于同归一 embedded fields 合成；后者为端口净交付功率，不是辐射效率或实现增益。此路径不会将内部天线馈点假装成外部匹配端口。

embedded field 函数仅对调用者已核对共同坐标、相位、终端和单位入射归一的复数场求线性和；要求字段已经包含安装位置相位，不重复乘位置相因子。本轮没有从 HFSS 导出 embedded fields，也没有实现完整 SLL/实现增益/指向误差验收；相应系统检查保持 UNKNOWN。

evaluate_system_constraints 检查冻结系统/任务/工况和数值阈值，结果可为 NUMERIC_FAIL、UNKNOWN 或 SAMPLED_NUMERIC_PASS_REQUIRES_VALIDATION。validity_status 仍为 UNKNOWN、independent_acceptance_status 仍为 NOT_RUN，不能升级 VERIFIED_PASS。

## 7. 预算协商、Pareto 与灵敏度

negotiate_transfer 逐工况核对 donor/receiver 的 LocalObservation：预算哈希、模块版本、单位、局部定义和有效性必须对应。同一模块只给中心频率或最好相位码时证据不足，不允许转移。

示例原合同为 feed/phase/transition/routing/reserve = 0.60/0.80/0.15/0.20/0.25 dB，总计 2.00。若完整适用工况中 phase 实际为 0.62、transition 为 0.27，可提议转移 0.12：phase=0.68、transition=0.27，总合同和预留均保持不变。该示例使用合成观测，未声称本地 HFSS 得到这些数字。

同路径转移不一定影响路径总额，但 donor 与 receiver 位于不同分支时不能照搬。新版本必须重验**所有**实际路径；另一个分支超限就拒绝，不能凭全模块预算总和不变放行。成功仅返回 PROPOSED_REQUIRES_SYSTEM_VERIFICATION，需重新计算幅度不平衡、相位和网络互载。

Pareto 工具只对相同 context_hash、带证据引用且完整有限的目标数据求最小化非支配集合；它不自动验证局部物理可行性，也不进行真实局部参数搜索。候选仍需独立 validity/DFM/参数域门禁。

finite_difference 对相同受控上下文和证据下的连续参数扰动估计已定义约束残差的局部导数；不对离散拓扑或 2-bit 码求连续导数。零步长、无证据或上下文改变时返回 UNKNOWN；未提供噪声模型时不声称导数显著性和全局单调性。

协调路由优先补足无效/未知证据，然后选择预算协商、局部修复或架构重规划，预算耗尽则停止。不存在本轮已可自主执行的无限优化循环、资源租约恢复或闭合测试反馈重用。

## 8. 几何检查

GeometryEnvelope 是带层号、位置、宽高、clearance 和 occupied/keepout 的轴对齐矩形。检查扩张后板框及同层重叠，不以总面积代替可布局性；不同层或明确允许的重叠例外单独处理。

这只是声明包络检查，不是自动放置布线、旋转优化、多边形碰撞、过孔避空、接地围栏或厂家 DFM。真实几何 region 所有权、参数与原生 CAD 仍须执行既有工程门禁。

## 9. 运行与本轮数值验证

安装项目既有依赖 `python -m pip install -e '.[dev,engineering]'`，选择实际 Python 后：

```powershell
python -m tools.agent.cooptimization_demo --output my_synthetic_coordination.json
python -m pytest tests/test_cooptimization.py tests/test_system_planner.py tests/test_system_graph.py -q
```

输出必须是已有目录下的新文件，不覆盖输入和原始证据。示例是四个等效两端口组成的合成链路，不是 4×4 天线仿真；覆盖 3 个频点 × 4 个离散码、单 broadside/nominal 工况。它不覆盖 ±30° 扫描及制造公差，因此不能成为用户整机任务验收。

本轮已验证：

- 匹配复数链路与传输乘积一致；合成链路额外损耗 1.69 dB。
- 失配两端口与含多次反射的解析关系一致，区别于简单 S21 乘积。
- 等幅并行路径相位翻转导致相长/相消，不能用 dB 相加替代。
- 命名多端口隔离计算、内部负载反射与净功率相互一致。
- 过期模型、端口顺序、工况缺失、坏证据哈希、有源矩阵、奇异连接、未建模耦合均不放行。
- 全工况预算转移可生成新版本；跨分支路径超限必须拒绝。
- 相位跨 ±180°、共同相位/幅度、零激励、同层/跨层包络及任务决策均有回归。

详细测试计数、原始 JUnit、示例与文件哈希见 `audit/cooptimization_v032/`。

## 10. 引用核对与后续实施

用户建议的工具定位与官方资料相符：[scikit-rf Circuit](https://scikit-rf.readthedocs.io/en/latest/tutorials/Circuit.html)支持多端口任意拓扑和复数响应；本项目当前是受限、独立编写的消元器，不声称拥有该库所有不等阻抗、任意节点连接能力。

[SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)提供连续受约束优化及有限差分配置，不保证这个混合离散、非凸、昂贵问题的全局最优。[OpenMDAO EQConstraintComp](https://openmdao.org/newdocs/versions/latest/features/building_blocks/components/eq_constraint_comp.html)提供一致性等式组件，不能仅凭一个组件示例就宣称本项目完成 IDF 协同优化。本轮未引入 SciPy/OpenMDAO 新依赖，也未复制第三方实现。

原文“HFSS 官方文档”未给具体页面，此处不把它当成已逐句核对的引文；有限阵列 embedded-pattern 适用性及前提沿此前已核对的[官方阵列示例](https://www.mathworks.com/help/phased/ug/modeling-mutual-coupling-in-large-arrays-using-embedded-element-pattern.html)处理。上述网页在 2026-10-29 查询，不是外部算法的实验复现。

下一步为真实 ADS/HFSS 导出适配、联合域等效块契约、真实局部候选与效用/成本模型，以及隔离验收接线；随后才开展 Fixed Allocation、Greedy Local、Deterministic Co-Optimization、Agent+PVDA 的等预算配对实验。新增引擎已能回答“这次合同转移在已声明模型和路径内是否可行”，不能声称已证明复杂相控阵物理上可制造、可扫描或已达标。
