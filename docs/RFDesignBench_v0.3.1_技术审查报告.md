# RFDesignBench v0.3 技术审查报告

日期：2026-10-29。审查对象为根目录 `RFDesignBench_v0.3_架构审查与层级设计扩展.md`，并对照 v0.2、PVDA 契约与本地代码。原建议稿保留原样；本报告修正已落实到统一 v0.3.1 设计稿。此次只核对关键公式、公开元数据/摘要、官方工程文档和可执行契约，不是对全部论文实验的独立复现或完整文献综述。

## 1. 结论

v0.3 的层级、连接、耦合三图及接口实体化方向可采纳；它补足了 v0.2 对系统组合的描述。但需先修正调度环、参考面语义、证据失效范围、分数适用性和引用定位。相控阵整机闭环仍属后续能力，不能由单器件历史 PASS 或本轮静态验证外推。

## 2. 技术问题与修正

| 级别 | 原位置 | 问题 | v0.3.1 修正 |
| --- | --- | --- | --- |
| P0 | §5 伪代码 | 同步循环未确保所有依赖完成，即可能集成；耦合图有环，普通 DAG ready_nodes 不能直接工作 | 装配树、执行 DAG、物理耦合图分别维护；联合求解域作为一个任务，循环迭代需冻结输入及收敛/预算停止条件 |
| P0 | §4.1 身份 | 新邻域、移除边或耦合域的旧依赖可能被遗漏；字符串版本不能自动捕捉真实几何变化 | 比较旧/新图并取依赖并集闭包；全局叠层/任务/构建器改变全部失效；上下文改变必须显式升级 revision |
| P0 | §2.1/§10 | 直接连接参考面不一致时不能靠“声明有过孔”放行；原测试把输入接输出的标签当作普遍方向规则 | 直接边只连接已对齐端口；过渡是有自身端口的物理模块；角色只作使用语义，不作单向传播假设 |
| P1 | §4 JSON | `feed_1to4` 四输出只列一个，未给出完整端口定义、其余连接和终端；示例不应被当作可验收任务 | 新增严格且完整的合成示例，每个端口恰有一个连接、外露或匹配终端；不使用缺省物理字段 |
| P1 | §6.1 PVS | 适用集合 A 未确定或为空时，覆盖率和上下界的分母不成立；该区间不是置信区间 | 未知适用性或空集合返回 null；区间仅为固定适用项及分数在 [0,1] 时的代数界，不替换旧 PVS |
| P1 | §3.2 预算 | 灵敏度×不确定性/成本可作为选择效用，但不是有保证的最优资源分配；B_i 的资源单位未定义 | 明确预算单位、预留验收资源；按冻结启发式选择下一试验，对实际求解成本对账 |
| P1 | §3.3 阵列 | 对有限小阵列，一个中心 embedded pattern 不足以替代所有阵元；功率归一和零激励需明确 | 逐阵元/经过验证的对称类复数场、共同坐标和相位参考；零或近零激励不算比值；另算总反射功率 |
| P1 | §7.1 私有门限 | 任务硬指标不可被任意隐藏门限替换，否则公开目标和验收目标不一致 | 隐藏的是已公布评价域内的频点/工况及故障标签；硬门限公开冻结，私有采样协议预注册 |
| P1 | §8 消融 | 去掉依赖失效或接口检查会制造已知不安全结果；不能直接将其用于平台正式验收 | 只在隔离实验中禁用研究机制；所有方法仍经过相同外部验收，不把不安全报告当成功 |
| P2 | §10 目录 | 多个新模块一次建设成本过大，且图的职责会重叠 | 首批只落地不可变契约、静态验证、版本失效索引和 CLI；网络求解、阵列场与调度后续实现 |

区域所有权检查只能识别显式 region ID 的重复，不能证明真实 CAD 没有空间重叠；引用同一 reference_plane 标签也不能证明去嵌入操作正确。正式求解需要原生几何、端口与后处理证据。这些边界在新代码和报告中明确保留。

## 3. 公式核对

### 3.1 网络连接消元：代数正确，须满足前提

从 `b_i = S_ie a_e + S_ii a_i` 和 `a_i = C b_i` 得：

\[
(I-S_{ii}C)b_i=S_{ie}a_e,
\qquad S_{eff}=S_{ee}+S_{ei}C(I-S_{ii}C)^{-1}S_{ie}.
\]

因此原公式正确。也可写成 `S_ee + S_ei (I-C S_ii)^(-1) C S_ie`；两种次序不可随意交换。实现时解线性方程而非显式求逆，逐频点检查病态/奇异、端口排列、模式、波定义和频率支持域。不通过时返回无效或升级联合仿真，不能用伪逆静默制造“通过”。C 必须编码已建模连接；理想直接连接是匹配内部端口的置换，不凭空包含过孔寄生。

该核对是直接代数推导；本轮没有实现网络消元器，也未把原参考文献 14 当成该公式的原始来源。

### 3.2 主动反射：正确，但不是无源性判据

`Gamma_active,m = (S a)_m / a_m` 在同一功率波定义和非零入射激励下成立。某一端口主动反射模超过 1 可能来自其他端口耦入，不能直接判整个网络有源。总反射功率比用 `||Sa||² / ||a||²`；辐射效率和实现增益另需场及功率归一。输入激励来自带反射馈电网络时，必须求解馈电与阵列的互载，不可直接使用理想权重代替实际 a。

### 3.3 无源性容差：统一定义

功率波兼容、完整矩阵等条件下 `sigma_max(S) <= 1`。原 v0.3 用 `sigma_max <= 1+eps`，旧 PVDA 使用 `sigma_max² <= 1+eps_p`；二者容差不是相同数值。若转换，`eps_p=(1+eps)²-1`。新研究默认沿用已有平方奇异值残差语义，标定前不引入数值阈值。

### 3.4 PVS 区间与信息增益

在 A 固定、K/U 对 A 不交且完备、w 非负且总权重为正、未知 q 位于 [0,1] 时，原 PVS_L/U 是合法代数界。它不是统计置信区间或有效概率，不能与旧指数和评分直接比较。出现未知适用性时，不能只从分母删除困难项。信息增益/成本目标在有校准概率预测时可研究；当前可执行方案只采用预注册的预测区分度与成本，不伪造概率。

## 4. 引用逐项核查

核查日期为 2026-10-29。网页可访问及摘要吻合不表示已验证作者全部性能声明；未锁定 commit 的 GitHub 页面是动态信息。下表覆盖原文 §11 的全部 14 项，另核对投稿日期。

| 原编号 | 核查范围与结果 | 证据 |
| --- | --- | --- |
| 1 rfauto | 仓库 README 确有确定性物理、求解器编排和门禁描述，并声明 GPL-3.0；功能数量为作者声明，本轮不复现 | [作者仓库](https://github.com/geer1895/rfauto) |
| 2 RF-Agent | arXiv 摘要支持教材 QTSA、SFT/RAG 与选择题评测定位；数据许可明确排除第三方版权内容 | [摘要](https://arxiv.org/abs/2607.18772)、[数据许可](https://github.com/Nina-nina123/RF-Agent/blob/main/LICENSE-DATASET) |
| 3 RFChipAgent | 标题和摘要吻合，覆盖 RFIC 多 Agent、拓扑、TPE/CMA-ES 和仿真数据库；摘要的 signoff 声明不视为本轮验证 | [作者预印本](https://arxiv.org/abs/2610.10858) |
| 4 Prompt to Prototype | 摘要明确 GNSS 天线/SAW/LNA 板级工作流及 CST/ADS/KiCad；不能由摘要推断其所有设计和实测均自主完成 | [作者预印本](https://arxiv.org/abs/2608.31006) |
| 5 BuildArena | PMLR 页面确认 ICML 2026、题名和物理交互构建评测 | [正式论文页](https://proceedings.mlr.press/v306/xia26d.html) |
| 6 Physics-in-the-Loop | IJCAI 正式页面确认题名、页码与物理工具驱动 CAD 闭环定位 | [正式论文页](https://ijcai.org/proceedings/2026/714) |
| 7 gdsfactory | 官方仓库存在，适合参数化组件工程参考；层级/端口具体 API 需实施时锁版本，非 RF 求解证明 | [官方仓库](https://github.com/gdsfactory/gdsfactory) |
| 8 PyAEDT | 官方仓库确认 AEDT Python 客户端；当前项目固定版本与上游最新版分开 | [官方仓库](https://github.com/ansys/pyaedt) |
| 9 Dynamic Links | 官方 2026 R1 文档支持多求解器协同仿真描述；未承诺跨切面强耦合自动精确 | [官方文档](https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v261/en/Subsystems/HFSS3DLayout/Content/Circuit/DynamicLinksandSolverOnDemand.htm) |
| 10 De-embedding | 官方文档明确去嵌入改变参考面、重归一化改变参考阻抗，并可影响网络参数/场 | [官方文档](https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v261/en/Subsystems/HFSS/Content/HFSS/PortPostProcessingTabModalSolutions.htm) |
| 11 Embedded pattern | 官方示例支持邻域改变阵元方向图；单中心模式近似有大阵列/边缘可忽略前提，小阵列不可无条件套用 | [官方示例](https://www.mathworks.com/help/phased/ug/modeling-mutual-coupling-in-large-arrays-using-embedded-element-pattern.html) |
| 12 Active reflection | IEEE 直链抓取失败；作者所在大学仓储确认完整题名、2022 年、TAP 70(12):11707–11717 及摘要定位 | [机构作者仓储](https://wrexham.repository.guildhe.ac.uk/id/eprint/18034/) |
| 13 DSM | DOI 对应 LED SiP 多学科耦合分解，不是名为 Design Structure Matrix for Coupled Systems 的通用理论论文；可作为工程案例参考 | [出版社原文页](https://link.springer.com/article/10.1007/s00158-016-1397-2) |
| 14 Redheffer | DOI 对应 *Systematic procedure to avoid unintended polarity mismatch in the cascade connection of multiport devices with symmetric feeding lines*；应改题名并仅支持模态/极性匹配论述。出版社抓取被阻，作者机构收录与作者稿可定位 | [作者机构条目](https://iteam.webs.upv.es/?publication=systematic-procedure-to-avoid-unintended-polarity-mismatch-in-the-cascade-connection-of-multiport-devices-with-symmetric-feeding-lines-3)、[作者机构稿](https://ruidera.uclm.es/server/api/core/bitstreams/d84ee206-d8f8-44f9-9297-fb2b37107932/content) |

NAACL 2027 SRW 官方页面确认导师申请 2026-11-16、投稿 2027-01-11；长稿 8 页、短稿 4 页，参考文献和附录另计。截止时间采用 AoE；这些属于当前核查的投稿信息，不成为平台冻结配置。[官方 CFP](https://2027.naacl.org/calls/srw/)

## 5. 工程可行性与本轮范围

首批标准库代码可以在无许可证条件下验证图身份、端口覆盖、接口所有权和失效闭包；这部分已实现，详见 [实现说明](HIERARCHY.md)。后续主要风险在于参考面转换、强耦合区域选择、真实原生模型抽取、场/端口统一归一和整机求解成本。它们不能靠图 schema 或提示词消除。

建议实施顺序为：严格契约与合成测试 → 可分离网络消元及独立电路对照 → 真实过孔局部 EM 与多端口导出 → 双模块集成 → 2×2 有限阵列 → 层级 PVDA 配对实验。4×4、热/偏置和主动 T/R 暂属扩展，不承诺与当前线性无源模型共用同一有效性判据。
