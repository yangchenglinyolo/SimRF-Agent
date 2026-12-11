<div align="center">

# SimRF-Agent

**让大模型老老实实按射频工程规矩干活：一套连接 AI Agent 与全波电磁仿真的开源工具集**

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A520-339933?logo=nodedotjs&logoColor=white)](rf_agent/integrations/dsh/rf-agent.mjs)
[![DSH & MCP](https://img.shields.io/badge/Integrations-DSH%20%7C%20MCP%20%7C%20CLI-0A7EA4)](DSH_INSTALL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[快速开始](#快速上手) · [工具一览](#核心工具箱) · [DSH / MCP 安装指南](DSH_INSTALL.md) · [核心工程红线](AGENTS.md) · [提 Issue 反馈](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

</div>

---

> [!NOTE]
> **写在前面（项目现状与欢迎反馈）**：  
> 这个仓库是我们从日常射频研发工作流里整理出来的开源工具包，**目前还远谈不上完善**——很多边缘场景还没覆盖到，部分器件模板、接口字段和文档也还在边用边改。  
> 之所以先开源出来，是希望能给同样在折腾 **AI + 射频/微波/EM 仿真** 的朋友提供一个可运行的起点。如果你在使用中碰到任何 Bug、觉得哪个物理诊断逻辑写得不合理、或者希望支持哪类新器件/新求解器，**非常欢迎直接到 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 留言或提 PR**，看到都会认真回复和改进。

---

## 一、 为什么写这套工具？

用过通用大模型直接辅助设计微带电路或天线的人，大概都遇到过这几个头疼的问题：

- **喜欢“编”性能指标**：拿几个理想传输线公式算个线宽线长，就敢在总结里写“回波损耗 < −20 dB，已达标”，其实连仿真都没跑。
- **改参数全靠猜**：仿真没过就开始随机乱扫参，既不看端口失配发生在哪个频段，也不检查是铜皮没搭接好还是谐振点偏了，白白烧掉大量 HFSS 求解时间。
- **容易把模型建坏**：端口积分线画反、RLC 电阻片和微带线只挨着一条棱边、或者在带中文的路径下直接跑 AEDT 导致静默报错。

**SimRF-Agent** 做的事情很朴素——把繁琐但必须讲规矩的射频工程动作封装成 **27 个确定性工具**，立下几条硬规矩：

1. **HFSS 全波结果是唯一判据**：电路计算、公式综合、代理模型统统只能用来“筛候选”，结果里必须写明「未经 HFSS 验证」；最终认账只认 `.aedt` 工程和 `.sNp` Touchstone 原档。
2. **先体检、再诊断、最后才动求解器**：用零成本的门禁和物理降维工具先把问题定位清楚（到底是什么地方没过、物理上合不合理），提出可证伪的假设，再在严格预算内提交 HFSS 求解。
3. **从简单到复杂分步走**：鼓励自底向上构建（例如先校对单根 50 Ω 线提取真实特征阻抗与等效介电常数，再拼核心单元和带端口结构），少走弯路。

---

## 二、 系统架构

<div align="center">
  <img src="docs/assets/architecture.svg" alt="SimRF-Agent 仿真驱动的射频工具闭环架构" width="100%" />
</div>

整个工作流分成四层：**上层宿主**（DSH Desktop、DSH CLI、标准 stdio MCP 或独立命令行）负责对话与调度；**中间调度层**负责校验入参并卡死读写权限与求解预算；**M1–M4 闭环引擎**分别承担门禁与物理降维、因果假设诊断、审计与协同建议、以及参数化建模；**底层异步队列**驱动本机 Ansys HFSS 2026.1 / PyAEDT 1.9.0，并在每次求解结束后把真实数据送回 M1 做新一轮核验。

---

## 三、 快速上手

### 1. 环境准备

- **Python ≥ 3.10**（必需）
- **Node.js ≥ 20**（使用 DSH 原生插件或跑插件测试时需要）
- **Ansys HFSS 2026.1 + PyAEDT 1.9.0**（可选）：**如果只想离线做尺寸候选计算、跑 S 参数体检、做物理降维与门禁审计，不需要本机安装 HFSS。**

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装基础依赖、测试与工程计算包
pip install -e ".[dev,engineering]"

# 可选：如果本机装有 HFSS 2026.1 并需要提交真实 3D 求解
# pip install -e ".[hfss]"
```

### 2. 四种使用方式

| 使用方式 | 适用场景 | 怎么启动 |
| --- | --- | --- |
| **DSH Desktop** | 带图形界面的日常交互设计、工作台面板查看 | 先运行 `python -m rf_agent.integrations.dsh.pack_desktop`，再双击 `RF-Agent-UI.cmd`（详见 [DSH_INSTALL.md](DSH_INSTALL.md)） |
| **DSH CLI (Headless)** | 自动化流水线、受控评测或工具白名单隔离 | 挂载 `rf_agent/integrations/dsh/rf-agent.patch.yml`（支持 `RF_BLIND_ALLOWED_TOOLS` 白名单） |
| **标准 stdio MCP** | 接入任何支持 `mcpServers` 的第三方 Agent 客户端 | 调用根目录 `RF-Agent-MCP.cmd` |
| **独立 CLI / Web 工作台** | 不接外部大模型，直接跑命令行工具或本地浏览器界面 | 运行 `.\RF-Agent.cmd tools list` / `.\RF-Agent.cmd size` / `.\launch_RFStudio.cmd` |

常用独立命令行示例：

```powershell
# 查看工具目录和当前支持的基础器件
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 估算候选几何尺寸（输出会明确标注「电路级预测，未经 HFSS 验证」）
.\RF-Agent.cmd size --device wilkinson
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"

# 生成可直接粘贴到 MCP 客户端的 mcpServers JSON 配置
@{mcpServers=@{rf=@{command='cmd.exe';args=@('/d','/c','call',(Resolve-Path '.\RF-Agent-MCP.cmd').Path)}}} | ConvertTo-Json -Depth 6
```

> **Windows 跑 HFSS 必看**：请务必把环境变量 `RF_SOLVER_WORK_DIR` 设成**纯英文、不带空格的短路径**（例如 `C:\hfss_work\rfa`），避开 Windows 260 字符路径限制和中文目录导致的 AEDT 报错；如果需要允许 Agent 提交求解，再额外配置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET`（预算上限）。详细配置项都在 [DSH_INSTALL.md](DSH_INSTALL.md)。

---

## 四、 核心工具箱

目前一共开放了 **27 项确定性工具**，按工程阶段分成 4 组（只读工具零求解成本，写入/求解工具默认关闭，必须显式授权作用域与预算才会放行）：

| 工具分组 | 主要解决什么问题 | 代表工具 |
| --- | --- | --- |
| **M1 门禁与物理降维** | S 参数体检、远场波束提取，把有效性/物理一致性/指标分开判，并用 SVD、特征模、群时延等数学工具找根因 | `rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling` |
| **M2/M3 诊断、规划与审计** | 逼着模型先写物理假设和预期变化再做试验；审查修改声明是否有 `.aedt`/`.sNp` 证据，求解前做可实现性预检 | `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate` |
| **M4 建模、分阶段与作业** | 候选综合、0.1 mm 栅格和 IR 几何静态校验、自底向上分阶段交接、以及异步 HFSS 队列查询 | `rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_stage_status`, `rf_stage_handoff`, `rf_job_status` |
| **知识库与耦合分析** | 检索离线 L1–L4 射频方法卡片与修复案例（只读参考，不替代仿真），以及双电桥/串联耦合辅助分析 | `rf_query_knowledge`, `rf_find_cases`, `rf_get_case`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon` |

<details>
<summary><b>展开查看全部 27 项工具名称速查</b></summary>

1. `rf_m1_validity_gate` — 三层失效理解门禁（模型有效性 / 物理一致性 / 指标达标）
2. `rf_m1_physics_reduce` — 零成本第一性原理物理降维（SVD、特征模、群时延、Bode-Fano 等）
3. `rf_tier1_card` — 求解后默认零成本体检卡（无源性、互易性、连续匹配带宽）
4. `rf_radiation_brief` — 远场 CSV 单频点方向图摘要（-3/-10 dB 波束宽度与偏斜）
5. `rf_frequency_scaling` — 受约束的麦克斯韦频率缩放估算
6. `rf_m2_diagnose` — Predict-Then-Test 因果诊断闭环
7. `rf_task_decompose_plan_loop` — 零成本任务分解与预算状态机
8. `rf_m3_eval_audit` — 原子因果声明与证据溯源审计
9. `rf_m3_coopt_propose` — 快速协同优化候选建议器
10. `rf_m4_realizability_gate` — 求解前 L4 可实现性建议门禁
11. `rf_m4_list_devices` — 查询参数化复杂/毫米波器件模板目录
12. `rf_list_devices` — 查询基础微带/传输线器件族与端口定义
13. `rf_design_turn` — 自然语言设计轮次入口与规格归并
14. `rf_size_device` — 器件候选尺寸计算（自然语言路由或显式参数）
15. `rf_synthesize_geometry` — 基于参考工程反算 0.1 mm 栅格候选几何
16. `rf_validate_geometry` — 提交求解前的 Geometry IR 静态校验
17. `rf_list_runs` — 列出当前会话可见器件的运行归档
18. `rf_get_run` — 读取指定 Run 的实测结果与全带判定
19. `rf_job_status` — 查询异步 HFSS 作业队列状态
20. `rf_stage_status` — 查询分阶段构建计划进度与阻塞门禁
21. `rf_stage_handoff` — 提取已通过阶段向下游交接的实测物理量
22. `rf_dual_hybrid_coverage` — 重放双电桥冻结指令表的相位覆盖与功率排序
23. `rf_dual_hybrid_feedback` — 双电桥与固定偏置耦合改型建议
24. `rf_plan_tandem_coupon` — 串联测试券双层折叠铜箔拓扑与间隙规划
25. `rf_query_knowledge` — 检索离线 L1–L4 物理知识卡片
26. `rf_find_cases` — 按拓扑/症状检索历史 L3 案例
27. `rf_get_case` — 读取案例详情与可重放干预记录

</details>

---

## 五、 当前支持的器件范围（持续扩充中）

现阶段工具内置的器件覆盖以下两类，更完整的参数与端口说明可以直接运行 `.\RF-Agent.cmd devices` 或调用 `rf_m4_list_devices` 查看：

- **常见平面无源基础器件**：90° 分支线电桥、二路 / 一分四 Wilkinson 功分器、180° 环形电桥、四分之一波阻抗变换器、开路单支节匹配网络等。
- **部分参数化进阶模板**：宽带多节功分器、平面 4×4 Butler 矩阵、毫米波 SIW 滤波器与耦合器、微带圆极化堆叠天线、以及若干多频带耦合器与波导滤波器模板。

---

## 六、 离线自检（无需 HFSS 许可证）

拉下代码装好依赖后，可以在根目录跑下面三条命令，确认工具接口、插件白名单过滤和核心单元测试都正常：

```powershell
# 1. 核心工具、物理降维、门禁与作业队列测试
pytest -q

# 2. DSH 插件工具白名单裁剪测试（需要 Node.js >= 20）
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs

# 3. CLI 工具目录发现（正常应导出 27 项工具）
.\RF-Agent.cmd tools list
```

---

## 七、 仓库里有什么

```text
SimRF-Agent/
├── rf_agent/          # 核心包：27 项工具实现、M1–M4 引擎、器件综合器、异步队列、DSH 插件与 Web 服务
├── src/emdesignarena/ # S 参数解析、指标计算与基础传输线计算库
├── tools/             # HFSS / ADS 求解器适配器、几何校验与 Studio 前后端
├── hub/rag/           # 离线物理知识卡片与方法库（只读检索用）
├── benchmarks/        # 通用器件任务卡与协议定义
├── phase0/, phase1/   # 底层 S 参数评测工具函数
├── validation/        # 独立 S 参数与指标交叉核验脚本
├── tests/             # 核心工具单元与回归测试
├── docs/              # 架构图、建模规范、检查清单、分阶段构建与 Studio 使用文档
├── .agents/           # 适配编码 Agent 的 RF-HFSS Skill
├── AGENTS.md          # 射频工程核心红线（HFSS 唯一判据、0.1 mm 栅格、路径/接触检查）
└── DSH_INSTALL.md     # DSH Desktop / DSH CLI / MCP 详细安装文档
```

---

## 八、 目前的不足与反馈方式

为了不误导大家，这里把当前版本已知的局限性直接摊开写清楚：

1. **平台与求解器绑定较重**：目前主要在 **Windows + Ansys HFSS 2026.1 (`pyaedt==1.9.0`)** 上验证，Linux 环境或开源 EM 求解器（如 openEMS）的适配还没有做完。
2. **器件覆盖仍有限**：内置的参数化建模模板主要围绕常用平面微带无源器件、部分 SIW/波导结构和少量天线单元，更复杂的三维封装、有源非线性电路或大型相控阵全阵自动建模仍在探索阶段。
3. **工具接口与文档仍在演化**：部分早期模块命名和历史文档还在整理中，少数提示词与校验阈值可能需要针对你自己的工艺叠层做微调。

**非常欢迎反馈！**  
不管你是发现了代码 Bug、对某个物理判据有不同看法、跑测试遇到环境坑，还是想提议增加新器件/新求解器支持，都请直接来 [GitHub Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 告诉我们，或者直接提交 Pull Request。

---

## 九、 开源协议

本项目代码基于 [MIT License](LICENSE) 开源；调用的第三方商业或开源工具（如 Ansys HFSS / PyAEDT、DSH Desktop 等）请遵守各自原厂许可协议。
