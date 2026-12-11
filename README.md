<div align="center">

# SimRF-Agent

**一套让大模型老老实实按射频工程规矩干活的开源工具集**

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Node.js](https://img.shields.io/badge/Node.js-%E2%89%A520-339933?logo=nodedotjs&logoColor=white)](rf_agent/integrations/dsh/rf-agent.mjs)
[![DSH & MCP](https://img.shields.io/badge/Integrations-DSH%20%7C%20MCP%20%7C%20CLI-0A7EA4)](DSH_INSTALL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[快速上手](#快速上手) · [工具一览](#工具与器件范围) · [DSH / MCP 安装](DSH_INSTALL.md) · [工程规范](AGENTS.md) · [提 Issue 反馈](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

</div>

---

> [!NOTE]
> 这套代码是从我们日常射频研发工作流里整理出来的早期开源工具包，**目前还远谈不上完善**——很多边界场景、器件模板和文档都在边用边打磨。欢迎同行试用，**如果发现 Bug、觉得哪块物理逻辑不够合理，或者想加新器件/求解器，直接提 [Issue](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 或 PR，看到都会认真看和改。**

## 核心特点

- **全波仿真是唯一判据**：公式综合和代理模型只用来筛候选（会显式标注「未经 HFSS 验证」），最终只认 `.aedt` 与 `.sNp` 原档。
- **先体检、再诊断、最后求解**：用零成本物理降维与三层门禁先定位原因，提出可证伪假设，再在严格预算内跑 HFSS，避免盲目扫参。
- **即插即用**：封装成 **27 个确定性工具**，可接入 DSH Desktop、DSH CLI、标准 stdio MCP 客户端，或直接命令行独立运行。

## 系统架构

<div align="center">
  <img src="docs/assets/architecture.svg" alt="SimRF-Agent 闭环工具架构" width="100%" />
</div>

<p align="center"><sub>上层宿主发起请求 → 调度层校验入参并隔离预算 → M1–M4 闭环完成体检/诊断/建模 → 驱动 HFSS 求解并把全波真值送回核验。</sub></p>

## 快速上手

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"   # 纯离线计算与单测无需 HFSS
# pip install -e ".[hfss]"            # 若需驱动本机 Ansys HFSS 2026.1
```

| 接入方式 | 适合场景 | 启动方式 |
| --- | --- | --- |
| **DSH Desktop** | 桌面端交互设计与面板审核 | `python -m rf_agent.integrations.dsh.pack_desktop` 后双击 [RF-Agent-UI.cmd](RF-Agent-UI.cmd) |
| **DSH CLI** | 自动化流程与工具白名单隔离 | 加载 [rf-agent.patch.yml](rf_agent/integrations/dsh/rf-agent.patch.yml)（详见 [DSH_INSTALL.md](DSH_INSTALL.md)） |
| **stdio MCP** | 接入第三方 `mcpServers` 客户端 | 调用根目录 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd) |
| **独立 CLI** | 不接外部模型，直接跑工具 | `.\RF-Agent.cmd tools list` / `.\RF-Agent.cmd size --device wilkinson` |

> **Windows 跑 HFSS 提示**：请把 `RF_SOLVER_WORK_DIR` 设为纯英文短路径（如 `C:\hfss_work\rfa`）避开 260 字符或中文路径坑；开启写权限需额外配置 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET`，完整环境变量说明见 [DSH_INSTALL.md](DSH_INSTALL.md)。

## 工具与器件范围

| 工具分组 | 作用 | 代表工具 |
| --- | --- | --- |
| **M1 门禁与降维** | S 参数体检、远场提取、SVD / 特征模 / 群时延分析 | `rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card` |
| **M2/M3 诊断与审计** | Predict-Then-Test 因果诊断、证据溯源与可实现性预检 | `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit` |
| **M4 建模与队列** | 候选综合、0.1 mm 栅格校验、分阶段交接与异步作业查询 | `rf_size_device`, `rf_validate_geometry`, `rf_stage_handoff`, `rf_job_status` |
| **知识库与耦合辅助** | L1–L4 只读方法卡/案例检索与双电桥耦合分析 | `rf_query_knowledge`, `rf_find_cases`, `rf_dual_hybrid_coverage` |

<details>
<summary>展开查看全部 27 项工具速查</summary>

`rf_m1_validity_gate` · `rf_m1_physics_reduce` · `rf_tier1_card` · `rf_radiation_brief` · `rf_frequency_scaling` · `rf_m2_diagnose` · `rf_task_decompose_plan_loop` · `rf_m3_eval_audit` · `rf_m3_coopt_propose` · `rf_m4_realizability_gate` · `rf_m4_list_devices` · `rf_list_devices` · `rf_design_turn` · `rf_size_device` · `rf_synthesize_geometry` · `rf_validate_geometry` · `rf_list_runs` · `rf_get_run` · `rf_job_status` · `rf_stage_status` · `rf_stage_handoff` · `rf_dual_hybrid_coverage` · `rf_dual_hybrid_feedback` · `rf_plan_tandem_coupon` · `rf_query_knowledge` · `rf_find_cases` · `rf_get_case`

</details>

- **基础无源器件**：分支线电桥、二路/一分四 Wilkinson 功分器、180° 环形电桥、四分之一波变换器、单支节匹配等。
- **参数化进阶模板**：宽带多节功分器、4×4 Butler 矩阵、毫米波 SIW 滤波器/耦合器、圆极化堆叠微带天线及波导滤波器等（详细列表可运行 `.\RF-Agent.cmd devices` 或调用 `rf_m4_list_devices` 查看）。

## 本地离线自检

```powershell
pytest -q                                                                                     # 核心工具、物理降维与门禁单测
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs  # DSH 白名单过滤测试
.\RF-Agent.cmd tools list                                                                     # 应正常导出 27 项工具 Schema
```

## 当前局限与反馈

1. **平台与求解器较局限**：当前主要在 **Windows + Ansys HFSS 2026.1 (`pyaedt==1.9.0`)** 下验证，Linux 和开源 EM 求解器（如 openEMS）尚未完整适配。
2. **模板覆盖有限**：仍以常见微带无源器件、部分 SIW/波导和天线单元为主，复杂三维封装与大型有源相控阵还在持续补齐。
3. **接口仍在迭代**：部分早期模块命名和文档还在整理，欢迎随时在 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 吐槽或提 PR。

---

基于 [MIT License](LICENSE) 开源 · 详尽工程红线见 [AGENTS.md](AGENTS.md)
