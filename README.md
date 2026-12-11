# SimRF-Agent

![Platform](https://img.shields.io/badge/platform-Windows-blue) ![HFSS](https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange) ![Python](https://img.shields.io/badge/python-3.10%2B-green) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[English](README_en.md) · **中文**

**让大模型调 HFSS 时少乱试、少乱下结论。** SimRF-Agent 是一组给大模型调用的射频工程工具。模型可以用它估算器件尺寸、检查仿真结果可不可信、提出物理假设并验证，在有限的 HFSS 求解次数内把失谐的设计调回来。支持任意标准 MCP 客户端和 DSH，也可以不接大模型，直接在命令行里用。

[30 秒了解](#30-秒了解) · [能做什么](#能做什么) · [5 分钟上手](#5-分钟上手不需要-hfss) · [接入大模型](#接入你的大模型) · [盲测结果](#盲测结果) · [工作原理](#工作原理) · [术语表](#术语表) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

---

## 30 秒了解

**问题**：大模型直接驱动电磁仿真时，常见三种错误：拿没收敛的结果下结论；看到指标不达标就随手改参数；把"教科书上说的"当成"这个设计里发生的"。每次 HFSS 求解都很贵，这样试几次预算就用完了。

**做法**：工具把调试拆成工程师的顺序——先判断这次仿真**可不可信**，再把一堆 S 参数压缩成几个能说明问题的物理量，然后要求模型**先写下假设和预期变化方向**再去改参数，最后核对每条结论确实来自 HFSS 求解文件。

**效果**：在 5 个器件任务 × 4 个模型（共 20 组配对）的测试里，每个任务最多新发起 3 次 HFSS 求解。启用工具后，全带达标从 **2/20（10%）提高到 14/20（70%）**，平均 PVS（0–1 的达标评分，见[术语表](#术语表)）从 **0.410 提高到 0.949**。样本量还小，详见[盲测结果](#盲测结果)。

![28 GHz SIW 带通滤波器修复回放](docs/assets/hfss_siw_repair_replay.gif)

*上图：28 GHz SIW 带通滤波器（`case_a`）的真实 HFSS 求解回放。初始设计已失谐（PVS 0.0022）；模型用工具定位频偏、调整腔体尺寸后，只新跑了 1 次 HFSS，中心频率回到 28.0 GHz，全部频段指标达标（PVS 1.000）。*

## 能做什么

| 你的环境 | 可以做 |
| --- | --- |
| **只有 Python**（不装 HFSS） | 估算器件候选尺寸（标注「未经 HFSS 验证」）；检查已有 Touchstone 结果是否可信；把 S 参数压缩成物理量；查阅调试知识库；跑全部离线测试 |
| **Python + Ansys HFSS 2026.1** | 以上全部，外加：让模型提交 HFSS 求解、读取结果、在预算内自动修正；命令行独立闭环建模与修正 |

> 所有电性能结论只认 HFSS 实际求解结果。解析公式和电路级估算只用来筛选候选，不能当作最终性能。

## 5 分钟上手（不需要 HFSS）

需要 Python 3.10+。如果要用 DSH 插件或跑插件测试，另需 Node.js 20+（使用内置 `node:test`，无需 `npm install`）。

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent
python -m venv .venv
# 若 PowerShell 提示执行策略拦截：Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"
```

然后试三条命令：

```powershell
# 1. 看有哪些工具和器件
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 2. 估算一个 3.5 GHz Wilkinson 功分器的尺寸（RO4350B：εr=3.66，厚 0.762 mm）
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json

# 3. 也可以直接用自然语言描述
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"
```

第 2、3 步不会启动 HFSS，输出的候选尺寸会标注「电路级预测，未经 HFSS 验证」。

**装了 HFSS 之后**（需要 `pip install -e ".[dev,engineering,hfss]"`，即 pyaedt==1.9.0）：

```powershell
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"   # 纯英文短路径，避开 Windows 260 字符限制
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2
```

`standalone` 的退出码：`0` 全带通过，`2` 已求解但未达标，`1` 执行出错。更多 CLI 用法（按工具名调用、后台排队）见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

## 接入你的大模型

### 方式一：任意标准 stdio MCP 客户端

把仓库根目录的 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd) 配进客户端：

```json
{
  "mcpServers": {
    "rf": {
      "command": "cmd.exe",
      "args": ["/d", "/c", "call", "<你的仓库路径>\\RF-Agent-MCP.cmd"],
      "env": {
        "RF_BACKEND_PYTHON": "<你的仓库路径>\\.venv\\Scripts\\python.exe",
        "RF_SOLVER_WORK_DIR": "C:\\hfss_work\\rfa",
        "RF_TOOL_WRITE_SCOPE": "study-01",
        "RF_TOOL_SOLVE_BUDGET": "6"
      }
    }
  }
}
```

**默认只读，不会启动求解。** 去掉 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 两项，模型就只能做分析和尺寸估算。加上后，模型才能提交 HFSS 求解，且总次数不超过预算。

| 环境变量 | 作用 | 示例 |
| --- | --- | --- |
| `RF_BACKEND_PYTHON` | 装好依赖（含 `pyaedt`）的 Python 路径 | `<仓库>\.venv\Scripts\python.exe` |
| `RF_SOLVER_WORK_DIR` | HFSS 临时工程目录，用纯英文短路径 | `C:\hfss_work\rfa` |
| `RF_TOOL_WRITE_SCOPE` | 开启求解和写入的作用域名；不设则只读 | `study-01` |
| `RF_TOOL_SOLVE_BUDGET` | 该作用域内最多跑几次 HFSS | `6` |

<details>
<summary>开启求解后，模型的典型调用顺序</summary>

1. `rf_m4_list_devices` / `rf_size_device`：查看器件模板或估算候选尺寸。
2. `rf_validate_geometry`：提交前检查尺寸越界、结构重叠等冲突。
3. `rf_submit_design`（或面向复杂器件的 `rf_m4_submit_trial`）：带唯一 `request_id` 提交异步 HFSS 求解。
4. `rf_trial_digest`：一次拿到作业状态、可信度检查结论、离指标最远的一项和下一步建议。
5. `rf_m1_physics_reduce` / `rf_m2_diagnose`：未达标时，不消耗求解次数地提取物理症状、写下改参假设，再改下一组参数。

</details>

### 方式二：DSH Desktop / DSH CLI

如果你用的是 Dataelem [DSH Desktop](https://github.com/dataelement/dsh-desktop)：

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui
```

新建会话时选择「RF 设计」预设。DSH CLI 无界面运行、写入权限、白名单等进阶设置见 [DSH_INSTALL.md](DSH_INSTALL.md)。

## 盲测结果

**设置**（Ansys HFSS 2026.1）：

- **任务**：5 类失谐设计或论文复现任务——28 GHz SIW 带通滤波器、28 GHz SIW 短缝隙耦合器、宽带 1 分 4 Wilkinson 功分器、三频微带分支线电桥、3D 打印圆极化堆叠天线。
- **模型**：`claude-opus-5.5`、`gpt-6.2-sol`、`glm-5.3-flash`、`deepseek-v4.1-flash`。
- **预算**：每个任务最多新发起 3 次 HFSS 求解（不含任务附带的初始失谐基线）。
- **信息**：模型只拿到指标要求和基线归档，拿不到任何真值答案。
- **通过**：`PVS = 1.000`，即所有频段和端口指标都达标。
- **对照**：
  - **启用工具**：开放全部可信度检查、诊断、审计和建模工具。
  - **无工具**：只保留"提交求解"和"查询结果"两个基础接口。

![盲测对比：无工具 vs 启用工具](docs/assets/blind_scores_anim.gif)

| 模型 | 启用工具：通过 | 启用工具：平均 PVS | 启用工具：平均求解次数 | 无工具：通过 | 无工具：平均 PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 | 0.479¹ |
| **合计（20 组）** | **14 / 20（70%）** | **0.949** | **2.30** | **2 / 20（10%）** | **0.410¹** |

¹ `deepseek-v4.1-flash` 在无工具模式下有 2 次调用了未开放的工具（`case_a`、`case_f`）。表中按原始结果计入，对无工具一侧更有利，因此是保守口径。若把这 2 次按初始 PVS 计分，该模型为 0.211，无工具合计为 0.343。

<details>
<summary>按器件看</summary>

| 任务 | 器件 | 初始 PVS | 启用工具：通过 / 平均 PVS | 无工具：通过 / 平均 PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW 带通滤波器 | 0.0022 | 4 / 4 · 1.000 | 1 / 4 · 0.635 |
| `case_f` | 28 GHz SIW 短缝隙耦合器 | 0.0000 | 2 / 4 · 0.990 | 1 / 4 · 0.533 |
| `case_g` | 宽带 1 分 4 Wilkinson 功分器 | 0.4813 | 4 / 4 · 1.000 | 0 / 4 · 0.638 |
| `case_e` | 三频微带分支线电桥 | 0.0005 | 3 / 4 · 0.936 | 0 / 4 · 0.047 |
| `case_h` | 3D 打印圆极化堆叠天线 | 0.0285 | 1 / 4 · 0.821 | 0 / 4 · 0.196 |

**还没解决的难题** `case_d`：25 GHz WR34 五阶四零点偏心螺钉波导滤波器（初始 PVS 0.0000）。3 次求解预算内，即使是 `claude-opus-5.5` 也只到 0.002（启用工具）和 0.001（无工具）。

</details>

**怎么看这组结果**：每个模型 × 器件只跑了一次，共 20 组配对，样本量小，应当看作初步证据而不是定论。原始 `.aedt` 归档有几十 GB，没有放进仓库；表格由 HFSS 收敛后导出的 Touchstone 和远场数据汇总。

## 工作原理

![SimRF-Agent 架构](docs/assets/architecture.png)

工具分四层，对应射频工程师调设计的顺序：

| 层 | 白话说法 | 做什么 | 代表工具 |
| --- | --- | --- | --- |
| **M1** | 这次仿真能信吗 | 检查模型与收敛；把 S 参数压缩成几个物理量（SVD、特征模、群时延等）；不消耗求解次数 | `rf_m1_validity_gate`、`rf_trial_digest` |
| **M2** | 为什么没达标 | 先写下物理假设和预期变化方向，再去试 | `rf_m2_diagnose` |
| **M3** | 结论有证据吗 | 核对每条结论确实来自 `.aedt` / `.sNp` 文件 | `rf_m3_eval_audit` |
| **M4** | 建模与排队 | 估算尺寸、检查几何冲突、提交求解、跟踪异步作业 | `rf_size_device`、`rf_submit_design` |

另有离线**知识库**（`rf_query_knowledge`、`rf_find_cases`），检索结果只用来辅助判断，不能替代 HFSS 仿真。

共 **42** 个工具：默认只读 **30** 个；设置写入作用域和求解预算后再开放 **12** 个求解与分阶段提交工具。每个工具的入参、返回字段和串联示例见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

## 支持的器件

- **平面微带无源器件**：分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波长变换器、单支节匹配。
- **参数化模板**：一部分多端口、SIW、波导和天线模板（盲测中的 5 类器件都在其中）。

完整目录与端口定义：

```powershell
.\RF-Agent.cmd devices                          # 基础微带器件族
.\RF-Agent.cmd tools call rf_m4_list_devices    # 参数化复杂器件 / 毫米波 / 论文器件模板
```

## 术语表

| 术语 | 含义 |
| --- | --- |
| **HFSS** | Ansys 的三维全波电磁仿真软件，本项目的唯一性能判据 |
| **Touchstone（.sNp）** | 仿真导出的 S 参数文件，N 为端口数 |
| **PVS** | 本项目对一次 HFSS 结果的达标评分，范围 0–1，按任务全部频段和端口约束综合计算。`1.000` 表示全部达标；接近 1 但不到 1 通常是某个端口或频段边缘还差一点，不算通过 |
| **M1–M4** | 工具的四层：可信度检查、诊断、审计、建模与排队（见[工作原理](#工作原理)） |
| **启用工具 / 无工具** | 盲测里的两种对照模式，内部 ID 分别为 `full_m1_m4` 和 `bare_no_m1_m3`（后者是早期命名） |
| **写入作用域 / 求解预算** | `RF_TOOL_WRITE_SCOPE` / `RF_TOOL_SOLVE_BUDGET`：不设就只读；设了才能求解，且次数有上限 |
| **MCP** | Model Context Protocol，大模型客户端调用外部工具的标准协议 |
| **DSH** | Dataelem 的桌面 / 命令行智能体客户端 |

## 测试

不需要 HFSS 许可证：

```powershell
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

## 局限

- 目前只在 Windows + Ansys HFSS 2026.1 上验证过，尚未适配 Linux 和开源电磁求解器。
- 盲测规模小（20 组配对，每组一次），结论是初步的。
- 小预算下的高阶多螺钉波导滤波器调谐（如 `case_d`）目前解决不了。
- 所有结果都是数值仿真，没有板级实测。
- 部分器件模板和文档仍在整理中。

## 引用

论文准备中。如果你在研究中用到本项目，暂时请引用本仓库：

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

## 更多

- [更新记录](AGENT_CHANGELOG.md)（当前 `v0.5.0`，含每个版本的文件 SHA-256）
- [设计约定](AGENTS.md)
- 问题与建议：[Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

## License

[MIT](LICENSE)
