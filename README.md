# SimRF-Agent

![Platform](https://img.shields.io/badge/platform-Windows-blue) ![HFSS](https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange) ![Python](https://img.shields.io/badge/python-3.10%2B-green) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[English](README_en.md) · **中文**

> 🛰️ 输入设计指标，SimRF-Agent 自动制定方案、完成 HFSS 建模与仿真，并持续迭代优化，直至达标。
>
> 🔌 MCP 原生——任意 stdio MCP 客户端、DSH Desktop / CLI 均可接入。

![28 GHz SIW 带通滤波器修复回放](docs/assets/hfss_siw_repair_replay.gif)

*`case_a` · 28 GHz SIW 带通滤波器：初始 PVS 0.0022，仅 1 次新求解，中心频率回到 28.0 GHz，PVS 1.000。*

## 目录

1. [核心能力](#1--核心能力)
2. [快速开始](#2--快速开始)
3. [接入大模型](#3--接入大模型)
4. [盲测结果](#4--盲测结果)
5. [工作流](#5--工作流)
6. [支持的器件](#6--支持的器件)
7. [局限](#7-️-局限)
8. [引用](#8--引用)

---

## 1. 🎯 核心能力

给定设计指标，SimRF-Agent 自动完成方案制定、建模、求解与优化的闭环：

**指标输入 → 方案制定（拓扑选型与尺寸综合）→ 参数化建模 → HFSS 求解 → 审核层 → 诊断与优化 ↺ 直至达标**

```text
> 3.5 GHz 等分 Wilkinson 功分器，RO4350B，3.325–3.675 GHz 内回损 ≥ 10 dB、隔离 ≥ 15 dB、额外插损 ≤ 1 dB
  ← 方案：拓扑与候选尺寸
  ← HFSS 求解 → 审核 → 定位未达标指标 → 修正 → 再求解
  ← 达标交付：指标判定、.aedt 工程与 Touchstone 归档
```

大模型直接驱动全波仿真时，容易基于未收敛的结果下结论、盲目扫参，或以通用经验代替当前设计的证据。SimRF-Agent 在每次求解后经过审核层，并要求每一步修正都有明确的物理假设。

5 类器件 × 4 个模型、每个任务至多 3 次新求解：启用工具后，全带达标 **2/20 → 14/20**，平均 PVS **0.410 → 0.949**；不限求解次数时，5 类任务全部达标，且所需求解次数少于无工具（开发阶段结果，见[第 4 节](#4--盲测结果)）。

## 2. 🚀 快速开始

```powershell
# 1. 安装（Python 3.10+；DSH 插件另需 Node.js 20+）
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"        # 需驱动本机 HFSS 2026.1 时改为 ".[dev,engineering,hfss]"

# 2. 查看可用工具与器件
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 3. 估算候选尺寸
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"

# 4. HFSS 独立闭环（退出码：0 达标 / 2 未达标 / 1 异常）
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"                  # 使用纯英文短路径
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2

# 5. 运行测试
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

完整 CLI 用法见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

## 3. 🔌 接入大模型

**MCP** —— 在客户端中注册 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)：

```json
{
  "mcpServers": {
    "rf": {
      "command": "cmd.exe",
      "args": ["/d", "/c", "call", "<仓库路径>\\RF-Agent-MCP.cmd"],
      "env": {
        "RF_BACKEND_PYTHON": "<仓库路径>\\.venv\\Scripts\\python.exe",
        "RF_SOLVER_WORK_DIR": "C:\\hfss_work\\rfa",
        "RF_TOOL_WRITE_SCOPE": "study-01",
        "RF_TOOL_SOLVE_BUDGET": "6"
      }
    }
  }
}
```

| 变量 | 说明 |
| --- | --- |
| `RF_BACKEND_PYTHON` | 已安装依赖（含 `pyaedt`）的 Python 解释器 |
| `RF_SOLVER_WORK_DIR` | HFSS 临时工程目录 |
| `RF_TOOL_WRITE_SCOPE` | 求解与写入的作用域，未设置时仅开放只读工具 |
| `RF_TOOL_SOLVE_BUDGET` | 该作用域内的 HFSS 求解次数上限 |

<details>
<summary>典型调用链</summary>

列器件 / 估尺寸 → 几何预检 → 提交求解 → 读取摘要 → 诊断后再改参

1. `rf_m4_list_devices` / `rf_size_device`
2. `rf_validate_geometry`
3. `rf_submit_design` / `rf_m4_submit_trial`（带 `request_id`，异步提交）
4. `rf_trial_digest`：作业状态、审核结论、最差指标与下一步建议
5. `rf_m1_physics_reduce` / `rf_m2_diagnose`：提取物理症状、写明假设，不占用求解次数

</details>

**DSH** ——

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui
```

新建会话时选择「RF 设计」预设，即可用自然语言描述需求。无界面运行与权限配置见 [DSH_INSTALL.md](DSH_INSTALL.md)。

## 4. 📈 盲测结果

- **任务**：28 GHz SIW 带通滤波器、28 GHz SIW 短缝隙耦合器、宽带 1 分 4 Wilkinson 功分器、三频微带分支线电桥、3D 打印圆极化堆叠天线
- **模型**：`claude-opus-5.5`、`gpt-6.2-sol`、`glm-5.3-flash`、`deepseek-v4.1-flash`
- **预算**：每个任务至多 3 次新 HFSS 求解（HFSS 2026.1），模型仅获得指标要求与失谐基线
- **判定**：PVS = 1.000 视为通过（PVS 按任务全部频段与端口约束折算为 0–1 分）
- **对照**：启用工具（10 个 M1–M4 工具，版本早于 `v0.5.0`）vs. 无工具（仅保留提交求解与查询结果）

![盲测对比](docs/assets/blind_scores_anim.gif)

| 模型 | 启用工具 · 通过 | 启用工具 · PVS | 启用工具 · 求解次数 | 无工具 · 通过 | 无工具 · PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 | 0.479 |
| **合计** | **14 / 20** | **0.949** | **2.30** | **2 / 20** | **0.410** |

<details>
<summary>分器件明细</summary>

| 任务 | 器件 | 初始 PVS | 启用工具 · 通过 / PVS | 无工具 · 通过 / PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW 带通滤波器 | 0.0022 | 4 / 4 · 1.000 | 1 / 4 · 0.635 |
| `case_f` | 28 GHz SIW 短缝隙耦合器 | 0.0000 | 2 / 4 · 0.990 | 1 / 4 · 0.533 |
| `case_g` | 宽带 1 分 4 Wilkinson 功分器 | 0.4813 | 4 / 4 · 1.000 | 0 / 4 · 0.638 |
| `case_e` | 三频微带分支线电桥 | 0.0005 | 3 / 4 · 0.936 | 0 / 4 · 0.047 |
| `case_h` | 3D 打印圆极化堆叠天线 | 0.0285 | 1 / 4 · 0.821 | 0 / 4 · 0.196 |

尚未攻克：`case_d`，25 GHz WR34 五阶四零点偏心螺钉波导滤波器（初始 PVS 0.0000），3 次求解内最好仅到 0.002。

</details>

## 5. 🔄 工作流

![SimRF-Agent 架构](docs/assets/architecture_zh.png)

工具按职责分为四层，覆盖从建模、求解到诊断、审计的全流程：

| 层 | 职责 | 代表工具 |
| --- | --- | --- |
| **M1** 审核层 | 校验模型与收敛；将 S 参数降维为 SVD、特征模、群时延等物理量，不占用求解次数 | `rf_m1_validity_gate`、`rf_trial_digest` |
| **M2** 诊断 | 先给出物理假设与预期变化方向，再做单变量试验 | `rf_m2_diagnose` |
| **M3** 审计 | 逐条核对结论在 `.aedt` / `.sNp` 中的出处 | `rf_m3_eval_audit` |
| **M4** 建模与调度 | 尺寸综合、几何冲突检查、求解提交与异步作业管理 | `rf_size_device`、`rf_submit_design` |

共 42 个工具：默认开放 30 个只读工具；配置写入作用域与求解预算后，再开放 12 个求解与分阶段提交工具。详见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

## 6. 🧩 支持的器件

- **平面微带**：分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波长阻抗变换器、单枝节匹配
- **参数化模板**：多端口网络、SIW、波导与天线

```powershell
.\RF-Agent.cmd devices                          # 基础微带器件族
.\RF-Agent.cmd tools call rf_m4_list_devices    # 复杂器件 / 毫米波 / 论文复现模板
```

## 7. ⚠️ 局限

- 仅在 Windows + Ansys HFSS 2026.1 下验证
- 测试规模有限（20 组配对），属开发阶段结果
- 多螺钉高阶波导滤波器在小预算下尚未调通（`case_d`）
- 仅有数值仿真，尚无实测

## 8. 📝 引用

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

[更新记录](AGENT_CHANGELOG.md) · [设计约定](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) · [MIT License](LICENSE)
