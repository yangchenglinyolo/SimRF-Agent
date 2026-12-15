<p align="center"><a href="README_en.md">English</a> · <b>简体中文</b></p>
<h1 align="center">📡 SimRF-Agent</h1>
<p align="center"><strong>给出射频设计指标，跟着 HFSS 看每一次修改带来了什么。</strong></p>

<p align="center"><img alt="Platform" src="https://img.shields.io/badge/platform-Windows-blue"> <img alt="HFSS" src="https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange"> <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-green"> <a href="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml/badge.svg"></a> <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></p>

<p align="center">
  <a href="#start">🚀 先试一次</a> · <a href="#connect">接入大模型</a> · <a href="#results">看盲测</a> · <a href="#preprint">📄 预印本与 RAG</a> · <a href="#workflow">看架构</a> · <a href="#devices">查器件</a>
</p>

### 滤波器的通带偏了。下一次仿真，你会改哪里？

![28 GHz SIW 带通滤波器修复回放](docs/assets/hfss_siw_repair_replay.gif)

**回放提示**　先找目标频率，再看修正前后的通带位置。这个案例用的是 28 GHz 基片集成波导（SIW）带通滤波器。想看看模型换一道题还能不能选对参数？[打开盲测对照 →](#results)

<details>
<summary><strong>换个任务试试 · 设计一只 Wilkinson 功分器</strong></summary>

> 请在 RO4350B 上设计一只 3.5 GHz 等分 Wilkinson 功分器。先给出候选尺寸，解释两条支路如何确定，等我确认后再启动 HFSS。最多允许两次修正。

| 你可以追问 | 去哪里核对 |
| --- | --- |
| 两条支路是否对称？ | 打开 `.aedt` 工程，查看支路线宽、长度和端口位置。 |
| 哪个频点的输出隔离最差？ | 检查求解是否收敛，再从同次导出的 `.s3p` 读取带内 S23。 |
| 这次修改有效吗？ | 在相同频带和端口定义下对比两次求解，检查其他指标是否退化。 |

</details>

<a id="start"></a>

## 🚀 快速开始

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

```

**准备好运行 HFSS 了吗？** 安装 `.[dev,engineering,hfss]` 并确认许可证可用后，再单独执行下面这段。上面的尺寸仅为「电路级预测，未经 HFSS 验证」。

```powershell
# 4. HFSS 独立闭环（退出码：0 达标 / 2 未达标 / 1 异常）
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"                  # 使用纯英文短路径
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2

```

**只运行测试**

```powershell
# 5. 运行核心无求解器测试与 DSH 插件回归（干净克隆可直接通过）
pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_rag_portable.py tests/test_rf_capabilities.py tests/test_rf_open_dialogue.py -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
```

完整 CLI 用法见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

<a id="connect"></a>

## 🔌 接入大模型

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

<a id="results"></a>

## 📈 盲测结果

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

<a id="preprint"></a>

## 📄 RFDesignBench 预印本、基准与四层 RAG（`v0.9.1` / `v0.9.2`）

- **预印本与事实底座**：完整技术报告见 [`paper/preprint_arxiv/main.pdf`](paper/preprint_arxiv/main.pdf)（[LaTeX 源码](paper/preprint_arxiv/main.tex) · 事实清单 [`preprint_facts_v091.json`](runs/rf_agent/bench_v080/preprint_facts_v091.json)）。
- **Tier-1 ($N=162$, $R=3$) 与 Tier-2 ($n=24$ 配对 / 74 条轨迹 / 237 次 HFSS 2026.1 求解)**：开放零强制可选助手 `rf_design_assist` 后，模型自主调用率由 `30/54 (55.6%)` 提升至 `47/54 (87.0%)`（$p=0.000242$，$\text{OR}=8.286$；[`tier1_v081_summary.json`](runs/rf_agent/bench_v080/tier1_v081_summary.json)）；全波闭环中 `Arm D v0.9.1` 将 Pass@4 由 `7/24 (29.2%)` 提升至 **`12/24 (50.0%)`**，预检阻塞轮次由 `14` 降至 **`0`**，中位最差归一化裕量由 `-0.3083` 改善为 **`+0.2013`**（[`tier2_n24_report.md`](runs/rf_agent/bench_v080/tier2_n24_report.md)）。
- **`RF-Agent v0.9.2`（`2026-12-15`）**：在 `rf_design_assist` 的 2.5D 版图预筛中加入有界内置优化与多支路/双频校准支持（输出均标为「电路级预测，未经 HFSS 验证」）；在严格隔离的真实 HFSS 2026.1 探针（[`summary.json`](runs/rf_agent/bench_v080/tier2_v092_probe/summary.json)，未混入冻结的 `v0.9.1` $n=24$ 主表）中，`T3_opus_d092` 首次通过 `5/5` 门限（最差归一化裕量 `+0.2478`，仅 `3` 次 `prescreen`；模型与数据：`runs/rf_agent/bench_v080/tier2_v092_probe/hfss_archives/t3_opus_d092_r4c/t3_opus_d092_r4c.aedt`、`native.s3p`）。
- **四层离线 RAG 知识库（[`hub/rag/`](hub/rag/README.md)）**：随附 L1–L4 共 `465` 张卡片、锁定 `10,056` 条项目来源条目与便携只读 SQLite FTS5 索引（[`rf_knowledge.sqlite3`](hub/rag/rf_knowledge.sqlite3)，约 `5.4 MB`），可通过 `pytest tests/test_rag_portable.py -q` 与 `.\hub\rag\rag.ps1 search` 离线验证和检索。

<a id="workflow"></a>

## 🔄 工作流

![设计输入、HFSS 求解、有效性检查、单变量修正与证据审计](docs/assets/workflow_zh.gif)

**为什么要再算一次？** 模型有效且求解收敛后，如果指标仍未达标，智能体会提出物理假设。在预算允许时，只改一个变量，重新求解并核对预测。

<details><summary>查看静态架构图与 M1–M4 工具表</summary>

![SimRF-Agent 架构](docs/assets/architecture_zh.png)

工具按职责分为四层，覆盖从建模、求解到诊断、审计的全流程：

| 层 | 职责 | 代表工具 |
| --- | --- | --- |
| **M1** 审核层 | 校验模型与收敛；将 S 参数降维为 SVD、特征模、群时延等物理量，不占用求解次数 | `rf_m1_validity_gate`、`rf_trial_digest` |
| **M2** 诊断 | 先给出物理假设与预期变化方向，再做单变量试验 | `rf_m2_diagnose` |
| **M3** 审计 | 逐条核对结论在 `.aedt` / `.sNp` 中的出处 | `rf_m3_eval_audit` |
| **M4** 建模与调度 | 尺寸综合、几何冲突检查、求解提交与异步作业管理 | `rf_size_device`、`rf_submit_design` |

共 46 个工具（含零强制可选设计助手 `rf_design_assist`）。详见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

</details>

<a id="devices"></a>

## 🧩 支持的器件

- **平面微带**：分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波长阻抗变换器、单枝节匹配
- **参数化模板**：多端口网络、SIW、波导与天线

```powershell
.\RF-Agent.cmd devices                          # 基础微带器件族
.\RF-Agent.cmd tools call rf_m4_list_devices    # 复杂器件 / 毫米波 / 论文复现模板
```

<a id="limits"></a>

## ⚠️ 局限

- 仅在 Windows + Ansys HFSS 2026.1 下验证
- 测试规模有限（20 组配对），属开发阶段结果
- 多螺钉高阶波导滤波器在小预算下尚未调通（`case_d`）
- 仅有数值仿真，尚无实测

<a id="citation"></a>

## 📝 引用

```bibtex
@software{simrf_agent,
  title  = {SimRF-Agent: Simulation-Grounded Tools for LLM-Driven RF Design},
  author = {{SimRF-Agent contributors}},
  year   = {2026},
  url    = {https://github.com/yangchenglinyolo/SimRF-Agent}
}
```

[更新记录](AGENT_CHANGELOG.md) · [设计约定](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) · [MIT License](LICENSE)
