<p align="center"><a href="README_en.md">English</a> · <b>简体中文</b></p>
<h1 align="center">📡 SimRF-Agent</h1>
<p align="center"><strong>给出射频设计指标，跟着 HFSS 看每一次修改带来了什么。</strong></p>

<p align="center"><img alt="Platform" src="https://img.shields.io/badge/platform-Windows-blue"> <img alt="HFSS" src="https://img.shields.io/badge/Ansys%20HFSS-2026.1-orange"> <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-green"> <a href="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yangchenglinyolo/SimRF-Agent/actions/workflows/ci.yml/badge.svg"></a> <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></p>

<p align="center">
  <a href="#start">🚀 先试一次</a> · <a href="#connect">接入大模型</a> · <a href="#results">看盲测</a> · <a href="#preprint">📄 预印本与 RAG</a> · <a href="#workflow">看架构</a> · <a href="#tools-22">🧰 1–22 号物理工具</a> · <a href="#devices">查器件</a>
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

## 📄 RFDesignBench 预印本、基准与四层 RAG（`v0.9.1` – `v0.12.3`）

- **预印本与事实底座**：完整技术报告见 [`paper/preprint_arxiv/main.pdf`](paper/preprint_arxiv/main.pdf)（[LaTeX 源码](paper/preprint_arxiv/main.tex) · Tier-2 事实清单 [`preprint_facts_v091.json`](runs/rf_agent/bench_v080/preprint_facts_v091.json) · Phase-III 建模实证 [`phase_b_summary.json`](runs/rf_agent/modeling_v0111_phase_b_verify/phase_b_summary.json) · `v0.12.0–v0.12.2` 验证摘要 [`verify_v0120`](runs/rf_agent/verify_v0120_phase_a/verify_v0120_summary.json) / [`DSH v0.12.0`](runs/rf_agent/bench_v0120_fullstack_dsh/summary.json) / [`verify_v0121`](runs/rf_agent/verify_v0121_phase_b/verify_v0121_summary.json) / [`verify_v0122`](runs/rf_agent/verify_v0122_phase_c/verify_v0122_summary.json)）。
- **Tier-2 全波 HFSS 闭环基准（$n=24$ 配对 / 74 条轨迹 / 237 次 HFSS 2026.1 求解）**：`Arm D v0.9.1` 将 Pass@4 由 `7/24 (29.2%)` 提升至 **`12/24 (50.0%)`**，预检阻塞轮次由 `14` 降至 **`0`**，中位最差归一化裕量由 `-0.3083` 改善为 **`+0.2013`**（[`tier2_n24_report.md`](runs/rf_agent/bench_v080/tier2_n24_report.md)）。
- **`RF-Agent v0.9.2–v0.9.7`（多模态 3D 自检、双频综合与 WR-34 波导恢复）**：`v0.9.2` 探针 `T3_opus_d092` 过 `5/5`（裕量 `+0.2478`）；`v0.9.3–v0.9.5` 压缩 1–22 工具输出并引入 SoM 多视角 3D 自检与解析双频综合，**`t5_synth_r1` 首轮即在 0.1 mm 栅格下以 `8/8` 全过 T5 双频功分器**（`12` 步收敛 `ΔS=0.01113`，裕量 `+0.0806`）；`v0.9.6` 验证三层 48 过孔带状线 `p2_stripline_viafence_v1`；`v0.9.7` 引入任意 3D 波导布尔建模与高阶模 $\Gamma(f)$ 识别，将盲测故障 `case_d` 由 `0/5 (PVS 6.9e-13)` 恢复至 **`4/5 (PVS 0.6096)`**（`p3_case_d_r3`）。
- **`RF-Agent v0.10.0–v0.11.1`（声明式 2D/2.5D/3D 建模、DFM 护栏与 3D SMA 自动装配）**：
  - `compile_topology` 统一提供端口贴合 PCell 图编译（`PlanarGraphIR`）、Deslandes–Wu 2.5D SIW 过孔围栏与 `build123d` OCCT/STEP 3D 实体建模（含 **`wilkinson_1to4`、`wilkinson_unequal`、`coupled_line_bpf`、`hairpin_bpf`、`siw_bpf`、`wr34_hplane_tee`、`waveguide_iris_filter`** 等 9 类参数化模板）；
  - 在 Stock DSH 盲测基准（[`v0.10.1 summary`](runs/rf_agent/bench_v0101_dsh_e2e/summary.json) · [`v0.10.2 DFM re-audit`](runs/rf_agent/bench_v0102_dfm_check/dfm_reaudit_v0101.json) · [`v0.11.0 full-stack`](runs/rf_agent/bench_v0110_fullstack_dsh/summary.json)）中，开放 `compile_topology`（Arm C）结合 EIA `0402–1206` 封装、$50\,\Omega$ 端口线宽及过孔/SIW DFM 护栏，将平面电路**可制造 Pass@4 由 `0/6 (0.0%)` 提升至 `5/6 (83.3%)`**（几何阻塞 `18→7`），并将 2.5D SIW + 3D WR-34 全栈首轮合法几何率由 **`1/4 (25.0%)` 提升至 `3/4 (75.0%)`**；
  - `v0.11.1` 新增 `attach_sma_connectors=True` 自动装配 PTFE 介质、中心发射片、法兰及接地爪的真实 3D 同轴边沿 SMA 接头：HFSS 2026.1 实测 `b1_thru_sma` 同轴波端口 `Zo = 49.996 / 50.030 Ω`、1–10 GHz 全带 `S11 ≤ -28.43 dB`（`7` 步收敛）；同步完成 `b2a_wilkinson_1to4`（3.5 GHz 四路输出差 `0.117 dB`）与 `b2b_hairpin_bpf`（峰值 `S21 = -1.214 dB @ 4.19 GHz`）全波收敛及四视图 3D 审计（[`phase_b_summary.json`](runs/rf_agent/modeling_v0111_phase_b_verify/phase_b_summary.json)）。
- **`RF-Agent v0.12.0`（2.5D SIW 与 3D 波导物理闭环 + DSH 100% Pass@4）**：
  - 新增三极点异步耦合矩阵综合与 Marcuvitz 厚膜片波导 ABCD 去嵌/宽带极小极大综合，在 HFSS 2026.1 驱动下两轮即令 `M1_siw_bpf_10g`（`9.8–10.2 GHz` 裕量 `+0.482`、`max_s11 = -16.21 dB`、`min_s21 = -2.018 dB`，[`verify_v0120_summary.json`](runs/rf_agent/verify_v0120_phase_a/verify_v0120_summary.json)）与 `M2_wr34_tee_25g`（`24.5–25.5 GHz` 裕量 `+0.03`、`max_s11 = -21.473 dB`、不平衡度 `0.0202 dB`）双双达标；
  - Stock DSH 全栈基准 `Arm C`（`auto/deepseek-v4.1-flash` 与 `auto/glm-5.3-flash`）达到 **`4/4 (100.0%) Pass@4`**，全部首轮几何合法且 `0` 预检阻塞（[`bench_v0120_fullstack_dsh/summary.json`](runs/rf_agent/bench_v0120_fullstack_dsh/summary.json)）。
- **`RF-Agent v0.12.1`（SMA 间距 DRC、一键 DXF/STEP/BOM 制造包与 21 号两端口去嵌）**：
  - 新增 3D 同轴 SMA 边沿端口碰撞/最小间距 DRC（`check_sma_port_clearance`），`export_fab=True` 一键输出六层 DXF（含过孔钻孔圆）、`build123d` OCCT STEP 实体与 BOM CSV/JSON，并实现 `Tool #21`（`deembed_two_port_fixtures`）；
  - HFSS 2026.1 实测：`sma_2x_thru` 去嵌后 `9.8–10.2 GHz` `s21_center = -0.15 dB`（`max_s11 = -22.996 dB`），带双 SMA 接头的 `siw_bpf_10g_sma`（76 过孔 DXF/STEP/BOM）去嵌与参考本体 `S21 RMS 误差 = 0.37057 dB`，5 端口同轴 SMA 扇出 `wilkinson_1to4_sma` 在 `2.8–3.2 GHz` 实测 `max_s11 = -14.906 dB`（3 GHz `-18.612 dB`）、四路最大不平衡仅 `0.091 dB`（[`verify_v0121_summary.json`](runs/rf_agent/verify_v0121_phase_b/verify_v0121_summary.json)）。
- **`RF-Agent v0.12.2–v0.12.3`（`rat_race`、`patch_array_2x2`、`siw_coupler` 新模板、`f0_ghz` 自动综合与全栈优化加固）**：
  - 新增 `rat_race`（180° 环形电桥）、`patch_array_2x2`（单口 H 型等长馈电 2×2 嵌入式贴片阵）与 `siw_coupler`（Riblet 短缝隙 SIW 耦合器）三类参数化模板，并为 `wilkinson_1to4`、`coupled_line_bpf` 与 `hairpin_bpf` 增加 `f0_ghz` 自动尺寸综合；
  - HFSS 2026.1 实测全部首次编译即收敛并附全套制造导出：`rat_race_3p5g` 在 `3.5 GHz` 测得 `S11 = -21.687 dB`、`S21 = -3.108 dB`、`S41 = -3.234 dB`、隔离 `S31 = -40.546 dB`、差相 `-167.84°`（`rat_race_3p5g.step` 含 `3` 完整 B-Rep 实体）；`patch_array_2x2_5p8g` 谐振 `5.75 GHz`（`min_s11 = -23.471 dB`、`5.8 GHz -12.817 dB`）；`siw_coupler_10g`（64 过孔 DXF/STEP/BOM）在 `10.5 GHz` 最佳平衡点测得 `S11 = -16.22 dB`、`S21 = -3.805 dB`、`S31 = -3.989 dB`、`S41 = -17.15 dB`、正交相位 `-89.39°`，三者均通过四视图 3D 审计（[`verify_v0122_summary.json`](runs/rf_agent/verify_v0122_phase_c/verify_v0122_summary.json)）；
  - `v0.12.3` 完成 Opus + 交叉审稿三批工程/物理/性能加固（修复带孔铜层 STEP 丢铜、2.5D SIW+SMA 3D 审计误报、`siw_bpf_10g_sma` 审计转为全过、`capabilities.py` 延迟导入将冷启动由 `1.088s` 降至 `0.310s` 且 MCP Schema 体积缩减 `35.3%`、DSH 插件保留 `pattern` 校验并按 `wait_seconds` 动态放宽超时）。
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

<a id="tools-22"></a>

<details open>
<summary><strong>🧰 1–22 号物理工具清单（第一性原理降维、因果诊断与协同优化）</strong></summary>

| 编号与工具名称 | 代码入口 | 针对情况 | 核心作用 |
| --- | --- | --- | --- |
| ① 耗散矩阵 SVD | `m1: dissipation_svd` | 插损偏大、网格疑似异常或需判别能量去向 | 计算 $D = I - S^H S$ 特征值与耗散本征模，校验无源性并区分辐射/介质/反射损耗 |
| ② 奇偶模 / C4 本征模 | `m1: symmetry_eigenmodes` | 电桥、功分器、圆极化阵等对称多端口器件 | 按奇偶模或 C4 基底本征分解 S 矩阵，解耦多口耦合并定位不平衡源 |
| ③ 级联互耦精确推演 | `m1: srf_cascade` | 馈网接负载/天线阵且端口间存在互耦 | 用馈网与阵列 S 矩阵精确求解级联响应，替代忽略互耦的近似式 |
| ④ 群时延色散 | `m1: group_delay_dispersion` | 宽带滤波器、移相器或馈网担心相位失真 | 统计通带群时延均值、斜率与峰峰值波动，识别高 Q 色散失真区 |
| ⑤ Bode–Fano 极限 | `m1: bode_fano` | 多轮优化带宽仍上不去，疑逼近物理上限 | 依据谐振负载 Q 值估算理论最大匹配带宽，判断继续调参还是换拓扑 |
| ⑥ 归一化阻抗与谷点 | `m1: impedance_and_notch` | 回损不达标、频点偏低/高或不知增减感容 | 提取阻抗实虚部象限、斜率与谐振谷点位置，明确感/容性调谐与线长缩放方向 |
| ⑦ TDR 时域冲击定位 | `m1: tdr_impulse` | 宽带反射大，不知是焊盘、拐角还是端口引起 | 对频域反射系数做 IFFT 得时域脉冲，按电长度定位具体物理不连续位置 |
| ⑧ AR / XPD 解析上界 | `m1: symmetry_eigenmodes` | 圆极化天线或四馈电网络轴比（AR）超标 | 由 C4 端口幅相模比推导 AR 与 XPD 上界，无需每次跑全远场即可定位瓶颈 |
| ⑨ 灵敏度雅可比 SVD | `m3: jacobian_svd` | 几何参数多、指标耦合紧，不知优先调哪维 | 对历史“参数-指标”雅可比矩阵做 SVD，挑出最敏感几何主方向并剔除冗余变量 |
| ⑩ M2 因果诊断与证伪 | `m2: rf_m2_diagnose` | 改参后指标反常、多指标冲突或陷入震荡 | 建 L4→L1 符号因果链并做冲突检验与 EIG 排序，选出最高信息收益最小验证步 |
| ⑪ 端口外侧秒级联 | `m3: port_extension` | 主体已算好，仅需在端口外侧补匹配/移相段 | 固定主体 HFSS `.sNp`，毫秒级筛选外接匹配或移相网络（G2 候选） |
| ⑫ 空间映射校准 | `m3: space_mapping` / `da: calibrate` | 1D/2.5D 粗模型与 HFSS 3D 存在系统偏差 | 对齐粗模型与 HFSS 精模型，以廉价粗模型寻优再映射到 3D（G2 候选） |
| ⑬ 内部端口分区优化 | `m3: internal_port` | 大尺寸馈网/功分器仅需改动局部匹配结构 | 拆分为固定子块与待改区并用内部端口重联，局部迭代后再交 HFSS 复核（G2 候选） |
| ⑭ 简化实频法（SRFT） | `m3: srft` | 天线或复阻抗负载宽带匹配且无预设拓扑 | 直接基于实测复负载数据综合宽带匹配初值，无需手推等效电路（G2 候选） |
| ⑮ CMA 特征模分析 | `m1: cma` | 宽带/多模贴片、缝隙或天线带宽拓展受限 | 提取特征角与模式显著度（MS），识别可激励谐振模式以指导馈点与开槽设计 |
| ⑯ 矢量拟合（VF） | `m1: vector_fitting` | 滤波/谐振器存在寄生杂散模或需提取 Q 值 | 将频域 S 参数拟合为有理分式极点-留数模型，读出谐振频点、有载 Q 与寄生极点 |
| ⑰ 耦合矩阵综合摘要 | `m1: coupling_matrix` | 多腔/耦合线滤波器通带波纹大或边带不对称 | 提取带内谐振频偏与级间耦合强度摘要，定位失谐谐振器与耦合偏强/偏弱级间 |
| ⑱ Co-Kriging 代理 | `m3: co_kriging` | 参数空间复杂且单次 HFSS 求解耗时较长 | 融合粗算与少量 HFSS 精算建 GP 代理，按预期改进（EI）与不确定度选高价值点（G2 候选） |
| ⑲ 扫描有源反射 / TARC | `m1: active_tarc` | 相控阵宽角扫描出现盲点或互耦恶化匹配 | 按波束扫描角与加权激励合成有源 S 与 TARC，评估真实扫描工况匹配与效率恶化 |
| ⑳ KK 因果性检验 | `m1: kramers_kronig` | 插值扫频结果可疑或高频段出现非物理抖动 | 用 Kramers–Kronig 关系检验实虚部一致性，拦截不收敛插值或非因果异常数据 |
| ㉑ 两端口夹具去嵌 | `physics_reduction.py: deembed_two_port_fixtures` | 仿真/测试含长馈线或 SMA 夹具遮蔽本征特性 | 通过 T 矩阵求逆剥离左右夹具网络效应，还原被测件（DUT）本征 S 参数 |
| ㉒ Rollett 稳定因子 K | `m1: rollett_stability` | 含放大器或有源移相链路需排查自激振荡 | 计算无条件稳定因子 $K$、$B_1$、MSG/MAG 与稳定圆，检验全频段无条件稳定性 |

注：标有「G2 候选」的代理/外推工具输出一律属于「电路级预测，未经 HFSS 验证」，仅用于候选筛选，最终电性能验收以 HFSS 2026.1 收敛求解及导出 Touchstone 为唯一判据。

</details>

<a id="devices"></a>

## 🧩 支持的器件

- **平面与阵列微带**：分支线电桥、Wilkinson（含一分四/不等分）功分器、180° 环形电桥（`rat_race`）、2×2 嵌入式贴片阵（`patch_array_2x2`）、发夹/耦合线滤波器、四分之一波长变换器、单枝节匹配
- **2.5D / 3D / 制造包**：2.5D SIW 带通滤波器与 Riblet 短缝隙耦合器（`siw_coupler`）、WR-34 波导 H 面 T 结与膜片滤波器、3D 边沿 SMA 自动装配与 DXF/STEP/BOM 一键导出

```powershell
.\RF-Agent.cmd devices                          # 基础微带器件族
.\RF-Agent.cmd tools call rf_m4_list_devices    # 复杂器件 / 毫米波 / 论文复现模板
```

<a id="limits"></a>

## ⚠️ 局限

- 仅在 Windows + Ansys HFSS 2026.1 下验证
- 测试规模有限，持续扩充复现实验中
- 盲测故障 `case_d`（多螺钉 WR-34 滤波器）在 `v0.9.7` 多轮恢复中已从 `0/5` 追平至 `4/5`（PVS `0.6096`），上边带 `-7.58 dB` 回损仍有待进一步优化；4 轮全栈 2.5D/3D 端到端自动 EM 达标仍为开放前沿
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
