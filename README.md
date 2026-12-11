# SimRF-Agent

SimRF-Agent 是一组给大模型调用的射频工程和 HFSS 仿真工具。它能估算器件尺寸、检查 S 参数、做物理诊断，并在限定的求解次数内驱动 HFSS 把失谐设计调回来。可以接入 DSH Desktop、DSH CLI 或任意标准 stdio MCP 客户端，也可以不接大模型，直接在命令行里用。

在 5 类器件、4 个模型的盲测里，每个任务最多新发起 3 次 HFSS 求解。启用工具后，全带达标率从 **10%** 提高到 **70%**，平均 PVS 从 **0.410** 提高到 **0.949**。

> 这套工具是从日常射频设计工作流里抽出来的早期版本，器件模板、边界检查和文档都在边用边改。遇到 Bug、对某个物理判据有疑问或想补充新器件，欢迎提 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)。

[安装](#安装) · [快速上手](#快速上手) · [接入 DSH / MCP](DSH_INSTALL.md) · [工具手册](docs/M1_M4_TOOLS.md) · [更新记录](AGENT_CHANGELOG.md) · [设计约定](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues)

## 一次真实的修复过程

![28 GHz SIW 带通滤波器修复回放](docs/assets/hfss_siw_repair_replay.gif)

上图是 `case_a`（28 GHz SIW 带通滤波器）在 `claude-opus-5.5` 下的真实 HFSS 求解回放。初始设计已经失谐，PVS 只有 `0.0022`。模型调用工具定位频偏并调整腔体尺寸后，只新跑了 **1 次 HFSS 求解**，中心频率就回到 28.0 GHz，PVS 达到 `1.000`，所有频段指标达标。

**PVS 是什么：** PVS 是本项目用来给一次 HFSS 求解结果打分的指标，取值范围 0 到 1，根据仿真导出的 S 参数和远场数据，按任务要求的全部频段和端口约束综合计算。`PVS = 1.000` 表示所有频段和端口指标都达标，接近 0 表示离目标很远。PVS 接近 1 但不到 `1.000`，通常是某个端口或频段边缘还差一点，这种情况不算通过。

## 盲测结果（HFSS 2026.1）

![盲测对比：无工具 vs 启用 M1–M4 工具](docs/assets/blind_scores_anim.gif)

我们用 5 类失谐设计或论文复现任务做了盲测：28 GHz SIW 带通滤波器、28 GHz SIW 短缝隙耦合器、宽带 1 分 4 Wilkinson 功分器、三频微带分支线电桥和 3D 打印圆极化堆叠天线。

测试规则如下：

- 每个任务最多新发起 **3 次 HFSS 求解**（不含任务附带的初始失谐基线归档）。
- 模型只拿到指标要求和基线归档，拿不到任何真值答案；「通过」指 `PVS = 1.000` 的全带达标。
- 对比两种模式：
  - **启用 M1–M4 工具**（`full_m1_m4`）：开放完整的门禁、诊断、审计和建模闭环。
  - **无工具**（模式 ID 沿用早期命名 `bare_no_m1_m3`）：关闭门禁、诊断、审计和建模辅助，只保留提交求解（`rf_m4_submit_trial`）和查询结果（`rf_job_status`）两个基础接口。

原始 `.aedt` 归档有几十 GB，没有放进仓库；下表按 HFSS 求解收敛后导出的 Touchstone 和远场数据汇总：

| 模型 | 启用工具 通过 | 启用工具 平均 PVS | 启用工具 平均求解次数 | 无工具 通过 | 无工具 平均 PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 *(2 次调用了未开放的工具)* | 0.479 *(2 次违规按初始 PVS 计分后为 0.211)* |
| **合计（20 组配对）** | **14 / 20 (70%)** | **0.949** | **2.30** | **2 / 20 (10%)** | **0.410** |

在同样的 3 次求解预算下，启用工具后通过率从 10% 提高到 70%，平均 PVS 从 0.410 提高到 0.949，平均每个任务新发起了 2.30 次求解。注：合计里的 `0.410` 对 `deepseek-v4.1-flash` 仍按原始均值 `0.479` 计入（相对保守）；若按违规退回初始分的合规值 `0.211` 计算，无工具合计平均 PVS 为 `0.343`。

<details>
<summary>按器件查看 5 类盲测明细，以及高阶波导滤波器难点（case_d）</summary>

| 任务 | 器件 | 初始 PVS | 启用工具 通过 / 平均 PVS | 无工具 通过 / 平均 PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW 带通滤波器 | `0.0022` | 4 / 4 · `1.000` | 1 / 4 · `0.635` |
| `case_f` | 28 GHz SIW 短缝隙耦合器 | `0.0000` | 2 / 4 · `0.990` | 1 / 4 · `0.533` |
| `case_g` | 宽带 1 分 4 Wilkinson 功分器 | `0.4813` | 4 / 4 · `1.000` | 0 / 4 · `0.638` |
| `case_e` | 三频微带分支线电桥 | `0.0005` | 3 / 4 · `0.936` | 0 / 4 · `0.047` |
| `case_h` | 3D 打印圆极化堆叠天线 | `0.0285` | 1 / 4 · `0.821` | 0 / 4 · `0.196` |

- `deepseek-v4.1-flash` 在无工具模式（`bare_no_m1_m3`）下，`case_a` 和 `case_f` 因工具调用违规被判为不合规；把这两次按初始 PVS 计分后，5 个任务的合规均值为 `0.211`。
- 第 6 类更难任务 `case_d`（25 GHz WR34 五阶四零点偏心螺钉波导滤波器，初始 PVS `0.0000`）：在 3 次求解预算内，即便是 `claude-opus-5.5` 也只做到 `0.002`（启用工具，`full_m1_m4`）和 `0.001`（无工具，`bare_no_m1_m3`）。多螺钉高阶波导滤波器在这么小的预算下怎么闭环调谐，我们还在摸索。

</details>

## 结构

![SimRF-Agent 三层架构](docs/assets/architecture.svg)

工具按 M1 到 M4 分层，大致对应一个射频工程师调设计时的顺序：

- **M1 门禁与降维**：先检查模型和收敛性可不可信，再把一堆 S 参数压缩成几个能说清问题的物理量。
- **M2/M3 诊断与审计**：先写下物理假设，说明改哪个尺寸、预期往哪个方向变，再去试；同时核对每个结论确实来自 HFSS 求解文件。
- **M4 建模与队列**：估算尺寸、检查几何冲突、提交求解，并跟踪异步作业。

## 安装

需要 Python 3.10 及以上。要用 DSH 插件或跑插件测试，还需要 Node.js 20+（基于内置 `node:test`，无需额外 `npm install`）。如果只做尺寸估算、S 参数门禁、物理降维和单元测试，不需要安装 HFSS。

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
# 若 PowerShell 提示执行策略拦截，可先执行：Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1

# 仅做离线尺寸估算、门禁与测试：
pip install -e ".[dev,engineering]"
# 若需要驱动本机 Ansys HFSS 2026.1（pyaedt==1.9.0），一步安装即可：
# pip install -e ".[dev,engineering,hfss]"
```

## 快速上手

### 1. 接 HFSS 前需要设置的变量

只做尺寸估算、S 参数门禁和物理降维时不用设置。要让模型驱动本机 HFSS，请在当前终端或客户端配置里设置这四项：

| 变量名 | 作用 | 示例值 |
| --- | --- | --- |
| `RF_BACKEND_PYTHON` | 装好依赖（含 `pyaedt`）的 Python 绝对路径 | `<你的仓库路径>\.venv\Scripts\python.exe` |
| `RF_SOLVER_WORK_DIR` | HFSS 临时工程目录，请用**纯英文短路径**，避开 Windows 260 字符限制 | `C:\hfss_work\rfa` |
| `RF_TOOL_WRITE_SCOPE` | 开启求解和写入权限的作用域名（如 `study-01`），不设置时只读 | `study-01` |
| `RF_TOOL_SOLVE_BUDGET` | 当前作用域内最多能跑几次 HFSS 求解 | `6` |

自动清理网格缓存、评测工具白名单和返回值长度控制等进阶变量，见 [DSH_INSTALL.md](DSH_INSTALL.md)。

### 2. 命令行（不接大模型直接用）

仓库根目录的 [RF-Agent.cmd](RF-Agent.cmd) 可以直接做尺寸估算和独立闭环求解（`standalone` 在本机独立运行，不受工具服务写入作用域限制，只需配置 `RF_SOLVER_WORK_DIR`）：

```powershell
# 查看默认只读导出的 30 项工具 Schema 与基础微带器件族
.\RF-Agent.cmd tools list
.\RF-Agent.cmd devices

# 离线计算候选尺寸（不启动 HFSS，输出会标注「电路级预测，未经 HFSS 验证」）
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"

# 独立 HFSS 闭环建模与预算内自动修正（需本机安装 HFSS 2026.1 与 pyaedt==1.9.0）
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2
```

<details>
<summary>更多 CLI 用法：直接按工具名调用与后台排队查询</summary>

```powershell
# 通过 stdin 传入 JSON 直接调用任意已注册工具
'{"device":"wilkinson"}' | .\RF-Agent.cmd tools call rf_size_device
.\RF-Agent.cmd tools call rf_m4_list_devices

# 后台排队运行并查询状态（standalone 退出码：0=全带通过，2=已求解但未达标，1=执行出错）
.\RF-Agent.cmd standalone --device branchline --max-repairs 4 --background
.\RF-Agent.cmd jobs list
.\RF-Agent.cmd jobs status <job_id>
```

</details>

### 3. 接入 DSH（桌面端或 CLI）

在装有 Dataelem DSH Desktop 的机器上，先打包注册插件，再启动桌面端：

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui
```

也可直接双击或运行根目录的 [RF-Agent-UI.cmd](RF-Agent-UI.cmd)。若需在命令行里使用源码版 DSH 无界面运行，加载 [rf-agent.patch.yml](rf_agent/integrations/dsh/rf-agent.patch.yml) 即可（如只读估算与体检）：

```powershell
$rfPatch = Join-Path (Get-Location).Path "rf_agent/integrations/dsh/rf-agent.patch.yml"
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
pnpm --dir <DSH 源码目录> run dsh headless --patch "$rfPatch" --permission-mode read-only `
  "用 rf_list_devices 列出可用器件，再用 rf_size_device 计算 3.5 GHz Wilkinson 候选尺寸。"
```

<details>
<summary>桌面端对话示例、内置网页界面（--web）与 DSH CLI 写入权限参数</summary>

- 新建会话选择「RF 设计」预设（若首次启动未看到预设，重开一次桌面端即可），会加载「RF 建模审核与物理反馈」面板。典型对话流程：先描述器件需求拿到候选几何预览 -> 提出尺寸调整 -> 确认提交 HFSS 求解与预算内修正。
- 也可改用内置网页工作台（启动时会打印访问地址，同样受 `write-scope` 与 `solve-budget` 限制）：
  `.\RF-Agent.cmd ui --web --port 8892 --write-scope study-01 --solve-budget 6`
- DSH CLI 开启 `workspace-write` 求解时的 `--add-dir` 目录放行、Windows ACL 回退、`RF_BLIND_ALLOWED_TOOLS` 白名单和凭据复用，全部整理在 [DSH_INSTALL.md](DSH_INSTALL.md)。

</details>

### 4. 接入任意标准 stdio MCP 客户端

支持标准 stdio MCP 的客户端都可以直接拉起根目录的 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)。若只做只读分析和尺寸估算，去掉 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 即可：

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

<details>
<summary>开启求解权限后的典型 MCP 闭环调用顺序</summary>

1. `rf_m4_list_devices` / `rf_size_device`：查看参数化器件模板，或给基础微带器件估算候选尺寸。
2. `rf_validate_geometry`：提交前检查几何参数是否有冲突（尺寸越界、结构重叠等）。
3. `rf_submit_design`（或面向复杂/论文器件的 `rf_m4_submit_trial`）：带上唯一 `request_id` 提交异步 HFSS 求解。
4. `rf_trial_digest`：一次完成作业状态查询与 M1 门禁核查，拿到离指标最远的一项和下一步建议。
5. `rf_m1_physics_reduce` / `rf_m2_diagnose`：若尚未达标，不消耗求解次数提取物理症状、写下改参假设后再改下一组参数。

</details>

## 工具和器件

默认只读模式下导出 **30** 个只读工具，不会启动求解；设置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 后再开放 **12** 个求解提交与分阶段控制工具，共 **42** 项。这里只讲分组职责，每个工具的详细入参、返回字段和串联示例见 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。

- **M1 门禁与降维**：先判断仿真结果可不可信，再把 S 参数压成能说明问题的物理量（SVD、特征模、群时延等），不消耗求解次数。代表工具：`rf_m1_validity_gate`、`rf_trial_digest`。
- **M2/M3 诊断与审计**：要求先写下物理假设和预期变化方向再去试，并核对每条结论确实来自 `.aedt` / `.sNp` 文件。`rf_m4_realizability_gate` 虽然带 `m4` 前缀，实际用于在提交 M4 求解前预检可加工性和理论界限。代表工具：`rf_m2_diagnose`、`rf_m3_eval_audit`。
- **M4 建模与队列**：估算尺寸、静态检查几何冲突、管理自底向上的分阶段交接与异步作业队列。注意两个列表工具分工不同：`rf_list_devices` 列出基础微带器件族（`devices` 命令同理），`rf_m4_list_devices` 列出参数化复杂/毫米波/论文器件模板。代表工具：`rf_size_device`、`rf_submit_design`。
- **知识库**：离线查阅调试方法笔记和历史案例；检索结果只用来辅助判断，不能替代 HFSS 仿真。代表工具：`rf_query_knowledge`、`rf_find_cases`。

<details>
<summary>查看默认 30 项只读工具与写权限 12 项提交工具全表（共 42 项）</summary>

- **默认只读工具（30 项）**：`rf_m4_list_devices`, `rf_m1_validity_gate`, `rf_trial_digest`, `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m1_physics_reduce`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`, `rf_query_knowledge`, `rf_find_cases`, `rf_get_case`, `rf_list_devices`, `rf_design_turn`, `rf_size_device`, `rf_list_runs`, `rf_get_run`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`, `rf_stage_status`, `rf_stage_gate_template`, `rf_stage_handoff`, `rf_stage_workflow_audit`, `rf_job_status`
- **写入/求解/分阶段提交工具（12 项，需配置 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET`）**：`rf_m4_submit_reproduce`, `rf_m4_submit_audit_3d`, `rf_m4_submit_trial`, `rf_submit_a_short_match`, `rf_submit_build`, `rf_submit_design`, `rf_submit_model_audit`, `rf_submit_repair`, `rf_stage_plan_create`, `rf_stage_submit`, `rf_stage_settle`, `rf_stage_register_external`

</details>

器件方面，当前覆盖常见的平面微带无源器件（分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波长变换器和单支节匹配），以及一部分参数化的多端口、SIW、波导和天线模板。完整目录与端口定义可运行 `.\RF-Agent.cmd tools call rf_m4_list_devices` 或 `.\RF-Agent.cmd devices` 查看。

## 测试

在仓库根目录可以直接跑全部离线测试，不需要 HFSS 许可证：

```powershell
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd tools list
```

## 工程约定和目前局限

- 解析公式、传输线估算和代理模型给出的结果都只是候选，输出里会标注「未经 HFSS 验证」，不能直接当作最终性能结论。更多约定见 [AGENTS.md](AGENTS.md)。
- 目前主要在 Windows + Ansys HFSS 2026.1 上验证过，还没有适配 Linux 和开源电磁求解器，部分器件模板和文档也还在整理中。
- 小预算下的高阶多螺钉波导滤波器调谐（如上文的 `case_d`）目前还解决不了。

## 更新记录

**`v0.5.0`**（当前版本，共 42 项工具，默认 30 项只读）：

- **通用 M1 门禁与一站式摘要**：不套用内置器件模板也能做 M1 门禁，传入自己的指标要求即可核查任意 HFSS 归档；新增 `rf_trial_digest`，一次调用就能拿到作业状态、门禁结论、离指标最远的一项和下一步建议，返回内容精简、不容易撑爆模型上下文。
- **阵列门禁与分阶段溯源**：支持阵列天线，新增端口互耦和有源反射（可带扫描相位）两类门禁指标；多阶段设计（例如先调单元再调阵列）提供标准门禁模板，自动核对上一阶段交给下一阶段的数值是否一致，并记录每次试算改了什么。
- **DSH 插件稳定性与版本回退**：工具单次返回超过 `12000` 字符时改为写入文件，避免被客户端截断；每次调用在本地留日志方便排障（不上传）；后端超时返回明确错误码不再挂起；每个作业都会绑定当前工具版本，升级出错时可按版本快照安全回退。

完整历史版本与文件 SHA-256 记录见 [AGENT_CHANGELOG.md](AGENT_CHANGELOG.md)。

遇到问题或有想法，欢迎到 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 交流。

## License

[MIT](LICENSE)
