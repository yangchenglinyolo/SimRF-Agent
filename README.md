# SimRF-Agent

SimRF-Agent 是一组给大模型调用的射频工程和 HFSS 仿真工具。它能估算器件尺寸、检查 S 参数、做物理诊断，并在有限的求解次数内驱动 HFSS 修正设计。你可以把它接入 DSH Desktop、DSH CLI 或任意标准 stdio MCP 客户端，也可以不接大模型，直接在命令行里用。

> 这套工具是从日常射频设计工作流里抽出来的早期版本，还有很多地方不完善。器件模板、边界检查和文档都在边用边改。如果你跑测试或实际接入时遇到 Bug，对某个物理判据有疑问，或者想补充新的器件，欢迎到 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 提出来。

| 想做什么 | 看这里 |
| --- | --- |
| 本地安装与接入示例 | [安装](#安装) · [使用](#使用) |
| 挂载到 DSH Desktop / DSH CLI / stdio MCP | [DSH_INSTALL.md](DSH_INSTALL.md) |
| 查看 M1–M4 的详细入参、返回字段与排障顺序 | [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md) |
| 了解设计约定、提 Bug 或建议 | [AGENTS.md](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) |

## 一次真实的修复过程

![28 GHz SIW 带通滤波器修复回放](docs/assets/hfss_siw_repair_replay.gif)

上图是 `case_a`（28 GHz SIW 带通滤波器）在 `claude-opus-5.5` 下的真实 HFSS 求解回放。初始设计已经失谐，PVS 只有 `0.002`。模型调用工具定位频偏并调整腔体尺寸后，只跑了 **1 次 HFSS 求解**，中心频率就回到 28.0 GHz，PVS 达到 `1.000`，全频段指标全部达标。

**PVS 是什么：** PVS 是本项目用来给一次 HFSS 求解结果打分的指标，取值范围 0 到 1，根据仿真得到的 S 参数和远场数据，按任务要求的全部频段和端口约束综合计算。`PVS = 1.000` 表示所有频段、所有端口指标全部达标，接近 0 表示离目标很远。下文提到的「通过」，均指 `PVS = 1.000` 的全带达标。

## 结构

![SimRF-Agent 三层架构](docs/assets/architecture.svg)

工具按 M1 到 M4 分层，大致对应一个射频工程师调设计时的顺序：

- **M1 门禁与降维**：先检查模型和收敛性可不可信，再把一堆 S 参数压缩成几个能说清问题的物理量。
- **M2/M3 诊断与审计**：先写下物理假设，说明改哪个尺寸、预期往哪个方向变，再去试；同时核对每个结论确实来自 HFSS 求解文件。
- **M4 建模与队列**：估算尺寸、校验几何、提交求解，并管理异步作业。

## 部分盲测评分（HFSS 2026.1 仿真）

![盲测对比：无工具 vs 启用 M1–M4 工具](docs/assets/blind_scores_anim.gif)

我们用 5 类失谐设计或论文复现任务做了盲测：28 GHz SIW 滤波器、28 GHz SIW 耦合器、宽带一分四 Wilkinson、三频微带电桥和 3D 打印圆极化堆叠天线。

测试规则如下：

- 每个任务最多只能发起 **3 次 HFSS 求解**。
- 模型只拿到指标要求和基线归档，拿不到任何真值答案。
- 对比两种模式：
  - **启用 M1–M4 工具**（`full_m1_m4`）：开放完整的门禁、诊断、审计和建模闭环。
  - **无工具**（`bare_no_m1_m3`）：不提供 M1–M4 的门禁、诊断、审计和建模辅助，只保留提交求解和查询结果两个基础接口。

所有 PVS 分数和通过判定均来自 HFSS 实际收敛求解得到的 Touchstone 与远场数据。原始 `.aedt` 归档有几十 GB，公开仓库没有收录，下表由本机同版本工具求解记录汇总得到：

| 模型 | 启用工具 全带通过 | 启用工具 平均 PVS | 启用工具 平均求解次数 | 无工具 通过 | 无工具 平均 PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 *(2 次工具调用违规)* | 0.479 *(2 次违规按初始 PVS 计分后为 0.211)* |
| **合计（20 组配对）** | **14 / 20 (70%)** | **0.949** | **2.30** | **2 / 20 (10%)** | **0.410** |

在同样的 3 次求解预算下，启用工具后通过率从 10% 提高到 70%，平均 PVS 从 0.410 提高到 0.949，平均每个任务用了 2.30 次求解。

<details>
<summary>按器件查看 5 类盲测明细，以及高阶波导滤波器难点（case_d）</summary>

| 任务 | 器件 | 初始 PVS | 启用工具 通过 / 平均 PVS | 无工具 通过 / 平均 PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW 带通滤波器 | `0.0022` | 4 / 4 · `1.000` | 1 / 4 · `0.635` |
| `case_f` | 28 GHz SIW 短缝隙耦合器 | `0.0000` | 2 / 4 · `0.990` | 1 / 4 · `0.533` |
| `case_g` | 宽带一分四 Wilkinson | `0.4813` | 4 / 4 · `1.000` | 0 / 4 · `0.638` |
| `case_e` | 三频微带分支线电桥 | `0.0005` | 3 / 4 · `0.936` | 0 / 4 · `0.047` |
| `case_h` | 3D 打印圆极化堆叠天线 | `0.0285` | 1 / 4 · `0.821` | 0 / 4 · `0.196` |

- `deepseek-v4.1-flash` 在无工具模式（`bare_no_m1_m3`）下，`case_a` 和 `case_f` 因工具调用违规被判为不合规；把这两次按初始 PVS 计分后，5 个任务的合规均值为 `0.211`。
- 第 6 类更难任务 `case_d`（25 GHz WR34 五阶四零点偏心螺钉波导滤波器，初始 PVS `0.0000`）：在 3 次求解预算内，即便是 `claude-opus-5.5` 也只做到 `0.002`（启用工具，`full_m1_m4`）和 `0.001`（无工具，`bare_no_m1_m3`）。多螺钉高阶波导滤波器在这么小的预算下怎么闭环调谐，我们还在摸索。

</details>

## 安装

需要 Python 3.10 及以上。要用 DSH 插件或跑插件测试，还需要 Node.js 20+（基于内置 `node:test`，无需额外 `npm install`）。如果只做尺寸估算、S 参数门禁、物理降维和单元测试，不需要安装 HFSS。

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
# 若 PowerShell 提示执行策略拦截，可先执行：Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"
# 如需驱动本机 Ansys HFSS 2026.1（pyaedt==1.9.0）：
# pip install -e ".[hfss]"
```

## 使用

### 1. 环境变量（涉及 HFSS 求解时先配好）

只做本地尺寸估算、S 参数门禁或物理降维时，不需要设置环境变量。如果要让 DSH 或 MCP 客户端调用本机 HFSS，请先在当前终端或客户端进程里配好下面几项：

| 变量名 | 说明 | 示例值 |
| --- | --- | --- |
| `RF_BACKEND_PYTHON` | 装好依赖（含 `pyaedt`）的 Python 绝对路径 | `C:\path\to\SimRF-Agent\.venv\Scripts\python.exe` |
| `RF_SOLVER_WORK_DIR` | HFSS 临时工程目录。必须用**纯英文短路径**，避开 Windows 260 字符的路径长度限制 | `C:\hfss_work\rfa` |
| `RF_TOOL_WRITE_SCOPE` | 开启求解和写权限的作用域名称，任意合法标识即可（如 `study-01`）。不设置时工具服务默认只读 | `study-01` |
| `RF_TOOL_SOLVE_BUDGET` | 当前作用域最多能发起的 HFSS 求解次数 | `6` |
| `RF_AUTO_PRUNE_AEDTRESULTS` | 核心数据归档后，自动清理体积很大的网格缓存 | `1` |
| `RF_BLIND_ALLOWED_TOOLS` | 评测或受限模式下允许模型使用的工具白名单，用逗号分隔 | 见 [DSH_INSTALL.md](DSH_INSTALL.md) |

### 2. 独立命令行（不接大模型直接用）

仓库根目录的 [RF-Agent.cmd](RF-Agent.cmd) 可以直接做尺寸估算、调用工具和独立闭环求解（`standalone` 在本机独立运行，不走工具服务权限门禁，只需配置 `RF_SOLVER_WORK_DIR`）：

```powershell
# 1) 查看当前注册的器件族、端口定义以及默认只读导出的 27 项工具 Schema
.\RF-Agent.cmd devices
.\RF-Agent.cmd tools list

# 2) 纯离线计算候选尺寸（不启动 HFSS，输出会标注「电路级预测，未经 HFSS 验证」）
.\RF-Agent.cmd size --device wilkinson --f0-ghz 3.5 --er 3.66 --height-mm 0.762 --json
.\RF-Agent.cmd size --device quarter_wave_transformer --f0-ghz 2.4 --reference-ohm 50 --load-ohm 100
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器尺寸，两个输出之间有隔离电阻"

# 3) 直接按工具名传 JSON 参数调用（stdin 传参）
'{"device":"wilkinson"}' | .\RF-Agent.cmd tools call rf_size_device
.\RF-Agent.cmd tools call rf_m4_list_devices

# 4) 独立 HFSS 闭环建模与预算内自动修正（需本机安装 HFSS 2026.1 与 pyaedt==1.9.0）
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2

# 5) 后台排队运行与进度查询（standalone 退出码：0=全带通过，2=已求解但未达标，1=执行出错）
.\RF-Agent.cmd standalone --device branchline --max-repairs 4 --background
.\RF-Agent.cmd jobs list
.\RF-Agent.cmd jobs status <job_id>
```

### 3. DSH Desktop（图形界面）

在装有 Dataelem DSH Desktop 的机器上，先打包注册插件，再启动桌面端：

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui   # 或者直接双击根目录 RF-Agent-UI.cmd
```

第一次启动时如果没看到「RF 设计」预设，关掉桌面端再打开一次就好。新建会话选择「RF 设计」后，会加载「RF 建模审核与物理反馈」面板。接下来可以按平时的工程流程提需求：

1. 先描述需求：“我想做一个 3.5 GHz 的三端口同相等分 Wilkinson 功分器，输出之间接隔离电阻。”工具会给出候选几何预览，并标注未经 HFSS 验证。
2. 调整参数：“把两条四分之一波长支路宽度改成 1.0 mm，其他保持不变。”
3. 确认求解：“按当前尺寸提交 HFSS 求解，最多修正 2 次。”

也可以用内置的网页界面启动，它会给出一个临时访问地址：

```powershell
.\RF-Agent.cmd ui --web --port 8892 --write-scope study-01 --solve-budget 6
```

### 4. DSH CLI（无界面命令行）

用源码版 DSH（获取与构建步骤见 [DSH_INSTALL.md](DSH_INSTALL.md)）挂载 [rf-agent.patch.yml](rf_agent/integrations/dsh/rf-agent.patch.yml)，就可以在命令行里无界面运行：

```powershell
$rfProject = (Get-Location).Path
$rfPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-agent.patch.yml"
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path

# 只读模式（不消耗求解次数，适合尺寸估算与 S 参数体检）
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode read-only `
  "用 rf_list_devices 列出可用器件，再用 rf_size_device 计算 3.5 GHz Wilkinson 候选尺寸。"

# 开启 HFSS 求解与写权限（需先设置作用域、预算和短路径）
$env:RF_TOOL_WRITE_SCOPE = "study-01"
$env:RF_TOOL_SOLVE_BUDGET = "6"
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode workspace-write `
  --add-dir "$rfProject\runs\rf_jobs" --add-dir "$rfProject\runs\rf_agent" `
  --add-dir "$rfProject\runs\rf_model_audits" --add-dir "$rfProject\hub\rag" `
  --add-dir "C:\hfss_work\rfa" "检查允许的 RF 工具并开始仿真。"
```

如何复用 DSH Desktop 的本地凭据、遇到 Windows ACL 报错时怎么回退、`RF_BLIND_ALLOWED_TOOLS` 白名单怎么过滤，见 [DSH_INSTALL.md](DSH_INSTALL.md)。

### 5. 标准 stdio MCP 接入（其他 Agent 客户端）

支持标准 stdio MCP 的客户端都可以直接启动根目录的 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)。在项目根目录运行下面这行 PowerShell，会输出一段带绝对路径的 `mcpServers` 配置：

```powershell
@{mcpServers=@{rf=@{command='cmd.exe';args=@('/d','/c','call',(Resolve-Path '.\RF-Agent-MCP.cmd').Path)}}} | ConvertTo-Json -Depth 6
```

如果要允许外部 MCP 客户端发起 HFSS 求解，可以在客户端配置里一起传入环境变量（配置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 后，会在默认 27 项只读工具之外额外开放 `rf_submit_design`、`rf_m4_submit_trial` 等 7 项提交工具）。只做只读调用时，去掉这两个变量即可：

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

接入并开启求解权限后，典型的调用顺序如下：

1. `rf_list_devices` / `rf_size_device`：查看端口定义，估算几何尺寸。
2. `rf_validate_geometry`：静态校验几何描述（IR）。
3. `rf_submit_design`（或面向复杂/论文器件的 `rf_m4_submit_trial`）：带上唯一的 `request_id` 提交异步求解。
4. `rf_job_status`：查询作业是否完成。
5. `rf_get_run` / `rf_m1_validity_gate`：读取 HFSS 求解得到的 `.aedt` / `.sNp` 数据和门禁结果。

## 工具和器件

默认只读模式下，工具集一共导出 27 个函数（配置写入作用域和预算后会再开放 7 个求解与 3D 审计提交工具）。M1–M4 的详细参数、返回字段和串联调用示例单独整理在 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)。下面是各组工具的分工：

- **M1 门禁与降维**（`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`）：检查模型是否有效、数据在物理上是否自洽，再用 SVD、特征模、群时延等方法找出问题所在。这组工具不消耗 HFSS 求解次数。
- **M2/M3 诊断与审计**（`rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`）：要求先登记物理假设和预期的变化方向，再做试验；提交前通过可加工性预检门禁（`rf_m4_realizability_gate`）筛查候选几何，并核对结论确实来自对应的 `.aedt` / `.sNp` 文件。
- **M4 建模、分阶段与队列**（`rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_stage_status`, `rf_stage_handoff`, `rf_job_status` 等）：负责候选尺寸估算、几何静态校验、分阶段交接，以及异步 HFSS 作业的状态查询。
- **知识库与耦合辅助**（`rf_query_knowledge`, `rf_find_cases`, `rf_get_case`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`）：离线检索 L1–L4 方法卡片和历史案例。检索结果只能帮助理解问题，不能替代仿真。

<details>
<summary>查看默认只读导出的 27 个工具与写权限开放的 7 个提交工具</summary>

- **默认只读工具（27 项）**：`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`, `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`, `rf_m4_list_devices`, `rf_list_devices`, `rf_design_turn`, `rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_list_runs`, `rf_get_run`, `rf_job_status`, `rf_stage_status`, `rf_stage_handoff`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`, `rf_query_knowledge`, `rf_find_cases`, `rf_get_case`
- **写入/求解提交工具（7 项，需配置 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET`）**：`rf_submit_design`, `rf_submit_build`, `rf_submit_repair`, `rf_submit_model_audit`, `rf_m4_submit_reproduce`, `rf_m4_submit_trial`, `rf_m4_submit_audit_3d`

</details>

器件方面，目前覆盖常见的平面微带无源器件，包括分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波长变换器和单支节匹配等，另外还有一部分参数化的多端口、SIW、波导和天线模板。完整的支持列表和端口定义可以运行 `.\RF-Agent.cmd devices` 或调用 `rf_m4_list_devices` 查看。

## 测试

在仓库根目录可以直接跑离线自检，不需要 HFSS 许可证：

```powershell
pytest -q
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd tools list
```

## 工程约定和目前局限

- 解析公式、传输线估算和代理模型给出的结果都只是候选，输出里会标注「未经 HFSS 验证」，不能直接当作最终性能结论。更多约定见 [AGENTS.md](AGENTS.md)。
- 目前主要在 Windows + Ansys HFSS 2026.1 上验证过，还没有适配 Linux 和开源电磁求解器。参数化模板和部分文档也还在整理。
- 小预算下的高阶多螺钉波导滤波器调谐（如上文的 `case_d`）目前还解决不了。

遇到问题或有想法，欢迎到 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 交流。

## License

[MIT](LICENSE)
