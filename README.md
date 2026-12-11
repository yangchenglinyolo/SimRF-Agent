# SimRF-Agent

一组给大模型用的射频工程和 HFSS 仿真工具，支持接入 DSH Desktop、DSH CLI、stdio MCP 客户端或命令行独立使用。

这套工具是从日常射频设计工作流里抽出来的早期版本，目前还很不完善，很多器件模板、边界检查和文档都在边用边改。如果你跑测试或实际接入时发现 Bug、对某个物理判据有疑问，或者想补新的器件支持，欢迎直接在 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 里提出来。

| 想做什么 | 看这里 |
| --- | --- |
| 本地安装与四种接入示例 | [安装](#安装) · [使用](#使用) |
| 挂载到 DSH Desktop / DSH CLI / stdio MCP | [DSH_INSTALL.md](DSH_INSTALL.md) |
| 查看 M1–M4 详细入参、返回与排障顺序 | [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md) |
| 了解设计约定与提 Bug / 建议 | [AGENTS.md](AGENTS.md) · [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) |

## 结构

![](docs/assets/architecture.svg)

## 部分盲测评分（HFSS 2026.1 实测）

在 5 类失谐或论文复现盲测任务（28 GHz SIW 滤波器、28 GHz SIW 耦合器、宽带一分四 Wilkinson、三频微带电桥、3D 打印圆极化堆叠天线）上，单任务限定 **≤ 3 次 HFSS 求解预算**、输入仅给指标与基线归档（零真值泄漏），对比开启完整 **M1–M4 工具闭环**（`full_m1_m4`）与仅保留基础提交/查询工具（`bare_no_m1_m3`）的表现；全部 PVS 分数和通过判定均来自 HFSS 实际收敛求解的 Touchstone 与远场数据（公开仓库不含几十 GB 原始 `.aedt` 归档，下表记录自本机同版本工具实测）：

| 模型 | M1–M4 全带通过 | M1–M4 平均 PVS | M1–M4 平均求解次 | 裸调通过 | 裸调平均 PVS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `claude-opus-5.5` | **5 / 5** | **1.000** | 2.00 | 1 / 5 | 0.596 |
| `gpt-6.2-sol` | **4 / 5** | **0.894** | 2.20 | 1 / 5 | 0.391 |
| `glm-5.3-flash` | **3 / 5** | **0.988** | 2.40 | 0 / 5 | 0.173 |
| `deepseek-v4.1-flash` | **2 / 5** | **0.915** | 2.60 | 0 / 5 *(2 次违规)* | 0.479 *(合规 0.211)* |
| **合计（20 组配对）** | **14 / 20 (70%)** | **0.949** | **2.30** | **2 / 20 (10%)** | **0.410** |

<details>
<summary>按器件查看 5 类盲测明细及高阶波导滤波器难点（case_d）</summary>

| 任务 | 器件 | 初始 PVS | M1–M4 通过 / 平均 PVS | 裸调通过 / 平均 PVS |
| --- | --- | :---: | :---: | :---: |
| `case_a` | 28 GHz SIW 带通滤波器 | `0.0022` | 4 / 4 · `1.000` | 1 / 4 · `0.635` |
| `case_f` | 28 GHz SIW 短缝隙耦合器 | `0.0000` | 2 / 4 · `0.990` | 1 / 4 · `0.533` |
| `case_g` | 宽带一分四 Wilkinson | `0.4813` | 4 / 4 · `1.000` | 0 / 4 · `0.638` |
| `case_e` | 三频微带分支线电桥 | `0.0005` | 3 / 4 · `0.936` | 0 / 4 · `0.047` |
| `case_h` | 3D 打印圆极化堆叠天线 | `0.0285` | 1 / 4 · `0.821` | 0 / 4 · `0.196` |

- `deepseek-v4.1-flash` 在 `bare_no_m1_m3` 模式下的 `case_a` 与 `case_f` 因工具调用违规记为不合规；合规均值按违规次保留初始 PVS 计为 `0.211`。
- 第 6 类更难任务 `case_d`（25 GHz WR34 五阶四零点偏心螺钉波导滤波器，初始 PVS `0.0000`）：在 3 次求解预算内，即便是 `claude-opus-5.5` 也仅到达 `0.002`（`full_m1_m4`）与 `0.001`（`bare_no_m1_m3`），多螺钉高阶波导滤波器在超小预算下的闭环调谐仍在探索中。

</details>

## 安装

需要 Python 3.10 及以上版本；如果要用 DSH 插件或跑插件测试，还需要 Node.js 20+。只做尺寸估算、S 参数门禁、物理降维和单测不需要安装 HFSS。

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"
# 如需驱动本机 Ansys HFSS 2026.1（pyaedt==1.9.0）：
# pip install -e ".[hfss]"
```

## 使用

### 1. 环境变量（涉及 HFSS 求解时先配好）

只做本地尺寸估算、S 参数门禁或物理降维不需要额外环境变量；如果需要让工具调用本机 HFSS，请先在当前终端或客户端进程里配好下面几项：

| 变量名 | 说明 | 示例值 |
| --- | --- | --- |
| `RF_BACKEND_PYTHON` | 实际安装好依赖（含 `pyaedt`）的 Python 路径 | `.venv\Scripts\python.exe` |
| `RF_SOLVER_WORK_DIR` | HFSS 临时工程目录，必须是**纯英文短路径**，避开 Windows 260 字符限制 | `C:\hfss_work\rfa` |
| `RF_TOOL_WRITE_SCOPE` | 开启求解与写权限的作用域名称（任意合法标识，默认只读） | `study-01` |
| `RF_TOOL_SOLVE_BUDGET` | 当前作用域最多允许发起的 HFSS 求解次数 | `6` |
| `RF_AUTO_PRUNE_AEDTRESULTS` | 归档完核心数据后自动清理重型网格缓存 | `1` |
| `RF_BLIND_ALLOWED_TOOLS` | 评测或受限模式下暴露给模型的工具白名单（逗号分隔） | 见 [DSH_INSTALL.md](DSH_INSTALL.md) |

### 2. 独立命令行（不接大模型直接用）

仓库根目录的 `RF-Agent.cmd` 可以直接运行尺寸估算、工具调用和独立闭环求解：

```powershell
# 1) 查看当前注册的器件族、端口定义以及全部 27 项工具 Schema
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

### 3. DSH Desktop（图形界面交互）

在装有 Dataelem DSH Desktop 的环境下，先打包注册插件，再启动桌面端：

```powershell
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
python -m rf_agent.integrations.dsh.pack_desktop
.\RF-Agent.cmd ui   # 或者直接双击根目录 RF-Agent-UI.cmd
```

首次启动如果没看到「RF 设计」预设，关掉桌面端重新打开一次即可。新建会话后选择「RF 设计」，会加载「RF 建模审核与物理反馈」面板，对话可以直接按工程流程提需求：

1. 先问：“我想做一个 3.5 GHz 的三端口同相等分 Wilkinson 功分器，输出之间接隔离电阻。”（工具会给出候选几何预览并标注未经 HFSS 验证）
2. 调整参数：“把两条四分之一波长支路宽度改成 1.0 mm，其他保持不变。”
3. 确认求解：“按当前尺寸提交 HFSS 求解，最多修正 2 次。”

也可以改用内置网页界面启动（自带临时访问地址）：

```powershell
.\RF-Agent.cmd ui --web --port 8892 --write-scope bridge-study-01 --solve-budget 6
```

### 4. DSH CLI（Headless 命令行）

用源码版 DSH 挂载 [rf-agent.patch.yml](rf_agent/integrations/dsh/rf-agent.patch.yml) 即可在命令行无界面运行：

```powershell
$rfProject = (Get-Location).Path
$rfPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-agent.patch.yml"
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path

# 只读模式（不消耗求解次数，适合尺寸估算与 S 参数体检）
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode read-only `
  "用 rf_list_devices 列出可用器件，再用 rf_size_device 计算 3.5 GHz Wilkinson 候选尺寸。"

# 开启 HFSS 求解与写权限（需先设置作用域、预算和短路径）
$env:RF_TOOL_WRITE_SCOPE = "rf_study_01"
$env:RF_TOOL_SOLVE_BUDGET = "6"
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode workspace-write `
  --add-dir "$rfProject\runs\rf_jobs" --add-dir "$rfProject\runs\rf_agent" `
  --add-dir "$rfProject\runs\rf_model_audits" --add-dir "$rfProject\hub\rag" `
  --add-dir "C:\hfss_work\rfa" "检查允许的 RF 工具并开始仿真。"
```

复用 DSH Desktop 本地凭据、Windows ACL 报错回退方式以及 `RF_BLIND_ALLOWED_TOOLS` 白名单过滤细节，见 [DSH_INSTALL.md](DSH_INSTALL.md)。

### 5. 标准 stdio MCP 接入（其他 Agent 客户端）

任何支持标准 stdio MCP 的客户端都可以直接拉起根目录的 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)。在项目根目录运行下面这句 PowerShell 会输出包含绝对路径的 `mcpServers` 配置：

```powershell
@{mcpServers=@{rf=@{command='cmd.exe';args=@('/d','/c','call',(Resolve-Path '.\RF-Agent-MCP.cmd').Path)}}} | ConvertTo-Json -Depth 6
```

如果需要允许外部 MCP 客户端发起 HFSS 求解，可以在客户端配置里一并传入环境变量（只读调用时去掉 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 即可）：

```json
{
  "mcpServers": {
    "rf": {
      "command": "cmd.exe",
      "args": ["/d", "/c", "call", "<你的仓库路径>\\RF-Agent-MCP.cmd"],
      "env": {
        "RF_BACKEND_PYTHON": "<你的仓库路径>\\.venv\\Scripts\\python.exe",
        "RF_SOLVER_WORK_DIR": "C:\\hfss_work\\rfa",
        "RF_TOOL_WRITE_SCOPE": "mcp-study-01",
        "RF_TOOL_SOLVE_BUDGET": "6"
      }
    }
  }
}
```

接入后典型的工具调用顺序是：`rf_list_devices` / `rf_size_device`（看端口和估算几何） → `rf_validate_geometry`（静态校验 IR） → `rf_submit_design`（带唯一 `request_id` 提交异步求解） → `rf_job_status`（查询作业完成状态） → `rf_get_run` / `rf_m1_validity_gate`（读取实测 `.aedt` / `.sNp` 与门禁结果）。

## 工具和器件

工具集一共导出 27 个函数，其中 M1–M4 的详细参数、返回字段和串联调用示例单独整理在 [docs/M1_M4_TOOLS.md](docs/M1_M4_TOOLS.md)，这里只做简要分工说明：

- M1 门禁与降维（`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`）：检查模型有效性和物理一致性，用 SVD、特征模、群时延等工具找问题，不消耗 HFSS 求解次数。
- M2/M3 诊断与审计（`rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`）：要求先登记物理假设和预期变化符号再做试验，提交前检查几何可实现性并核对 `.aedt` / `.sNp` 溯源。
- M4 建模、分阶段与队列（`rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_stage_status`, `rf_stage_handoff`, `rf_job_status` 等）：候选尺寸估算、几何静态校验、分阶段交接以及异步 HFSS 作业状态查询。
- 知识库与耦合辅助（`rf_query_knowledge`, `rf_find_cases`, `rf_get_case`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`）：离线检索 L1–L4 方法卡片和历史案例（只作解释参考，不能替代仿真）。

<details>
<summary>查看全部 27 个工具名称</summary>

`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`, `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`, `rf_m4_list_devices`, `rf_list_devices`, `rf_design_turn`, `rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_list_runs`, `rf_get_run`, `rf_job_status`, `rf_stage_status`, `rf_stage_handoff`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`, `rf_query_knowledge`, `rf_find_cases`, `rf_get_case`

</details>

器件方面目前覆盖常见平面微带无源器件（分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波变换器、单支节匹配等）和一部分参数化多端口/SIW/波导/天线模板，具体支持列表和端口定义可以运行 `.\RF-Agent.cmd devices` 或调用 `rf_m4_list_devices` 查看。

## 测试

仓库根目录下可以直接跑离线自检（不需要 HFSS 许可证）：

```powershell
pytest -q
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd tools list
```

## 工程约定和目前局限

- 解析公式、传输线估算和代理模型的结果只能算候选（会标记「未经 HFSS 验证」），不能直接当成最终性能结论（更多约定见 [AGENTS.md](AGENTS.md)）。
- 目前主要在 Windows + Ansys HFSS 2026.1 下验证，Linux 和开源 EM 求解器还没有适配；参数化模板和部分文档也还在持续整理中。

## License

[MIT](LICENSE)
