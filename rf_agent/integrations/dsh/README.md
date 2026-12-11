# 将 RF-Agent 工具装入 DSH

在 DSH 启动命令中追加本目录的 `rf-agent.patch.yml` 绝对路径即可。插件通过原生 `ctx.tools.register` 挂载工具，参数 Schema 和执行逻辑来自项目的 `rf_agent.capabilities`。已验证的 DSH commit 为 `fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159`。

## 从项目入口打开

在项目根双击 `RF-Agent-UI.cmd`，或运行 `.\RF-Agent.cmd ui`。装有 Dataelem 的 DSH Desktop 时，入口启动桌面应用。新建会话选择「RF 设计」，在模型菜单沿用已配置的 DSH 模型。「RF 设计」预设加载「RF 建模审核与物理反馈」工作台面板，内置「建模审核」「物理反馈」「论文复现」三项快捷工作流。首次安装的桌面端会先初始化配置。初始化后关闭桌面端并从项目入口再次打开，载入 RF 预设。修改 `rf_agent/integrations/dsh/` 后，可运行 `python -m rf_agent.integrations.dsh.pack_desktop` 重新打包桌面插件。

`.\RF-Agent.cmd ui --web` 使用固定版本 DeepSeek Harness 自带的网页界面。网页模式自动打开带临时本机访问凭据的地址。按照原版 DSH 的页面配置所用模型。这个独立网页配置和 DSH 会话保存在 `runs/rf_dsh_web/home`。

普通入口可整理需求草案、预检候选几何，并从已归档的 HFSS 结果复核物理指标。输入归档编号时，可以直接问「审核这个版本的建模条件和全带验收，给出同次工程和 Touchstone」。候选预检与已归档工程的原生复审分别报告。需要提交原生建模、复审或修正作业时，从固定版本的 DSH 网页入口指定作业范围和求解预算。

```powershell
.\RF-Agent.cmd ui --web --port 8892 --write-scope bridge-study-01 --solve-budget 6
```

## 可选的离线验收

在 RFDesignBench 项目根目录执行：

```powershell
$rfPython = "$env:USERPROFILE\aris-mcp\pyaedt-mcp-venv\python.exe"
& $rfPython -X utf8 -B -m rf_agent.integrations.dsh.verify --run-id baseline_002
```

该固定实验使用之前封存的本机模型与原版 DSH，独立于常规交互入口。它调用一次 `rf_get_run`，将模型收到的结果和 Session 中的工具结果分别与 Python 独立复算对照。输出含实际 Session 路径、调用 ID、AEDT、S4P 和文件哈希。此验收复用已有求解。

## 挂载到自己的 DSH 配置

已配置可用模型的 DSH 源码版可在项目根目录执行下面的命令。如需启用其他模型的配置文件，将已有的模型 `--patch` 参数放在 RF 插件补丁前；若在 `headless` 模式下复用 DSH Desktop 凭据库（`DSH_HOME=%APPDATA%\dsh-desktop\harness`），请额外追加 `rf-headless-credentials.patch.yml` 以启用 `dsh-credentials-local`。

```powershell
$rfProject = (Get-Location).Path
$rfPatch = Join-Path $rfProject 'rf_agent/integrations/dsh/rf-agent.patch.yml'
$env:RF_BACKEND_PYTHON = "$env:USERPROFILE\aris-mcp\pyaedt-mcp-venv\python.exe"
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode read-only "用 rf_get_run 查询 baseline_002，并给出对应工程与 S4P 路径。"
```

只读会话默认提供 18 项只读工具（含 8 项常规设计/求解追踪工具、6 项知识检索与双电桥案例回放工具，以及 4 项 M1–M4 门禁/诊断/声明审计/清单工具：`rf_m4_list_devices`、`rf_m1_validity_gate`、`rf_m2_diagnose`、`rf_m3_eval_audit`）。`rf_design_turn` 接收用户本轮的原文 `message` 和上一轮返回的 `state`，支持澄清需求、生成几何和修改尺寸。`rf_list_devices` 列出全部 6 类已登记器件族（`branchline`、`wilkinson`、`wilkinson_1to4`、`rat_race`、`quarter_wave_transformer`、`single_stub`）的端口定义、可执行操作和固定求解频带。`rf_size_device` 接受器件和中心频率，目前原生 HFSS 建模支持前 5 类，开路单支节（`single_stub`）支持候选综合与 Geometry IR 预检。所有尺寸预览均为电路级预测，未经 HFSS 验证。

`rf_list_runs` 和 `rf_validate_geometry` 支持已登记原生器件的归档查询与几何预检。`rf_synthesize_geometry` 使用分支线电桥的参考工程综合候选尺寸。`rf_job_status` 跟踪求解队列。`rf_get_run` 对已归档的工程复核全波数据，三端口/五端口任务分别传入 `{"device":"wilkinson","run_id":"实际运行编号"}` 或 `"wilkinson_1to4"`。电桥采用四端口 S4P，二路 Wilkinson 采用宽带与离散验收 S3P，一分四 Wilkinson 采用 S5P。

可通过一次只读 DSH 模型调用复核 5 GHz、100 Ω 负载变换器的候选尺寸。

```powershell
& $rfPython -X utf8 -B -m rf_agent.integrations.dsh.verify --size-device quarter_wave_transformer --f0-ghz 5 --load-ohm 100
```

综合工具将完整工作表写入原生 DSH Session 的工具结果元数据，模型可见内容包含候选 Geometry IR、证据状态以及参考工程和 S4P 路径。

需要提交 HFSS 作业时，宿主先设置写入范围、求解工作目录（默认 `C:\hfss_work\rfa`，可通过 `RF_SOLVER_WORK_DIR` 指定纯 ASCII 短路径）和该范围的总求解额度，再为 DSH 开放队列、归档、审核、案例库与求解目录。一个逻辑任务的重试沿用同一范围。预算按提交时的上限预留。

```powershell
$env:RF_TOOL_WRITE_SCOPE = 'bridge-study-01'
$env:RF_TOOL_SOLVE_BUDGET = '6'
pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode workspace-write --add-dir "$rfProject\runs\rf_jobs" --add-dir "$rfProject\runs\rf_agent" --add-dir "$rfProject\runs\rf_model_audits" --add-dir "$rfProject\hub\rag" --add-dir "C:\hfss_work\rfa" "列出本次会话可用的 RF 工具。"
```

此模式增加七项提交能力：

| 工具 | 执行内容 |
| --- | --- |
| `rf_submit_design` | 验证 `branchline`（3.1–3.9 GHz）、`wilkinson`（3.325–3.675 GHz）、`wilkinson_1to4`（1.5–4.0 GHz 树形一分四）、`rat_race`（3.325–3.675 GHz 差/和模双激励）或 `quarter_wave_transformer` 原生 HFSS 闭环设计与修正。 |
| `rf_submit_build` | 按传入的 Geometry IR 新建原生 HFSS 工程并求解（设计级变量、实体铜 `solve_inside=False`、空气盒与面接触检查）。 |
| `rf_submit_repair` | 从已验证的基准工程执行有限轮几何修正。 |
| `rf_submit_model_audit` | 在独立 AEDT 实例中打开已求解工程的副本，测量原生几何、设计变量与端口并导出三视图。 |
| `rf_submit_a_short_match` | 提交 `A_short` 四端口短桩匹配 HFSS 单次求解，核查 3.4 GHz 最差端口回损。 |
| `rf_m4_submit_reproduce` | 为 7 款非阵列 v4 复杂/毫米波/IEEE 论文器件排队提交原生参数化 HFSS 2026.1 复现求解。 |
| `rf_m4_submit_audit_3d` | 在无新求解的前提下打开 M4 已求解工程执行独立 3D 几何/网格重叠/材料/变量审计与截图导出。 |

插件在工具列表生成时及提交时核对当前会话权限。队列返回 `id`，由 `rf_job_status` 查询进度和交付的 `run_id`，再用 `rf_get_run` 检查约束、工程及导出。提交作业必传 `request_id`。响应超时后用同一份输入和 ID 查回提交凭据。工具错误携带 `code`、`field`、`message`、`retryable`。后台失败由查询结果的 `state` 和 `job_error` 表示，HFSS 性能判定由完成结果中的约束字段表示。可在项目根运行 `node --test rf_agent/integrations/dsh/plugin.test.mjs` 检查权限切换。

## 冻结评测所用归档

在评测宿主配置 `RF_TOOL_ARCHIVE_SCOPE` 指向冻结 JSON 文件，并在 `RF_TOOL_ARCHIVE_SHA256` 写入文件的 SHA-256。文件示例为 `{"readable_runs":["baseline_002","wilkinson:wk_reference"],"calibration_runs":["baseline_002"]}`。分支线工程使用裸 ID，Wilkinson 和环形电桥使用 `wilkinson:` 或 `rat_race:` 加工程 ID。校准集合只包含允许读取的分支线工程。

设置冻结范围后，分支线综合必须显式指定已准入的参考工程或校准列表。几何诊断只得到授权归档的当前报告。该会话用 `rf_job_status` 查询同一范围内生成的作业。封存评估使用仅暴露已配置 RF 工具的会话。
