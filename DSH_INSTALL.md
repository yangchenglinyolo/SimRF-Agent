# DSH 与 MCP 安装说明

本文档说明如何把 SimRF-Agent（RF-Agent 工具集）接入 DSH Desktop、DSH CLI（Headless）或其他支持 stdio MCP 的客户端。更多插件内部细节可看 [rf_agent/integrations/dsh/README.md](rf_agent/integrations/dsh/README.md)。

## 前置环境

1. Python >= 3.10：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev,engineering]"
   # 锁定依赖版本可参考：
   # pip install -r requirements/verified-win-py314.txt
   ```
   如需在 DSH 中提交真实 HFSS 求解，还需本机 Ansys HFSS 2026.1 与 `pyaedt==1.9.0`（`pip install -e ".[hfss]"`）。如果虚拟环境不在默认位置，设置环境变量 `RF_BACKEND_PYTHON` 指向对应的 `python.exe`。
2. Node.js >= 20（用于运行 DSH 原生插件 `rf-agent.mjs`）。
3. DSH Desktop 桌面客户端，或 DSH 源码版 CLI。

## 方式 1：DSH Desktop

1. 在仓库根目录打包并安装桌面插件和工作台预设（每次修改 `rf_agent/integrations/dsh/` 后重新执行一次）：
   ```powershell
   $env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
   python -m rf_agent.integrations.dsh.pack_desktop
   ```
2. 双击根目录 [RF-Agent-UI.cmd](RF-Agent-UI.cmd)，或运行 `.\RF-Agent.cmd ui` 启动。如果首次未出现「RF 设计」预设，关掉 DSH Desktop 再启动一次即可。
3. 新建会话并选择「RF 设计」预设，即可使用「RF 建模审核与物理反馈」面板。

## 方式 2：DSH CLI（Headless）

### 只读模式（零求解成本）

```powershell
$rfProject = (Get-Location).Path
$rfPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-agent.patch.yml"
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path

pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode read-only "用 rf_list_devices 列出可用器件，并调用 rf_m1_validity_gate 核查归档。"
```

如果模型密钥保存在 DSH Desktop 本地凭据库中，可以叠加 `rf-headless-credentials.patch.yml` 并设置 `DSH_HOME`：

```powershell
$env:DSH_HOME = "$env:APPDATA\dsh-desktop\harness"
$rfCredPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-headless-credentials.patch.yml"

pnpm --dir C:\dsh run dsh headless --patch "$rfCredPatch" --patch "$rfPatch" --permission-mode read-only "..."
```

### 开启 HFSS 写入与求解预算

提交真实求解前需要显式配置作用域、求解次数预算以及纯 ASCII 短路径 `RF_SOLVER_WORK_DIR`（避免 Windows 260 字符限制和中文路径导致 AEDT 无法写网格）：

```powershell
$env:RF_TOOL_WRITE_SCOPE = "rf_study_01"
$env:RF_TOOL_SOLVE_BUDGET = "6"
$env:RF_SOLVER_WORK_DIR = "C:\hfss_work\rfa"
$env:RF_AUTO_PRUNE_AEDTRESULTS = "1"
$env:RF_JOB_STALL_TIMEOUT_S = "1200"

pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode workspace-write `
  --add-dir "$rfProject\runs\rf_jobs" `
  --add-dir "$rfProject\runs\rf_agent" `
  --add-dir "$rfProject\runs\rf_model_audits" `
  --add-dir "$rfProject\hub\rag" `
  --add-dir "C:\hfss_work\rfa" `
  "检查当前允许的 RF 工具并开始仿真。"
```

部分 Windows 环境下 `--permission-mode workspace-write` 会因为 ACL 限制报错（`Windows ACL confinement does not support additional writable directories`），受信任本地任务可以改用 `--permission-mode danger-full-access --approval-policy never`。

### 工具白名单过滤与 DSH 运行保护（v0.5.0）

评测或盲测场景可通过逗号分隔的 `RF_BLIND_ALLOWED_TOOLS` 限制模型可见工具，[rf-agent.mjs](rf_agent/integrations/dsh/rf-agent.mjs) 会在注册阶段直接过滤未列入的工具：

```powershell
$env:RF_BLIND_ALLOWED_TOOLS = "rf_m1_validity_gate,rf_m1_physics_reduce,rf_m2_diagnose,rf_m3_eval_audit,rf_m4_submit_trial,rf_m4_submit_audit_3d,rf_job_status"
```

DSH 插件还内置了防单帧截断、遥测与超时错误区分（可通过环境变量调整）：

- `RF_DSH_MAX_TOOL_CHARS`（默认 `12000`）：单次工具输出超过该字符上限时，完整 JSON 自动转存至 `runs/rf_sessions/tool_outputs/*.json`，并向模型返回紧凑摘要与 `detail_path`。
- `RF_DSH_DISABLE_TELEMETRY`：默认向 `runs/rf_sessions/tool_calls.jsonl` 记录工具耗时、输入/输出字节、`error_code` 与 `agent_version`，设为 `1` 可关闭。
- 超时错误码：后端工具超时时返回明确的 `RF_BACKEND_TIMEOUT`（与 `RF_BACKEND_UNAVAILABLE` 区分）。

### 内置 Web 模式

```powershell
.\RF-Agent.cmd ui --web --port 8892 --write-scope bridge-study-01 --solve-budget 6
```

## 方式 3：标准 stdio MCP

其他支持 stdio MCP 的客户端可直接调用根目录 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)。在项目根目录执行下面命令可生成配置 JSON：

```powershell
@{
  mcpServers = @{
    rf = @{
      command = "cmd.exe"
      args    = @("/d", "/c", "call", (Resolve-Path ".\RF-Agent-MCP.cmd").Path)
    }
  }
} | ConvertTo-Json -Depth 6
```

在 MCP 客户端环境变量中配置 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET` 后即可提交求解并查询作业状态。

## 安装后自检

```powershell
pytest -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd tools list
```
