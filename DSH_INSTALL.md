# 将 SimRF-Agent（RF-Agent 工具集）安装并接入 DSH（DeepSeek Harness）

本文档说明如何把 **SimRF-Agent** 仓库的 **RF-Agent 工具集**（包括器件尺寸综合、物理降维、M1 有效性/一致性/指标门禁、M2 因果诊断与任务规划、M3 审计，以及 M4 HFSS 2026.1 参数化求解/独立 3D 几何审计）安装到 **DSH Desktop**、**DSH 源码版 / CLI（Headless）** 或其他支持 **MCP** 的 Agent 宿主中。

> 更多内部接口与冻结评测协议细节，也可同时参阅 [rf_agent/integrations/dsh/README.md](rf_agent/integrations/dsh/README.md)。

---

## 一、前置环境与依赖

1. **Python 环境**（必需，`Python >= 3.10`）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev,engineering]"
   # 或安装完整锁定依赖：
   # pip install -r requirements/verified-win-py314.txt
   ```
   - 如需在 DSH 中提交真实 **Ansys HFSS** 求解，还需安装 `pyaedt==1.9.0` 与本机 **HFSS 2026.1**（或 `pip install -e ".[hfss]"`）。
   - 若虚拟环境不在默认路径，设置环境变量 `RF_BACKEND_PYTHON` 指向你的 `python.exe` 绝对路径（例如 `C:\Users\<user>\aris-mcp\pyaedt-mcp-venv\python.exe` 或 `.venv\Scripts\python.exe`）。
2. **Node.js**（必需，用于运行 DSH 原生插件 `rf-agent.mjs`）：`Node.js >= 20`（已在 Windows `v24.20.0` 验证）。
3. **DSH 运行时**（二选一）：
   - **Dataelem DSH Desktop** 桌面端；或
   - **DSH 源码版 CLI**（已验证 commit：`fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159`）。

---

## 二、方式 1：安装到 DSH Desktop（桌面客户端 + 工作台面板）

适合日常交互式射频器件设计、模型审核与论文复现：

1. **打包 / 安装桌面插件与 RF 工作台预设**：
   在仓库根目录执行（每次修改 `rf_agent/integrations/dsh/` 后也可重新执行）：
   ```powershell
   python -m rf_agent.integrations.dsh.pack_desktop
   ```
   如需指定 Python 解释器：
   ```powershell
   $env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
   python -m rf_agent.integrations.dsh.pack_desktop
   ```
2. **启动桌面端**：
   - 双击根目录 [RF-Agent-UI.cmd](RF-Agent-UI.cmd)，或在终端运行：
     ```powershell
     .\RF-Agent.cmd ui
     ```
   - 首次安装会先初始化 DSH Desktop 配置；若首次未看到「RF 设计」预设，关闭 DSH Desktop 后再次运行 `.\RF-Agent.cmd ui` 即可载入。
3. **使用工作台**：
   在 DSH Desktop 新建会话并选择 **「RF 设计」** 预设，即可在模型菜单选用已配置的模型，并自动加载 **「RF 建模审核与物理反馈」** 面板及 **「建模审核」「物理反馈」「论文复现」** 三项快捷工作流。

---

## 三、方式 2：挂载到 DSH 源码版 / CLI（Headless 与评测模式）

DSH 原生插件通过 [rf-agent.patch.yml](rf_agent/integrations/dsh/rf-agent.patch.yml) 与 [rf-agent.mjs](rf_agent/integrations/dsh/rf-agent.mjs) 挂载，后端逻辑来自 `rf_agent.capabilities`。

### 3.1 只读挂载（零 HFSS 成本：尺寸预测 + 物理诊断 + 门禁审查）

在仓库根目录执行：

```powershell
$rfProject = (Get-Location).Path
$rfPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-agent.patch.yml"
$env:RF_BACKEND_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path

pnpm --dir C:\dsh run dsh headless --patch "$rfPatch" --permission-mode read-only "用 rf_list_devices 列出可用器件，并调用 rf_m1_validity_gate 核查归档。"
```

> 说明：如已有自定义模型配置文件，将模型 `--patch` 参数放在 `$rfPatch` 之前；只读模式默认开放只读工具（含 `rf_list_devices`、`rf_size_device`、`rf_m4_list_devices`、`rf_m1_validity_gate`、`rf_m1_physics_reduce`、`rf_m2_diagnose`、`rf_m3_eval_audit` 等）。所有尺寸综合输出均明确标注「电路级预测，未经 HFSS 验证」。

### 3.2 复用 DSH Desktop 本地凭据库（Headless 模式）

如果模型 API 密钥保存在 DSH Desktop 中，可追加 `rf-headless-credentials.patch.yml` 并设置 `DSH_HOME`：

```powershell
$env:DSH_HOME = "$env:APPDATA\dsh-desktop\harness"
$rfCredPatch = Join-Path $rfProject "rf_agent/integrations/dsh/rf-headless-credentials.patch.yml"

pnpm --dir C:\dsh run dsh headless --patch "$rfCredPatch" --patch "$rfPatch" --permission-mode read-only "..."
```

### 3.3 开启 HFSS 写入权限与求解预算

如需让 DSH 中的模型提交真实 HFSS 求解与 3D 几何审计，必须显式设置工作区范围与预算上限，并指定**纯 ASCII 短路径**作为 `RF_SOLVER_WORK_DIR`（规避 Windows 260 字符路径及中文目录导致 AEDT 无法写出网格文件的问题）：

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

> 注意（Windows ACL 限制）：在部分 Windows 环境下，若 DSH `--permission-mode workspace-write` 报错 `Windows ACL confinement does not support additional writable directories`，可改用 `--permission-mode danger-full-access --approval-policy never` 运行受信任的本地任务。

### 3.4 盲测工具白名单过滤（`RF_BLIND_ALLOWED_TOOLS`）

在自动化盲测或受限评测中，可通过 `RF_BLIND_ALLOWED_TOOLS`（逗号分隔工具名）严格限制暴露给模型的工具目录。[rf-agent.mjs](rf_agent/integrations/dsh/rf-agent.mjs) 会在 `apply(ctx)` 注册阶段直接过滤未在白名单内的工具（如 `rf_m4_list_devices`），避免模型触及禁止工具导致作废：

```powershell
$env:RF_BLIND_ALLOWED_TOOLS = "rf_m1_validity_gate,rf_m1_physics_reduce,rf_m2_diagnose,rf_m3_eval_audit,rf_m4_submit_trial,rf_m4_submit_audit_3d,rf_job_status"
```

### 3.5 使用内置 Web 界面模式启动

```powershell
.\RF-Agent.cmd ui --web --port 8892 --write-scope bridge-study-01 --solve-budget 6
```

---

## 四、方式 3：通过 MCP 接入其他 Agent 宿主

除 DSH 原生插件外，任何支持标准 **stdio MCP** 的客户端也可直接使用根目录的 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd)。在项目根目录执行以下 PowerShell 命令生成可直接粘贴进客户端的 `mcpServers` 配置：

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

在 MCP 宿主进程环境变量中配置 `RF_TOOL_WRITE_SCOPE` 与 `RF_TOOL_SOLVE_BUDGET` 后，即可向已登记器件提交 HFSS 求解并追踪作业状态。

---

## 五、安装后自检（推荐）

在仓库根目录依次执行以下三项自检命令，验证 Python 工具逻辑、CLI 注册表与 DSH 插件过滤均正常工作：

```powershell
# 1. 纯代码核心 RF 工具、物理降维、门禁与作业稳定性单元测试（无需 runs/ 仿真归档或 HFSS）
pytest -q

# 2. 验证 DSH 插件白名单工具裁剪逻辑（Node >= 20）
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs

# 3. 验证 CLI 工具目录发现
.\RF-Agent.cmd tools list
```
