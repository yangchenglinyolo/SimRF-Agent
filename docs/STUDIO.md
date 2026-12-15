# RF Studio：本地浏览器与命令行工作台

2026-10-30：现有 Wilkinson 仿真按钮默认调用[双闭环运行时 v1](DUAL_LOOP_RUNTIME.md)，讨论仍可使用已配置模型。多器件与天线阵列通过 `tools.agent.run_design` 统一 CLI 接入；浏览器任务绑定尚未扩展到这些 family。API 可传 `runtime=legacy` 保留旧求解策略。

双击项目根目录 `launch_RFStudio.cmd` 打开浏览器界面，
双击 `launch_RFStudio_CLI.cmd` 进入命令行对话。两者共用本机服务、会话和产物。
服务默认只监听 `http://127.0.0.1:8765`，不会发布到互联网。

## 连接自己的模型

浏览器右上角“API 设置”填写 Base URL（通常以 `/v1` 结尾）、模型 ID 和 API Key。
密钥仅保存在服务进程内存，重启后需重新配置，也可预先设置环境变量：

```powershell
$env:OPENAI_BASE_URL = 'https://你的地址/v1'
$env:OPENAI_API_KEY = '你的密钥'
$env:RFDB_LLM_MODEL = '模型ID'
.\start_studio.ps1
```

模型服务须兼容 `/chat/completions`，支持 system/user 消息、JSON object 响应和 temperature=0。
保存配置不发送测试请求；发送对话才会调用模型。正常讨论调用四个角色各一次；
审核拒绝最多返工一次，角色格式错误最多修复一次，团队上限12次逻辑调用。
会话内容、当前参数与冻结任务卡会发给你配置的模型服务。

## 浏览器功能

- 中文多轮对话，analyst → designer → reviewer → coordinator 协作；审核通过才应用参数。
- 程序检查TaskSpec、候选DFM和候选哈希；审核与总控均同意执行才提交，stop/needs_input不提交。
- 对话按参数哈希读取真实observation/verdict，旧版本单列为历史证据，不使用版本数字推断结果对应关系。
- 设计前的方案、步骤、假设与待确认点；默认方案标注为项目模板。
- 交互式三维几何：拖动旋转、滚轮缩放、等轴测/俯视、分层和放大。
- 同一参数源派生的结构版图、电路拓扑、材料层叠剖面；支持编辑四个现有设计变量。
- 项目真实 DFM 检查；真实 Touchstone 曲线和独立运行判定。
- 产物库：图片预览、CAD/工程下载、场图/网格等求解器输出、日志、调用记录及报告。
- 会话历史、DesignSpec 导出、多智能体消息轨迹。

每个参数版本还自动保存版图、电路图、剖面和等轴测 SVG、DesignSpec、
毫米单位的 OBJ/MTL 初步三维网格，以及带文件校验值和来源标签的 manifest。
这些文件均可在产物库下载；OBJ 是矩形几何网格，不是可求解或可制造的 CAD 工程。

三维视图是根据实际参数生成的长方体几何预览，不是已建立的 HFSS 工程。
XY 尺寸来自 `tools/agent/design.py`，铜厚在视图中为可见性略作夸大；
分层按钮会人为拉开层间距离。软件导出图只从实际运行产物读取，未运行时不填充虚假结果。
场分布、网格、报告和其他图像在求解器实际导出后出现在产物库，不保证每次仿真自动导出所有种类。

## 真实仿真

右上角“运行仿真”选择 ADS 参数优化或 ADS → HFSS → ADS 回验证。
使用现有多智能体闭环，并保留版本、预算、DFM 门槛和冻结验收指标。
界面明确选择自动 VCC；需要接收待确认工艺事项时需自行勾选。
要人工逐轮 VCC 可继续使用 `tools.agent.run_wilkinson_loop --interactive`。

当前自动建模与求解仅支持现有 **3.5 GHz Wilkinson** 流程。
其他器件/频率可讨论方案，界面会保留原模型、标出范围不匹配并阻止启动误用的仿真；
后续可增加工具适配器和产物类型。
运行需要本机 ADS/HFSS、许可证和正确的 Python 环境。HFSS 可通过
`RFDESIGNBENCH_HFSS_PYTHON` 指定现有求解环境。

## 命令行

```powershell
# 已验证的本机解释器
Set-Alias python 'C:/Users/admin/anaconda3/python.exe'

# 打开浏览器，自动启动本地服务
python -m tools.studio open

# 终端对话，默认继续最近会话
python -m tools.studio chat
python -m tools.studio chat --session <会话ID> --message '解释当前设计方案'

# 读取会话与参数
python -m tools.studio show --session <会话ID>

# 同一会话启动求解
python -m tools.studio run --session <会话ID> --ads-rounds 3
python -m tools.studio run --session <会话ID> --with-hfss --ads-rounds 5

# 从另一个终端取消任务（浏览器运行中也有“取消任务”按钮）
python -m tools.studio cancel --session <会话ID>

# 前台启动服务，Ctrl+C 停止（同时停止浏览器/CLI连接）
python -m tools.studio serve --port 8765
```

交互命令：`/show`、`/files`、`/run`、`/cancel`、`/exit`。
浏览器的 URL 包含会话 ID，CLI 输出也会显示该 ID。
关闭命令行对话不会停止后台服务；停止服务可在任务管理器中结束对应
`python -m tools.studio serve` 进程。服务重启会将未完成任务标记为 INTERRUPTED；
求解软件的外部任务可能仍需在软件中检查。

取消后不再提交参数或继续角色调用；正在阻塞的HTTP请求需等返回或60秒超时，
退避重试前也检查取消标志。仿真取消会终止所属CLI进程树，不会按进程名批量终止软件。
同一后端的仿真任务串行排队，排队时可取消。

每次角色调用前后保存checkpoint、状态与用量台账；这些用于诊断与安全重提，
重启后不会自动续跑中断的模型/求解器步骤。已有工程和证据保留。
会话任务必须匹配固定工具的器件、端口、频率、材料和指标；
不支持的讨论只留在discussion中，被否决方案不覆盖当前已接受方案。

## 持久化与扩展

会话位于 `runs/studio/<会话ID>/session.json`，对话调用在 `calls/<任务ID>/`，
仿真产物在 `simulations/<任务ID>/run/`。
浏览器与 CLI 都调用 `tools/studio/server.py`，业务集中在 `core.py`。
团队协作在 `team_chat.py`；共享输出合约/预算在 `tools/agent/contracts.py` 和 `team_runtime.py`。
新图像/报告可直接进入对应会话产物目录；结构化新视图可在前端增加 tab。
服务没有外部 CDN 或前端构建依赖，不暴露任意命令执行入口。
