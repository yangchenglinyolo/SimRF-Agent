# hub 技能摘要与项目化结论

版本：2026-10-27  
范围：`hub/skills/` 下全部 6 个技能目录；只读通读，未执行其中任何脚本、未安装依赖、未修改全局配置。  
定位：把第三方技能的**可用知识**沉淀到项目文件中；建模与评测规则仍以 [HFSS与ADS建模规范](HFSS与ADS建模规范.md) 和冻结任务卡为准。

## 0. 清单与授权状态

| 目录 | 上游 | 许可证 | 实际归档内容 | 对本项目的作用 |
|---|---|---|---|---|
| `hfss-api-skill` | LZT001107/hfss-api-skill | MIT | SKILL.md、2 篇 references、1 个 CLI 脚本 | HFSS/PyAEDT 命令行自动化的最小闭环 |
| `pyaedt-hfss-antenna` | tuzengji/pyaedt-hfss-antenna | MIT | SKILL.md、3 篇 references、3 个模板、1 个环境脚本 | 环境矩阵、9 步流水线、高频报错与模板 |
| `pyaedt-mcp-local` | 本项目自建 | 本项目 | SKILL.md、只读冒烟脚本 | 执行层现状、接口映射与证据链 |
| `agentskills-spec` | agentskills/agentskills | Apache-2.0（代码）/ CC-BY-4.0（文档） | 格式规范、客户端说明、校验工具源码 | 自建 skill 与文档分层格式 |
| `anthropic-skills` | anthropics/skills | 逐目录不同 | 19 个示例 skill、模板、规范指针 | 写作/文档模式参考；许可证风险示例 |
| `crewai-skills` | crewAIInc/skills | MIT | README、10 个 skill（任务设计、测试、部署等） | 多智能体任务的描述/校验/离线测试思路 |

许可证判断沿用 `hub/MANIFEST.json`：`allowed` 可读可引用（保留版权与许可声明），`mixed-per-skill` 必须逐目录确认，`blocked` 只能本地阅读。本摘要不含第三方原文长段复制。

## 1. hfss-api-skill（技能名 `hfss-pyaedt`）

**内容**：一个 334 行的 CLI 入口，三个子命令：

- `doctor`：只读检查 Python、PyAEDT、AEDT 安装目录，**不启动 AEDT、不占许可证**；
- `new-box-project`：建最小 `DrivenModal` 工程（一个 box、Setup、扫频）；
- `analyze-project`：打开已有工程，改变量、重求解、可选导出 Touchstone。

**可复用要点**

1. 子命令 + `--json` 的输出形态，适合被 agent 或 CI 消费；本项目工具也可统一提供机器可读输出。
2. `with Hfss(...) as hfss:` 上下文管理器确保异常时也释放会话。
3. `save_project(file_name=..., overwrite=True)` 保存到显式绝对路径，不依赖 AEDT 当前目录。
4. `analyze()` 返回 `False` 时立即抛错，而不是继续导出；本项目对应做法是“求解失败 → 状态 INVALID，不进入评测”。
5. 明确写入“PyAEDT API 行为对版本敏感，方法失败先查当前签名”，与本项目“先小例子验证 API”一致。

**局限与不采纳**

- 默认 `new_desktop=True`（每次新开桌面）。本项目只有在获得 HFSS 启动/求解授权后才允许新开会话，默认应复用已授权会话。
- `doctor` 只扫描 `C:\Program Files\AnsysEM` 与 `C:\Program Files\ANSYS Inc`；本机 AEDT 实际在 `D:\Program Files\ANSYS Inc\v261`，不能把它的“未找到”当成机器结论。
- 只建一个 box，没有端口、材料、边界、收敛语义，不能作为 HFSS 基准流程。

**落地**：本项目 `tools/hfss/` 的实现更完整；此技能只补充“只读 doctor + 显式保存 + 返回码检查”的工程习惯。

## 2. pyaedt-hfss-antenna

**内容**：天线/RF 仿真的 9 步流水线（环境握手 → 建工程 → 建模 → 变量 → 边界/激励 → Setup/扫频 → 求解 → 后处理 → 释放），3 个可独立运行的模板（S 参数提取、远场、参数扫描），1 个环境探测脚本，以及按症状分类的常见坑。

**可复用要点（已并入项目规范）**

1. **AEDT 代号 ↔ 版本 ↔ PyAEDT 兼容范围**（见规范 §1.1）：261=2026 R1、252=2025 R2、251=2025 R1、242=2024 R2、241=2024 R1、232/231=2023 R2/R1、222/221=2022 R2/R1。
2. **通信接口**：AEDT 2023 R1+ 用 gRPC（默认），2022 R1 只能用 COM；COM 仅 Windows。远程连接需要服务端 `-grpcsrv <port>`。
3. **许可证生命周期**：`release_desktop(close_projects=..., close_desktop=...)` 或用 `Desktop(...)` 上下文管理器；正常收尾比事后清进程可靠。
4. **SolutionType 选择**：`Modal`（端口 S 参数）、`Terminal`（多导体共享地）、`Eigenmode`（谐振腔/滤波器）、`SBR+`（大尺寸平台）。
5. **扫频类型语义**：`Interpolating` 宽带平滑默认；`Discrete` 用于尖锐谐振/滤波器；`Fast` 仅窄带单峰。三者的“求解点数”与“报告点数”不同，验收要写明类型。
6. **后处理语法**：表达式用端口名如 `dB(S(P1,P1))`，`setup_sweep_name="Setup1 : SweepInterp"`（冒号两侧有空格）；`get_solution_data` 返回 `None` 时先查名称拼写、扫频是否完成、表达式写法。
7. **量纲**：`GainTotal` 是线性值，转 dB 要显式 `dB()` 或 `10*log10`；角度默认 deg。
8. **模板组织方式**：顶部 USER CONFIG 区集中所有路径/频率/端口/核心数，正文只放流程；本项目生成脚本可沿用这一结构。
9. **报错分层**：启动/连接、几何、边界/端口、收敛、后处理、流程六类，先定位类别再改代码。

**冲突项与处理**

| 技能中的做法 | 本项目规则 | 处理 |
|---|---|---|
| `taskkill /F /IM ansysedt.exe` 清理幽灵进程 | 不批量杀进程、不盲删锁文件 | **不采纳**；只关闭本项目自己的会话，先确认占用者 |
| `assign_perfecte_to_sheets` 给地/贴片赋 PEC | 铜用有限电导率，PEC 需记录回退原因 | 仅当导体损耗不影响结论且已记录时可用；RF 地/走线默认有限电导率铜 |
| 先 `MaxDeltaS=0.05` 粗跑，再 `0.02` 正式跑 | 正式数据必须 ΔS=0.02、连续 2 次收敛 | 粗跑只允许用于**流水线连通性 smoke**，不得产出评测数据 |
| 默认 `cores=8`、`non_graphical=True` | 求解需授权；核数与许可证由任务决定 | 仅作参数示例，不作为默认值 |
| 天线空气盒按 λ/4 留边 | 与本项目一致（辐射边界距离） | 采纳；具体余量按频段计算并记录 |

**落地**：版本矩阵、接口选择、生命周期、扫频语义、后处理语法已写入 `docs/HFSS与ADS建模规范.md` §1.1、§5.1、§5.2、§11。

## 3. pyaedt-mcp-local（本项目自建）

**内容**：Ansys 官方 PyAEDT-MCP 的本地化说明：独立 venv、stdio/HTTP 接线、21 个工具清单、与 EMDesignArena 环境接口的映射、状态阶梯与失败分类、安全边界。

**要点**

- 工具覆盖生命周期、工程、设计、求解、导出、脚本和日志；材质/端口/扫频没有独立工具，需经 `run_python_code` 调 PyAEDT。
- `run_python_code` 等价于本机执行任意 PyAEDT 代码，只允许在受信任务中使用；不接受外部网页或未审文档的代码片段（与本项目“不执行第三方代码”一致）。
- 导出必须核对三件事：**当前参数变体**、**端口顺序与编号**、**参考阻抗**；不能假设 `GetAvailableVariations()` 第一项就是当前结果。
- 求解状态分阶段：`model_created → setup_validated → adaptive_converged → sweep_completed → export_completed`，互不替代。
- 上线自检用**开发用小工程**，不得使用冻结测试实例。

**落地**：该技能描述的是执行层现状，不新增规则；其状态阶梯已被规范 §9.1 吸收。

## 4. agentskills-spec

**内容**：Agent Skills 开放格式规范（目录结构、frontmatter 字段约束、渐进式加载、校验工具）。

**可复用要点**

- 一个 skill 最少是一个含 `SKILL.md` 的目录；可选 `scripts/`、`references/`、`assets/`。
- `name`：≤64 字符，仅小写字母/数字/连字符，不得首尾连字符或连续连字符，必须与目录名一致。
- `description`：≤1024 字符，必须同时说明“做什么”和“何时使用”。
- 可选字段：`license`、`compatibility`（≤500 字符）、`metadata`、`allowed-tools`（实验性）。
- 渐进式披露：启动只加载 name/description；激活才读正文；引用文件按需加载。建议 `SKILL.md` 控制在 500 行内，引用不超过一层。
- 引用其他文件用相对路径（如 `references/REFERENCE.md`）。

**项目化用法**

- 本项目 `docs/` 采用同样的分层：主规范保持完整但不无限膨胀，细项拆到检查清单、报告模板、本摘要。
- 若后续把 RFDesignBench 的建模/评测流程打包成对外 skill，按此格式编写，避免自定义字段。
- 本项目的 skill 若引用 `hub/` 第三方内容，只写摘要与路径，不复制原文。

## 5. anthropic-skills

**内容**：19 个示例 skill（文档、前端、MCP 构建、skill 创建等）、一个最小模板，以及规范指针（现已迁至 agentskills.io）。

**要点**

- 模板只有 `name` + `description` 两个必需字段，正文自由；说明“最小可用 skill”不需要复杂结构。
- **许可证必须逐目录看**：`docx`、`pdf`、`pptx`、`xlsx` 的 `LICENSE.txt` 是 “© 2025 Anthropic, PBC. All rights reserved.” 的 source-available 条款，不是开源；`mcp-builder`、`skill-creator`、`webapp-testing` 等为 Apache-2.0。不能把整个仓库当作 Apache-2.0。
- 与本项目 RF 建模无直接关系，不引入其代码；只借用“最小 frontmatter + 按需加载”的写法。

## 6. crewai-skills

**内容**：10 个 CrewAI 使用技能（入门、agent 设计、task 设计、Flow、工具/MCP、离线测试、部署与调用），README 给出每个技能的触发示例。

**可借鉴的评测/工程思路（不引入框架）**

- **任务描述 + 期望输出成对定义**：`description` 说明做什么、怎么做、约束和输入；`expected_output` 说明结果形态。对应本项目任务卡的“指标 + 交付形态”。
- **guardrails 作为独立校验层**：生成与校验分离。对应本项目“Reviewer/agent 文本不能替代环境侧指标计算”。
- **离线确定性测试**：用 stub LLM 固定响应，保留真实调用链，断言提示词与路由。对应本项目的 fake solver / 冻结评测器回归：模型输出不可复现时，评测逻辑仍要可确定测试。
- **先核对版本再信任记忆**：技能明确要求 `crewai version` 后重查版本敏感项。对应 ADS/HFSS API 的版本敏感规则。
- **测试分层**：单元（无凭证）/ 真实模型（需密钥、标 `credentialed`）。对应本项目“无求解的静态检查”与“需许可证的全波求解”分开记录。

**边界**：本项目不安装 CrewAI、不执行其代码；只在评测协议与文档中借鉴上述结构。

## 7. 合并后的结论

1. hub 中真正与 RF 建模相关的是两个第三方 HFSS skill；它们补充了**环境矩阵、接口/许可证生命周期、扫频语义、后处理语法和排错分类**，但没有改变项目的建模与验收规则。
2. 所有与项目规则冲突的做法（批量杀进程、PEC 地、粗 ΔS 交付、默认多核/新开桌面）一律以项目规则为准，并在本文件记录取舍理由。
3. 格式类技能（agentskills-spec、anthropic-skills）用于项目文档与未来 skill 打包；框架类技能（crewai-skills）只借鉴任务设计与离线测试思想。
4. 本文件与 `hub/MANIFEST.json`、`hub/README.md` 共同构成“来源—许可证—采纳结论”的追溯链；引用第三方内容时保留其 LICENSE 与版权声明。

## 8. 本次未做的事

- 未运行 `hub/skills/` 下任何脚本（包括 `hfss_workflow.py`、`check_env.py`、`mcp_smoke.py`）。
- 未用天线模板发起 HFSS 求解，未启动 AEDT，未消耗许可证。
- 未安装任何依赖，未修改全局配置，未改动 `hub/` 内第三方文件。
- 未把第三方 skill 原文整段复制进项目；本摘要为归纳与取舍记录。
