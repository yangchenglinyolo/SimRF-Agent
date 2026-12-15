# RFDesignBench

RFDesignBench 用射频设计任务评估语言智能体。给定器件规格，RF-Agent 生成候选几何、调用 HFSS 建模求解，再按任务卡检查端口、频带和验收指标。复核时可以沿着修正记录找到每一版工程和对应的 Touchstone 数据。

[English](README_en.md) · [DSH 安装](DSH_INSTALL.md) · [预印本 PDF](paper/preprint_arxiv/main.pdf) · [arXiv LaTeX 源码](paper/preprint_arxiv/main.tex) · [四层 RAG 知识库](hub/rag/README.md) · [分阶段设计](docs/staged_build.md) · [DSH 接入](rf_agent/integrations/dsh/README.md) · [RF-Agent 版本记录](AGENT_CHANGELOG.md) · [MIT License](LICENSE)

## 最新基准成果与预印本（2026-12-15, `v0.9.1`）

- **预印本与事实底座**：完整技术报告见 [`paper/preprint_arxiv/main.pdf`](paper/preprint_arxiv/main.pdf)（对应事实索引 [`runs/rf_agent/bench_v080/preprint_facts_v091.json`](runs/rf_agent/bench_v080/preprint_facts_v091.json)）。
- **Tier-1 跨家族零强制工具采纳基准（$N=162$，$R=3$）**：开放可选工具 `rf_design_assist` 将模型自主调用率由 `30/54 (55.6%)` 提升至 `47/54 (87.0%)`（CMH $p=0.000242$，$\text{OR}=8.286$；见 [`runs/rf_agent/bench_v080/tier1_v081_summary.json`](runs/rf_agent/bench_v080/tier1_v081_summary.json)）。
- **Tier-2 全波 HFSS 闭环基准（74 条轨迹、237 次 HFSS 2026.1 求解、0 缓存命中）**：在 `T1–T7` 七类无源器件上完成 $n=24$ 配对对照（`Arm D v0.9.1` vs `Arm A`）。结合修复 Kirschning–Jansen 色散、2.5D 版图电路抽取、HFSS 校准空间映射与有界预检重试，`Arm D v0.9.1` 将 Pass@4 从 **`7/24 (29.2%)`** 提升至 **`12/24 (50.0%)`**（配对不均衡比 `6:1`，McNemar $p=0.125$；DeepSeek `4:0`），预检阻塞轮次从 `14` 降至 **`0`**，中位最差归一化裕量由 `-0.3083` 改善为 **`+0.2013`**（见 [`runs/rf_agent/bench_v080/tier2_n24_report.md`](runs/rf_agent/bench_v080/tier2_n24_report.md)）。
- **`rf_design_assist` 五合一可选设计助手**：统一提供 `microstrip`、`preflight`、`prescreen`（1D 网表与 2.5D 版图提取）、`diagnose`（隔离 S 参数实测诊断）与 `calibrate`（HFSS 空间映射校准）。所有电路/空间映射输出均严格标注「电路级预测，未经 HFSS 验证」或「外推预测，未经 HFSS 验证」。
- **`RF-Agent v0.9.2`（`2026-12-15`）**：在 `rf_design_assist` 的 2.5D 版图预筛中增加有界内置优化与多支路/双频校准支持（输出均标为「电路级预测，未经 HFSS 验证」）；在严格隔离的真实 HFSS 2026.1 探针（[`runs/rf_agent/bench_v080/tier2_v092_probe/summary.json`](runs/rf_agent/bench_v080/tier2_v092_probe/summary.json)，未混入冻结的 `v0.9.1` $n=24$ 主表）中，`T3_opus_d092` 首次全门限通过（`5/5`，最差归一化裕量 `+0.2478`，仅 3 次 `prescreen`；模型与数据：`runs/rf_agent/bench_v080/tier2_v092_probe/hfss_archives/t3_opus_d092_r4c/t3_opus_d092_r4c.aedt`、`native.s3p`）。

## 四层离线 RAG 知识库（`hub/rag/`）

仓库随附完整的四层射频检索库（L1–L4 共 `465` 张卡片、锁定 `10,056` 条项目来源条目，预构建索引 [`hub/rag/rf_knowledge.sqlite3`](hub/rag/rf_knowledge.sqlite3) 约 `5.4 MB`）：

```powershell
# 便携只读校验（验证 SQLite FTS5 与来源摘要一致性，不依赖本地大体积 .aedtresults）
pytest tests/test_rag_portable.py -q

# 离线检索示例
.\hub\rag\rag.ps1 stats
.\hub\rag\rag.ps1 search "分支线耦合器" --layer L2 --limit 3
.\hub\rag\rag.ps1 search "MXD8262K02" --layer L4 --json
```

完整层级边界与构建/校验规范见 [hub/rag/README.md](hub/rag/README.md)。

## 快速开始

在 Windows 项目根目录打开 PowerShell，使用 Python 3.10 或更高版本。以下命令运行核心无求解器测试与 DSH 插件回归检查：

```powershell
python -m pip install -e '.[dev,engineering]'
python -m pytest tests/test_general_rf_tools.py tests/test_unified_planar_builder.py tests/test_rag_portable.py tests/test_rf_capabilities.py tests/test_rf_synthesis.py tests/test_rf_open_dialogue.py -q
node --test rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd devices
.\RF-Agent.cmd size --device wilkinson
```

`devices` 返回每种器件支持的操作和端口定义。`size` 的输出是**电路级预测，未经 HFSS 验证**。验收电性能时，按[项目规则](AGENTS.md)核对同一次 HFSS 求解的工程、收敛记录和导出的 Touchstone 文件。

## 从设计需求到验收

![RFDesignBench 中文系统架构图](notes/figures/architecture_v2/architecture_zh.png)

[中文矢量图](notes/figures/architecture_v2/architecture_zh.svg) · [English diagram](notes/figures/architecture_v2/architecture_en.png) · [English SVG](notes/figures/architecture_v2/architecture_en.svg)

从头设计功分器时，先验证馈线和支路线，再组装核心单元。单元通过后才能进入整件验证，带 SMA 的设计还需单独验证接口。天线设计从单元开始，验证通过后再修改单元或组阵。

以 [Wilkinson 分阶段记录](runs/rf_agent/staged/wk35_audit_e2e_01/DESIGN_CHANGELOG.md) 为例，前三次提交分别验证馈线、支路线和功分器核心。记录中可以逐版查看结构变化、修改依据和求解文件。这份计划到核心单元为止，整件和 SMA 接口仍需独立验收。

| 评估环节 | 要回答的问题 | 工具入口 |
| --- | --- | --- |
| M1 有效性检查 | 模型是否有效、物理行为是否一致、规格是否满足？ | `rf_m1_validity_gate` |
| M2 诊断 | 哪个单变量试验能区分几种可能的失效原因？ | `rf_m2_diagnose` |
| M3 证据审核 | 每条结论有哪些证据支持或反驳，哪些还缺数据？ | `rf_m3_eval_audit` |
| M4 复现 | 哪些参考器件可复现，求解和三维审计进展如何？ | `rf_m4_list_devices` |

## RF-Agent 射频器件设计

双击 [RF-Agent-UI.cmd](RF-Agent-UI.cmd)，或执行 `.\RF-Agent.cmd ui`，使用 Dataelem 的 [DSH Desktop](https://github.com/dataelement/dsh-desktop) 与 RF 工具。命令行、MCP 和独立 HFSS 作业可单独使用。[DSH 接入说明](rf_agent/integrations/dsh/README.md)

在 DSH 里直接描述功能，或执行 `.\RF-Agent.cmd chat`。比如先说“我想做一个 3.5 GHz 的微带功分器”，再补充“两路等分、输出同相，用隔离电阻，参考阻抗 50 Ω”。拿到几何预览后，可继续说“把两条支路的宽度改为 1.0 mm，其他尺寸保持”。想把这份几何送入 HFSS 时，再说“按当前尺寸开始 HFSS 求解，最多修正 0 次”。预览为「电路级预测，未经 HFSS 验证」，最终验收使用所提交几何对应的工程与 Touchstone 归档。

在项目根运行 `.\RF-Agent.cmd devices` 查看器件、端口定义、可执行操作与验收频带。小模型或其他智能体可通过 MCP 或 DSH 调用 `rf_list_devices` 发现器件，`rf_size_device` 计算几何候选，`rf_submit_design` 为已接入的器件发起 HFSS 作业，`rf_get_run` 按器件协议重新读取结果。每种器件分别声明端口映射、工作模式和硬/软约束。

| 器件 | 尺寸计算和评价口径 |
| --- | --- |
| `branchline` · 分支线电桥 | 单节四端口，P1 输入、P2/P3 输出、P4 隔离，目标相差 +90°。已有[可打开的 HFSS 工程和验收记录](runs/rf_agent/validation/four_interfaces_20261119_143600/delivery_j_e03ff90e88c047d89f_r1/验收报告.md)。 |
| `wilkinson` · Wilkinson 等分二功分器 | 三端口，两条四分之一波长支路和跨输出隔离电阻。在 3.325–3.675 GHz 检查各端口匹配、额外插损、分配误差与 S23 隔离，另评连续匹配带宽。同相误差是该协议的软约束。[任务卡](benchmarks/tasks/divider_3p5_wilkinson.json) · [实际工程](runs/rf_agent/wilkinson/wk_3p5_native_02/divider.aedt) · [宽扫 S3P](runs/rf_agent/wilkinson/wk_3p5_native_02/divider.s3p) · [离散验收 S3P](runs/rf_agent/wilkinson/wk_3p5_native_02/divider_acceptance.s3p) |
| `rat_race` · 180° 环形电桥 | 环宽、中心线半径、三个短弧和一个长弧。P1 为差端、P3 为和端，P2/P4 为输出。已按两种激励独立检查功分、输出相位、匹配与隔离。[实际工程](runs/rf_agent/rat_race/rr35_native_01/rat_race.aedt) · [同次 S4P](runs/rf_agent/rat_race/rr35_native_01/rat_race.s4p) · [环形电桥验收口径](runs/rf_agent/rat_race/rr35_native_01/protocol.json) |
| `quarter_wave_transformer` · 阻抗变换器 | 二端口，由给定的实源阻抗和负载阻抗反算线宽、导波波长与栅格线长，支持 HFSS 建模、求解与 S2P 评价。 |
| `wilkinson_1to4` · Wilkinson 一分四功分器 | 五端口树形结构，检查四路输出的幅相一致性及六对输出端口的隔离。 |
| `single_stub` · 开路单支节匹配网络 | 支持尺寸计算与几何预检，尚未接入原生 HFSS 求解。 |

```powershell
.\RF-Agent.cmd size --device wilkinson
.\RF-Agent.cmd size --task "计算 3.5 GHz 三端口同相等分功分器的尺寸，两个输出之间有隔离电阻"
.\RF-Agent.cmd size --device rat_race --f0-ghz 2.45
.\RF-Agent.cmd size --device quarter_wave_transformer --reference-ohm 50 --load-ohm 100
```

以下独立模板示例会启动 HFSS 2026.1，需要 PyAEDT 1.9.0 和可用许可证。每条命令最多允许两次修正。

```powershell
.\RF-Agent.cmd standalone --device wilkinson --max-repairs 2
.\RF-Agent.cmd standalone --device rat_race --max-repairs 2
```

尺寸入口可指定频率、阻抗、介电常数和基板厚度。小模型也可将一条明确的尺寸要求原样放入 `rf_size_device` 的 `task` 字段，后端检查端口数和器件类型；若只写“做个电桥”会返回需要补充的拓扑信息。HFSS 原生任务使用已实现并校验的固定模板和叠层。尺寸输出标记为「电路级预测，未经 HFSS 验证」；求解输出附带同次工程、原始数据和判定。

### 本地模型与对照实验

本机工具调用基线使用千问团队在魔搭发布的 Qwen3-1.7B 官方 Q8_0 量化权重，通过 llama.cpp 加载。`qwen3-1.7b-rf` 是本地服务别名。下载修订、文件哈希、运行参数记在[运行清单](phase1/local_model_runtime.json)，本机权重的 SHA-256 与[官方文件](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/main/Qwen3-1.7B-Q8_0.gguf)一致。

本地 Qwen3-1.7B 已通过原版 DSH 插件实际提交过一次分支线设计，单次修正后重新求解并通过原生几何与电性能验收。其实际工具参数、Job ID、工程、导出和审核路径保存在[小模型端到端验收记录](runs/rf_sessions/dsh_qwen_design_5c135d41ec1e/hfss_delivery.json)。

Wilkinson 支路过短的对照实验从输出隔离未达标的工程开始。控制器只改变支路终点位置，每次重建工程并重新求解。第一次修正改善隔离，第二次通过本器件的验收。环形电桥另有独立的环半径故障与修正对照。见[功分器初始工程](runs/rf_agent/wilkinson/j_ea8956f3cf5b4c97b4_seed/divider.aedt)和[初始 S3P](runs/rf_agent/wilkinson/j_ea8956f3cf5b4c97b4_seed/divider.s3p)、[修正工程](runs/rf_agent/wilkinson/j_ea8956f3cf5b4c97b4_r2/divider.aedt)和[修正 S3P](runs/rf_agent/wilkinson/j_ea8956f3cf5b4c97b4_r2/divider.s3p)、[功分器修正轨迹](runs/rf_jobs/j_ea8956f3cf5b4c97b4/wilkinson_trajectory.json)及[环形电桥修正轨迹](runs/rf_agent/validation/rr35_radius_01/rat_race_trajectory.json)。

在 Wilkinson 功分器和 180° 环形电桥的两条中文尺寸任务上，Qwen3-1.7B 自行填写拓扑时两次均选错。要求模型只将用户原文传入 `rf_size_device` 的 `task` 字段后，工具按端口、拓扑和工作模式识别器件，两次均返回对应的候选尺寸。该对照只检验这两个案例的选型与工具调用。见[自由选型记录](runs/rf_sessions/qwen_topology_sizing_2ba88244ea8b/routing_summary.json)和[原文传入对照](runs/rf_sessions/qwen_topology_sizing_2ba88244ea8b/task_routing_verification.json)。

解析起点可对照 Steer 教材的[传输线混合器](https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Microwave_and_RF_Design_III_-_Networks_%28Steer%29/05%3A_Chapter_5/5.13%3A_Transmission_Line-Based_Hybrids)、[Wilkinson 功分器](https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Fundamentals_of_Microwave_and_RF_Design_%28Steer%29/09%3A_Passive_Components/9.10%3A_Wilkinson_Combiner_and_Divider)及[四分之一波阻抗变换](https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Fundamentals_of_Microwave_and_RF_Design_%28Steer%29/03%3A_Transmission_Lines/3.04%3A_Special_Cases_of_Lossless_Terminated_Lines)。端口编号以各自的几何与任务卡为准。

### 建一只电桥

在 Windows 上双击 [RF-Agent-Bridge.cmd](RF-Agent-Bridge.cmd)，或运行 `.\RF-Agent.cmd standalone`。独立模式使用 Python、NumPy、PyAEDT 和本机 HFSS 2026.1。默认以 [RO4350B 电桥开发标定集](rf_agent/branchline_sizing_profile.json) 的十组成对工程与 S4P 综合候选尺寸，按 0.1 mm 栅格创建可编辑工程，再用实际求解结果选择单变量修正。标定集记录每份文件的 SHA-256，可另指定自己的训练集。在 3.1–3.9 GHz 上检查回波损耗、耦合误差、隔离度、幅度不平衡和正交相位误差。前台独立模式以退出码 0 表示全带电性能与原生建模审核通过，2 表示已有结果但未通过交付检查，1 表示任务出错。

```powershell
.\RF-Agent.cmd size
.\RF-Agent.cmd standalone --synthesize-from baseline_002 --max-repairs 5 --background
.\RF-Agent.cmd tools list
'{"run_id":"baseline_002"}' | .\RF-Agent.cmd tools call rf_get_run
```

`size` 只计算几何。加 `--json` 查看完整尺寸工作表，包括叠层、端口参考阻抗、中心线定义和取整依据。手中已有同叠层、同拓扑的训练工程时，可给 `size` 或 `standalone` 增加 `--calibration-runs <参考工程ID> <其他工程ID> ...`；系统只读取点名的样本，在短馈线和长馈线两个区间分别筛选候选，记录超出标定范围的尺寸。两项工具 `rf_synthesize_geometry` 和 `rf_submit_design` 接受同一可选字段 `calibration_run_ids`。

也可以用 `--ir <Geometry IR 文件>` 从指定几何开始，或用 `--baseline <run_id>` 复用已有模型。每个新任务的 Job ID 用于查询队列；完成后 `rf_job_status` 返回最终的 Run ID、决定和轨迹。综合输出标记为「电路级预测，未经 HFSS 验证」。真实的 AEDT、S4P、预检、收敛记录和四个协议对象保存在 `runs/rf_agent/<run_id>/`。

| 使用入口 | 如何接入 |
| --- | --- |
| 独立 RF-Agent | 使用上述电桥启动器。独立命令可以在不启动模型和 DSH 的情况下完成建模与定向修正。 |
| DSH 原生插件 | 向上游 DSH 加载 [插件配置](rf_agent/integrations/dsh/rf-agent.patch.yml)。[接入说明](rf_agent/integrations/dsh/README.md)包含只读会话和可以提交求解的工作区设置。 |
| 其他智能体的 Skill | 使用项目内的 [rf-hfss-design](.agents/skills/rf-hfss-design/SKILL.md)。其他支持该格式的客户端可复制整个 Skill 文件夹，并指定这份项目的位置。 |
| 其他智能体的 MCP | 使用 [RF-Agent-MCP.cmd](RF-Agent-MCP.cmd) 启动本地 stdio 服务。外部宿主通过工具发现读取实时输入 Schema；作业使用与独立系统相同的 HFSS 队列。 |

在项目根目录运行下面这行 PowerShell 可生成包含启动器**绝对路径**的 MCP 配置示例，供采用 `mcpServers` 格式的客户端使用。

```powershell
@{mcpServers=@{rf=@{command='cmd.exe';args=@('/d','/c','call',(Resolve-Path '.\RF-Agent-MCP.cmd').Path)}}} | ConvertTo-Json -Depth 6
```

外部宿主默认可读。要从 MCP 提交求解，可在该宿主进程环境中配置 `RF_TOOL_WRITE_SCOPE`（如 `rf-lab-demo`）与 `RF_TOOL_SOLVE_BUDGET`（如 `6` 次）。模型随后可调用 `rf_submit_design`，传入 `{"max_repairs":5,"request_id":"bridge-001"}`，再用 `rf_job_status` 查询作业。尺寸反算、栅格取整、HFSS 建模与重新求解由 RF-Agent 执行。查看综合任务目录的 `synthesis.json`，可核对连续线宽、栅格线宽、四分之一导波波长、候选尺寸到 AEDT 变量的映射，以及校准用的参考工程和 S4P。

分步操作可用 `rf_synthesize_geometry`、`rf_validate_geometry`、`rf_submit_build`、`rf_get_run` 和 `rf_submit_repair`。`rf_submit_model_audit` 会重新打开原生工程副本，读取实际材料、铜体、端口和边界并导出几何视图。四项提交操作均要求 `request_id`。同一范围内用相同参数和 ID 重试会返回原作业；改用新 ID 表示提交新作业。查询状态只读取队列。中断的作业由队列 worker 接手时标记，可用 `RF-Agent.cmd jobs worker` 主动接手。

DSH 提供对话、模型和 Session，RF-Agent 作为领域插件压缩重复的工程操作。`rf_design_turn` 归并原始需求和已确认规格，有证据时还可复核上一版。授权后，`rf_submit_design` 将几何校验、HFSS 建模、求解和预算内修正交给同一作业，`rf_job_status` 与 `rf_get_run` 返回可核验的结果。插件使用 DSH 已选的模型来协作，RF 工具本身执行确定性的检查与计算。 [研发工作流](docs/RFDesignBench_自然语言RF研发工作流.md)

自然语言设计请求可显式指定器件。各原生模板的频带、板材和评价阈值由对应任务确定。分支线电桥的多角色动作在 [controller.py](rf_agent/controller.py)，其单变量修正在 [feedback_loop.py](rf_agent/feedback_loop.py)。Wilkinson 功分器的反馈使用[既有任务卡和三端口诊断](rf_agent/wilkinson_feedback.py)，环形电桥使用[和差端协议及修正逻辑](rf_agent/rat_race.py)。查看归档、复算指标和检索知识库可独立于模型进程运行。分支线电桥的不同方法使用[冻结的求解预算与消融协议](benchmarks/pvda/frozen_protocol.json)。

**面向论文的扩展设计。** 参考 MathRSI 将通用流程、领域插件和单题工作区分开的设计，可先保持 DSH 版本固定，将电桥的参数域、端口约定、几何编译和物理诊断整理成首个器件插件。RF 控制器负责分配求解预算和接受或回滚。每项设计独立保存原始规格、各次求解的几何、成对的 AEDT 与 S4P、诊断依据和最终交付版本。跨案例复用的修正规则须记录适用条件，以开发集中的单变量对照建立，再冻结到独立测试集验证。当前单节电桥的局部修正轨迹只能支持对应的测试条件。参见 [MathRSI 项目说明](https://github.com/lisresearchgroup/math-rsi) 和[领域插件契约](https://github.com/lisresearchgroup/math-rsi/blob/main/docs/PLUGIN_CONTRACT.md)。

以下独立命令保留了阶段 1 的历史复现实验。复现原对照时使用记录中的 DeepSeek Harness 提交、本地 Qwen、PyAEDT 和 HFSS 2026.1。

```powershell
.\RF-Agent.cmd ask "评价现有电桥的目标带宽"
.\RF-Agent.cmd knowledge "分支线电桥如何设计" --layer L2 --limit 1
.\RF-Agent.cmd design --task "改善分支线电桥的匹配与隔离" --baseline baseline_002 --max-repairs 1
.\RF-Agent.cmd build --ir runs/rf_agent/baseline_002/geometry_ir.json
.\RF-Agent.cmd repair --baseline baseline_002 --max-repairs 2
.\RF-Agent.cmd bench --baseline pvda_gate6_fault
.\RF-Agent.cmd bench --paired-pso
.\RF-Agent.cmd bench --cma-es
.\RF-Agent.cmd jobs list
.\RF-Agent.cmd status
```

`design` 由模型分角色交接，省略 `--baseline` 会从可编辑模板开始建模。`repair` 直接执行确定性诊断和修正策略。`--background` 返回作业 ID，`jobs status <ID>` 可查状态，`jobs retry <ID>` 为失败作业另开一次运行。新求解的四个数据对象位于 `runs/rf_agent/<run_id>/records/`。再次评价时使用 `evaluate --simulation-id rf:<run_id> --design-id RF_AGENT_BRANCHLINE`。每次修改几何均须用 IR 重建四个端口的积分线并重新求解。

设计说明、验收与原始数据入口见 [RF-Agent 系统设计方案](RF-Agent.docx)、[顺序验收记录](phase1/logs/sequential_acceptance.json)和[六方法消融协议](benchmarks/pvda/frozen_protocol.json)。

需要引用既有设计资料时，在 `design` 后追加 `--knowledge`。当前电桥工作流给规划和诊断角色提供已发布的 L2 方法卡，将卡片 ID、出处与适用条件写入会话。`knowledge` 可单独检索 [L1–L4 离线库](hub/rag/README.md)，候选需显式指定 `--status candidate`。正式六方法与数值对照使用已冻结的无检索配置。

**建模—物理反馈双闭环自主优化系统（Physics-Guided Dual-Loop RF Design Agent）。**

项目持续优化两项核心能力：通过物理预计算与参数化几何提高建模可靠性；通过真实 ADS/HFSS 证据、竞争根因和受控干预改善电磁性能。架构拆解、指标分配和接口合同是两个闭环的共同上层，由统一协调器管理候选、依赖、预算、回验及独立验收。

当前核心架构以[双闭环核心架构](docs/RFDesignBench_双闭环核心架构.md)为入口。[双闭环运行时 v1](docs/DUAL_LOOP_RUNTIME.md)已接入 Wilkinson 与多器件原生模板，包括天线单元、2×2 子阵、4×4 阵列、馈网和过渡；各类构建、求解与修复能力分级声明。当前不能声明所有器件均完成可信 HFSS 基准验证或整机独立验收。

## 浏览器 / 命令行设计工作台

双击 `launch_RFStudio.cmd` 打开本地浏览器，双击 `launch_RFStudio_CLI.cmd` 使用终端对话。
两者共用会话；浏览器内配置自己的兼容模型 API，查看初步设想、交互三维模型、
结构版图、电路图、层叠、真实 DFM、仿真曲线、协作记录与全部产物。
当前自动建模和求解接入 3.5 GHz Wilkinson；其他需求可讨论，自动求解范围会明确标记。
详见 [工作台使用说明](docs/STUDIO.md)。

## 运行与测试

[RF-Agent v0.5.0 验证记录](AGENT_CHANGELOG.md)（2026-12-11）覆盖 10 个 Python 模块，82 项测试和 26 个子测试通过。DSH 插件另有 6 项测试通过。两次回归的测试范围不同，不能直接比较通过数量。

2026-10-29 历史回归：**207 passed，54 个子测试通过，无失败**。此前 4 个启动器退出码子项因测试夹具遗漏冻结输入而失败，现已修复；详见 [修复与验证记录](audit/launcher_fixture_fix_20261029/REPORT.md)。未运行真实求解器。

Python >=3.10；评测核心使用标准库，规则与闭环需要 PyYAML。在项目根目录运行：

```powershell
python -m pip install -e .
python -m unittest discover -s tests -q
python tools/run_metric_validation.py
python validation/independent_sparam_checker.py
python validation/compare_metric_impls.py
```

运行全部回归测试需要工程依赖：`python -m pip install -e '.[dev,engineering]'`。优化脚本另用 `.[optimize]`，HFSS 另用 `.[hfss]`。环境快照、路径配置与模型版本见 [运行环境与版本管理](docs/运行环境与版本管理.md)。

若 python 指向 WindowsApps 占位程序，须换成实际 Python 路径。ADS API 必须使用 ADS 自带 Python；HFSS 建模需要 PyAEDT 和许可证。ADS 适配器支持环境变量 `RFDESIGNBENCH_ADS_PYTHON`、`RFDESIGNBENCH_ADS_WORK_ROOT`。

## 目录

- `src/emdesignarena/`：S 参数解析与任务判定。
- `benchmarks/`、`hub/standards/`：任务卡、协议、阈值和 DFM。
- `tools/`：求解器适配、建模、闭环和设计预览。
- `tests/`、`validation/`：回归与独立复核。
- `runs/`：历史执行证据；FAIL 与 INVALID 分开统计。
- `hub/repos/`、`hub/skills/`、`hub/mcp/`：下载的第三方资源，须单独核查授权和供应链。
- `可视化设计流程/`：浏览器原型，合成曲线不能作为求解证据。
- `designs/20261027/`：本次两种电路的 ADS 工作区归档、原始数据和曲线。
- `audit/`：审核、原文件备份、源文件清单和验证日志。

[审核与修改报告](audit/审核与修改报告_20261027.md) · [电路交付说明](designs/20261027/README.md)

[2026-10-28 审核报告](audit/项目系统审核报告_20261028.md) · [本轮修复与验证](audit/修复与验证报告_20261028.md)。Agent 当前使用实体铜 `solid_copper_v3`，新线宽为 1.7/0.9 mm；历史模型和曲线保留，不能作为 v3 的求解证明。服务器使用 `server_bundle_20261028_fixed.zip`；原 ZIP 保留作历史归档。

2026-10-28 后续全波验证：新**二路 Wilkinson v3** 已完成 HFSS 自适应求解、401 点宽扫和 51 点离散验收，判定 `VALID_PASS`；[求解报告与原始证据](runs/hfss_revalidation_20261028/wilkinson_v3_r1/REPORT.md)。该结果不表示四类基准整体完成，也不表示已完成 ADS 同版本回验证。

## 交付

- [3.5 GHz 一分四 Wilkinson 设计报告](closure_20261027/deliverables/wilkinson_1to4/REPORT.md)：材料、尺寸、结构标注与数值验收；本任务 PASS，未实测，DFM 待确认，不代表协议冻结或四类器件整体完成。

## 文档

- [PGGS v0.3.4 首批实现](docs/PGGS_v0.3.4.md)：物理预计算、确定性几何配方、静态门禁、微带 HFSS 原生构建与哈希缓存；微带示例通过原生构建验证，尚未求解。过孔馈线、Wilkinson 几何及 Layout/PVDA 接入待完成。

- [v0.3.2 指标分配与协同优化](docs/RFDesignBench_v0.3.2_指标分配与协同优化.md)：独立指标/分配版本、逐路径传播、复数网络、幅相/隔离、预算协商与合成验证；真实联合 EM 和整机验收尚未接入。
- [v0.3.2 自动架构拆解](docs/RFDesignBench_v0.3.2_自动架构拆解设计与实现.md)：多候选、有界规则分解、接口规划、v0.3.1 编译、任务 DAG、预算与可选模型选择；真实阵列求解适配尚未接入。
- [统一架构设计 v0.3.1](docs/RFDesignBench_统一架构设计_v0.3.1.md)：当前架构入口；整合单器件平台与层级/接口/系统设计，明确已实现范围和后续里程碑。
- [v0.3 技术审查](docs/RFDesignBench_v0.3.1_技术审查报告.md)：公式、调度与物理边界修正，以及全部 14 项引用核查。
- [层级契约与依赖验证](docs/HIERARCHY.md)：首批可执行实现、合成示例、端口连接校验、依赖失效和 CLI 用法；不启动求解器。
- [RFDesignBench 整体架构方案 v0.2（历史）](docs/RFDesignBench_整体架构方案.md)：单器件平台架构来源；当前统一设计以 v0.3.1 为准。
- [PVDA 系统设计与研究方案](docs/PVDA_系统设计与研究方案.md)：研究主线调整为物理有效性、证据诊断、受控干预与定向修正；包含现有组件映射、评测与分阶段实施设计。
- [PVDA v0.1 机器可读设计契约](benchmarks/protocol/pvda_v0_1.json)：新增报告、状态、诊断和预算约定；当前为设计协议，尚未接入运行时。
- [PG-RF 器件物理知识库](hub/knowledge_base/README.md)：从五本教材整理的 80 个器件族，以及 RF-Agent 开源论文、代码与数据集的引用/许可记录。
- [HFSS 与 ADS 建模规范](docs/HFSS与ADS建模规范.md)：面/材料/端口/收敛/报告的项目执行版。
- [建模与求解检查清单](docs/建模检查清单.md)：建模前、求解前、导出后逐项核对。
- [设计报告模板](docs/设计报告模板.md)：材料表、尺寸表、结构标注、证据清单。
- [hub 技能摘要](docs/Hub技能摘要.md)：`hub/skills` 六个技能的要点、取舍与授权状态。

## 开源协议

本项目代码、基准配置、四层 RAG 卡片索引与预印本源码基于 [MIT License](LICENSE) 开源（`hub/MXD8262K02/`、`hub/knowledge_base/` 中的第三方器件数据手册与教材/论文引文保留各自原始版权）。
