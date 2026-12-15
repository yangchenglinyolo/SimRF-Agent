---
name: rf-hfss-design
description: 通过 RF-Agent 的 MCP、DSH 工作台或本地 CLI 综合并审核无源微带/毫米波器件与 IEEE 论文复现，在 HFSS 中建立并验收分支线电桥、180° 环形电桥、三端口/五端口一分四 Wilkinson 功分器、四分之一波变换器及 3D/毫米波辐射拓扑，严格遵守 PyAEDT 1.9.0 / HFSS 2026.1 建模、收敛、远场与 3D 审计规范。
---

# HFSS 电桥与功分器建模及物理反馈

收到连续的自然语言设计要求时，可调用只读 `rf_design_turn`。首轮传 `{"message":"我想做一个 3.5 GHz 的微带功分器"}`。后续每轮原样传入用户的 `message` 和上一轮返回的 `state`，让后端保存频率、端口、工作模式及逐次尺寸编辑。向用户转达 `clarify` 的追问，核对 `candidate` 的几何与待验证状态。用户明确要求求解后，工具返回 `ready_to_submit`。在有写入权限的会话中，以返回的 `geometry_ir` 作为 `rf_submit_design` 的 `geometry`，带上预算 `max_repairs` 和此次提交的 `request_id`，确保进入 HFSS 的是同一份几何。终端用户也可运行 `RF-Agent.cmd chat`。

先用 `rf_list_devices({})` 核对拓扑、端口、操作和原生求解频带。只需尺寸时，调用 `rf_size_device` 并传入 `device`、`f0_ghz`，可按规格设置基板高度、介电常数及参考阻抗。返回状态为候选，标明「电路级预测，未经 HFSS 验证」。三种原生模板均固定为 RO4350B、中心 3.5 GHz、板厚 0.762 mm 和 50 Ω 参考阻抗。若 `native_template_matches_inputs` 为 false，保留用户选定的规格，交付候选尺寸或说明需要的建模扩展。

| 器件 ID | 支持的求解与证据 |
| --- | --- |
| `branchline` | 单节 90° 四端口电桥，使用本节后续的分支线工具链。HFSS 频带 3.1–3.9 GHz，交付 AEDT 与 S4P。 |
| `wilkinson` | 三端口等分功分器，HFSS 频带 3.325–3.675 GHz。输出隔离用 S23，两输出同相是软目标。交付 AEDT、宽带 S3P 和离散验收 S3P。 |
| `wilkinson_1to4` | 五端口树形一分四 Wilkinson 功分器，原生 HFSS 支持中心 1.5–4.0 GHz（默认 2.45 GHz，2.4–2.5 GHz），核查 P2–P5 等幅同相及全部 6 对输出隔离。交付 AEDT 与 S5P。 |
| `rat_race` | 180° 环形电桥，HFSS 频带 3.325–3.675 GHz。P1 差端激励时 P2/P4 反相，P3 和端激励时 P2/P4 同相。交付 AEDT 与 S4P。 |
| `quarter_wave_transformer` | 两端口四分之一波阻抗变换器，支持尺寸预览、Geometry IR 校验与原生 HFSS 求解（需正实数 `load_ohm`）。交付 AEDT 与 S2P。 |
| `single_stub` | 两端口开路单支节匹配网络，当前支持候选尺寸综合与 Geometry IR 预检（需正实数 `load_ohm`），尚未接入原生 HFSS 求解。 |

中文尺寸请求可直接调用 `rf_size_device({"task":"用户完整原文"})`。只传这个字段，保留用户给定的数值与相位约定。此入口接收中心频率、参考阻抗、以 mm 表示的板厚与介电常数。要指定支路宽度、环半径等几何条件，请用 `rf_design_turn`。收到 `DEVICE_SPEC_REQUIRED` 时，按返回提示补充或修正规格。

分支线、Wilkinson 和环形电桥都支持分步操作。以 `rf_validate_geometry({"device":"wilkinson"})` 为例，可取得该器件的参考几何。编辑后以 `geometry` 传回同一工具预检。向 `rf_submit_build` 提交通过预检的 `geometry` 和 `request_id`，后端从几何的拓扑识别器件。用 `rf_list_runs` 或 `rf_get_run` 查看归档、用 `rf_submit_repair` 从归档修正时，显式传入对应的 `device`。四个 `rf_submit_*` 工具均要求 `request_id`。MCP 默认仅开放只读工具，宿主为写入设置 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 后可提交作业。

## 三端口 Wilkinson 的全波闭环

需要原生固定频带求解且已获授权时，调用 `rf_submit_design({"device":"wilkinson","max_repairs":1,"request_id":"divider_trial_01"})`。用 `rf_job_status({"job_id":"实际作业号"})` 跟踪，将完成后的 `run_id` 传给 `rf_get_run({"device":"wilkinson","run_id":"实际运行号"})`。沿用返回的器件协议，区分硬约束和软目标。核对回波、两个输出、S23 隔离以及输出相位约定。记录同次原生 AEDT、两份 S3P 及哈希。新求解需要可用的 HFSS 许可证。可用 `wk_3p5_native_02` 只读复核。

## 180° 环形电桥的全波闭环

使用 `rf_submit_design({"device":"rat_race","max_repairs":1,"request_id":"ring_trial_01"})` 提交固定频带设计。通过作业查询获得运行号，再用 `rf_get_run({"device":"rat_race","run_id":"实际运行号"})` 读取同次工程与 S4P。核对返回的端口反射和隔离、两类激励各自的功分误差、幅度不平衡与相位误差，并记录每项最差频点及通道。独立运行示例可用 `rr35_native_01` 只读复核。

## 分支线电桥的建模与修正

用户要交付这类电桥且已授权求解时，可调用 `rf_submit_design({"device":"branchline","max_repairs":5,"request_id":"bridge_trial_01"})`，共预留一次初始求解及最多五次修正。分支线协议支持用 `reference_run_id` 指定已登记的校准参考。用 `rf_job_status` 跟踪，得到最终 run 后用 `rf_get_run` 核对五项带内约束。分支线有独立建模审核工具 `rf_submit_model_audit`，传入 `run_id` 和 `request_id`，查询作业并核对审核状态、失败项及由原生模型生成的多视图。完整尺寸推导可通过 `rf_synthesize_geometry` 的 `dimensioning` 工作表核对。需要逐步控制时按下文分别操作。

宿主已连接 RF-Agent MCP 时，列出该服务器的工具，按下文名称及参数对象调用。宿主可能给工具名附加服务器前缀。直接调用工具即可，无需启动 DSH。

使用 CLI 时，在包含 `RF-Agent.cmd` 的 RFDesignBench 项目根目录运行 PowerShell。Skill 可以单独复制，CLI 和求解环境由工程所在的 Windows 主机提供。下列示例读取模板和一个已登记案例：

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
.\RF-Agent.cmd tools list
'{}' | .\RF-Agent.cmd tools call rf_list_devices
'{"message":"我想做一个 3.5 GHz 的微带功分器"}' | .\RF-Agent.cmd tools call rf_design_turn
'{"device":"quarter_wave_transformer","f0_ghz":5,"load_ohm":100}' | .\RF-Agent.cmd tools call rf_size_device
'{}' | .\RF-Agent.cmd tools call rf_validate_geometry
'{}' | .\RF-Agent.cmd tools call rf_list_runs
'{"run_id":"baseline_002"}' | .\RF-Agent.cmd tools call rf_get_run
'{"run_id":"baseline_002"}' | .\RF-Agent.cmd tools call rf_synthesize_geometry
```

参数以 UTF-8 JSON 写入标准输入。`tools list` 返回实时 Schema，`tools call` 的成功输出在 `result`，失败输出在 `error` 且进程返回非零。其他工作区可通过工程启动器的绝对路径调用。案例 ID 应来自用户或 `rf_list_runs`。

## 分支线电桥的分步操作

1. **核验已有设计**　调用 `rf_get_run({"run_id":"…"})`。核对仿真 ID、几何版本、评价频带、求解器及端口映射。P1 为输入，P2 为直通，P3 为耦合，P4 为隔离。核验现有结果到此即可。
2. **建立候选几何**　设计一只新电桥时，选择符合规格的参考 run，调用 `rf_synthesize_geometry({"run_id":"…"})`。综合器用该工程的 S4P 校准微带模型，输出新的候选几何，标明「电路级预测，未经 HFSS 验证」。把返回的 `geometry_ir` 提交给后续预检、HFSS 建模及求解。若用户给定具体尺寸，则从参考 IR 或 `rf_validate_geometry({})` 返回的模板出发，按要求编辑支臂长度、串联臂宽、并联臂宽和馈线的宽度、长度，使用 mm 与 0.1 mm 栅格，改版时递增 revision。将完整对象作为 `geometry` 调用 `rf_validate_geometry`。`VALID_IR` 表示输入通过预检。
3. **建模并求解**　用通过预检的同一 `geometry` 和本次提交的 `request_id` 调用 `rf_submit_build`。后端使用短 ASCII 工作路径并检查原生模型、辐射边界、空气盒、基板与铜厚、四个集总端口的积分线、参考阻抗及与实体铜的面接触。新的求解需要该主机上可用的 HFSS 和许可证。记录返回的 `id`。
4. **追踪作业**　用 `rf_job_status({"job_id":"…"})` 查询同一作业，遇到 `queued` 或 `running` 留出时间再查。提交响应丢失时，用相同请求参数和相同 `request_id` 重试，以便后端复用原作业。作业失败时读取 `message`，在有文件访问权限时检查 `job_dir` 中的求解日志。完成后，用返回的 `run_id` 调用 `rf_get_run`。作业 ID 用于查队列，run ID 用于取证。
5. **闭环修正**　对新建或选定的 run 读取带内最差频点、违反量、PVS 和对应证据。新设计已达标即可交付。若仍有超限且有修正预算，用 `rf_submit_repair` 传入这个已求解的 `run_id`、当前预算 `max_repairs`，并记录本次提交的 `request_id`。预算为零时只复核起点。每轮受控试验改一项尺寸，保留父版本，在新工程上重新求解。在相同协议下，PVS 的增量超过 `1e-6` 且原先达标的指标全部保持达标时接受，否则回滚。检查作业终态的 `decisions`、`trajectory_path` 和最终 `run_id`，有回滚时交付当前保留的版本。记录预算耗尽后尚未满足的约束。

## 交付证据

- **建模结论**依据对应器件的原生几何核验、端口映射及求解证据。**电性能结论**使用同次 HFSS 导出的 Touchstone 复算，依照该器件的 `metrics` 和 `passed` 判读。分支线协议另有 `pvs`。区分几何通过、硬约束通过及软目标表现。
- 汇报电性能数值时，每组数值附上 `artifacts.model` 和 `artifacts.touchstone` 的路径及 SHA-256。Wilkinson 还要列出 `artifacts.acceptance` 的离散验收 S3P。相对路径按该归档返回的根目录解析。前后对照须分别给出两组证据，注明所改尺寸、最差频点和接受或回滚。修订旧结论时指出作废条目及相应证据。
- 电路计算只用于筛选候选，逐处标注「电路级预测，未经 HFSS 验证」。仅用真实求解和导出的 Touchstone 填写结论性表格。遇到哈希不符、端口错配、数据缺失或未收敛，保留错误，输出待核验状态，不以估计数值补齐。

## 复杂器件、毫米波与论文复现（HFSS 2026.1 / PyAEDT 1.9.0）

扩展至 1 分 4 宽带/毫米波阵列、SIW 腔体、双频/UWB 滤波器及 IEEE 论文复现时，除遵循 `AGENTS.md` 硬性规则外，必须遵守以下经实测验证的工程约束（完整配方与源码级细节见 [references/hfss-reproduction-playbook.md](./references/hfss-reproduction-playbook.md)）：

- **Non Model 局部网格盒与铜面重叠**：在 PyAEDT 1.9.0 中禁止写 `obj.model = False`（会被静默忽略），必须使用 `m[name].is_model = False` 或调用 `tools.hfss.hfss_common.create_non_model_mesh_box(..., require_z_overlap=(0.0, t))`，且加密盒 Z 范围务必包住目标信号铜层（避免悬空加密在空气中）。
- **设计级变量与空气盒全实体挖除**：全部参数化变量一律建为**设计级变量**（禁用 `$` 前缀，规避 PyAEDT 1.9.0 Touchstone 导出缺陷）；空气盒用 `hf.create_airbox(..., subtract_all_model_solids=True)` 自动挖除全部 `is_model=True` 物理体（包括次级介质与 PEC），实体铜显式设置 `solve_inside=False` 且严禁对 PEC 调用。
- **ASCII 短路径与启动韧性**：求解目录保持纯 ASCII 且全长 `< 200` 字符（推荐 `C:\hfss_work\rfa` 或 `D:\Users\admin\Desktop\com\srf\...`，先过 `hf.assert_ascii_short_path()`）；用 `hf.launch_hfss(..., retries=3)` 抵御 gRPC 启动瞬断，严禁强杀 `ansyslmd`。
- **多端口远场激励与厚板探针补偿**：顺序旋转/相控阵列在导出远场前必须调用 `hf.apply_farfield_sources(app, sources)` 设置各端口幅度与相位（注意 HFSS $e^{+j\omega t}$ 下 RHCP 顺旋单元滞后需超前 $+90^\circ \cdot k$ 激励）并配 `SweepRad` 离散扫频；厚板同轴探针可用短桩集总端口 + 宽边电容圆盘 `CapDisk` 抵消 `+jX` 感抗。
- **物理优先诊断与 3D/2D 复审**：复现论文先核对原图几何/切角定义再建基线；连轮未改善时停扫参，先查复阻抗 $Z_{11}(f)$、端口参考面与 `AR(f)` 定位机理，交付前完成原生 `.aedt` 3D 属性审计与 2D/3D 视图目检。

## M1–M4 证据门禁、预测诊断与 7 器件复现工作流（DSH / MCP）

针对 7 款非阵列复杂/毫米波/IEEE 复现器件（排除 4 款阵列），后端通过 `rf_agent/m1_m4_tools.py` 与 DSH 插件暴露全套 M1–M4 工具链：

- **只读核验与诊断**：
  - `rf_m4_list_devices`：列出精确 7 款非阵列器件及当前全波/3D 审计状态。
  - `rf_m1_validity_gate`：三层严格分离门禁（`model_validity` / `physical_consistency` / `spec_compliance`），输出编号证据 `F1..Fn`、`Z11(f)`、`sweep_features`（`S11` 极小、`S21` 3 dB 通带中心偏移）与当前 `design_variables.json` 参数；UNKNOWN 绝不转 PASS，领域知识仅标 `interpretive_aid_only=true, proof_of_cause=false`。
  - `rf_m2_diagnose`：四步预测-检验闭环（列竞争假设→冻结预测→确定性分类→预算内挑选判别试验），零无标定概率并显式列出 `unresolved_hypotheses`。
  - `rf_m3_eval_audit`：按词边界与受控对照规则核查原子声明，归类为 `Supported` / `Contradicted` / `Not Addressed` 并绑定 `.aedt` + `.sNp` 哈希。
- **异步求解与 3D 审计**：
  - `rf_m4_submit_reproduce`：提交标准 7 器件全波复现（归档至 `runs/rf_agent/dsh_m4_repro/`）。
  - `rf_m4_submit_trial`：从已有归档的 `design_variables.json` 出发提交单次参数修改（自动对齐 `grid_mm` 并先跑 Shapely `dry_check_layout`），经 HFSS 2026.1 实测后归档至短路径 `runs/rf_agent/m4_t/`。
  - `rf_m4_submit_audit_3d`：独立无头打开 `.aedt` 检查单位、`solve_inside`、无 `$` 项目变量、`Mesh_*` 重叠与导出三视图（PyAEDT 1.9.0 强制使用小写 `view="isometric"` / `"xy"` / `"xz"`，并对 `"xy"` 铜层半透明化显影过孔）。
- **零泄露封闭盲测**：使用 [rf-blind-sandbox.patch.yml](../../rf_agent/integrations/dsh/rf-blind-sandbox.patch.yml) 与 `RF_BLIND_SANDBOX=1` 运行 `scripts/direct_blind_eval.py`，仅暴露 M1–M3、试算与 3D 审计 6 工具并隔离 `dsh_m4_repro`，防止模型经由搜索/清单读取参考答案；可视化对比与实时 DSH 会话可在 `scripts/direct_dsh_m4.py` + `http://127.0.0.1:8765/#dsh` 查看。
- **永久统一实验台账（追加写入、不改报告位置）**：所有参考器件复现、`eval_harness` 题目/消融批次、实机 HFSS 盲测对比一律通过 `scripts/update_experiment_ledger.py` 追加汇总至固定位置 `runs/rf_agent/experiment_ledger/ledger.json` 与 `runs/rf_agent/experiment_ledger/EXPERIMENT_REPORT.md`，后续新加题目只需再次 `--ingest-eval` 即可并入同份报告。

## 分阶段构建：先验证每一步，再进入下一步

复杂器件按「50 Ω 线 → 单元 → 整件」逐级建，带连接器时先单独验证 SMA 接口，多层结构先单独验证层间过渡再接上两层。用 `rf_stage_plan_create` 冻结计划，每个阶段带一个验证门；`rf_stage_submit` 只接受已打开的阶段，前置未通过时返回 `STAGE_LOCKED`；作业完成后用 `rf_stage_settle` 核对工程与 Touchstone 哈希、收敛记录并评门。SMA 接口和层间过渡没有内置建模器，用自己的脚本求解后以 `rf_stage_register_external` 登记 `.aedt`、`.sNp` 和收敛导出。重做上游阶段会让下游已做的阶段变为 `stale`。通过的线阶段用 `rf_stage_handoff` 取实测 Z0、等效介电常数和导波波长，供下一级定尺寸。验证门只取导出采样点，不插值、不在窗口内挑频点。完整说明见 [docs/staged_build.md](../../../docs/staged_build.md)，示例链路见 `scripts/staged_wilkinson_ladder.py`。

模型给出的平面走线候选通过 `planar_candidate` 作业求解：提交时先过几何预检（端口象限与宽度、最小边距、连通性、与参考长度的偏差、外角切角），不合格的候选不进队列；回执绑定工程、Touchstone 和候选三者的哈希。

## 工具门控与常用零成本算子（2026-12-06 实战反馈）

- **带宽一律取包含目标频点的最长连续区间**，同时报带内最差值。孤立的窄凹坑不能把带宽两端拉开。
- **TDR**：反射分辨率 Δz = c/(2√εeff·B)。只有 Δz < 0.3×器件长度时才输出峰位；未给器件长度时不输出峰位。窄带扫频（如 1.2 GHz 带宽，Δz≈70 mm）不要用 TDR 定位故障。
- **雅可比 SVD**：同拓扑已求解样本数 N ≥ p+2 才启用，冷启动时不可用。
- **约束尺度缩放**（`rf_agent.frequency_scaling.propose_frequency_scaling`）：响应形状对、只是整体频偏时，按连续匹配带中心求缩放因子，锁定板厚、50 Ω 线宽、接插件等工艺量，只缩放自由尺寸并取整到栅格。结果是候选，需 HFSS 复验。
- 优先使用阻抗象限 z=r+jx、端口外侧级联匹配和 D 矩阵无源性定位问题；L3 场/电流只在单调性冲突或疑似高次模时按需导出。

## Tier-1 默认诊断卡与辐射算子

- `rf_tier1_card`：每次 HFSS 求解后先调用。参数为 `archive_dir`、`band_ghz`（两端必须是导出点）、`center_ghz`。返回无源性与互易性、各端口的连续匹配带和带内最差值、最差点与中心点的归一化阻抗 z=r+jx 及修改方向、频偏与约束缩放候选、单节端口外侧匹配候选，以及 Tier-2 工具（TDR、雅可比 SVD、Bode–Fano、L3 场）当前是否开放和原因。双频器件按包含目标频点的那段匹配带判定频偏，不会被另一频带带偏。单节匹配的最优解落在阻抗搜索边界时不推荐。
- `rf_radiation_brief`：读一个频点的 HFSS 远场 CSV，给出 E/H 面 −3/−10 dB 波束宽度、峰值偏离、波束中心偏移与左右不对称、30° 后向锥内的前后比、辐射效率；给出半张角时另算反射面溢出效率、照射效率和口径效率。增益导出不含相位，相位中心需另导出 rETheta/rEPhi 后用 `radiation_reduction.phase_centre_fit`。
- `rf_frequency_scaling`：约束尺度缩放，锁定的参数保持不变。
- 周期单元斜入射的有源反射漂移用 `radiation_reduction.scan_active_reflection`。