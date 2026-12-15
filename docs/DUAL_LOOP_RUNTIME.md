# 双闭环运行时 v1

2026-10-30：从架构设计进入可执行接入。统一入口为 `python -m tools.agent.run_design`；已有 Wilkinson CLI 和 Studio 的非基线仿真默认使用双闭环协调器。A–E 基线保留旧协议，`--runtime legacy` 可运行原策略。

## 当前器件能力

| family | 接入能力 | 本轮实际检查 |
| --- | --- | --- |
| `wilkinson` | ADS 搜索、单参数竞争干预、HFSS 确认、ADS 同版本回验 | 真实 ADS：初始 FAIL，一次干预后 PASS；HFSS 可信求解后性能 FAIL，按预算停止，未进入 ADS 最终回验 |
| `antenna_element` | 几何预检、HFSS 构建/求解、冻结轴比/回波评价、有界参数试验 | 真实原生 BUILD_VERIFIED；尚未在新协调器中复跑远场求解 |
| `subarray_2x2`、`array_4x4` | 子阵/阵列几何、原生构建/求解、主动反射/互耦/轴比/增益/方向图评价、统一尺寸扰动 | 两者均完成新入口的几何与 DFM 预检；未复跑阵列全波 |
| `via_transition` | 既有多层过渡模板的预检、构建、求解与单参数试验 | 新入口几何与 DFM 预检通过；不同于 PGGS 尚无端口的简化 coupon |
| `coupler` | coupon90 模板预检、构建、求解及参数试验 | 新入口几何与 DFM 预检通过 |
| `feed_1to4` | 顺序旋转馈网模板预检、构建、求解及参数试验 | 新入口几何与 DFM 预检通过；不是 Wilkinson 1→4 模板的别名 |
| `feed_1to16` | 固定拓扑馈网预检、构建、求解 | 新入口几何与 DFM 预检通过；尚无可编辑参数适配 |
| `filter` | 既有基准模板预检与真实求解入口 | 新入口 PREPARED；工艺条件按仿真假设显式记录，未新增自动结构修复 |
| `microstrip` | PGGS 配方预览与原生构建 | 延续 PGGS 已有构建证据；此入口不宣称 S 参数通过 |
| `phase_shifter` | 冻结任务全部状态的真实 Touchstone 评价 | 状态集合必须完整；尚未接入原生状态扫描及自动修复 |
| `phased_array_system` | 模块依赖 DAG 检查、按依赖顺序执行预检/构建/求解、共享时间预算 | 馈网→过渡→2×2 子阵的模块预检已运行；不等于物理连接后的联合 EM |

能力注册表 `tools/agent/device_registry.py` 是入口的可执行分派依据。`--list` 显示准确模式和边界；未支持的模式明确拒绝。适配器复用现有固定频率和叠层工程，不代表任意频率、任意阵列尺寸的自动综合。移相器和整机均有入口，但目前的能力不等价于完整双闭环修复。

## 命令

```powershell
python -m tools.agent.run_design --list
python -m tools.agent.run_design --family array_4x4 --mode preview --output-dir runs/my_array_preview
python -m tools.agent.run_design --family antenna_element --mode build --auto-approve --output-dir runs/my_element_build
python -m tools.agent.run_design --family subarray_2x2 --mode optimize --auto-approve --max-rounds 3 --output-dir runs/my_subarray_trials
python -m tools.agent.run_design --family phased_array_system --mode preview --parameters-json benchmarks/pggs/antenna_system_modules.json --output-dir runs/my_system_preview
python -m tools.agent.run_wilkinson_loop --runtime dual_loop --auto-approve --acknowledge-dfm --parameters-json benchmarks/pggs/wilkinson_short_arm.json --max-ads-rounds 4 --with-hfss --max-hfss-rounds 1 --output-dir runs/my_wilkinson_loop
```

本机使用 `C:/Users/admin/aris-mcp/pyaedt-mcp-venv/python.exe`；WindowsApps 下的 `python` 是占位程序。不要复用已存在的输出目录。新原生工程默认在 `D:/rf_closure/dual_loop/<uuid>/`，可用 `RFDESIGNBENCH_NATIVE_WORK_ROOT` 调整为 ASCII 路径。

原生器件的参数 JSON 只允许注册白名单，例如 `{"patch_mm":22.2,"para_mm":22.1,"probe_off_mm":7.7}`。所有新几何扰动采用 0.1 mm 网格，不修改选定介质厚度。数组当前是统一阵元尺寸扰动，不是逐阵元或扫描状态优化。

移相器使用 `--mode evaluate --parameters-json <manifest>`，manifest 包含 `task`（任务卡路径）与 `states`（冻结状态名到 `.s2p` 路径的完整映射）。禁止补齐缺失状态；仅数据评价时 `solve_validity=UNKNOWN`，不由 Touchstone 推断求解收敛。模块系统 manifest 的 `depends_on` 仅为执行依赖，不冒充端口电连接合同。

## 两个闭环怎样执行

Wilkinson 协调器复用现有 DFM/VCC 与真实 ADS/HFSS。建模闭环预算检查在每次门禁执行前完成，初始非网格线宽可按用户已有规则量化并记录修复。其他非法几何、DFM FAIL 或未确认工艺条件继续阻断，不随意剪裁尺寸。HFSS 正式求解前输出绑定当前 `design_hash` 的 `build_validation.json`；缺少该证据时新协调器不接受其性能结论。

物理反馈只消费 VALID 数据。候选按冻结硬指标的违反数量、归一化违反总量和最大违反量排序。生成至少两种可执行竞争解释，每次只改变一个参数，记录父候选、证据、边界、预测、预算、回滚点及下一轮响应；较差候选之后从最佳可信参数再提出新试验。改变参数使当前建模/求解/性能证据失效，必须重新执行建模门禁。预算不足时不应用无法验证的补丁。

原生多器件协调器在独立 worker 中加载白名单模板，每个候选拥有独立任务卡、预览、自动审查记录和原生目录，不覆写历史源文件/结果。参数试验围绕最佳可信候选按 0.1 mm 单参数扰动，比较冻结检查失败数；同分不声称改善。假设记录为未确认；本版是有界敏感性试验，尚不是完整的 CL-PVDA 因果定位器。

`max-rounds` 约束原生候选数，Wilkinson 使用单独 ADS/HFSS/建模预算。时间预算限制新任务派发，原生 worker 有子进程超时；外部 AEDT 服务可能仍在退出或执行，因此这不是机器级强制求解时长上限。超时会停止新试验并保留原生工作目录，不终止无关 AEDT 进程。

构建、求解可信性、性能、独立验收分别记录。冻结文件只能表示搜索候选冻结；`accepted_candidate=null`、`acceptance_status=UNKNOWN`，直到真正独立验收接入。既有 `ADS_ONLY_PASS`/`PASS` 保留搜索判据语义，不提升为整机独立验收通过。

## 本轮证据

- `runs/dual_loop_v1/ads_repair_r1/`：工艺未确认时阻断，ADS/HFSS 消耗为零。
- `runs/dual_loop_v1/ads_repair_r3/`：真实 ADS 两轮；初始 FAIL，单次干预后 PASS；完整 `trajectory.jsonl`、`dual_loop_state.json` 与原始数据。
- `runs/dual_loop_v1/antenna_build_r1/`：原生天线单元构建与验证通过，工程位置记录在 `candidate_000/candidate.json`。
- `runs/dual_loop_v1/*_preview_r1/`：天线单元、2×2、4×4、过渡、耦合器与馈网的几何/DFM/预览。
- `runs/dual_loop_v1/system_preview_r1/`：依赖排序的模块执行记录，装配与独立系统状态保持 UNKNOWN。
- `runs/dual_loop_v1/fullwave_repair_r1/`：真实 ADS 两轮、HFSS 一轮。HFSS 构建与收敛/数据验证通过，性能 FAIL；因预先设定 HFSS 预算为 1 而 STOP_BUDGET，未应用无法验证的补丁、未进入最终 ADS 回验，也未冻结为通过候选。证明运行时能够区分代理模型达标与全波不达标，不能将该轨迹称为设计修复成功。

全库最终回归：**226 passed，54 subtests passed**（17.72 秒）；其中新增运行时回归 13 项。

新增回归覆盖预算阻断、冻结任务不可变、单参数补丁、证据失效、缺失指标、系统循环依赖/路径注入、设备能力边界和默认入口。旧 A–E 研究基线不会因新默认入口改变协议。
