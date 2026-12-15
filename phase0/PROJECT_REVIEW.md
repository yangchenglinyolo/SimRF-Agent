# 阶段 0 项目一致性审查

审查范围覆盖 `AGENTS.md`、`benchmarks/`、`tools/agent/`、`tools/hfss/`、`src/emdesignarena/`、`runs/` 和阶段 0 新增目录。以下问题会影响 DesignSpec、RF Task Dataset 和评价协议的可复现性。

## 必须在阶段 0 关闭的问题

### 评价带和任务卡版本漂移

`benchmarks/tasks/coupler_3p5_branchline.json` 仍把任务带写成 3.325–3.675 GHz，拓扑说明写成 50 ohm / 70.7 ohm。当前项目规则已经把目标带宽调整为 3.1–3.9 GHz，真实 HFSS 基准的参数记录使用 35.355 ohm 串联臂和 50 ohm 并联臂。

相关证据包括：

- `benchmarks/tasks/coupler_3p5_branchline.json`
- `runs/hfss_baselines_v011/branchline_3p5_protocol_v1/design.json`
- `runs/hfss_baselines_v011/branchline_3p5_protocol_v1/coupler_3p5_baseline.aedt`
- `runs/hfss_baselines_v011/branchline_3p5_protocol_v1/coupler_3p5_baseline.s4p`

阶段 0 已将新口径冻结到 `phase0/evaluation_protocol.json`。旧任务卡在迁移完成前只能标记为 legacy，不能与新协议混合统计。

### 新四对象协议尚未接入 Agent Runtime

阶段 0 对象使用 `design_id → geometry_id → run_id/result_id → feedback` 关联。现有 `tools/agent/protocol.py` 仍主要写入 `rf_feedback.v1` 和 `rf_simulation_job.v1`，核心关联依靠 `task_id`、`round` 和 `design_hash`，没有强制 `geometry_id` 与 `result_id`。

需要增加一个适配层，并在写入 FeedbackReport 前强制检查以下关系：

```text
FeedbackReport.result_id == SimulationResult.id
SimulationResult.geometry_id == GeometrySpec.id
GeometrySpec.design_id == DesignSpec.design_id
```

适配层完成前，阶段 0 JSON 记录与旧 Session 日志应并行保存，不能把旧协议文件直接当成四对象数据集。

### 现有分支线 Builder 属于历史模型

`tools/hfss/build_branchline.py` 当前使用矩形面片 Unite 建立导体，默认线宽包含 2.803 mm 和 1.668 mm。项目规则要求新建或重建模型使用 0.1 mm 栅格，并使用指定厚度的实体铜。阶段 0 的 `GeometrySpec.rev1.json` 已把该记录标成 `legacy_continuous_source`。

因此该案例可以作为真实 HFSS 历史基准和失败反馈样本，不能作为已经满足新几何规则的交付模型。若要成为新基准，必须重建实体铜、取整尺寸、重新求解并导出新的 `.s4p`。

### 受控故障轨迹还缺少故障模型和修正模型的 HFSS 证据

`trajectory.json` 已定义端口角色交换故障和恢复端口映射的修正提案，但当前状态是 `pending_hfss_resolve`。故障和修正后的电性能指标只能在各自产生新的 `.aedt` 与 `.s4p` 后补齐。

### 旧验收扫频代码仍锁定旧带宽

`tools/hfss/hfss_evidence.py` 的 `acceptance_data()` 仍固定检查 3.325–3.675 GHz 和旧的离散端点。它与阶段 0 的 3.1–3.9 GHz 协议不一致。需要给旧评测器绑定协议版本，或者新增 `RFDesignBench-Eval-v0.1` 分支，禁止静默改变旧结果的含义。

## 需要在环境冻结时处理的问题

### Python 解释器记录不统一

`requirements/verified-win-py314.txt` 的注释记录 Python 3.13.17，`docs/运行环境与版本管理.md` 描述为 Python 3.14，而当前阶段 0 验证使用的运行时是 Python 3.12.14。HFSS 运行应固定到已经验证能导入 PyAEDT 且与 AEDT 版本匹配的解释器，并把解释器路径、版本和包清单写入每个 SimulationResult。

### HFSS 工作目录约定不统一

项目文档要求使用用户指定的 ASCII 工作目录 `D:\Users\admin\Desktop\com\srf`，而 `tools/hfss/build_branchline.py` 的默认工作目录仍是 `C:/hfss_work/RFDesignBench/...`。应通过一个统一的环境变量或运行清单选择工作目录，并在求解前检查 ASCII、绝对路径长度和实际模型路径。

### 指标实现有多个入口

阶段 0 使用 `phase0/scripts/compute_s4p_metrics.py`，项目原有评测使用 `src/emdesignarena/metrics.py`、`tools/hfss/evaluate_wilkinson_run.py` 和部分旧审计脚本。每份 FeedbackReport 必须写入 `metric_protocol` 和 evaluator 版本，并通过同一 `.s4p` 做独立复核。没有绑定协议版本的历史数值不能直接并入新数据集。

### 合成数据与真实证据需要明确分桶

`benchmarks/tasks/*.json` 中的 expected datasets 仍大量使用 `synthetic`。这些数据适合 Schema、边界条件和 INVALID 测试。它们不能进入 HFSS 性能结论统计。数据集清单应按 `synthetic`、`circuit_simulation`、`fullwave_simulation` 和 `measurement` 分桶。

## 已确认的正向条件

- 真实分支线工程存在 `.aedt`、`.s4p`、收敛文件、网格统计、求解日志和哈希。
- `.s4p` 可以被阶段 0 脚本独立读取并重新计算反馈指标。
- 阶段 0 的四对象 Schema、ID 关联检查、文件哈希检查和轨迹结构检查已经通过。
- 真实基准当前保持为 HFSS 有效但评价失败的样本，适合用于诊断和修正闭环。
