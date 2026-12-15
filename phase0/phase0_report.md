# RFDesignBench 阶段 0 二次审核报告

**顺序验收更新。** 四类协议已用于新建 HFSS 分支线电桥，求解归档包含原生变量、收敛证据、端口面接触和软件标识。独立的臂长故障及两次修正已保存实际工程与导出数据，满足清单第七项。旧端口交换提案仍需另行求解。最新判定及两组双文件路径见[阶段 0 验收清单](./ACCEPTANCE.md)。下文保留历次审查时点。

**2026-11-19 复核更正。** 下文“六项完成，一项待 HFSS 补证”的总判定已撤回。原始基准复算成立，异常输入暴露出关联检查、输入有效性和复现记录的缺口。具体反例、工程及 S4P 路径见[本次审核报告](./review_2026-11-19.md)，现行状态见[验收清单](./ACCEPTANCE.md)。

审核日期为 2026-11-09。审核对象包括项目规则、阶段 0 数据协议、真实 HFSS 分支线案例、Benchmark 任务卡、HFSS Builder、Agent Runtime、独立评测器和运行环境记录。

## 审核结果

阶段 0 目录已经移动到项目根目录 `phase0/`。以下自动检查通过：

- 四个 JSON Schema 校验通过
- `DesignSpec → GeometrySpec → SimulationResult → FeedbackReport` 关联通过
- `.aedt`、`.s4p` 和来源文件 SHA256 校验通过
- 真实 Touchstone 频率单调性、端口顺序和频点数量校验通过
- FeedbackReport 指标由真实 HFSS `.s4p` 重新计算，并与记录一致
- 受控故障和修正轨迹结构存在

验证命令如下。

```powershell
& "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe" phase0/scripts/build_real_case.py
& "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe" phase0/scripts/validate_phase0.py
```

当前阶段 0 验收状态为六项完成，一项待 HFSS 补证。待补项目是故障模型和修正模型各自的真实 HFSS 求解及新 `.s4p`。

## 必须优先处理

### 旧任务卡与新协议并存

`benchmarks/tasks/coupler_3p5_branchline.json` 仍使用旧评价带和旧拓扑说明。阶段 0 已冻结新的评价协议到 `evaluation_protocol.json`。两个版本必须通过协议 ID 分桶，不能直接混合结果。

真实基准证据位于：

- `runs/hfss_baselines_v011/branchline_3p5_protocol_v1/coupler_3p5_baseline.aedt`
- `runs/hfss_baselines_v011/branchline_3p5_protocol_v1/coupler_3p5_baseline.s4p`
- `records/COUPLER_3P5_BRANCHLINE/SimulationResult.run001.json`

旧任务卡暂时保留，因为审计文件引用了它的历史哈希。迁移时必须新增版本记录并写明作废范围。

### 新 Schema 尚未接入 Agent Runtime

`tools/agent/protocol.py` 仍输出 `rf_feedback.v1` 和 `rf_simulation_job.v1`。这些协议没有强制保存 `geometry_id` 和 `result_id`，无法单独保证反馈使用的是同一版几何和同一次求解结果。

阶段 1 接入前需要增加四对象适配器，并强制检查：

```text
FeedbackReport.result_id == SimulationResult.id
SimulationResult.geometry_id == GeometrySpec.id
GeometrySpec.design_id == DesignSpec.design_id
```

### 真实分支线模型是历史证据

现有 `tools/hfss/build_branchline.py` 使用历史连续尺寸和面片导体。阶段 0 已在 `GeometrySpec.rev1.json` 中写入 `legacy_continuous_source`。

该案例可以用于验证真实 HFSS 证据链和 FAIL 反馈。要成为新协议下的交付基准，必须重建实体铜，按 0.1 mm 栅格取整，再重新求解 HFSS。

### 受控故障轨迹尚未形成电性能证据

`records/COUPLER_3P5_BRANCHLINE/trajectory.json` 已记录端口角色交换故障和恢复提案，但当前是 `pending_hfss_resolve`。在新故障模型和修正模型没有各自的 `.aedt` 与 `.s4p` 前，不能报告修正有效性。

## 需要随后处理

### 旧评测器锁定旧频段

`tools/hfss/hfss_evidence.py`、`tools/hfss/independent_evidence.py` 和 `tools/hfss/evaluate_wilkinson_run.py` 仍包含旧离散验收带。应给评测器绑定协议版本，保留历史结果解释，并为新协议增加独立入口。

### 环境记录不统一

项目中存在 Python 3.13、Python 3.14 和当前阶段 0 验证运行时 Python 3.12 的不同记录。HFSS 运行必须固定到已验证的 PyAEDT/AEDT 解释器，并把解释器路径、Python 版本、PyAEDT 版本和 AEDT 版本写入 `SimulationResult`。

### HFSS 工作目录不统一

项目规范指定 ASCII 工作目录，部分 Builder 默认使用其他路径。求解接口应统一使用环境变量，并在求解前检查路径编码和 Windows 路径长度。归档路径可以保留在项目内，求解副本需要记录来源和复制关系。

### 指标实现需要统一版本

阶段 0、`src/emdesignarena/metrics.py` 和旧 HFSS 评测器存在多个计算入口。每个 FeedbackReport 都需要写入 `metric_protocol` 和 evaluator 版本，并用同一 `.s4p` 进行独立复核。

### 合成数据需要和真实数据分桶

`benchmarks/tasks/*.json` 的 synthetic fixture 适合 Schema、边界条件和 INVALID 测试。它们不能进入 HFSS 电性能结论统计。数据集清单需要继续区分 `synthetic`、`circuit_simulation`、`fullwave_simulation` 和 `measurement`。

## 当前阶段 0 交付物

- `schemas/` 四类对象及公共字段定义
- `evaluation_protocol.json` 统一评价口径
- `environment.json` HFSS 和文件环境定义
- `dataset_manifest.json` 数据集入口
- `records/COUPLER_3P5_BRANCHLINE/` 首个真实 HFSS 案例
- `scripts/build_real_case.py` 真实工程转换脚本
- `scripts/compute_s4p_metrics.py` Touchstone 指标计算脚本
- `scripts/validate_phase0.py` Schema、哈希、关联和指标验证脚本
- `ACCEPTANCE.md` 阶段 0 验收清单

本报告没有把旧任务卡、旧评测器或历史 Builder 静默改写。它们的冲突已经记录，后续迁移需要新增版本和重新求解证据。
