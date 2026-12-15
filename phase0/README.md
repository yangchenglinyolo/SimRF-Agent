# RF-Agent 阶段 0

本目录冻结任务规范、数据对象和评价协议。`RFDesignSchema-v0.1.zip` 是原始起步包，示例中的 S4P 是合成数据。阶段 0 的真实种子记录使用现有 HFSS 2026 分支线电桥工程及其导出的 `.s4p`。

## 版本与证据等级

- 四种对象的当前协议版本为 `0.1.1`。它保留 ZIP 中 `0.1.0` 的对象概念，并补充强制 provenance、模型哈希、Touchstone 哈希、实验条件和对象关联字段。
- `fullwave_simulation` 才能产生电性能结论。`synthetic`、`circuit_simulation` 和 `reference` 只能作为候选或软件接口测试数据。
- 每个几何修订生成新的 `geometry_id`，每次求解生成新的 `run_id`，反馈必须引用同一次求解的 `result_id`。

## 统一约定

- 频率使用 GHz，长度使用 mm，角度使用 deg，阻抗使用 ohm。
- Touchstone 统一记录 50 ohm。四端口顺序固定为 P1、P2、P3、P4。
- 分支线电桥角色固定为 P1 input、P2 through、P3 coupled、P4 isolated。
- 目标带宽固定为 3.1–3.9 GHz，参考频率为 3.5 GHz。
- 可交付几何尺寸使用 0.1 mm 栅格。取整后必须重新求解 HFSS。
- 指标由 `scripts/compute_s4p_metrics.py` 从原始 S 参数计算，禁止由 LLM 写入数值。

## 首个真实案例

首个案例来自 `runs/hfss_baselines_v011/branchline_3p5_protocol_v1`。其模型路径和 S4P 路径写入四个对象的 provenance，哈希由生成脚本实时计算。该基准当前保留为 HFSS 有效但指标 FAIL 的真实样本，用于验证失败反馈和后续修正轨迹。

## 验收命令

```powershell
& "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe" phase0/scripts/validate_phase0.py
```

脚本会校验 JSON Schema、对象 ID 关联、文件哈希、Touchstone 频率和端口顺序，并重新从真实 `.s4p` 计算反馈指标。

项目内的协议漂移、旧任务卡、运行时适配和 HFSS Builder 风险记录在 `PROJECT_REVIEW.md`。最新二次审核结果见 `phase0_report.md`。在阶段 1 Tool Calling 接入前，先处理其中的必修项。
