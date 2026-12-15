# 阶段 0 验收状态

2026-11-19 的[阶段 0 / 1 审核报告](./review_2026-11-19.md)记录修复前的行为。以下状态采用修复后的顺序验收结果。原始 HFSS 工程与 S4P 的路径、哈希见[实测响应](../phase1/logs/step2_tool_response.json)。

| 条目 | 状态 | 证据 |
|---|---|---|
| DesignSpec、GeometrySpec、SimulationResult、FeedbackReport 版本与字段 | 已完成 | `schemas/*.schema.json`，当前版本 `0.1.1` |
| 频率、长度、角度、S 参数、端口统一约定 | 已完成 | `evaluation_protocol.json`、`environment.json` |
| 一个真实 HFSS 电桥转成四种对象 | 已完成 | `records/COUPLER_3P5_BRANCHLINE/` |
| JSON Schema 和对象 ID 关联检查 | 当前基准通过 | 四对象及来源同源核对通过；错绑设计、缺指标、端口错配、求解无效和错误哈希测试均被拒绝。[第二步回归](../phase1/logs/step2_evidence_policy_test.log) |
| 从真实 S4P 自动计算性能指标 | 当前基准通过 | 原始导出复算维持历史 FAIL；缺带边、非有限数据和非 S 参数输入已通过拒绝测试。[第一步回归](../phase1/logs/step1_metrics_test.log) |
| 模型版本、文件哈希、来源、实验条件 | 新建基准已验收，老样本保留原始记录 | 原生求解变体、工程、S4P、建模代码、运行环境及哈希见[基准证据](../runs/rf_agent/baseline_002/evidence.json)和[本地模型来源](../phase1/local_model_runtime.json)。 |
| 一组受控故障及修正轨迹 | 臂长故障及两次修正已独立求解并回放 | [故障工程](../runs/rf_agent/pvda_gate6_fault/coupler.aedt)和[故障 S4P](../runs/rf_agent/pvda_gate6_fault/coupler.s4p)与[最终工程](../runs/rf_agent/pvda_gate6_r2/coupler.aedt)和[最终 S4P](../runs/rf_agent/pvda_gate6_r2/coupler.s4p)分别归档。[轨迹复核](../runs/rf_agent/feedback/pvda_gate6/verification.json)。 |

## 只读复核命令

先在选定的 Python 环境中安装 `phase0/requirements.txt`，然后在项目根目录执行。

```powershell
& "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe" -B phase0/scripts/validate_phase0.py
```

单独运行 `phase0/scripts/build_real_case.py` 会重写归档对象及轨迹。复核已有记录时直接运行校验器。

历史端口角色交换 `branchline_port_role_swap` 保持 `pending_hfss_resolve`。第七项由独立的臂长故障轨迹满足。这两条轨迹采用不同干预。
