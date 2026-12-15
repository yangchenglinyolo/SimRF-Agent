# RF-Agent 可选诊断工具

模型可以跳过任一建议，不按工具调用次数或建议采纳率评分。下列功能不自动修改几何或启动 HFSS 求解。原有分阶段设计、证据验收和盲测隔离继续生效。用 `RF-Agent.cmd tools list` 查看当前权限下可见的工具。

## 看诊断选项

调用 `rf_trial_digest` 时可在原参数中加 `"include_options": true`。省略时保持原响应。运行 `python scripts/p0_replay.py` 可统计旧盲测记录中的工具使用情况。历史回放不能衡量修改提示词后的修复成功率。

## 对比已保存的场

`rf_field_export` 需要队列、求解器工作区和归档写权限。仅适用于原生作业，要求保留对应求解结果、匹配的工程与宽带 Touchstone，以及目标频点的场。示例中的坐标仅适用于该工程的铜面。

```json
{"run_id":"j_012839db5a6642baa2","request_id":"sample_js_01","quantity":"Jsurf","solution":"Setup1 : LastAdaptive","frequency_ghz":3.5,"excitation":"P1:1","component":"x","points_mm":[[6.95,0,0.035],[0,6.95,0.035]]}
```

队列在副本中将指定端口设为 1 W、0°，其他端口为零激励。可选 `E`、`H`、`Jsurf`。直接使用 Python `export_samples` 时由调用方配置并核实源。用 `rf_job_status` 查询导出作业，将输出的 `archive_dir` 传给 `rf_field_compare`。可加 `compare_dir` 对比同一频点、激励、端接、归一化、分量和采样坐标的另一份归档。幅度取矢量模，相位取指定分量。`NEEDS_EXPORT` 表示缺少采样，不能当作零场。Python 的 `rf_agent.field_diagnostics.plot_fields(archive_dir, compare_dir, plane='xy')` 可用统一色标绘图。

## 回看试验或比较候选

`rf_trial_advice` 按请求读取指定的 M4 基线和最多 8 份试验归档。以下占位路径需换成实际目录。

```json
{"device_id":"mmw_28g_siw_bpf_v4","archive_dir":"<基线>","trial_archive_dirs":["<试验>"],"remaining_solves":1,"candidates":[{"name":"单变量试验","parameter":"iris_int_y_mm","value_mm":1.2,"cost":1,"predictions":{"假设甲":1,"假设乙":-1}}]}
```

只想查看历史时可省略 `candidates` 和 `remaining_solves`。`controlled_pairs` 的索引 0 表示基线，后续按输入顺序编号。仅从同协议单变量对照计算局部裕量变化，`lost_constraints` 标记曾丢失的约束。`skipped` 说明排除原因。`UNAUDITED` 仅供诊断，交付仍需原生审计。

候选应对同一观测量使用相同的一组假设，以 -1、0、1 表示下降、不变、上升。排序按预测方向不同的假设对数除以预计求解次数计算。假设数量不同会影响排名。未给预算或预算为零时不排序。排序不预留预算，也不代表达标概率。所有候选均需独立验证。
