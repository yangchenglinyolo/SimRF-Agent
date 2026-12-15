# 阶段 1 最小 DSH RF Tool Calling

阶段 1 使用固定提交的 DSH 接入只读工具 `rf.evaluate_sparameters`。Python 后端按数据集清单查找输入，核对 DesignSpec、GeometrySpec、SimulationResult 与历史 HFSS 作业，再用阶段 0 计算器从通过校验的 S4P 重算反馈。

DSH 固定 commit 见 `dsh_commit.json`。源码位于 `phase1/dsh/`。

Python 后端可独立运行。本机验收使用 ADS 2026 附带的 Python。换用独立解释器时，请安装 `phase0/requirements.txt`。

```powershell
& "D:/Program Files/Keysight/ADS2026/tools/python/python.exe" -B phase1/rf_tool/evaluate_sparameters.py COUPLER_3P5_BRANCHLINE__result__run001 COUPLER_3P5_BRANCHLINE
```

Python 后端的成功响应包含配套 AEDT、S4P 的路径和哈希、约束违反量以及符合阶段 0 Schema 的 `feedback_report`。结构化拒绝响应只包含状态、错误码与原因。历史[阶段 0 / 1 审核报告](../phase0/review_2026-11-19.md)所列输入反例的修复证据见[回归测试](logs/step2_evidence_policy_test.log)、[归档对象复核](logs/step2_validate_phase0.log)和[正常调用原始响应](logs/step2_tool_response.json)。

## DSH 原版环境验证（2026-11-10）

- Node.js LTS `v24.20.0` 由 winget 安装，随附 npm。pnpm 固定为 `11.28.5`。
- 原项目路径过长会使 pnpm postinstall 触发 Windows `ENAMETOOLONG`。因此使用短路径工作副本 `C:\dsh` 完成依赖安装；源码提交哈希与 `phase1/dsh/` 相同。
- `pnpm install --frozen-lockfile` 覆盖 394 个 workspace 项目，安装 1434 个依赖包。
- `pnpm run typecheck`：通过，5/5 gates。
- `pnpm run build`：通过，10/10 gates；生成 367 个 client artifacts。
- 原项目目录保留固定提交和实验记录；后续运行 DSH CLI/Web 时应在 `C:\dsh` 执行，避免路径长度问题。

## 最小验收

固定提交下，官方离线夹具和本地 Qwen 均已运行。真实模型先通过内置 read 读出随机码，再通过 RF 插件取得结构化反馈。相同只读配置拦截了向工程副本写入的请求。模型原始答复保存在 Session 中，`RF-Agent.cmd ask` 从 Session 内工具返回的完整结构化对象呈现指标与双文件路径。[只读基础工具](logs/dsh_live_read_run001/verification.json) · [RF 工具和拒写](logs/dsh_live_rf_run002/verification.json) · [当前验收](logs/sequential_acceptance.json)。

- 合法 simulation_id 和 design_id 返回 `status=OK`。
- 不存在的 simulation_id 返回结构化错误。
- design_id 不匹配时拒绝执行。
- Touchstone 哈希变化时拒绝执行。
- 工具输出包含来源、协议版本、指标、PVS 和通过状态。
