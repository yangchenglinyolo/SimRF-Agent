# SimRF-Agent

一组给大模型用的射频工程和 HFSS 仿真工具，支持接入 DSH Desktop、DSH CLI、stdio MCP 客户端或命令行独立使用。

这套工具是从日常射频设计工作流里抽出来的早期版本，目前还很不完善，很多器件模板、边界检查和文档都在边用边改。如果你跑测试或实际接入时发现 Bug、对某个物理判据有疑问，或者想补新的器件支持，欢迎直接在 [Issues](https://github.com/yangchenglinyolo/SimRF-Agent/issues) 里提出来。

## 结构

![](docs/assets/architecture.svg)

## 安装

需要 Python 3.10 及以上版本；如果要用 DSH 插件或跑插件测试，还需要 Node.js 20+。只做尺寸估算、S 参数门禁、物理降维和单测不需要安装 HFSS。

```powershell
git clone https://github.com/yangchenglinyolo/SimRF-Agent.git
cd SimRF-Agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,engineering]"
# 如需驱动本机 Ansys HFSS 2026.1（pyaedt==1.9.0）：
# pip install -e ".[hfss]"
```

## 使用

支持四种方式（详细环境变量和 DSH 接入见 [DSH_INSTALL.md](DSH_INSTALL.md)）：

- DSH Desktop：运行 `python -m rf_agent.integrations.dsh.pack_desktop` 安装插件后，双击 `RF-Agent-UI.cmd` 打开桌面端，在新建会话时选「RF 设计」预设。
- DSH CLI（Headless）：用 `rf_agent/integrations/dsh/rf-agent.patch.yml` 挂载工具，盲测时可通过 `RF_BLIND_ALLOWED_TOOLS` 限制暴露的工具列表。
- 标准 stdio MCP：调用根目录 `RF-Agent-MCP.cmd`，客户端 `mcpServers` 配置可直接用下面这条命令生成：
  ```powershell
  @{mcpServers=@{rf=@{command='cmd.exe';args=@('/d','/c','call',(Resolve-Path '.\RF-Agent-MCP.cmd').Path)}}} | ConvertTo-Json -Depth 6
  ```
- 独立命令行：
  ```powershell
  .\RF-Agent.cmd tools list
  .\RF-Agent.cmd devices
  .\RF-Agent.cmd size --device wilkinson
  ```

Windows 下调用 HFSS 求解时，建议把 `RF_SOLVER_WORK_DIR` 设成纯英文短路径（例如 `C:\hfss_work\rfa`），避免 Windows 260 字符或中文路径导致 AEDT 写不出网格。写操作和求解默认关闭，需要通过 `RF_TOOL_WRITE_SCOPE` 和 `RF_TOOL_SOLVE_BUDGET` 显式开启并限制求解次数。

## 工具和器件

工具集一共导出 27 个函数，大致分成四块：

- M1 门禁与降维（`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`）：检查模型有效性和物理一致性，用 SVD、特征模、群时延等工具找问题，不消耗 HFSS 求解次数。
- M2/M3 诊断与审计（`rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`）：要求先登记物理假设和预期变化符号再做试验，提交前检查几何可实现性并核对 `.aedt` / `.sNp` 溯源。
- M4 建模、分阶段与队列（`rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_stage_status`, `rf_stage_handoff`, `rf_job_status` 等）：候选尺寸估算、0.1 mm 栅格校验、分阶段交接以及异步 HFSS 作业状态查询。
- 知识库与耦合辅助（`rf_query_knowledge`, `rf_find_cases`, `rf_get_case`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`）：离线检索 L1–L4 方法卡片和历史案例（只作解释参考，不能替代仿真）。

<details>
<summary>查看全部 27 个工具名称</summary>

`rf_m1_validity_gate`, `rf_m1_physics_reduce`, `rf_tier1_card`, `rf_radiation_brief`, `rf_frequency_scaling`, `rf_m2_diagnose`, `rf_task_decompose_plan_loop`, `rf_m3_eval_audit`, `rf_m3_coopt_propose`, `rf_m4_realizability_gate`, `rf_m4_list_devices`, `rf_list_devices`, `rf_design_turn`, `rf_size_device`, `rf_synthesize_geometry`, `rf_validate_geometry`, `rf_list_runs`, `rf_get_run`, `rf_job_status`, `rf_stage_status`, `rf_stage_handoff`, `rf_dual_hybrid_coverage`, `rf_dual_hybrid_feedback`, `rf_plan_tandem_coupon`, `rf_query_knowledge`, `rf_find_cases`, `rf_get_case`

</details>

器件方面目前覆盖常见平面微带无源器件（分支线电桥、Wilkinson 功分器、180° 环形电桥、四分之一波变换器、单支节匹配等）和一部分参数化多端口/SIW/波导/天线模板，具体支持列表和端口定义可以运行 `.\RF-Agent.cmd devices` 或调用 `rf_m4_list_devices` 查看。

## 测试

仓库根目录下可以直接跑离线自检（不需要 HFSS 许可证）：

```powershell
pytest -q
node --test --test-name-pattern RF_BLIND_ALLOWED_TOOLS rf_agent/integrations/dsh/plugin.test.mjs
.\RF-Agent.cmd tools list
```

## 工程约定和目前局限

- 解析公式、传输线估算和代理模型的结果只能算候选（会标记「未经 HFSS 验证」），不能直接当成最终性能结论；所有可优化尺寸按 `0.1 mm` 栅格取整，取整后需用 HFSS 重新求解确认（更多约定见 [AGENTS.md](AGENTS.md)）。
- 目前主要在 Windows + Ansys HFSS 2026.1 下验证，Linux 和开源 EM 求解器还没有适配；参数化模板和部分文档也还在持续整理中。

## License

[MIT](LICENSE)
