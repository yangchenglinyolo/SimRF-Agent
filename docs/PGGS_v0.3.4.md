# PGGS v0.3.4 首批实现与验证

> 项目定位：PGGS 承担[双闭环核心架构](RFDesignBench_双闭环核心架构.md)中的建模闭环，与 PVDA 物理反馈闭环协同迭代；不是独立于物理反馈的项目主线。

本次把物理预计算、结构化配方、确定性实体计划、静态门禁和微带 HFSS 原生构建落到代码。它是 v0.3.4 的基础实现，不是粘贴方案全部能力的完成声明。没有更改现有 v0.3.1/0.3.2 图编译、Studio 或已有设计结果。

## 可用范围

| 模块 | 已实现 | 边界 |
| --- | --- | --- |
| `predesign/transmission_line.py` | 微带阻抗、有效介电常数、二分反求线宽、Wilkinson 初始支路长度和电阻 | 准静态、零铜厚近似；不包含色散、结点、弯折或封装修正 |
| `geometry/geometry_recipe.py` | 显式层叠来源、单位、模板版本、参数与输入身份 | 当前仅支持一个介质层的双面 coupon，不能表达任意多层 PCB |
| `geometry/geometry_compiler.py` | 微带实体和端口锚点；过孔孔壁、钻孔、焊盘、反焊盘、四个回流孔及布尔计划 | 过孔尚缺馈线、端口、任意目标层，因此 G3 必须阻断 |
| `backend/hfss3d_builder.py` | 微带有限厚度铜、介质损耗、两个集总端口、开放区域、Setup、原生验证 | 只构建新空设计；不调用求解，不导出 S 参数 |
| `component_library` | 模板能力目录与精确身份的构建文件哈希缓存 | 无已表征全波组件；不能从缓存获得新设计 S 参数 |

所有新线宽按 0.1 mm 网格量化；量化后重新计算阻抗与有效介电常数。连续反求值单独保留。示例层叠明确标注为工程假设，未冒充板厂标准层叠。

## 门禁含义

- G1：有限正值、固定参数字段、mm、模板及版本。外部连接目前不支持并明确拒绝。
- G2：微带板宽、过孔环宽、反焊盘净空、回流孔与板框尺寸关系。这是已编码配方约束，不是通用 CAD 相交、连通性或 DFM 证明。
- G3：微带端点采用固定命名与积分线合同；过孔馈线及端口缺失时报告具体规则。当前不是任意布线图连通性检查器。
- G4：实际调用 `validate_full_design(ports=2)`，返回原生消息。只有实际通过才允许后续仿真。

静态报告始终 `simulation_allowed=false`。HFSS 构建报告通过 G4 后可为 true，但 `solve_completed=false`。`BUILD_VERIFIED` 只属于对应输入的构建证据，模板目录默认仍是 PREVIEW；未实现自动升级至 SOLVE_VERIFIED。

## 使用

在项目根目录，使用真正的 Python 解释器（本机 `python` 是 WindowsApps 占位程序）：

```powershell
python tools/pggs_preview.py benchmarks/pggs/microstrip.json --output runs/pggs_v034/microstrip_preview.json
python tools/pggs_hfss_build.py benchmarks/pggs/microstrip.json --output-dir D:/rf_closure/pggs_new_build
python -m pytest -q
```

第二条需要 PyAEDT 和 AEDT/许可证，创建新的任务专用进程，要求输出目录不存在；结束时仅释放该进程。不覆盖既有工程，不启动求解。当前本机可用解释器为 `C:/Users/admin/aris-mcp/pyaedt-mcp-venv/python.exe`，实际发现 AEDT 位于 `D:/Program Files/ANSYS Inc/v261/AnsysEM/ansysedt.exe`。

非法静态配方 CLI 返回码为 2，并输出结构化问题；通过返回 0。对象名称和端口坐标保持稳定，不使用 `faces[0]`。

## 实际验证（2026-10-30）

- 全库 pytest：**213 passed，54 subtests passed**，17.46 秒；新增 PGGS 测试 6 项。
- 原生版本：AEDT 2026.1，PyAEDT 1.9.0。
- 原生工程：`D:/rf_closure/pggs_v034_microstrip_build_r2/PGGS.aedt`（r1 保留作历史）。
- 原生证据：同目录 `evidence.json`；HFSS 返回 `Design validation check PASSED`，请求和实际激励数均为 2，Setup 为 `PGGS_Setup`。
- Setup：Maximum Delta S = 0.02，连续两次收敛，最大 15 次；未求解，因此不存在收敛与 S 参数验收声明。
- HFSS 保留了端口重归一化与场后处理相关警告，见完整证据，未隐藏。
- 离线计划：`runs/pggs_v034/microstrip_preview.json`；构建文件哈希登记：`runs/pggs_v034/build_cache/`。

缓存按配方、层叠、编译器版本、后端标识及显式求解配置建立身份，命中时复核登记文件的 SHA256。当前构建后端版本标识为 `hfss3d-microstrip-2`；实际 AEDT/PyAEDT 运行版本自动纳入身份并写入原生证据。r2 已再次通过原生验证；r1 的旧身份不与新后端混用。这只是本地完整性检查，不是独立仿真认证；不接受 SOLVE_VERIFIED 写入构建缓存。

## 尚需完成的里程碑

1. 任意多层叠层、目标连接层、盲埋孔、微带馈线与过孔端口合同，以及真实 CAD 连通性检查。
2. Wilkinson 三端口几何、隔离电阻边界与焊盘封装、布尔拓扑检查。
3. HFSS 3D Layout/EDB 后端、原生组件插入和跨组件坐标变换。
4. 收敛检查、原始 Touchstone 导出、全端口指标验收和全波特征缓存。
5. SystemSpec/ModuleSpec/InterfaceDesignSpec 到 Recipe 的适配及 PVDA 定向重建。

不使用未实现后端的空壳冒充双后端功能。原生验证成功不能替代上述里程碑或真实 S 参数测试。

## API 核查

本地已核对 PyAEDT 1.9.0 的函数签名，并用实际 AEDT 构建核验。官方参考：[lumped_port](https://aedt.docs.pyansys.com/version/stable/API/_autosummary/ansys.aedt.core.hfss.Hfss.lumped_port.html)、[create_open_region](https://aedt.docs.pyansys.com/version/stable/API/_autosummary/ansys.aedt.core.hfss.Hfss.create_open_region.html)、[validate_full_design](https://aedt.docs.pyansys.com/version/stable/API/_autosummary/ansys.aedt.core.hfss.Hfss.validate_full_design.html)。
