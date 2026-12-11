# HFSS 2026.1 / PyAEDT 1.9.0 复杂器件、毫米波与论文复现工程手册

本手册沉淀自本项目 11 项复杂微带/毫米波/IEEE 论文全波复现（v4 完整收敛组合，`rf_agent/devices_v4/`），所有条目均经 HFSS 2026.1 与 PyAEDT 1.9.0 实测验证。

---

## 1. PyAEDT 1.9.0 / AEDT 2026.1 必避缺陷

1. **非模型（Non Model）局部网格加密盒必须用 `obj.is_model = False` 且覆盖铜面**：
   - PyAEDT 1.9.0 的 `Object3d` 会静默忽略 `obj.model = False`——加密盒会保留为物理真空实体并与 `AirBox` 相交，导致 `validate_simple()` 失败。必须显式设置 `m[box_obj.name].is_model = False`。
   - **Z 轴覆盖防漂浮检查**：本库平面模型将介质放在 `z = [-h, 0]`、信号铜放在 `z = [0, t]`。若把加密盒放在 `z > t` 悬空区域，细化网格不会命中铜边/窄缝。`Inside Selection` 局部加密盒必须跨过铜层平面（推荐 `z = [-0.05, t + 0.05]`），可用 `tools.hfss.hfss_common.create_non_model_mesh_box(..., require_z_overlap=(0.0, t))` 强制校验。
2. **禁止使用 `$` 前缀工程变量**：
   - PyAEDT 1.9.0 导出 Touchstone 时对 `$` 工程变量存在已知缺陷。全部几何/材料参数一律设为**设计级（design-scoped）变量**（无 `$` 前缀，推荐规范命名 `x_`/`y_`/`z_`/`g_`），写入 `design_variables.json` 并在保存前通过 `app.variable_manager.design_variables` 核对 `missing_vars == []`。
3. **空气盒 `AirBox` 必须减去全部物理实体**：
   - 旧版默认只减 `Substrate` 与 `copper` 实体，容易漏掉 `pec` 实体及多层板次级介质（如 `Sub_Upper`、`PLA_Box`、`PLA_Col_*`、`ADS_RO4350B`）。
   - 同时须显式执行重叠铜/介质布尔减法（`keep_originals=True`）并用 `hf.create_airbox(..., subtract_all_model_solids=True)` 自动跳过 `is_model=False` 网格盒、挖除所有物理 `is_model=True` 实体。
4. **实体铜 `solve_inside=False` 与 PEC 禁区**：
   - 所有 3D 实体铜导体均设为 `material="copper"` 且 `solve_inside = False`，避免金属内部产生大量四面体网格。
   - **切勿对 PEC 材质对象调用 `solve_inside = False`** 或在片扫描体后修改 `material_name = "pec"`——PyAEDT 1.9.0 会抛出 `GrpcApiError: ChangeProperty`。如需 PEC，请在创建时直接指定，由 `AirBox` 挖空即可。
5. **纯 ASCII 短求解路径（< 200 字符，禁止中文）与本地启动保护**：
   - Windows/AEDT 在含中文或接近 260 字符的路径下会在求解约 8 秒后静默写网格失败。求解目录必须使用纯 ASCII 短路径（如 `C:\hfss_work\rfa` 或 `<HFSS_WORK_DIR>\...`，可用 `hf.assert_ascii_short_path()` 预检），完结后再归档到项目 `runs/`。
   - PyAEDT 1.9.0 `Hfss()` 初始化偶发 `'NoneType' object has no attribute 'GetName'` gRPC 递归卡死；使用 `hf.launch_hfss(..., retries=3)` 并保持单求解器进程互斥，**绝不强杀 `ansyslmd` 许可证服务**。

---

## 2. 端口建模、厚板探针补偿与多端口阵列远场

1. **内部波端口 PEC 背衬陷阱**：
   - `app.wave_port` 若位于空气盒内部而非外部边界面，HFSS `hf3d` 会报 `Waveport is internal to solution domain and not fully backed with a PEC object`。仅在外部空气盒边界面使用波端口，或改用已挖空背衬的同轴集总端口。
2. **厚介质同轴馈电感抗诊断与宽边容性补偿**：
   - 在厚基板（如 $h_b = 4.0\text{ mm}$ @ 3.45 GHz）上，未去嵌细探针与窄径向集总端口桥会引入 $+45\sim 54j\ \Omega$ 感抗（例如 $Z_{11} = 53 + 49j\ \Omega$）。
   - 经验证有效的物理修正方案：
     1. 缩短短桩段并用较宽径向桥（`z_port = -0.3 mm`, `span = 0.60 mm`）连接参考地与探针；
     2. 在贴片正下方、与探针顶端共面增设**宽边电容补偿圆盘** `CapDisk`（间隙 `gap_c`，估算公式 $C \approx \varepsilon_0 \varepsilon_r [\pi r^2 / d + r(\ln(16\pi r / d) - 1)]$）直接抵消探针电感，可将 $Z_{11}$ 拉回接近实轴并显著改善 $S_{11}$。
3. **多端口阵列远场必须先 `edit_sources`（顺序旋转极化符号约定）**：
   - HFSS 默认只激励端口 1（`P1=1W`, 其余为 0）。对于顺序旋转或相控 2×2 阵列，导出远场/轴比前**必须**调用 `app.edit_sources(...)`（或 `hf.apply_farfield_sources(...)`）。
   - **HFSS $e^{+j\omega t}$ 符号约定**：顺时针物理旋转 $90^\circ \cdot k$ 的单元对 RHCP（Right-Hand Circular Polarization）产生 $-90^\circ \cdot k$ 相位滞后，因此馈电相位必须给**超前 $+90^\circ \cdot k$**（如 `{"P1:1": ("1W", "0deg"), "P2:1": ("1W", "90deg"), "P3:1": ("1W", "180deg"), "P4:1": ("1W", "270deg")}`），才能同相叠加 RHCP、相消 LHCP。
   - 圆极化带宽（AR ≤ 3 dB）需配置覆盖辐射场保存（`save_fields=True, save_rad_fields=True`）的离散扫频 `SweepRad` 提取 `RealizedGainRHCP/LHCP` 随频曲线，不能只看单频 `LastAdaptive`。

---

## 3. 窄缝、双频与毫米波拓扑网格/收敛配方

1. **紧耦合窄缝与大线宽跳变**：
   - 面对 0.05 mm UWB 耦合缝（如 Zhu MWCL 2005 MMR 滤波器）或 >8:1 线宽跳变（如 Zhang MWCL 2007 双频电桥），务必使用覆铜面 `is_model=False` 局部网格加密盒（分别取 `0.25 mm` 与 `0.60–0.75 mm`），并在 90° 拐角做平滑圆角（`fillet_path`）抑制奇异电流，配合直线水平 50 Ω 馈线避免正交馈线端寄生耦合。
2. **双频器件自适应**：
   - 对两个工作频点跨度较大的双频电路（如 0.90 GHz / 2.00 GHz），必须调用 `setup.enable_adaptive_setup_multifrequency(...)` 在高低两频同时控制 `MaxDeltaS <= 0.02`。
3. **28 GHz 毫米波与周期结构经验**：
   - 直连耦合 SIW 腔体滤波器通过 Cohn 不等腔长微调（如 `cav2 - cav1`）拉平通带顶部跌落；
   - 蛇形并馈阵列需以程序自动检查内折馈线与相邻辐射贴片之间的安全净空，防止隐蔽短路；
   - SIW 金属化过孔中心应居中于保护框内（如 `0.5 * wc`），避免贴边产生狭长退化四面体；
   - 周期性超表面单元（如 10×10 铜圆盘 PRS）用 12 边形替代 20 边形，可在不损失等效电容精度的前提下削减约 40% 铜壁三角面。

---

## 4. 论文复现与物理优先诊断闭环（AGENTS.md Rule 6）

1. **先抠图与坐标核对，再建初值**：
   - 动手扫参前务必打开 PDF 原图并用像素/标尺核对歧义尺寸定义（例如 45° 垂直切角边长 `cut_edge = sqrt(2) * L_CUT`、八边形空心支撑壳体而非实心方框、端口参考面是否带 SMA 接头/馈线长度）。
2. **禁止盲目追加同质扫参**：
   - 当连续迭代未见改善或某端口/频点卡死时，立刻停下扫参，先查看复输入阻抗 $Z_{11}(f) = R + jX$、端口参考面和宽带 `AR(f)` 曲线，区分**电抗未抵消**、**辐射电阻偏低**、**双贴片/模序错位**还是**馈线参考面相移**，写出可证伪的物理假设后每次仅做单变量对照。

---

## 5. 交付前 3D + 2D 双审计与取证清单

- **实时 `.aedt` 原生检查**：`model_units == "mm"`、`copper` 实体全部 `solve_inside == False`、设计变量完整无 `$` 前缀且 `missing_vars == []`、边界/端口片与铜体面接触无悬空、`validate_simple() == True`。
- **双视图视觉复核**：导出 2D 版图（含端口/尺寸标尺）与 3D 等轴测透视图（区分铜/介质/空气盒透明度）+ 全带 S 参数/`Z11`/远场方向图实眼审查。
- **唯一判据**：仅使用同次 HFSS 求解导出的 `.aedt` + Touchstone（`.sNp`）及 SHA-256 校验报告性能；一切电路级估算均须标注「电路级预测，未经 HFSS 验证」。
