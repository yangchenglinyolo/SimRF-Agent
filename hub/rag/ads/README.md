# ADS 2026 元件与工程方法检索

在项目根目录运行以下命令。第一条定位到 ADS 原理图可放置的具体元件，第二条查设计方法，第三条通过 RF-Agent 返回带来源的 JSON。

```powershell
.\hub\rag\rag.ps1 search "MCLIN" --topic ads --layer L1 --limit 1
.\hub\rag\rag.ps1 search "线宽和长度要怎么从阻抗反算" --topic ads --limit 1
.\RF-Agent.cmd knowledge "为什么第二级选了44却读到了17" --topic ads --layer L2 --limit 1
```

专题共 41 张卡。L1 收录 27 个本机 ADS 2026 元件，L2 收录 11 张新增卡和 3 张既有卡。只要本项目的来源文件和离线索引齐备，检索即可工作。要在 ADS 中放置符号，按返回的 `库名:单元名:symbol` 定位。

## 可以查哪些库

| ADS 原生库 | 已核对的单元 | 常见问题 |
|---|---|---|
| `ads_rflib` | R、L、C、GROUND | 原理图中的集总模型和参考地怎样接？ |
| `ads_tlines` | TLIN、CLIN、MSUB、MLIN、MCLIN、MTEE、MSTEP、MBEND、MCURVE、MGAP、MLOC、SSUB、SCLIN、SBCLIN | 理想线、微带线与带状线用什么模型？如何表示间隙、T 结、拐角、开路端或上下层宽边耦合？ |
| `ads_datacmps` | S1P、S2P、S4P、SnP、VAR | 怎么嵌入实测器件、四端口桥块或命名设计变量？ |
| `ads_simulation` | Term、TermG、S_Param、ParamSweep | 端口如何指定参考节点？怎样配置扫频和多维扫参？ |

每个元件的库映射已与安装目录下的 `oalibs/analog_rf.defs` 核对。目录保存实际 `symbol.oa` 与对应帮助页的相对路径和 SHA-256，路径以 ADS 安装根目录为起点。元件选型说明可以离线检索，打开帮助页使用本机 ADS 安装。[已核对的元件目录](components.json)

## 可直接复查的方法

| 在专题中查询 | 返回的具体内容 |
|---|---|
| 线宽和长度要怎么从阻抗反算 | LineCalc 输入叠层、参考频率与电长度，合成 W/L，栅格取整后回算，再用项目的 MLIN 模型扫频。[Keysight LineCalc 手册](https://edadownload.software.keysight.com/eedl/ads/2011/pdf/linecalc.pdf) |
| ADS 怎么用史密斯圆图调匹配 | 在同一参考面取复负载，选择串联、并联或支节路径，将网络放回原理图检查带内轨迹。[Keysight Smith Chart Utility 教程](https://www.keysight.com/us/en/assets/7018-05300/technical-overviews/5992-1635.pdf) |
| 两个频点的电流图一样红，该怎么比较 | 在 Momentum 的 Solution Setup 核对源激励和频率，比较相同图层、单位和色标。判断支路总电流还需考虑截线方向和电流分布。[Keysight EM Simulation 手册](https://edadownload.software.keysight.com/eedl/ads/2011/pdf/em.pdf) |
| 原理图看似连上了怎么检查 | 按实际引脚号和吸附点核对连接，再从生成网表辨认开路、跨接和参考地。[项目原理图实例](../../../designs/20261108_array2x2_cp_d42p8/srf4_ads_match_run.py) |
| DDS 如何从 .ds 读复数 S 参数 | 在本次运行目录选择数据集、分析块及自变量，按端口方向读取复数列，核对 Data Display 的绑定与表达式。[项目数据集读取实例](../../../designs/20261108_array2x2_cp_d42p8/srf4_ads_match_run.py) |

方法卡还覆盖嵌套扫参、S 参数文件嵌入和 Momentum 端口与网格。电路模型用于筛选候选，其输出按「电路级预测，未经 HFSS 验证」引用。项目电性能结论须绑定实际 HFSS 求解工程和导出的 Touchstone。[方法卡与一手出处](methods.json) · [项目约定](../../../AGENTS.md)

## 两级移相器的历史网表发现

四份网表的文件名分别表示两级状态，实例 `D1a/D1b` 对应第一级，`D2a/D2b` 对应第二级。逐个读取 `TSfile` 后得到下表。表中数字是 S1P 文件编号。

| 归档网表 | 文件名标注的两级编号 | 网表实际引用的两级编号 |
|---|---|---|
| [run_00_01.net](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/run_00_01.net) | 0 / 1 | 0 / 0 |
| [run_12_13.net](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/run_12_13.net) | 12 / 13 | 12 / 12 |
| [run_17_44.net](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/run_17_44.net) | 17 / 44 | 17 / 17 |
| [run_32_07.net](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/run_32_07.net) | 32 / 7 | 32 / 32 |

这四份网表作废的用途是按文件名证明相应的混合状态。生成器先将模板的四个文件全部替换成第一级编号，再用旧的 `S1P / File` 规则替换第二级。模板实际使用 `S_Port / TSfile`。已有结果 JSON 中的两级状态标签来自调用参数。复验时应从最终网表按实例读回文件编号，确认依次为 `b1、b1、b2、b2`，再在新的运行目录生成数据集。此次审核依据为归档网表与生成代码。卡号为 `ads-state-files`。[生成器](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/run_states.py) · [网表模板](../../../designs/20261030_ps_rtps_128/ads_rtps_2stage/rtps_2stage_s63_63.net)
