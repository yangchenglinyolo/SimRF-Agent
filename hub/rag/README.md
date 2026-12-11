# RF-Agent 四层 RAG 检索库

在项目根目录运行下面的命令，可查到三频移相器如何分步嵌入滤波结构。结果包含方法、适用条件、验证动作和原文位置。已有索引可以直接查询。Windows 入口优先使用 Codex 随附的 Python。独立运行可使用带 SQLite FTS5 的 Python 3.10 或更新版本。

```powershell
.\hub\rag\rag.ps1 search "三频 DMS DGS 滤波器如何嵌入耦合器" --layer L2 --limit 1
.\hub\rag\rag.ps1 search "开路点与槽中心偏移" --layer L3 --status candidate --limit 1
.\hub\rag\rag.ps1 search "切角 HFSS 基线与变体" --layer L3 --json
.\hub\rag\rag.ps1 search "MXD8262K02" --layer L4 --json
```

第一条定位到三频笔记的嵌入流程，第二条返回槽位置的历史假设和单变量对照建议。第三条可取到求解日志、工程、内部设计名和两份导出。第四条给出按编号排列的器件文件和数据手册。

## 物理链路报告和无源器件案例

2026-11-26 已将物理链路报告的 22 个编号方法及 3 项闭环规程按章节登记。L1 收录物理关系、变量与适用条件，L2 收录设计和诊断步骤。第八章的 4 项预留扩展保持候选状态。部分方法卡注明本机对应函数与版本摘要，运行范围以函数实现以及案例内的工具记录为准。[方法卡及原文章节](report_methods.json)

L3 收录第九章七个器件族的干预案例。每张卡连到各自的对照和候选 AEDT、原生 Touchstone、收敛及同会话读回记录。单支节卡保留第六次 B 的限定验收和 F 的预测失败，环行器的低频变化标为未分辨。L4 继续用于校准规程与实测。报告内 L0–L4 描述诊断层级，M1–M4 描述工作流程；知识库层级表示可引用的证据类型。

同一专题还收录了八种无源原型的十份 HFSS 求解，包括三种匹配网络、四种滤波器及一种 T 型功分器。平行耦合带通与开路带阻各保留初版及一次尺寸修正。发夹带通保留目标频点传输偏弱的结果。按 `hfss_trace` 可查这些原型，按 `reviewed_intervention` 可查七族的 M1–M4 对照。[原型工程、导出和求解日志](../../runs/rf_agent/passive-designs-20261126)

双电桥专题包括固定吸收电阻的电容对照和吸收支路单变量试验。用 `rf_find_cases` 搜索“双电桥”，再用 `rf_get_case` 复核工程和导出的指纹。带六端口校准的案例支持 `rf_dual_hybrid_feedback`。带冻结状态表的案例支持 `rf_dual_hybrid_coverage`，它按实际码序从独立加载的原生数据复算中心和带内功率、离散相位跨度，以及同码切档的相位差。[双电桥原生证据](../../runs/rf_agent/dual-hybrid-35)

```powershell
.\hub\rag\rag.ps1 search "发夹型双谐振器 抽头馈电" --topic passive_rf --kind hfss_trace --limit 1
.\hub\rag\rag.ps1 search "单位成本期望信息增益" --topic rf_methods --layer L2 --limit 1
.\hub\rag\rag.ps1 search "Kramers–Kronig 因果性核对" --topic rf_methods --status candidate --limit 1
.\hub\rag\rag.ps1 search "铁氧体环行器 磁偏置 未分辨" --topic passive_rf --kind reviewed_intervention --limit 1
```

设计工具可通过 `rf_find_cases(query, topic="passive_rf")` 查找无源案例，再用 `rf_get_case(case_id)` 逐件复核已锁定文件。角色知识检索 `rf_query_knowledge` 的请求支持 `rf_methods` 和 `passive_rf` 专题。设计 MCP 也支持 `rf_query_knowledge`，可按 L1–L4、专题与类型查找已发布卡片。例如以“分支线耦合器”为查询词，选择 L3、`passive_rf` 与 `reviewed_intervention`，可定位第九章的耦合器对照。离线 CLI 的 `stats` 返回当前各层各类型数量。

## 分层与使用边界

截至 2026-12-06 的索引共 436 张卡片（已发布 415 张、候选 21 张），锁定 9865 份项目来源（含 RFagent 自动归档与论文复现案例）。当前数量用 `rag.ps1 stats` 查看。查询“麦克斯韦方程”“史密斯圆图怎么调匹配”或“HFSS 怎么看电流分布图和回流路径”可得到相应规则或步骤。ADS 专题含 27 个本机原生元件索引、11 张新增方法与检查卡及 3 张既有卡。[教材与附件审核记录](AUDIT_20261119.md) · [ADS 专题与示例](ads/README.md)

| 层 | 当前可检索内容 | Agent 如何使用 |
|---|---|---|
| L1 基础物理与元件索引 | 35 张已发布规则卡（另有 2 张候选）、80 条器件族索引（其中 3 条公式待复核，按候选发布）、5 本教材的章节导航及 27 个 ADS 原生元件索引。覆盖麦克斯韦方程、电流与回流、传输线和网络模型。 | 读取公式、单位、适用条件和出处；ADS 元件带有库名、单元名、符号与帮助位置。 |
| L2 设计方法 | 85 张方法卡（含 `episodes/` 下 74 张专题方法卡）、36 条已发布规程（另有 2 条候选）、7 篇本地论文定位。包括圆图匹配、场图判读、耦合器和滤波器建模、移相器嵌入以及 ADS 工程检查。 | 按拓扑或症状查找设计步骤、验证项及修正策略。 |
| L3 工程经验 | 126 条已发布 HFSS 轨迹（另有 3 条候选）、7 个经复核的干预对照（`reviewed_intervention`）、5 条三频笔记候选诊断、7 个 RFagent 自动归档的已验收工程（`verified_run`）、6 个论文复现案例（`verified_reproduction`，所附 HFSS 模型尚未求解或未通过验收，全部按候选发布，需 `--status candidate` 查询）。 | 查询历史工程与导出、复跑论文复现脚本核对证据哈希，或显式指定 `--status candidate` 获取对照实验线索。 |
| L4 实测校准 | 2 条 PCB/VNA 规程、1 组 MXD8262K02 器件测量，覆盖 64 个文件编号。 | 查找校准面、夹具与留样复验方法。当前整板样机仿真与实测配对记录为 0。 |

四层含义取自项目根目录的《agent开发.docx》段 107–170 及其图表。三频笔记的段号从 Word 主文档的第一个段落起按 1 计数，包含空段、图段及表格段。来源摘要以附件作为研究资料。当前项目约束以根目录 AGENTS.md 为准。首版未做论文全文向量化或截图曲线数值提取。

## Agent 查询

离线构建将手工卡片、教材、ADS 专题和工程案例编入 SQLite。中文相邻双字、英文词、器件型号和常见中英别名进入 FTS5 倒排索引。BM25 对标题、标签、正文分别加权。层、专题、证据类型和发布状态在排序之前过滤，无匹配返回空数组。需要整板测量依据时指定 `--layer L4 --kind paired_calibration`，需要已复核的干预经验时指定 `--layer L3 --kind reviewed_intervention`。[手工卡片](cards.json) · [工程案例](episodes/tandem-mitre.json) · [SQLite 索引](rf_knowledge.sqlite3)

Agent 可以调用上面的 CLI 加 `--json`，也可以在项目根目录使用 Python 接口。查询以只读模式打开数据库，不启动仿真。一个问题可分别查 L2 的方法和 L3 的既有案例，两个结果保留各自的引用及证据类型。

```python
from contextlib import closing
from hub.rag.rag import connect, search

with closing(connect()) as db:
    hits = search(db, "反射式移相器如何选择固定状态表", layer="L2", limit=3)
for card in hits:
    print(card["id"], card["summary"], card["source"], card["locator"])
```

| 返回字段 | 含义 |
|---|---|
| `id / revision` | 稳定卡号，以及随内容和所引文件变化的版本摘要。 |
| `layer / kind / status / use` | 知识层、证据类型、知识卡发布状态和可支持的用途。`published` 仅表示进入默认检索。 |
| `summary / details` | 原创摘要、适用范围、核对状态及类型专有字段。方法的几何与验证入口、候选的对照实验均在此处。 |
| `details.web_sources / checked_on` | 经过联网核对的卡片携带一手来源的标题、URL 和核对日期，离线查询也能返回这些引用。 |
| `source / locator / source_sha256` | 相对项目根目录的来源文件、文内位置和 SHA-256。相关工程、导出、日志的路径及摘要随 HFSS 轨迹返回。 |
| `details.notice` | 引用理想模型筛选内容时随条目传递「电路级预测，未经 HFSS 验证」。 |

构造模型上下文时一并传入用途、适用范围和引用，保留资料中的假设与限制。电性能结论仍须回到 HFSS 同次求解的工程和 Touchstone。RTPS 使用项目指定的精确负载终接、中心频点固定状态表及带内统一后处理。

## 自动归档与复用

RF-Agent 队列在原生设计、建模或修正作业完成后，重新核对最终 Run ID、该器件的验收、收敛和证据文件。通过的结果以 `verified_run` 发布到 L3，并按器件与 Run ID 去重。作业状态中的 `case_learning` 记录入库结果。可以通过 `rf_find_cases` 按器件、症状或已记录的参数改动查找，再通过 `rf_get_case` 复查来源文件和 SHA-256。启用 `design --knowledge` 时，规划和诊断角色也会收到检索到的历史案例及其适用范围。

可在 RF-Agent 项目根目录手动回放已完成作业，无需重求解。

```powershell
python -m rf_agent.case_library learn <Job-ID>
python -m rf_agent.case_library find "Abbosh UWB 超宽带耦合器"
python -m rf_agent.case_library get abbosh-uwb-3db
```

自动归档适用于经过 RF-Agent 作业队列和原生验收适配器的工程。外部 HFSS 脚本和未注册的器件可继续用下方的 L3 历史轨迹入库流程。

## 扩充 L3 和 L4

1. 把原始轨迹或测量保存在项目中。为待复核案例在 `hub/rag/episodes/` 增加独立 JSON，填写 `id, layer, kind, status, title, summary, tags, source, locator, details.scope`。可参照已有案例的结构。历史笔记的候选样例在 `cards.json` 中。
2. 初次采集使用 `raw`，提取出的假设使用 `candidate`，完成复核可标为 `reviewed`。这三种状态均须显式查询。对已归档内容的修订保留旧卡号，以 `deprecated` 和 `details.retirement_reason` 指明作废结论、替代卡号及依据工程和导出，给替代记录分配新 ID。
3. 维护者在离线构建时发布。L3 的 `hfss_trace` 绑定 `project / log / exports`。原有 PyAEDT 轨迹使用文本日志和四端口导出。带 `native_runs` 的轨迹按每次求解核对 AEDT、原生多端口 Touchstone、会话日志、读回记录、收敛和求解完成记录。
4. 发布 `reviewed_intervention` 还要提供至少两份导出、`intervention`、`controlled_conditions` 和 `review_file`。复核文件记录 `card_id, reviewer, reviewed_on, decision="accepted", file_sha256, checks`。摘要字典以工程、日志和各导出的路径为键。检查项为 `convergence, ports, frequency_grid, physical_checks, tradeoffs`，每项填写 `passed` 与可复查的 `basis`。记录中区分可重复观察与原因推断。
5. 发布 L4 的 `paired_calibration` 时，除 HFSS 证据外还要提供符合项目 MeasurementResult 字段约定的 `measurement_record` 和独立样机 S4P。卡片需写明 `prototype_id, design_id, pcb_batch, stackup, fixture, comparison_grid, uncertainty, port_mapping`。配对复核项为 `prototype_match, reference_planes, uncertainty, port_mapping`，复核摘要额外绑定测量记录和原始测量。批次、夹具和参考面的物理一致性由具名复核者审定。
6. 运行 `fingerprints` 查看当前依赖的路径与 SHA-256。在确认变更文件、引用位置和适用范围后，将核对过的差异更新到 [来源锁定清单](sources.lock.json)，再运行 `build` 和 `verify`。重建先写临时库，校验成功后才替换查询库。版本归档时一起保存卡片、来源清单和证据文件。

```powershell
.\hub\rag\rag.ps1 stats
.\hub\rag\rag.ps1 fingerprints
.\hub\rag\rag.ps1 build
.\hub\rag\rag.ps1 verify
```

[回归测试](test_rag.py)使用临时数据库检查中英文术语检索、候选隔离、工程与导出错配、合成数据误用、重建失败和理想匹配公式，另有非对称四端口文件读序用例。使用同一 Python 运行 `hub/rag/test_rag.py` 即可。
