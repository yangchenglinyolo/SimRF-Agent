# PG-RF Physics Knowledge Base

本目录是 RFDesignBench/PVDA 的可追溯器件知识库。首轮已根据 `hub/papers/book/` 中五本本地教材建立器件覆盖目录；记录采用原创摘要与可执行关系，保留来源书、主题章节、适用前提、诊断线索和下一步验证动作。知识条目是检索与实验设计的候选依据，不是硬性判据；PVS 的阈值必须来自确定性验证协议或项目工艺规则。

## 文件

- `device_catalog_v0_1.json`：机器可读器件族清单，供后续 RAG、检查器和任务生成器读取。
- `器件知识目录与提取路线.md`：人读索引、覆盖范围、记录字段约定和缺口。
- `sources_v0_1.json`：教材、论文和开源语料的来源/许可登记；已加入 RF-Agent。
- `references.bib`、`开源RF-Agent引用与复用记录.md`：论文引用条目、代码/数据许可边界和复现实验留档规则。
- [`zhang2017_matching/README.md`](zhang2017_matching/README.md)：Zhang 2017 的 Smith 圆图匹配提取，含页码、四类 L/C 轨迹、拓扑选择、扩带/双频/重构方法，以及 9–10 GHz 单 SMA 过渡规程；配套 18 条结构化规则、公式核验和原创示意图。

## 状态约定

`extracted_summary` 表示已从可读文本/目录归纳主题；`chapter_locator_only` 表示由目录或章节标题确认范围，尚未人工核对完整正文推导；`needs_equation_review` 表示公式或方向性规律须经独立推导、代码或仿真验证。不得将章节定位当作页码级引文，也不得将候选根因标成仿真真值。

原始受版权保护教材只作本地研究来源。公开发布时，只发布原创知识表达、可独立验证的公式、引用定位及许可允许的材料；每卷 LibreTexts 资料也应核对具体页面的许可与第三方内容例外。此知识库不包含整本 PDF 转写或教材长段落。

## 纳入 PVDA

条目可以为 Planner/Drafter 提供拓扑与初值，为 Reviewer 提供带前提的候选物理关系，为 Guidance 生成可证伪的小扰动实验。Diagnosis 结果必须引用实际仿真/测量证据，不能只引用教材知识。知识库条目本身不自动改变 `rf_feedback.v1`、任务阈值或运行时 PASS/FAIL。


