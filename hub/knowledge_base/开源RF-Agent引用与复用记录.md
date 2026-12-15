# RF-Agent 开源项目引用与复用记录

核对日期：2026-10-28。用于后续 related work、数据来源说明、基线设计和开源合规检查。

## 推荐引用

Xing, Yueqi, Houbo He, Jolie Wang, Erin Ni, Shikai Wang, Qiufeng Li, Weidong Cao, and Taiyun Chi. “RF-Agent: A Practical Framework for Building Language Agents for RFIC Design.” Accepted at the 2026 IEEE International Conference on LLM-Aided Design (ICLAD). arXiv:2607.18772v1, submitted July 21, 2026. https://doi.org/10.48550/arXiv.2607.18772.

BibTeX 已放在 [`references.bib`](references.bib)。arXiv 页面列出作者、标题、v1 提交日期和 ICLAD 2026 接收信息；正式论文集卷期、页码及出版 DOI 如有发布，应再补到引用记录。

## 开源资源与许可记录

| 资源 | 记录 |
| --- | --- |
| [官方 GitHub 仓库](https://github.com/Nina-nina123/RF-Agent) | README 描述 textbook-driven RF reasoning corpus、QTSA 流水线、RAG、SFT 和难度分类。仓库默认分支 `main` 会变化；实际复现实验前须解析并记下 commit SHA、下载日期和数据文件哈希。 |
| [代码许可](https://github.com/Nina-nina123/RF-Agent/blob/main/LICENSE) | 仓库 LICENSE 声明 MIT 覆盖源码与 notebooks；数据和 benchmark 另有许可证。复用代码时保留版权与许可文本，并记录具体 commit。 |
| [数据集许可](https://github.com/Nina-nina123/RF-Agent/blob/main/LICENSE-DATASET) | `mcQTSA`、`ndQTSA` 和 1,000 题 benchmark 声明 CC BY 4.0。改编或再分发时按许可署名、链接许可并标明改动。 |
| 第三方教材/文献摘录 | 同一数据许可明确指出第三方版权摘录不包含在 CC BY 4.0 授权内，并称其仅供非商业学术研究。必须区分作者生成的结构/文本与教材原文摘录，逐条追溯底层来源；不能把仓库总许可当作每条样本及底层教材的统一再授权。 |

## 论文与仓库声称的资源

论文摘要及当前 README 报告：七本 RF 教材、1,108 个 subsection 单元、5,540 条 mcQTSA、5,529 条 ndQTSA、1,000 题选择题 benchmark，以及基于 950 篇 RF 论文和七本教材的 RAG 知识源。仓库还描述 Question/Answer/Process 三 Agent QTSA 流程、五类问题视角、RAG 检索配置比较、SFT 和难度/题型分析。这些是来源方报告的数字与方法，不代表本项目已逐条审计文件、重复项、来源许可或实验复现；正式引用数量时应固定仓库版本并复核实际文件。

## 在 RFDesignBench/PVDA 中的定位

把 RF-Agent 作为 RF 基础知识增强、RAG/SFT 或知识问答评测的已有工作和可选基线。它不能替代本项目拟研究的 PVS、仿真有效性审查、竞争根因诊断、参数干预及独立 HFSS 验收。论文对照应分开呈现“领域知识是否足够”与“物理证据诊断是否增加收益”。

若实际下载并使用：

1. 在 `data/third_party/rf_agent/<commit-sha>/` 保持原始副本只读，保存仓库 SHA、下载时间、文件哈希及许可证副本。
2. 派生数据单独存放，逐行保留原样本 ID、源字段、过滤理由、改写记录和底层教材/论文来源；切勿覆盖原始数据。
3. 1,000 题 benchmark 是来源方描述的 mcQTSA 留出子集，不得进入训练、提示词开发或规则调参；使用前核对固定版本的拆分定义，保留作外部评估。
4. 通过教材小节派生的多个问答按来源小节分组去重与划分；诊断/修正测试则按器件、故障机制和仿真种子隔离，防止轨迹泄漏。
5. 公开发布前检查第三方摘录、CC BY attribution、模型及数据集许可兼容性；仅有 GitHub 可下载不等于可无条件重新打包或用于任何模型训练场景。

## 核验链接

- 论文与作者/版本：[arXiv:2607.18772](https://arxiv.org/abs/2607.18772)
- 仓库结构、资产数量和方法说明：[RF-Agent README](https://github.com/Nina-nina123/RF-Agent)
- 代码许可：[LICENSE](https://github.com/Nina-nina123/RF-Agent/blob/main/LICENSE)
- 数据许可与第三方内容限制：[LICENSE-DATASET](https://github.com/Nina-nina123/RF-Agent/blob/main/LICENSE-DATASET)
- 原始调研记录：[RF-Agent 语料库分析原文](../../docs/research/RF-Agent_语料库分析原文_20261028.txt)
