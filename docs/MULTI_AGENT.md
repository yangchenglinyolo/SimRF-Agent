# 自有 API 多智能体运行

> 当前项目主线为[建模—物理反馈双闭环](RFDesignBench_双闭环核心架构.md)。本文说明既有角色策略的运行方式；角色是统一流程中的可替换策略，不代表多个独立的设计、诊断与修复平台。

当前支持 Wilkinson 3.5 GHz 参数优化。运行前需要配置可用的 ADS 环境；
使用 `--with-hfss` 还需要 HFSS。该入口沿用现有冻结任务卡，不支持任意拓扑的自然语言建模。

在项目根目录的 PowerShell 中配置（不要将真实密钥提交到代码）：

本机 `python` 当前指向 Windows 应用别名，可先用
`Set-Alias python 'C:/Users/admin/anaconda3/python.exe'` 选择已验证的解释器。

```powershell
$env:OPENAI_BASE_URL = "https://你的服务地址/v1"
$env:OPENAI_API_KEY = "你的密钥"
$env:RFDB_LLM_MODEL = "你的模型名称"
python -m tools.agent.run_wilkinson_loop --policy multi_agent --llm-provider openai --auto-approve --demo-short-arm --max-ads-rounds 3
```

接口应支持 `POST /chat/completions`、system/user messages、`temperature=0` 和
`response_format={"type":"json_object"}`，返回 `choices[0].message.content` 文本。

完整 ADS → HFSS → ADS 回验证：

```powershell
python -m tools.agent.run_wilkinson_loop --policy multi_agent --llm-provider openai --auto-approve --with-hfss --max-ads-rounds 5 --max-hfss-rounds 2
```

`--auto-approve` 表示自动通过 VCC 预览确认；需要人工审图可改为 `--interactive`。
DFM 失败仍阻断，需确认事项仍按原有规则处理。

每次有效 FAIL 反馈依次经过 analyst → designer → reviewer → coordinator。
各角色共用一个模型客户端，通过不同提示词及显式 JSON 消息协作。
审核拒绝后允许一次设计返工；再次拒绝则停止。总控只能执行同一候选哈希的已审核动作、停止或请求补充。
浏览器与仿真路径共用 `team-v2` 输出合约和提交检查，所有必填字段在本地验证。
正常每轮四次逻辑模型调用；每个角色允许一次格式修复，团队上限12次逻辑调用、已知用量24000 token。
单次兼容API请求输出上限2048 token；429/502/503/504最多重试两次，每个逻辑调用因此最多三个HTTP尝试。
返回用量前无法预知实际token，预算是调用/提交的停止门槛，不是服务商账单硬上限。
PASS/INVALID 不调用模型。
仿真仍由确定性工具层执行，Agent 不具有任意代码执行能力。

运行目录下 `llm_calls/` 保存各角色输入、输出和聚合 token 用量；
`trajectory.jsonl` 保存动作轨迹，`verdict.json` 保存仿真判定。
修复后仍非法、引用错误候选或接口持续失败会停止，失败调用的输入和错误也会保留。
ADS-only 的成功只标记为 ADS_ONLY_PASS，不能代表 HFSS 达标。
A–E 原有单智能体基线保持独立，不与本策略混用。
