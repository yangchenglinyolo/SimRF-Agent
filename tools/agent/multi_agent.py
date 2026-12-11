"""Bounded, evidence-grounded collaboration using one compatible API client.

The existing loop owns simulator execution, budgets and final verdicts. Agents
exchange explicit JSON messages; only a reviewed, validated action can execute.
"""
from __future__ import annotations

import json
from typing import Any

from tools.agent import llm, policy, prompts, contracts
from tools.agent.team_runtime import TeamRuntime


class TeamError(llm.LLMError):
    def __init__(self, message: str, record: dict[str, Any]):
        super().__init__(message)
        self.record = record


def multi_agent_propose(
    observation, history, *, params, client, task, design_spec,
    feedback_level="structured", round_index=1, stage="policy",
):
    if observation.get("status") in {"PASS", "INVALID"}:
        return policy.llm_propose(
            observation, history, params=params, client=client, task=task,
            design_spec=design_spec, feedback_level=feedback_level,
            round_index=round_index, stage=stage,
        )
    system, context, schema = prompts.build_proposal_prompt(
        observation=observation, history=history, params=params, task=task,
        design_spec=design_spec, feedback_level=feedback_level,
    )

    # Reuse the same role contracts and guarded commit as browser conversations.
    team = TeamRuntime(client, mode="simulation", params=params,
                       system=system + "\n各角色遵循自己的输出格式，替代通用动作格式。",
                       context={"solver_evidence": context})
    try:
        team.call("analyst", "分析真实指标和历史。只输出 JSON："
                        '{"diagnosis":"原因和证据","recommendation":"修改方向"}。'
                        "禁止宣称未运行的仿真结果。")
        for revision in range(2):
            parsed = team.call("designer", "根据分析和已有审核意见提出动作，输出 action/patch/reason/strategy/confidence。"
                               "modify 必须给出全部可编辑参数，stop可省略patch；confidence为0–1数值。")
            candidate = policy._parse_action(json.dumps(parsed, allow_nan=False), params)
            proposed = policy.design_mod.apply_patch(params, candidate.get("patch", {}))
            report = contracts.candidate_report(proposed, task)
            team.messages["candidate_checks"] = report
            review = team.call("reviewer", contracts.REVIEW_INSTRUCTION)
            if review["candidate_hash"] != report["candidate_hash"]:
                raise ValueError("审核候选 hash 不匹配")
            if review["approved"] or candidate["action"] == "stop" or revision == 1:
                break
            team.messages["revision_request"] = review
        decision = team.call("coordinator", contracts.DECISION_INSTRUCTION)
        allowed = contracts.may_commit(review, decision, report)
        if team.usage["total_tokens"] > team.max_tokens:
            raise llm.LLMError("团队token预算已用尽，未执行候选")
        action = candidate if allowed else {
            "action": "stop", "reason": ("审核拒绝：" + review["reason"] if not review["approved"] else decision["reason"]),
            "strategy": "review_veto" if not review["approved"] else "coordinator_stop", "confidence": 1.0}
        action["source"] = "multi_agent"
        team_record = {**team.record(), "round_index": round_index, "stage": stage}
        team_record["parsed"] = dict(action)
        action["llm_record"] = team_record
        return action
    except Exception as exc:
        team_record = {**team.record(), "round_index": round_index, "stage": stage}
        safe_error = team.clean(f"{type(exc).__name__}: {exc}")
        team_record["error"] = safe_error
        raise TeamError(f"多智能体决策失败：{safe_error}", team_record) from exc
