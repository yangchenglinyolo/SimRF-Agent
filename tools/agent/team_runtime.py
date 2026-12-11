"""Bounded role calls, repair attempts, durable checkpoints and cancellation."""
from __future__ import annotations

import json

from tools.agent import contracts, llm


class Cancelled(llm.LLMError):
    pass


class TeamRuntime:
    def __init__(self, client, *, mode, params, system, context, persist=None, event=None,
                 cancelled=None, max_calls=12, max_tokens=24000):
        self.client, self.mode, self.params = client, mode, params
        self.system, self.context = system, context
        persist_callback = persist or (lambda record: None)
        event_callback = event or (lambda *args: None)
        self.persist = lambda record: persist_callback(self.clean(record))
        self.event = lambda role, status, detail: event_callback(role, status, self.clean(detail))
        self.cancelled = cancelled or (lambda: False)
        if hasattr(client, "cancel_check"):
            client.cancel_check = self.cancelled
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.messages, self.records = {}, []
        self.usage = {k: 0 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}

    def clean(self, value):
        key = getattr(self.client, "api_key", "")
        if isinstance(value, str):
            return value.replace(key, "[REDACTED]") if key else value
        if isinstance(value, dict):
            return {k: self.clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        return value

    def check(self):
        if self.cancelled():
            raise Cancelled("任务已取消，不再应用参数或启动工具")
        if len(self.records) >= self.max_calls or self.usage["total_tokens"] >= self.max_tokens:
            raise llm.LLMError("团队调用次数/token预算已用尽")

    def call(self, role, instruction):
        last_error = None
        for attempt in (1, 2):
            self.check()
            user = json.dumps({"context": self.context, "team_messages": self.messages},
                              ensure_ascii=False, allow_nan=False)
            if len(user) > 120000:
                raise llm.LLMError("团队输入超过120000字符上限，请缩短上下文")
            if last_error:
                user += "\n修复上一次不合格输出，只返回合法JSON：" + last_error
            system = self.system + "\n角色：" + role + "。" + instruction
            record = {"role": role, "attempt": attempt, "call_index": len(self.records) + 1,
                      "system_prompt": system, "user_prompt": user,
                      "contract_version": contracts.VERSION, "status": "RUNNING"}
            self.records.append(record)
            self.persist(record)
            self.event(role, "RUNNING", f"角色调用 {len(self.records)}/{self.max_calls}")
            response_received = False
            try:
                response = self.client.complete(system_prompt=system, user_prompt=user,
                                                response_schema={"type": "object"})
                response_received = True
                record.update(response.to_record(system_prompt=system, user_prompt=user))
                for key in self.usage:
                    self.usage[key] += response.usage.get(key, 0)
                if self.cancelled():
                    raise Cancelled("任务已取消")
                parsed = llm.extract_json_object(response.text)
                contracts.validate(role, parsed, mode=self.mode, params=self.params)
                if role in {"reviewer", "coordinator"} and parsed["candidate_hash"] != self.messages["candidate_checks"]["candidate_hash"]:
                    raise ValueError("角色引用的 candidate_hash 与实际候选不一致")
                record.update(status="DONE", parsed=parsed)
                self.messages[role] = parsed
                self.persist(record)
                self.event(role, "DONE", json.dumps(parsed, ensure_ascii=False, allow_nan=False))
                return parsed
            except Cancelled:
                record.update(status="CANCELLED", error="任务已取消")
                self.persist(record)
                raise
            except Exception as exc:
                if self.cancelled():
                    record.update(status="CANCELLED", error="任务已取消")
                    self.persist(record)
                    raise Cancelled("任务已取消") from exc
                last_error = f"{type(exc).__name__}: {exc}"
                record.update(status="FAILED", error=last_error)
                self.persist(record)
                self.event(role, "ERROR", last_error)
                # Transport errors already have bounded HTTP retries; don't repeat a whole role.
                if not response_received or not isinstance(exc, (ValueError, TypeError, llm.LLMError)):
                    raise
                if attempt == 2:
                    raise llm.LLMError(f"{role} 两次输出不合格：{last_error}") from exc
        raise llm.LLMError(last_error)

    def record(self):
        return self.clean({"contract_version": contracts.VERSION, "provider": "multi_agent",
                "model": getattr(self.client, "model", "unknown"), "agents": self.records,
                "usage": dict(self.usage), "call_count": len(self.records)})
