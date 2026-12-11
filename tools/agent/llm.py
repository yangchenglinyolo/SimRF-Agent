"""LLM 客户端适配器：优先复用 Codex CLI 的现有登录，不依赖 API Key。

设计约束：
- 只负责“发 prompt、取文本、记 usage”，不解释 RF 语义；
- 任何失败都显式抛 ``LLMError``，绝不返回伪造的模型输出；
- Codex 侧使用只读沙箱并把工作目录指向临时目录，避免 agent 改动工程文件；
- 原始 prompt / response 由调用方写入 run 目录，保证轨迹可审计。
"""

from __future__ import annotations

import json
import http.client
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CODEX_BIN = Path(os.environ.get("CODEX_BIN", shutil.which("codex") or "codex"))
DEFAULT_CODEX_MODEL = "gpt-6.1-sol"


class LLMError(RuntimeError):
    """模型调用或输出解析失败；调用方应终止本轮而不是猜测结果。"""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_record(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        parsed: Any = None,
        attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """返回可 JSON 序列化的完整调用记录。"""
        return {
            "provider": self.provider,
            "model": self.model,
            "usage": dict(self.usage),
            "latency_s": self.latency_s,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_text": self.text,
            "parsed": parsed,
            "attempts": attempts or [],
            "meta": self.meta,
        }


def _normalise_usage(raw: dict[str, Any] | None) -> dict[str, int]:
    raw = raw or {}
    prompt = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    completion = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
    total = int(raw.get("total_tokens") or (prompt + completion))
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
    for source, target in (
        ("cached_input_tokens", "cached_input_tokens"),
        ("reasoning_tokens", "reasoning_tokens"),
        ("reasoning_output_tokens", "reasoning_tokens"),
    ):
        if source in raw and raw[source] is not None:
            usage[target] = int(raw[source])
    return usage


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取第一个 JSON 对象；容忍 ```json 围栏与前后说明文字。"""
    if not text or not text.strip():
        raise LLMError("模型返回空文本")
    cleaned = text.strip().lstrip("\ufeff")
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        fenced = "\n".join(lines).strip()
        try:
            value = json.loads(fenced)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError(f"模型输出不含合法 JSON 对象: {cleaned[:400]!r}")


class BaseLLMClient:
    provider = "base"

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class CodexExecClient(BaseLLMClient):
    """通过 ``codex exec`` 调用已有 ChatGPT 登录；不使用 OpenAI API Key。"""

    provider = "codex_exec"

    def __init__(
        self,
        *,
        model: str = DEFAULT_CODEX_MODEL,
        codex_bin: Path | str = DEFAULT_CODEX_BIN,
        timeout_s: int = 600,
        workdir: Path | str | None = None,
        sandbox: str = "read-only",
    ) -> None:
        self.model = model
        self.codex_bin = Path(codex_bin)
        self.timeout_s = int(timeout_s)
        self.workdir = Path(workdir) if workdir else Path(tempfile.gettempdir()) / "rfdesignbench_codex"
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.sandbox = sandbox
        if not self.codex_bin.exists():
            raise LLMError(f"Codex CLI 不存在: {self.codex_bin}")

    def _invoke(self, prompt: str, schema_path: Path | None, tag: str) -> LLMResponse:
        out_file = self.workdir / f"last_{tag}.txt"
        command = [
            str(self.codex_bin), "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox", self.sandbox,
            "-m", self.model,
            "-C", str(self.workdir),
            "--json",
            "-o", str(out_file),
        ]
        if schema_path is not None:
            command.extend(["--output-schema", str(schema_path)])
        command.append("-")
        started = time.monotonic()
        try:
            proc = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"Codex 调用超时 ({self.timeout_s}s)") from exc
        latency = round(time.monotonic() - started, 3)

        messages: list[str] = []
        errors: list[str] = []
        usage: dict[str, Any] = {}
        thread_id = None
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                thread_id = event.get("thread_id")
            elif kind == "error":
                errors.append(str(event.get("message") or event))
            elif kind == "item.completed":
                item = event.get("item") or {}
                if item.get("type") == "agent_message" and item.get("text"):
                    messages.append(str(item["text"]))
                elif item.get("type") == "error":
                    errors.append(str(item.get("message") or item))
            elif kind == "turn.completed":
                usage = event.get("usage") or {}

        text = ""
        if out_file.exists():
            text = out_file.read_text(encoding="utf-8", errors="replace").strip()
        if not text and messages:
            text = messages[-1].strip()
        if not text:
            tail = " | ".join(errors[-3:]) or (proc.stderr or "").strip()[-500:]
            raise LLMError(
                f"Codex 未返回最终消息 (returncode={proc.returncode}): {tail or '未知错误'}"
            )
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            usage=_normalise_usage(usage),
            latency_s=latency,
            meta={
                "codex_bin": str(self.codex_bin),
                "sandbox": self.sandbox,
                "returncode": proc.returncode,
                "thread_id": thread_id,
                "errors": errors,
                "message_count": len(messages),
            },
        )

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        # Codex exec 没有独立 system role，这里用清晰分隔符把约束放在最前面。
        prompt = (
            "===== SYSTEM INSTRUCTIONS (highest priority) =====\n"
            f"{system_prompt}\n\n"
            "===== USER INPUT =====\n"
            f"{user_prompt}\n"
        )
        schema_path = None
        tag = f"{int(time.time() * 1000)}_{os.getpid()}"
        if response_schema is not None:
            schema_path = self.workdir / f"schema_{tag}.json"
            schema_path.write_text(
                json.dumps(response_schema, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        try:
            return self._invoke(prompt, schema_path, tag)
        finally:
            if schema_path is not None and schema_path.exists():
                schema_path.unlink(missing_ok=True)


class OpenAICompatibleClient(BaseLLMClient):
    """可选 OpenAI 兼容 HTTP 客户端；仅在用户显式提供 API Key 时使用。"""

    provider = "openai_compatible"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: int = 300,
        max_output_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.timeout_s = int(timeout_s)
        self.max_output_tokens = int(max_output_tokens)
        self.cancel_check = lambda: False
        if not self.api_key:
            raise LLMError(
                "OpenAI 兼容客户端需要 OPENAI_API_KEY；"
                "若使用已有 Codex 登录，请选择 provider=codex。"
            )

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.monotonic()
        for http_attempt in range(3):
            if self.cancel_check():
                raise LLMError("模型请求已取消")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    body = response.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
                if exc.code in {429, 502, 503, 504} and http_attempt < 2:
                    time.sleep(0.5 * (2 ** http_attempt))
                    continue
                raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                # Don't retry ambiguous transport timeouts: the provider might already have billed the request.
                raise LLMError(f"LLM 连接失败: {exc}") from exc
        latency = round(time.monotonic() - started, 3)
        try:
            data = json.loads(body)
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMError(f"LLM 响应结构异常: {body[:500]}") from exc
        return LLMResponse(
            text=str(text),
            provider=self.provider,
            model=self.model,
            usage=_normalise_usage(data.get("usage")),
            latency_s=latency,
            meta={"base_url": self.base_url, "http_attempts": http_attempt + 1,
                  "max_output_tokens": self.max_output_tokens},
        )


def make_client(
    provider: str,
    *,
    model: str | None = None,
    timeout_s: int = 600,
    workdir: Path | str | None = None,
) -> BaseLLMClient:
    """按显式 provider 创建客户端；未知 provider 直接报错。"""
    provider = (provider or "").strip().lower()
    if provider in {"codex", "codex_exec"}:
        return CodexExecClient(
            model=model or os.environ.get("RFDB_LLM_MODEL") or DEFAULT_CODEX_MODEL,
            timeout_s=timeout_s,
            workdir=workdir,
        )
    if provider in {"openai", "openai_compatible"}:
        resolved = model or os.environ.get("RFDB_LLM_MODEL")
        if not resolved:
            raise LLMError("OpenAI 兼容客户端必须显式指定 --llm-model")
        return OpenAICompatibleClient(model=resolved, timeout_s=timeout_s)
    raise LLMError(f"未知 LLM provider: {provider!r}（可选 codex / openai）")
