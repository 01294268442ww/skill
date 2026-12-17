"""OpenAI 兼容反代客户端: 统一 reasoning_effort、token 记账与 0-token/402/5xx 熔断。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import httpx

from cegis_skill.config import LLMConfig, ModelConfig


class GatewayBreakerError(RuntimeError):
    """连续 0-token / 5xx / 超时 或 HTTP 402 触发熔断, 立即中止实验防止静默记败。"""


@dataclass(frozen=True)
class LLMResponse:
    content: str
    reasoning_content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    finish_reason: str = ""

    @property
    def total_tokens(self) -> int:
        # 实测反代 reasoning_tokens 已含在 completion_tokens 中
        return self.prompt_tokens + self.completion_tokens


class LLMClientProtocol(Protocol):
    def chat_actor(self, messages: Sequence[dict[str, str]]) -> LLMResponse: ...
    def chat_proposer(self, messages: Sequence[dict[str, str]]) -> LLMResponse: ...


class ProxyLLMClient:
    def __init__(self, cfg: LLMConfig):
        cfg.require_llm()
        self.cfg = cfg
        self._base = cfg.base_url.rstrip("/")
        self._key = cfg.api_key
        self._consecutive_failures = 0
        self._client = httpx.Client(
            timeout=cfg.timeout_s,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )

    def _clean(self, text: Any) -> str:
        return str(text).replace(self._base, "<BASE>").replace(self._key, "<KEY>")[:400]

    def close(self) -> None:
        self._client.close()

    def _record_failure(self, reason: str, *, immediate: bool = False) -> None:
        self._consecutive_failures += 1
        if immediate or self._consecutive_failures >= self.cfg.zero_token_breaker:
            raise GatewayBreakerError(
                f"gateway breaker tripped ({self._consecutive_failures}/{self.cfg.zero_token_breaker}): {self._clean(reason)}"
            )

    def _call(self, mcfg: ModelConfig, messages: Sequence[dict[str, str]]) -> LLMResponse:
        body: dict[str, Any] = {**mcfg.request_kwargs(), "messages": list(messages)}
        t0 = time.time()
        try:
            resp = self._client.post(f"{self._base}/chat/completions", json=body)
        except Exception as exc:
            self._record_failure(f"transport_error:{exc}")
            raise GatewayBreakerError(f"transport_error:{self._clean(exc)}") from exc

        dt = time.time() - t0
        if resp.status_code == 402:
            self._record_failure("http_402_quota", immediate=True)
        if resp.status_code >= 500 or resp.status_code == 429:
            self._record_failure(f"http_{resp.status_code}:{resp.text}")
            raise RuntimeError(f"gateway http {resp.status_code}: {self._clean(resp.text)}")
        if resp.status_code != 200:
            raise RuntimeError(f"gateway http {resp.status_code}: {self._clean(resp.text)}")

        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            err_msg = self._clean(data["error"])
            if any(k in err_msg.lower() for k in ("quota", "insufficient", "expired", "balance")):
                self._record_failure(err_msg, immediate=True)
            raise RuntimeError(f"gateway body error: {err_msg}")

        choices = data.get("choices") or []
        if not choices:
            self._record_failure("empty_choices")
            raise RuntimeError("gateway returned empty choices")

        msg = choices[0].get("message") or {}
        finish_reason = str(choices[0].get("finish_reason") or "")
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        rt = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)

        if prompt_tok == 0 and comp_tok == 0 and not content.strip():
            self._record_failure("zero_token_empty_response")
            raise RuntimeError("gateway returned 0-token empty response")

        self._consecutive_failures = 0
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            model=str(data.get("model") or mcfg.model),
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            reasoning_tokens=rt,
            latency_s=dt,
            finish_reason=finish_reason,
        )

    def chat_actor(self, messages: Sequence[dict[str, str]]) -> LLMResponse:
        return self._call(self.cfg.actor, messages)

    def chat_proposer(self, messages: Sequence[dict[str, str]]) -> LLMResponse:
        return self._call(self.cfg.proposer, messages)
