"""配置加载: 只读 .env, 绝不打印 API Key / 反代地址的真实值。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_opt(name: str, default: str = "") -> str:
    """读取环境变量; 若变量显式设为空字符串, 保持空字符串 (表示不发送 reasoning_effort)。"""
    if name in os.environ:
        return os.environ[name].strip()
    return default


@dataclass(frozen=True)
class ModelConfig:
    model: str
    reasoning_effort: str
    max_tokens: int
    temperature: float | None = None

    def request_kwargs(self) -> dict:
        """构造 OpenAI 兼容 chat.completions 的基础请求参数; reasoning_effort 为空则省略。"""
        kwargs: dict = {"model": self.model, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    actor: ModelConfig
    proposer: ModelConfig
    timeout_s: float
    max_concurrency: int
    zero_token_breaker: int

    def masked(self) -> dict:
        """可安全打印/写日志的摘要 (不含任何密钥或 URL 的真实值)。"""
        return {
            "base_url": "set" if self.base_url else "empty",
            "api_key": "set" if self.api_key else "empty",
            "actor": {
                "model": self.actor.model,
                "reasoning_effort": self.actor.reasoning_effort,
                "max_tokens": self.actor.max_tokens,
                "temperature": self.actor.temperature,
            },
            "proposer": {
                "model": self.proposer.model,
                "reasoning_effort": self.proposer.reasoning_effort,
                "max_tokens": self.proposer.max_tokens,
            },
            "timeout_s": self.timeout_s,
            "max_concurrency": self.max_concurrency,
            "zero_token_breaker": self.zero_token_breaker,
        }

    def require_llm(self) -> None:
        missing = [
            n
            for n, v in (("DEEPSEEK_BASE_URL", self.base_url), ("DEEPSEEK_API_KEY", self.api_key))
            if not v
        ]
        if missing:
            raise RuntimeError(f"请先在 .env 中填写: {', '.join(missing)}")


@dataclass(frozen=True)
class StageConfig:
    """方案核心超参 (docs/spec.md §7.1) 与路径。"""

    tau: float
    r_max: int
    n_pair: int
    k_win: int
    embed_model_path: str
    runs_dir: Path


def load_env(env_file: str | Path | None = None) -> None:
    load_dotenv(Path(env_file) if env_file else REPO_ROOT / ".env", override=False)


def load_llm_config(env_file: str | Path | None = None) -> LLMConfig:
    load_env(env_file)
    return LLMConfig(
        base_url=_env("DEEPSEEK_BASE_URL"),
        api_key=_env("DEEPSEEK_API_KEY"),
        actor=ModelConfig(
            model=_env("ACTOR_MODEL", "deepseek-v4.1-flash"),
            reasoning_effort=_env_opt("ACTOR_REASONING_EFFORT", "none"),
            max_tokens=int(_env("ACTOR_MAX_TOKENS", "1024")),
            temperature=float(_env("ACTOR_TEMPERATURE", "0")),
        ),
        proposer=ModelConfig(
            model=_env("PROPOSER_MODEL", "deepseek-v4.1-flash"),
            reasoning_effort=_env_opt("PROPOSER_REASONING_EFFORT", "medium"),
            max_tokens=int(_env("PROPOSER_MAX_TOKENS", "8192")),
            temperature=None,
        ),
        timeout_s=float(_env("REQUEST_TIMEOUT_S", "120")),
        max_concurrency=int(_env("MAX_CONCURRENCY", "4")),
        zero_token_breaker=int(_env("ZERO_TOKEN_BREAKER", "3")),
    )


def load_stage_config(env_file: str | Path | None = None) -> StageConfig:
    load_env(env_file)
    runs = Path(_env("RUNS_DIR", "runs"))
    return StageConfig(
        tau=float(_env("TAU", "0.80")),
        r_max=int(_env("R_MAX", "3")),
        n_pair=int(_env("N_PAIR", "4")),
        k_win=int(_env("K_WIN", "2")),
        embed_model_path=_env("EMBED_MODEL_PATH", "/root/ww/models/paraphrase-multilingual-MiniLM-L12-v2"),
        runs_dir=runs if runs.is_absolute() else REPO_ROOT / runs,
    )
