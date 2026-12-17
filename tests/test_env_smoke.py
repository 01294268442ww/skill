"""环境冒烟测试: 0 次 API 调用。"""

import numpy as np
import pytest

from cegis_skill.config import load_llm_config, load_stage_config
from cegis_skill.embedder import LocalMiniLMEmbedder, cos


def test_imports():
    import openai  # noqa: F401
    import sentence_transformers  # noqa: F401
    import torch

    assert torch.__version__.startswith("2.3.1")


def test_config_loads_without_key_and_masks_secrets(monkeypatch, tmp_path):
    for k in ("DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    cfg = load_llm_config(empty_env)
    assert cfg.masked()["api_key"] == "empty"
    with pytest.raises(RuntimeError):
        cfg.require_llm()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-SECRET-VALUE")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://secret.example/v1")
    cfg = load_llm_config(empty_env)
    shown = repr(cfg) + str(cfg.masked())
    assert "SECRET" not in shown and "secret.example" not in shown
    assert cfg.masked()["api_key"] == "set"
    assert "reasoning_effort" in cfg.masked()["actor"]
    assert "reasoning_effort" in cfg.masked()["proposer"]
    assert "thinking" not in cfg.masked()["actor"]
    cfg.require_llm()


def test_request_kwargs_reasoning_effort(monkeypatch, tmp_path):
    for k in ("ACTOR_REASONING_EFFORT", "PROPOSER_REASONING_EFFORT", "ACTOR_MODEL", "PROPOSER_MODEL"):
        monkeypatch.delenv(k, raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")

    cfg = load_llm_config(empty_env)
    a_kw = cfg.actor.request_kwargs()
    p_kw = cfg.proposer.request_kwargs()
    assert a_kw["model"] == "deepseek-v4.1-flash"
    assert a_kw["reasoning_effort"] == "none"
    assert a_kw["temperature"] == 0.0
    assert p_kw["reasoning_effort"] == "medium"
    assert p_kw["max_tokens"] == 16384
    assert "temperature" not in p_kw

    monkeypatch.setenv("ACTOR_REASONING_EFFORT", "")
    monkeypatch.setenv("PROPOSER_REASONING_EFFORT", "")
    cfg_empty = load_llm_config(empty_env)
    assert "reasoning_effort" not in cfg_empty.actor.request_kwargs()
    assert "reasoning_effort" not in cfg_empty.proposer.request_kwargs()


def test_stage_hyperparams_match_spec(monkeypatch, tmp_path):
    for k in ("TAU", "R_MAX", "N_PAIR", "K_WIN"):
        monkeypatch.delenv(k, raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    s = load_stage_config(empty_env)
    assert (s.tau, s.r_max, s.n_pair, s.k_win) == (0.80, 3, 4, 2)


def test_local_embedder_offline():
    s = load_stage_config()
    emb = LocalMiniLMEmbedder(s.embed_model_path)
    v = emb.encode(["heat the apple", "warm up an apple", "delete the email"])
    assert v.shape == (3, 384)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert cos(v[0], v[1]) > cos(v[0], v[2])


def test_embed_config_masks_secrets(monkeypatch, tmp_path):
    for k in ("EMBED_BACKEND", "EMBED_URL", "EMBED_API_KEY", "EMBED_MODEL"):
        monkeypatch.delenv(k, raising=False)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    s_local = load_stage_config(empty_env)
    assert s_local.embed.resolved_backend("auto") == "local"
    assert s_local.embed.masked()["api_key"] == "empty"

    monkeypatch.setenv("EMBED_URL", "https://embed-secret.example/v1")
    monkeypatch.setenv("EMBED_API_KEY", "sk-or-SECRET-EMBED-KEY")
    monkeypatch.setenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-8b:free")
    s_api = load_stage_config(empty_env)
    shown = repr(s_api) + str(s_api.embed.masked())
    assert "SECRET-EMBED-KEY" not in shown and "embed-secret.example" not in shown
    assert s_api.embed.resolved_backend("auto") == "api"
    assert s_api.embed.resolved_backend("local") == "local"
    assert s_api.embed.masked() == {
        "backend": "api",
        "configured_backend": "auto",
        "model": "nvidia/nemotron-3.5-embed-8b:free",
        "api_url": "set",
        "api_key": "set",
    }
