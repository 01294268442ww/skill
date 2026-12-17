"""嵌入模块: 支持本地离线 CPU MiniLM 与 OpenAI 兼容远程 API (如 OpenRouter Nemotron), 均输出 L2 归一化单位向量。"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


class LocalMiniLMEmbedder:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_path, device="cpu")
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """返回 (N, D) 单位向量。"""
        vecs = self._load().encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


class OpenAIAPIEmbedder:
    """OpenAI 兼容 /embeddings 封装: 分批编码、index 排序、L2 归一化、内存缓存与脱敏重试。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        batch_size: int = 32,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        client: Any = None,
    ):
        if not base_url or not api_key or not model:
            raise RuntimeError("OpenAIAPIEmbedder 缺少必要的 base_url / api_key / model 配置")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self._client = client
        self._injected_client = client is not None
        self._prefer_curl = False
        self._cache: dict[str, np.ndarray] = {}

    def _clean(self, text: Any) -> str:
        return str(text).replace(self.base_url, "<EMBED_URL>").replace(self._api_key, "<EMBED_KEY>")[:400]

    def _get_client(self) -> Any:
        if self._client is None:
            import ssl

            import httpx
            from openai import OpenAI

            # 规避部分 Linux OpenSSL 3.5 TLS 1.3 + IPv6 对 OpenRouter 的握手超时
            ctx = ssl.create_default_context()
            ctx.maximum_version = ssl.TLSVersion.TLSv1_2
            http_client = httpx.Client(
                transport=httpx.HTTPTransport(verify=ctx, local_address="0.0.0.0"),
                timeout=self.timeout_s,
            )
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self._api_key,
                http_client=http_client,
                max_retries=0,
            )
        return self._client

    def _parse_and_normalize(self, raw_items: Sequence[Any], expected_len: int) -> list[np.ndarray]:
        def _idx(d: Any) -> int:
            return int(d["index"] if isinstance(d, dict) else getattr(d, "index", 0))

        def _emb(d: Any) -> Any:
            return d["embedding"] if isinstance(d, dict) else d.embedding

        items = sorted(raw_items, key=_idx)
        if len(items) != expected_len:
            raise RuntimeError(f"embedding count mismatch: got {len(items)}, expected {expected_len}")
        vecs: list[np.ndarray] = []
        for item in items:
            v = np.asarray(_emb(item), dtype=np.float32)
            if not np.all(np.isfinite(v)):
                raise RuntimeError("embedding contains NaN or Inf")
            norm = float(np.linalg.norm(v))
            if norm == 0.0:
                raise RuntimeError("embedding has zero norm")
            vecs.append(v / norm)
        return vecs

    def _fetch_batch_curl(self, batch: list[str]) -> list[np.ndarray]:
        """HTTP/2 回退: 仅把非敏感 JSON body 写临时文件, URL 与 Bearer Key 严格通过 stdin --config - 传递。"""
        if "\n" in self.base_url or "\r" in self.base_url or "\n" in self._api_key or "\r" in self._api_key:
            raise RuntimeError("invalid newline in embedding API config")
        body = json.dumps({"model": self.model, "input": batch, "encoding_format": "float"}, ensure_ascii=False)
        url = f"{self.base_url}/embeddings"
        cfg_lines = "\n".join([
            f"url = {json.dumps(url)}",
            f'header = {json.dumps("Content-Type: application/json")}',
            f'header = {json.dumps(f"Authorization: Bearer {self._api_key}")}',
        ]) + "\n"
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False) as tf:
                tf.write(body)
                tmp_path = tf.name
            cmd = [
                "curl", "-sS",
                "--max-time", str(max(1, int(self.timeout_s))),
                "--config", "-",
                "--data-binary", f"@{tmp_path}",
                "-w", "\n__HTTP_STATUS__:%{http_code}",
            ]
            proc = subprocess.run(cmd, input=cfg_lines, capture_output=True, text=True)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        if proc.returncode != 0:
            raise RuntimeError(f"curl exit {proc.returncode}: {self._clean(proc.stderr)}")
        marker = "\n__HTTP_STATUS__:"
        if marker not in proc.stdout:
            raise RuntimeError(f"curl missing http status marker: {self._clean(proc.stdout)}")
        payload_text, status_text = proc.stdout.rsplit(marker, 1)
        try:
            status_code = int(status_text.strip())
        except ValueError:
            raise RuntimeError(f"curl invalid http status: {self._clean(status_text)}") from None
        if status_code != 200:
            err = RuntimeError(f"http {status_code}: {self._clean(payload_text)}")
            setattr(err, "status_code", status_code)
            raise err
        data = json.loads(payload_text)
        if not isinstance(data, dict) or "data" not in data:
            raise RuntimeError(f"invalid embedding response body: {self._clean(payload_text)}")
        return self._parse_and_normalize(data["data"], len(batch))

    def _fetch_batch(self, batch: list[str]) -> list[np.ndarray]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if not self._injected_client and self._prefer_curl:
                    return self._fetch_batch_curl(batch)
                client = self._get_client()
                resp = client.embeddings.create(
                    model=self.model,
                    input=batch,
                    encoding_format="float",
                )
                return self._parse_and_normalize(resp.data, len(batch))
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                cause_msg = str(getattr(exc, "__cause__", "") or "").lower()
                joined = f"{msg} {cause_msg}"
                if (
                    not self._injected_client
                    and not self._prefer_curl
                    and any(k in joined for k in ("connection error", "remoteprotocolerror", "disconnected", "timed out"))
                ):
                    self._prefer_curl = True
                    try:
                        return self._fetch_batch_curl(batch)
                    except Exception as curl_exc:
                        last_exc = curl_exc
                        exc = curl_exc
                        msg = str(curl_exc).lower()
                status = getattr(exc, "status_code", None)
                retryable = (
                    status in (429, 500, 502, 503, 504)
                    or "rate limit" in msg
                    or "timeout" in msg
                    or "temporarily" in msg
                )
                if retryable and attempt + 1 < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"embedding api failed: {self._clean(exc)}") from None
        raise RuntimeError(f"embedding api failed: {self._clean(last_exc)}")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """返回 (N, D) 单位向量; 重复文本直接命中内存缓存。"""
        items = [str(t) for t in texts]
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        missing: list[str] = []
        seen: set[str] = set()
        for t in items:
            if t not in self._cache and t not in seen:
                missing.append(t)
                seen.add(t)
        for i in range(0, len(missing), self.batch_size):
            chunk = missing[i : i + self.batch_size]
            vecs = self._fetch_batch(chunk)
            for t, v in zip(chunk, vecs):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in items], axis=0).astype(np.float32)


def build_embedder(stage_cfg: Any, backend: str | None = None) -> LocalMiniLMEmbedder | OpenAIAPIEmbedder:
    """根据 StageConfig.embed 与可选命令行覆盖返回本地或远程 Embedder。"""
    ecfg = getattr(stage_cfg, "embed", None)
    if ecfg is None:
        return LocalMiniLMEmbedder(stage_cfg.embed_model_path)
    resolved = ecfg.resolved_backend(backend)
    if resolved == "api":
        return OpenAIAPIEmbedder(
            base_url=ecfg.api_url,
            api_key=ecfg.api_key,
            model=ecfg.api_model,
        )
    return LocalMiniLMEmbedder(ecfg.model_path)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """两个单位向量的余弦相似度 (内积)。"""
    return float(np.dot(a, b))
