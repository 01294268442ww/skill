"""本地离线 CPU 嵌入 (paraphrase-multilingual-MiniLM-L12-v2, 384 维, L2 归一化, 零 LLM Token)。"""

from __future__ import annotations

import os
from typing import Sequence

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
        """返回 (N, 384) 单位向量。"""
        vecs = self._load().encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """两个单位向量的余弦相似度 (内积)。"""
    return float(np.dot(a, b))
