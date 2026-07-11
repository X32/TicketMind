"""Mock Embedding Provider —— 测试 / CI / 离线环境用。

特性：
  1. 完全确定性：相同文本 → 相同向量（hash-based seed），便于断言；
  2. L2 归一化：cosine 相似度 = dot product，与 BGE-M3 等真实模型行为一致；
  3. 零外部依赖：不调用网络、不加载模型；
  4. 同文本（不同次调用）返回完全相同向量，可被去重缓存识别。

注意：Mock 向量是伪随机的，不能用于真实检索质量评测。
真实评测必须用 OpenAICompatEmbeddingProvider 接 BGE-M3 等模型。
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..base import EmbeddingProvider, EmbeddingResult


class MockEmbeddingProvider(EmbeddingProvider):
    """hash-based 伪 embedding。"""

    def __init__(self, dim: int = 1024, seed: int = 42):
        self._dim = dim
        self._seed = seed

    @property
    def model_name(self) -> str:
        return "mock"

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_texts(self, texts: list[str]) -> list[EmbeddingResult]:
        if not texts:
            return []
        out: list[EmbeddingResult] = []
        for t in texts:
            vec = self._deterministic_vector(t)
            out.append(EmbeddingResult(dense=vec, model="mock", dim=self._dim))
        return out

    def _deterministic_vector(self, text: str) -> np.ndarray:
        """对文本做 SHA256 → 转 int seed → numpy RNG → L2 归一化。

        相同 text + 相同 seed 必产生完全相同向量。
        """
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # 异或 seed 让不同 seed 的 provider 输出可区分
        seed_int = int.from_bytes(h[:8], "big") ^ self._seed
        rng = np.random.default_rng(seed=seed_int)
        vec = rng.standard_normal(self._dim).astype(np.float32)
        # L2 归一化：cosine 相似度 = dot product，便于与真实模型对比
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            # 极端退化：返回 e_0
            vec = np.zeros(self._dim, dtype=np.float32)
            vec[0] = 1.0
        else:
            vec /= norm
        return vec
