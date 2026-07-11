"""Provider 抽象基类与公共数据结构。

设计原则：
  1. 业务代码只依赖抽象基类（EmbeddingProvider），不直接 import 具体实现。
  2. 所有 provider 必须线程/协程安全，可被多个 task 共享。
  3. 单条/批量接口统一：单条 = 批量长度 1。
  4. 资源释放（http client、模型句柄）通过 close() 显式管理，
     由 registry 单例在应用 shutdown 时统一回收。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EmbeddingResult:
    """单条文本的 embedding 结果。

    Attributes:
        dense: float32 numpy 数组，已 L2 归一化（cosine = dot product）
        model: 实际产生该向量的模型名（用于 trace / 评测）
        dim: 维度（=len(dense)），冗余存储便于快速校验
    """
    dense: np.ndarray
    model: str
    dim: int

    def __post_init__(self):
        # frozen=True 时无法直接赋值，但可以校验
        if self.dense.dtype != np.float32:
            raise TypeError(f"dense must be float32, got {self.dense.dtype}")
        if self.dense.ndim != 1:
            raise ValueError(f"dense must be 1-D, got shape {self.dense.shape}")
        if len(self.dense) != self.dim:
            raise ValueError(f"dim mismatch: declared {self.dim}, actual {len(self.dense)}")


class EmbeddingProvider(ABC):
    """Embedding 服务抽象基类。

    子类契约：
      - embed_texts 空列表 → 返回空列表（不抛异常）
      - 返回结果与输入顺序一一对应
      - 内部失败必须抛 EmbeddingError（来自 app.core.errors）
      - 长输入由子类自行分批，调用方无需关心
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """实际模型名（如 'BAAI/bge-m3'），用于 trace。"""

    @property
    @abstractmethod
    def dim(self) -> int:
        """输出向量维度。"""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[EmbeddingResult]:
        """批量 embed。

        Args:
            texts: 文本列表，长度上限由子类决定（OpenAI 兼容默认 32）。

        Returns:
            与 texts 等长的 EmbeddingResult 列表，顺序一一对应。

        Raises:
            EmbeddingError: 调用失败（网络/鉴权/维度不匹配等）。
        """

    async def embed_one(self, text: str) -> EmbeddingResult:
        """单条便捷方法，默认走批量。子类可覆盖优化。"""
        return (await self.embed_texts([text]))[0]

    async def close(self) -> None:
        """释放底层资源（http client / 模型句柄），默认空实现。"""
        pass
