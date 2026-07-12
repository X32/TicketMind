"""OpenAI 兼容 Embedding Provider。

适配范围（同一套代码，仅 .env 切 base_url）：
  - 自建 Infinity：  http://infinity:7997/v1（dev/prod 默认，OpenAI 兼容，走 /v1/embeddings）
  - OpenAI 官方：    https://api.openai.com/v1
  - SiliconFlow：    https://api.siliconflow.cn/v1
  - 智谱 GLM：       https://open.bigmodel.cn/api/paas/v4
  - vLLM OpenAI 端点：http://vllm:8000/v1（Week 3+ 生产）

请求格式：POST {base_url}/embeddings，body {"model": ..., "input": [...]}
响应格式：{"data": [{"index": 0, "embedding": [...]}, ...]}

设计要点：
  1. 单例 httpx.AsyncClient，连接复用；
  2. tenacity 指数退避重试，仅对网络错误重试（4xx 不重试）；
  3. 调用方传入任意长度，内部自动分批 + 并发；
  4. 按 index 排序保证顺序对齐；
  5. dim 自检：返回向量维度与配置不符直接报错。
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx
import numpy as np
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.errors import EmbeddingError
from app.core.logging import get_logger

from ..base import EmbeddingProvider, EmbeddingResult

log = get_logger(__name__)


class OpenAICompatEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model: str,
        api_base: str,
        api_key: str,
        dim: int,
        batch_size: int = 32,
        timeout: float = 60.0,
        max_concurrency: int = 4,
    ):
        """
        Args:
            model: 模型 ID，如 "BAAI/bge-m3"
            api_base: OpenAI 兼容端点，如 "https://api.siliconflow.cn/v1"
            api_key: Bearer token
            dim: 期望维度（用于运行时自检）
            batch_size: 单次请求最大文本数（OpenAI 兼容协议建议 ≤64）
            timeout: 单次请求超时（秒）
            max_concurrency: 批次间最大并发（防瞬时打爆 API）
        """
        if not api_key:
            raise EmbeddingError("EMB_API_KEY is empty; cannot use OpenAI-compatible provider")
        if batch_size < 1:
            raise EmbeddingError(f"batch_size must be >= 1, got {batch_size}")

        self._model = model
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._dim = dim
        self._batch_size = batch_size
        self._max_concurrency = max_concurrency
        self._client = httpx.AsyncClient(timeout=timeout)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_texts(self, texts: list[str]) -> list[EmbeddingResult]:
        if not texts:
            return []

        # 长输入切批
        batches = [texts[i:i + self._batch_size] for i in range(0, len(texts), self._batch_size)]

        # 用 semaphore 限批并发，避免一次请求几十批被 rate limit
        sem = asyncio.Semaphore(self._max_concurrency)
        tasks = [self._embed_batch_with_limit(sem, b) for b in batches]

        try:
            batch_results: list[list[list[float]]] = await asyncio.gather(*tasks)
        except RetryError as e:
            # tenacity 重试耗尽会抛 RetryError，包装成业务错误
            raise EmbeddingError(f"embedding retry exhausted: {e}") from e

        # 展平，保持顺序
        flat = [vec for batch in batch_results for vec in batch]
        if len(flat) != len(texts):
            raise EmbeddingError(
                f"embedding count mismatch: input={len(texts)}, output={len(flat)}"
            )

        # 转 numpy + dim 自检
        out: list[EmbeddingResult] = []
        for i, vec in enumerate(flat):
            if len(vec) != self._dim:
                raise EmbeddingError(
                    f"dim mismatch at index {i}: expected {self._dim}, got {len(vec)}. "
                    f"Check EMB_MODEL ('{self._model}') matches EMB_DIM ({self._dim})."
                )
            arr = np.asarray(vec, dtype=np.float32)
            out.append(EmbeddingResult(dense=arr, model=self._model, dim=self._dim))
        log.info("embedding_done", count=len(out), batches=len(batches), model=self._model)
        return out

    async def _embed_batch_with_limit(
        self, sem: asyncio.Semaphore, inputs: list[str]
    ) -> list[list[float]]:
        async with sem:
            return await self._embed_batch_with_retry(inputs)

    async def _embed_batch_with_retry(self, inputs: list[str]) -> list[list[float]]:
        """带重试的单批请求。仅对网络错误 / 5xx 重试，4xx 直接抛。"""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(min=1, max=10),
            retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
            reraise=True,
        ):
            with attempt:
                return await self._call_api(inputs)
        # Unreachable：AsyncRetrying reraise=True 会直接抛最后一次异常
        raise EmbeddingError("unreachable: retry loop exited without return")

    async def _call_api(self, inputs: list[str]) -> list[list[float]]:
        url = f"{self._api_base}/embeddings"
        try:
            resp = await self._client.post(
                url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": inputs},
            )
        except httpx.TransportError as e:
            log.warning("embedding_transport_error", url=url, error=str(e))
            raise
        if resp.status_code >= 500:
            # 5xx 重试
            log.warning("embedding_5xx", status=resp.status_code, body=resp.text[:200])
            raise httpx.HTTPStatusError(
                f"server error {resp.status_code}", request=resp.request, response=resp
            )
        if resp.status_code >= 400:
            # 4xx 不重试（鉴权/参数错误）
            raise EmbeddingError(
                f"embedding api client error status={resp.status_code} body={resp.text[:300]}"
            )
        try:
            data: Any = resp.json()
        except ValueError as e:
            raise EmbeddingError(f"invalid json response: {e}; body={resp.text[:200]}") from e

        items = data.get("data")
        if not isinstance(items, list) or not items:
            raise EmbeddingError(f"empty data in response: {data}")

        # 按 index 排序保证与输入对齐
        items_sorted = sorted(items, key=lambda x: x.get("index", 0))
        return [list(item["embedding"]) for item in items_sorted]

    async def close(self) -> None:
        await self._client.aclose()
