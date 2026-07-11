"""Provider 工厂与单例管理。

设计要点：
  1. lru_cache 让同一进程内只初始化一次 http client / 模型句柄；
  2. 测试通过 cache_clear() 强制重新初始化（避免 monkeypatch 残留）；
  3. 各模块通过 get_embedding_provider() 取实例，不直接 import 具体类；
  4. 应用 shutdown 时调用 close_all_providers() 释放 http client。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from app.core.config import settings
from app.core.errors import ConfigError
from app.core.logging import get_logger

from .base import EmbeddingProvider

log = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """按 settings.emb_provider 实例化。

    单例：多次调用返回同一实例（httpx.AsyncClient 复用连接池）。
    单测里要 reset 可以 get_embedding_provider.cache_clear()。
    """
    name = settings.emb_provider
    log.info("embedding_provider_initializing", provider=name, model=settings.emb_model)

    if name == "openai_compat":
        from .embedding.openai_compat import OpenAICompatEmbeddingProvider
        provider = OpenAICompatEmbeddingProvider(
            model=settings.emb_model,
            api_base=settings.emb_api_base,
            api_key=settings.emb_api_key.get_secret_value(),
            dim=settings.emb_dim,
            batch_size=settings.emb_batch_size,
            timeout=settings.emb_timeout_sec,
        )
    elif name == "mock":
        from .embedding.mock import MockEmbeddingProvider
        provider = MockEmbeddingProvider(dim=settings.emb_dim)
    else:
        # 理论上 settings 校验已经拦截，这里兜底
        raise ConfigError(f"unknown embedding provider: {name!r}")

    log.info("embedding_provider_ready", provider=name, model=provider.model_name, dim=provider.dim)
    return provider


async def close_all_providers() -> None:
    """应用 shutdown 时调用，释放 http client 等资源。"""
    embedder = _peek_singleton()
    if embedder is not None:
        try:
            await embedder.close()
        except Exception as e:
            log.warning("embedding_provider_close_failed", error=str(e))
    get_embedding_provider.cache_clear()
    log.info("embedding_providers_closed")


def _peek_singleton() -> Optional[EmbeddingProvider]:
    """安全地查看已初始化的单例（不存在返回 None，不触发初始化）。"""
    info = get_embedding_provider.cache_info()
    if info.currsize == 0:
        return None
    return get_embedding_provider()
