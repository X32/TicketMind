"""Provider Registry 工厂与单例测试。"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_singleton():
    """每个测试前后清空 registry 缓存。"""
    from app.providers.registry import get_embedding_provider
    get_embedding_provider.cache_clear()
    yield
    get_embedding_provider.cache_clear()


async def test_returns_mock_provider_when_configured():
    """emb_provider=mock → 返回 MockEmbeddingProvider 实例。"""
    from app.core.config import Settings
    from app.providers.registry import get_embedding_provider

    # 临时构造一份 settings 并 patch 进 registry 模块
    settings = Settings(emb_provider="mock", emb_dim=64)
    from app.providers import registry
    registry.settings = settings

    provider = get_embedding_provider()
    from app.providers.embedding.mock import MockEmbeddingProvider
    assert isinstance(provider, MockEmbeddingProvider)
    assert provider.model_name == "mock"
    assert provider.dim == 64


async def test_returns_openai_compat_when_configured():
    """emb_provider=openai_compat → 返回 OpenAICompatEmbeddingProvider 实例。"""
    from pydantic import SecretStr
    from app.core.config import Settings
    from app.providers import registry

    registry.settings = Settings(
        emb_provider="openai_compat",
        emb_model="BAAI/bge-m3",
        emb_api_base="https://api.siliconflow.cn/v1",
        emb_api_key=SecretStr("sk-test"),
        emb_dim=1024,
        emb_batch_size=16,
        emb_timeout_sec=30.0,
    )

    provider = registry.get_embedding_provider()
    from app.providers.embedding.openai_compat import OpenAICompatEmbeddingProvider
    assert isinstance(provider, OpenAICompatEmbeddingProvider)
    assert provider.model_name == "BAAI/bge-m3"
    assert provider.dim == 1024
    await provider.close()


def test_singleton_returns_same_instance():
    """多次调用返回同一实例（lru_cache）。"""
    from app.providers import registry
    from app.core.config import Settings

    registry.settings = Settings(emb_provider="mock")
    a = registry.get_embedding_provider()
    b = registry.get_embedding_provider()
    assert a is b


def test_cache_clear_forces_reinit():
    from app.providers import registry
    from app.core.config import Settings

    registry.settings = Settings(emb_provider="mock", emb_dim=64)
    a = registry.get_embedding_provider()
    registry.get_embedding_provider.cache_clear()
    registry.settings = Settings(emb_provider="mock", emb_dim=128)
    b = registry.get_embedding_provider()
    assert a is not b
    assert a.dim == 64
    assert b.dim == 128


async def test_close_all_providers_releases_singleton():
    from app.providers import registry
    from app.core.config import Settings

    registry.settings = Settings(
        emb_provider="openai_compat",
        emb_api_key="sk-test",
        emb_dim=8,
    )
    provider = registry.get_embedding_provider()
    await registry.close_all_providers()

    # close 后 cache 被清，下次调用会重新初始化
    new_provider = registry.get_embedding_provider()
    assert new_provider is not provider
    await new_provider.close()


def test_peek_singleton_without_init_returns_none():
    from app.providers.registry import _peek_singleton, get_embedding_provider
    get_embedding_provider.cache_clear()
    assert _peek_singleton() is None
