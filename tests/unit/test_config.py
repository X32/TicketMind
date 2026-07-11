"""Settings 加载与校验的单元测试。"""
from __future__ import annotations

import pytest
from pydantic import ValidationError


def _build_settings(**overrides):
    """绕过 .env / 环境变量，直接构造一个 Settings。"""
    from app.core.config import Settings
    return Settings(**overrides)


def test_default_settings_load():
    """默认配置可加载（用 mock provider 兜底）。"""
    s = _build_settings(emb_provider="mock", parser="mock")
    assert s.app_env == "dev"
    assert s.emb_dim == 1024
    assert s.parent_chunk_size == 1500
    assert s.is_dev is True
    assert s.is_prod is False


def test_invalid_app_env_rejected():
    with pytest.raises(ValidationError):
        _build_settings(app_env="prod-ish")


def test_invalid_emb_provider_rejected():
    with pytest.raises(ValidationError):
        _build_settings(emb_provider="custom")


def test_invalid_parser_rejected():
    with pytest.raises(ValidationError):
        _build_settings(parser="pdfbox")


def test_invalid_dim_rejected():
    with pytest.raises(ValidationError):
        _build_settings(emb_dim=0)
    with pytest.raises(ValidationError):
        _build_settings(emb_dim=8192)


def test_child_size_must_be_lt_parent_size():
    """CHILD_CHUNK_SIZE >= PARENT_CHUNK_SIZE 应被拒绝。"""
    with pytest.raises(ValidationError):
        _build_settings(parent_chunk_size=300, child_chunk_size=300)
    with pytest.raises(ValidationError):
        _build_settings(parent_chunk_size=300, child_chunk_size=500)


def test_final_k_must_be_le_top_k():
    with pytest.raises(ValidationError):
        _build_settings(retrieval_top_k=5, retrieval_final_k=10)


def test_langfuse_enabled_flag():
    """三个字段齐全才算启用。"""
    from pydantic import SecretStr
    s = _build_settings(langfuse_host=None)
    assert s.langfuse_enabled is False

    s = _build_settings(
        langfuse_host="https://lf.example.com",
        langfuse_public_key="pk-x",
        langfuse_secret_key=SecretStr("sk-x"),
    )
    assert s.langfuse_enabled is True


def test_settings_singleton_via_get_settings():
    """get_settings() 走 lru_cache，返回同一实例。"""
    from app.core.config import get_settings
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b


def test_secret_str_does_not_leak():
    """API key 用 SecretStr 包装，repr 不暴露原文。"""
    from pydantic import SecretStr
    s = _build_settings(emb_api_key=SecretStr("super-secret-key"))
    assert "super-secret-key" not in repr(s)
    assert s.emb_api_key.get_secret_value() == "super-secret-key"
