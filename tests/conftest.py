"""pytest 全局 fixture。

策略：
  - 所有测试默认强制 EMB_PROVIDER=mock + PARSER=mock，避免外网/CPU 重负载调用；
  - 提供 reset_settings() 让需要测真实配置加载的 case 重置单例；
  - 集成测默认跳过（标 -m integration），CI 显式开启。
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator

import pytest


def _set_default_env() -> None:
    """测试期默认环境变量（不覆盖已设置的）。"""
    defaults = {
        "APP_ENV": "dev",
        "LOG_LEVEL": "WARNING",          # 测试期减少噪音
        "EMB_PROVIDER": "mock",          # 默认 mock，避免外网
        "PARSER": "mock",
        "POSTGRES_DSN": "postgresql://ticketmind:ticketmind_dev@localhost:5432/ticketmind",
        "REDIS_URL": "redis://localhost:6379/0",
        "CELERY_BROKER_URL": "redis://localhost:6379/1",
        "CELERY_RESULT_BACKEND": "redis://localhost:6379/2",
        "UPLOAD_DIR": "data/test_uploads",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


_set_default_env()


@pytest.fixture(scope="session")
def event_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """单 session 共享 event loop，避免 asyncio_gather 跨 loop 报错。"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def reset_settings() -> Iterator[None]:
    """每个测试前清掉 settings 单例缓存，确保 _set_default_env 生效。"""
    from app.core.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
