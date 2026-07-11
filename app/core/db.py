"""PostgreSQL 连接池（asyncpg）。

设计要点：
  1. 模块级单例 _pool，应用生命周期内复用；测试用 override_pool 临时替换。
  2. init callback 注册 pgvector 的 halfvec codec —— Week 1 暂时不用，
     Week 2 切到 codec 后 indexing.py/retrieval.py 可以直接传 numpy array。
  3. asyncpg 默认 read_committed，符合 90% 场景；事务用 conn.transaction() 显式开。
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import asyncpg

from app.core.config import settings
from app.core.errors import ConfigError
from app.core.logging import get_logger

log = get_logger(__name__)

_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """每个新连接的初始化回调。

    Week 1：注册 halfvec codec 占位（pgvector 包未启用 codec 时静默跳过）。
    Week 2：启用 pgvector.asyncpg.register_halfvec_async 后，
            indexing.py 可以直接传 numpy array 给 INSERT，无需字符串 literal。
    """
    try:
        from pgvector.asyncpg import register_halfvec_async

        await register_halfvec_async(conn)
        log.debug("halfvec_codec_registered")
    except ImportError:
        # pgvector 包未装时静默降级（用字符串 literal 兜底）
        log.debug("pgvector_codec_unavailable_using_literal")
    except Exception as e:
        # 数据库扩展未启用 → 跳过；后续 INSERT halfvec 时会显式报错
        log.debug("halfvec_codec_register_skipped", reason=str(e))


async def init_pool() -> asyncpg.Pool:
    """初始化连接池（应用 startup 时调用一次）。"""
    global _pool
    if _pool is not None:
        return _pool

    if not settings.postgres_dsn.startswith("postgresql://"):
        raise ConfigError(
            f"POSTGRES_DSN must start with 'postgresql://', got: {settings.postgres_dsn!r}"
        )

    log.info(
        "db_pool_initializing",
        min_size=settings.db_min_size,
        max_size=settings.db_max_size,
        dsn=__redacted_dsn(settings.postgres_dsn),
    )
    _pool = await asyncpg.create_pool(
        dsn=settings.postgres_dsn,
        min_size=settings.db_min_size,
        max_size=settings.db_max_size,
        command_timeout=settings.db_command_timeout,
        init=_init_connection,
    )
    log.info("db_pool_ready")
    return _pool


async def get_pool() -> asyncpg.Pool:
    """获取已初始化的连接池。未初始化会自动 init。"""
    if _pool is None:
        await init_pool()
    assert _pool is not None
    return _pool


async def close_pool() -> None:
    """关闭连接池（应用 shutdown 时调用）。"""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        log.info("db_pool_closed")


@asynccontextmanager
async def override_pool(pool: asyncpg.Pool) -> AsyncIterator[None]:
    """临时替换全局 pool（测试用）。

    用法：
        async with override_pool(test_pool):
            # get_pool() 返回 test_pool
            await some_function_that_uses_get_pool()
    """
    global _pool
    original = _pool
    _pool = pool
    try:
        yield
    finally:
        _pool = original


def __redacted_dsn(dsn: str) -> str:
    """把 DSN 里的密码替换成 ***，仅用于日志输出。"""
    if "@" not in dsn:
        return dsn
    scheme_and_auth, host_part = dsn.split("@", 1)
    if ":" in scheme_and_auth:
        prefix, _password = scheme_and_auth.rsplit(":", 1)
        return f"{prefix}:***@{host_part}"
    return dsn


# —— 健康检查
async def check_db() -> bool:
    """快速检查数据库连通性（用于 /health 端点）。"""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            value = await conn.fetchval("SELECT 1")
            return value == 1
    except Exception as e:
        log.error("db_health_check_failed", error=str(e))
        return False
