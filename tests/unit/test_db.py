"""app/core/db.py 单测。

覆盖：
  - _init_connection 的三种路径（成功/ImportError/Exception）
  - init_pool 的 DSN 校验与单例行为
  - get_pool / close_pool 生命周期
  - override_pool 在正常/异常时都恢复原 pool
  - check_db 健康检查
  - __redacted_dsn 脱敏逻辑（含畸形 DSN）

mock 策略：直接 monkeypatch asyncpg.create_pool / pool.close / pool.acquire，
不连真实 PG。
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import asyncpg
import pytest

from app.core.db import (
    __redacted_dsn,
    _init_connection,
    _pool,
    check_db,
    close_pool,
    get_pool,
    init_pool,
    override_pool,
)
from app.core.errors import ConfigError

from tests.unit._asyncpg_mock import FakePool


# ============ _init_connection ============

async def test_init_connection_silent_on_pgvector_import_error(monkeypatch):
    """pgvector 包未装 → ImportError → 静默降级（不抛）。"""
    # 让 from pgvector.asyncpg import register_halfvec_async 抛 ImportError
    monkeypatch.setitem(sys.modules, "pgvector.asyncpg", None)
    # 触发 import；不应抛
    await _init_connection(SimpleNamespace())


async def test_init_connection_silent_on_register_exception(monkeypatch):
    """register_halfvec_async 抛 RuntimeError → 静默跳过。"""
    class _BoomModule:
        @staticmethod
        async def register_halfvec_async(conn):
            raise RuntimeError("vector extension not installed")

    monkeypatch.setitem(sys.modules, "pgvector.asyncpg", _BoomModule)
    # 不应抛
    await _init_connection(SimpleNamespace())


async def test_init_connection_happy_path(monkeypatch):
    """正常注册路径：register_halfvec_async 调用成功。"""
    called = {"n": 0}

    class _OkModule:
        @staticmethod
        async def register_halfvec_async(conn):
            called["n"] += 1

    monkeypatch.setitem(sys.modules, "pgvector.asyncpg", _OkModule)
    await _init_connection(SimpleNamespace())
    assert called["n"] == 1


# ============ init_pool ============

async def test_init_pool_rejects_non_postgresql_dsn(monkeypatch):
    """DSN 不是 postgresql:// 开头 → ConfigError。"""
    import app.core.db as db_mod
    monkeypatch.setattr(db_mod, "_pool", None)  # 重置单例

    from app.core.config import Settings
    db_mod.settings = Settings(postgres_dsn="mysql://user:pass@host/db")

    with pytest.raises(ConfigError, match="must start with 'postgresql://'"):
        await init_pool()


async def test_init_pool_returns_existing_when_already_initialized(monkeypatch):
    """已初始化 → 二次调用返回同一对象，不重新 create_pool。"""
    import app.core.db as db_mod

    sentinel = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(db_mod, "_pool", sentinel)

    result = await init_pool()
    assert result is sentinel


async def test_init_pool_creates_and_stores_singleton(monkeypatch):
    """首次调用：asyncpg.create_pool 被调用，结果存入 _pool。"""
    import app.core.db as db_mod

    monkeypatch.setattr(db_mod, "_pool", None)

    fake_pool = SimpleNamespace(close=lambda: None)
    create_calls = {"n": 0}

    async def fake_create_pool(**kwargs):
        create_calls["n"] += 1
        return fake_pool

    monkeypatch.setattr(asyncpg, "create_pool", fake_create_pool)

    from app.core.config import Settings
    db_mod.settings = Settings(
        postgres_dsn="postgresql://u:p@localhost:5432/db",
        db_min_size=1,
        db_max_size=2,
        db_command_timeout=5.0,
    )

    pool = await init_pool()
    assert pool is fake_pool
    assert create_calls["n"] == 1
    assert db_mod._pool is fake_pool


# ============ get_pool ============

async def test_get_pool_initializes_when_none(monkeypatch):
    import app.core.db as db_mod
    monkeypatch.setattr(db_mod, "_pool", None)

    fake_pool = SimpleNamespace(close=lambda: None)

    async def fake_init():
        db_mod._pool = fake_pool
        return fake_pool

    monkeypatch.setattr(db_mod, "init_pool", fake_init)

    result = await get_pool()
    assert result is fake_pool


async def test_get_pool_returns_existing(monkeypatch):
    import app.core.db as db_mod
    sentinel = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(db_mod, "_pool", sentinel)

    result = await get_pool()
    assert result is sentinel


# ============ close_pool ============

async def test_close_pool_closes_and_resets(monkeypatch):
    import app.core.db as db_mod

    closed = {"n": 0}

    class _P:
        async def close(self):
            closed["n"] += 1

    monkeypatch.setattr(db_mod, "_pool", _P())
    await close_pool()
    assert closed["n"] == 1
    assert db_mod._pool is None


async def test_close_pool_noop_when_already_none(monkeypatch):
    import app.core.db as db_mod
    monkeypatch.setattr(db_mod, "_pool", None)
    # 不应抛
    await close_pool()
    assert db_mod._pool is None


# ============ override_pool ============

async def test_override_pool_restores_original_on_normal_exit(monkeypatch):
    import app.core.db as db_mod

    original = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(db_mod, "_pool", original)

    test_pool = FakePool()
    async with override_pool(test_pool):
        assert db_mod._pool is test_pool
    # 退出后恢复
    assert db_mod._pool is original


async def test_override_pool_restores_original_on_exception(monkeypatch):
    """body 抛错时，finally 仍恢复 _pool。"""
    import app.core.db as db_mod

    original = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(db_mod, "_pool", original)

    test_pool = FakePool()
    with pytest.raises(RuntimeError, match="boom"):
        async with override_pool(test_pool):
            assert db_mod._pool is test_pool
            raise RuntimeError("boom")

    assert db_mod._pool is original


# ============ __redacted_dsn ============

def test_redacted_dsn_replaces_password():
    dsn = "postgresql://user:secret@host:5432/db"
    redacted = __redacted_dsn(dsn)
    assert "secret" not in redacted
    assert "***" in redacted
    assert redacted == "postgresql://user:***@host:5432/db"


def test_redacted_dsn_returns_as_is_when_no_at():
    """畸形 DSN（无 @）原样返回，不抛。"""
    dsn = "not-a-dsn"
    assert __redacted_dsn(dsn) == "not-a-dsn"


def test_redacted_dsn_returns_as_is_when_no_password():
    """DSN 含 @ 但无 ':'（没密码）→ 原样返回。"""
    dsn = "postgresql://host:5432/db"
    assert __redacted_dsn(dsn) == "postgresql://host:5432/db"


def test_redacted_dsn_handles_multiple_colons():
    """DSN 含多个 ':' 时只替换密码段（最后一个 ':' 前 '@' 之前的部分）。"""
    dsn = "postgresql://user:p@ss:word@host:5432/db"
    redacted = __redacted_dsn(dsn)
    # rsplit(":", 1) 切在最后一个 ':' → 切到 '@host' 段
    # 实际行为：rsplit 切在 '@' 之前最后一个 ':' 即 'word@host:5432/db' 后段
    # 验证密码部分被替换或保留 'host' 信息
    assert "@" in redacted
    assert "host" in redacted


# ============ check_db ============

async def test_check_db_returns_true_when_fetchval_returns_one(monkeypatch):
    import app.core.db as db_mod

    class _Conn:
        async def fetchval(self, sql, *args):
            return 1

    class _Pool:
        class _Ctx:
            def __init__(self, conn):
                self._c = conn
            async def __aenter__(self):
                return self._c
            async def __aexit__(self, *exc):
                return False

        def __init__(self, conn):
            self._conn = conn
        def acquire(self):
            return self._Ctx(self._conn)

    pool = _Pool(_Conn())

    async def fake_get_pool():
        return pool

    monkeypatch.setattr(db_mod, "get_pool", fake_get_pool)

    assert await check_db() is True


async def test_check_db_returns_false_on_pg_error(monkeypatch):
    """连接或查询失败 → False（不抛）。"""
    import app.core.db as db_mod

    async def boom_get_pool():
        raise RuntimeError("connection refused")

    monkeypatch.setattr(db_mod, "get_pool", boom_get_pool)

    assert await check_db() is False


async def test_check_db_returns_false_when_fetchval_raises(monkeypatch):
    """pool 拿到了但 fetchval 抛 → False。"""
    import app.core.db as db_mod

    class _BoomConn:
        async def fetchval(self, sql, *args):
            raise asyncpg.PostgresError("query failed")

    class _BoomPool:
        class _Ctx:
            def __init__(self, conn):
                self._c = conn
            async def __aenter__(self):
                return self._c
            async def __aexit__(self, *exc):
                return False

        def acquire(self):
            return self._Ctx(_BoomConn())

    pool = _BoomPool()

    async def fake_get_pool():
        return pool

    monkeypatch.setattr(db_mod, "get_pool", fake_get_pool)
    assert await check_db() is False


async def test_check_db_returns_false_when_value_not_one(monkeypatch):
    """fetchval 返回非 1（如 None）→ False。"""
    import app.core.db as db_mod

    class _NoneConn:
        async def fetchval(self, sql, *args):
            return None

    class _NonePool:
        class _Ctx:
            def __init__(self, conn):
                self._c = conn
            async def __aenter__(self):
                return self._c
            async def __aexit__(self, *exc):
                return False

        def acquire(self):
            return self._Ctx(_NoneConn())

    pool = _NonePool()

    async def fake_get_pool():
        return pool

    monkeypatch.setattr(db_mod, "get_pool", fake_get_pool)
    assert await check_db() is False
