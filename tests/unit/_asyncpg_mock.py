"""asyncpg Pool / Connection 的最小 mock，供单测使用。

设计要点：
  - 单测不依赖真实 PostgreSQL（CI 用 testcontainers 跑集成测）
  - 记录每次调用的 SQL 与参数，便于断言
  - 支持预设返回值 / 抛指定异常
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import UUID, uuid4

import asyncpg


@dataclass
class Call:
    """单次 SQL 调用记录。"""
    op: str                # fetch / fetchrow / execute / executemany
    sql: str
    args: tuple


@dataclass
class FakeConn:
    """模拟 asyncpg.Connection。

    用 responses 设置返回值：
      responses[sql_substring] = value 或 Exception
    SQL 匹配用 substring（不要求精确字符串相等）。
    """
    responses: dict[str, Any] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)

    async def fetch(self, sql: str, *args) -> list:
        self.calls.append(Call("fetch", sql, args))
        return self._lookup(sql, default=[])

    async def fetchrow(self, sql: str, *args) -> Any:
        self.calls.append(Call("fetchrow", sql, args))
        return self._lookup(sql, default=None)

    async def fetchval(self, sql: str, *args) -> Any:
        self.calls.append(Call("fetchval", sql, args))
        return self._lookup(sql, default=None)

    async def execute(self, sql: str, *args) -> str:
        self.calls.append(Call("execute", sql, args))
        return "OK"

    async def executemany(self, sql: str, args: list[tuple]) -> None:
        self.calls.append(Call("executemany", sql, tuple(args)))
        # 默认无副作用；需要触发异常时通过 responses 配置

    @asynccontextmanager
    async def transaction(self):
        yield

    def _lookup(self, sql: str, default: Any) -> Any:
        for key, value in self.responses.items():
            if key in sql:
                if isinstance(value, Exception):
                    raise value
                if callable(value):
                    return value()
                return value
        return default


@dataclass
class FakePool:
    """模拟 asyncpg.Pool。

    每次 acquire 返回同一个 FakeConn（除非显式重置）。
    """
    conn: FakeConn = field(default_factory=FakeConn)

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    async def close(self) -> None:
        pass


def _row(**kwargs) -> Any:
    """构造一个像 asyncpg.Record 的对象，支持 row["col"] / row.col / dict(row)。"""
    class _R:
        def __init__(self, d):
            self._d = d
        def __getitem__(self, k):
            return self._d[k]
        def __getattr__(self, k):
            try:
                return self._d[k]
            except KeyError:
                raise AttributeError(k)
        def keys(self):
            return self._d.keys()
        def __iter__(self):
            return iter(self._d)
        def __len__(self):
            return len(self._d)
        def __repr__(self):
            return f"Record({self._d})"
    return _R(kwargs)


def _make_doc_row(doc_id: UUID | None = None, is_new: bool = True) -> Any:
    """构造 store_document 的 RETURNING 行。"""
    return _row(id=doc_id or uuid4(), is_new=is_new)


def _make_chunk_row(
    chunk_id: UUID | None = None,
    doc_id: UUID | None = None,
    parent_id: UUID | None = None,
    text: str = "",
    score: float = 0.5,
    metadata: dict | None = None,
) -> Any:
    return _row(
        id=chunk_id or uuid4(),
        doc_id=doc_id or uuid4(),
        parent_chunk_id=parent_id,
        text=text,
        score=score,
        metadata=metadata or {},
    )


def _make_postgres_error(msg: str = "simulated pg error") -> asyncpg.PostgresError:
    """构造一个 asyncpg.PostgresError（不连接真实 PG）。"""
    err = asyncpg.PostgresError(msg)
    return err
