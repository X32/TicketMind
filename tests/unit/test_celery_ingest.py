"""ingest_kb 任务单测。

测试目标：
  - _ingest_async 异步入口的 happy path / 错误路径 / 幂等去重
  - 不依赖真实 Celery / Redis / PG / 文件系统（mock 所有外部依赖）

mock 策略：
  - get_pool → FakePool（unit/_asyncpg_mock.py）
  - get_parser → 模拟 NormalizedDocument 输出
  - get_embedding_provider → _NoopEmbedder（不实际 embed）
  - Path.exists() → True / False 控制
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from app.core.errors import IngestError
from app.rag.parsing.base import NormalizedDocument, TextBlock
from tests.unit._asyncpg_mock import FakePool, _make_doc_row, _row


@pytest.fixture(autouse=True)
def _restore_event_loop():
    """asyncio.run() 会把 policy 留在 _set_called=True + loop=None 状态，
    让后续 async 测试的 get_event_loop() 报 RuntimeError。
    每个 sync 测试后强制恢复一个 fresh loop。
    """
    yield
    try:
        loop = asyncio.get_event_loop_policy().get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


class _NoopEmbedder:
    """什么都不做的 embedder。"""
    model_name = "mock-test"
    dim = 8

    async def embed_texts(self, texts):
        from app.providers.base import EmbeddingResult
        import numpy as np
        return [
            EmbeddingResult(dense=np.zeros(8, dtype=np.float32), model="mock-test", dim=8)
            for _ in texts
        ]

    async def embed_one(self, text):
        return (await self.embed_texts([text]))[0]


class _StubParser:
    """返回固定 NormalizedDocument 的 parser。"""
    name = "stub"

    def __init__(self, doc: NormalizedDocument | None = None):
        self._doc = doc or NormalizedDocument(
            title="stub",
            blocks=[TextBlock(text="hello world")],
        )

    async def parse(self, file_path, mime_type=None):
        return self._doc


def _patch_ingest_deps(monkeypatch, pool, parser=None, embedder=None, file_exists=True):
    """把 _ingest_async 内部依赖换成 mock。"""
    async def fake_get_pool():
        return pool

    # ingest_kb._ingest_async 内部是延迟 import，patch 模块属性即可
    import app.workers.tasks.ingest_kb as task_mod
    monkeypatch.setattr("app.core.db.get_pool", fake_get_pool)
    monkeypatch.setattr(
        "app.rag.parsing.factory.get_parser",
        lambda: parser or _StubParser(),
    )
    monkeypatch.setattr(
        "app.providers.registry.get_embedding_provider",
        lambda: embedder or _NoopEmbedder(),
    )

    # 让父块 INSERT RETURNING id 能返回（index_chunks 需要拿 parent id）
    pool.conn.responses.setdefault("INSERT INTO kb_chunks", lambda: _row(id=uuid4()))

    if not file_exists:
        def patched_exists(self, *args, **kwargs):
            return False
        monkeypatch.setattr(Path, "exists", patched_exists)


# ============ _ingest_async ============

async def test_ingest_async_happy_path(monkeypatch, tmp_path):
    from app.workers.tasks.ingest_kb import _ingest_async

    # 准备一个 fake file
    fake_file = tmp_path / "doc.txt"
    fake_file.write_text("hello world")

    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(is_new=True)
    _patch_ingest_deps(monkeypatch, pool)

    doc_id = await _ingest_async(str(fake_file), "text", str(fake_file))
    assert doc_id is not None

    # 验证 store_document 的 INSERT 被调用过
    insert_calls = [c for c in pool.conn.calls if "INSERT INTO kb_documents" in c.sql]
    assert len(insert_calls) == 1


async def test_ingest_async_skips_duplicate(monkeypatch, tmp_path):
    """is_new=False 时跳过 index_chunks。"""
    from app.workers.tasks.ingest_kb import _ingest_async

    fake_file = tmp_path / "dup.txt"
    fake_file.write_text("dup content")

    pool = FakePool()
    # store_document 返回 is_new=False
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(is_new=False)
    _patch_ingest_deps(monkeypatch, pool)

    doc_id = await _ingest_async(str(fake_file), "text", str(fake_file))
    assert doc_id is not None

    # 不应该有任何 INSERT INTO kb_chunks（因为 is_new=False 跳过）
    chunk_inserts = [c for c in pool.conn.calls if "INSERT INTO kb_chunks" in c.sql]
    assert chunk_inserts == []


async def test_ingest_async_file_not_found(monkeypatch, tmp_path):
    from app.workers.tasks.ingest_kb import _ingest_async

    pool = FakePool()
    _patch_ingest_deps(monkeypatch, pool, file_exists=False)

    with pytest.raises(IngestError, match="file not found"):
        await _ingest_async("/nonexistent/file.txt", "text", "/nonexistent/file.txt")


async def test_ingest_async_parse_failure_raises(monkeypatch, tmp_path):
    """parser 抛错 → IngestError。"""
    from app.workers.tasks.ingest_kb import _ingest_async

    fake_file = tmp_path / "broken.pdf"
    fake_file.write_text("xxx")

    class _BrokenParser:
        name = "broken"
        async def parse(self, file_path, mime_type=None):
            raise RuntimeError("parser crashed")

    pool = FakePool()
    _patch_ingest_deps(monkeypatch, pool, parser=_BrokenParser())

    with pytest.raises(IngestError, match="parse failed"):
        await _ingest_async(str(fake_file), "pdf", str(fake_file))


async def test_ingest_async_store_document_failure(monkeypatch, tmp_path):
    """store_document 阶段 PG 报错 → IngestError。"""
    import asyncpg
    from app.workers.tasks.ingest_kb import _ingest_async

    fake_file = tmp_path / "x.txt"
    fake_file.write_text("x")

    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_documents"] = asyncpg.PostgresError("db down")
    _patch_ingest_deps(monkeypatch, pool)

    with pytest.raises(IngestError, match="store_document failed"):
        await _ingest_async(str(fake_file), "text", str(fake_file))


# ============ Celery task wrapper（同步上下文，避免 asyncio.run 嵌套） ============

def test_ingest_document_returns_doc_id_string(monkeypatch, tmp_path):
    """Celery task 入口返回 str(doc_id)。"""
    from app.workers.tasks import ingest_kb

    fake_file = tmp_path / "wrap.txt"
    fake_file.write_text("wrap content")

    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(is_new=True)
    _patch_ingest_deps(monkeypatch, pool)

    # 直接调用 task 函数本体（绕过 Celery worker）
    result = ingest_kb.ingest_document(
        str(fake_file), "text", str(fake_file),
    )
    # 返回值是 doc_id 的字符串形式
    assert isinstance(result, str)


def test_ingest_document_marks_failed_on_exception(monkeypatch, tmp_path):
    """任务失败时应该尝试 mark_failed（即使失败也不抛二次异常）。"""
    from app.workers.tasks import ingest_kb

    fake_file = tmp_path / "fail.txt"
    fake_file.write_text("fail")

    pool = FakePool()
    # store_document 报错
    import asyncpg
    pool.conn.responses["INSERT INTO kb_documents"] = asyncpg.PostgresError("connection lost")
    _patch_ingest_deps(monkeypatch, pool)

    # task 应该 re-raise 原异常（让 Celery autoretry 处理）
    with pytest.raises(Exception):
        ingest_kb.ingest_document(str(fake_file), "text", str(fake_file))


# ============ ingest_document_sync ============

def test_ingest_document_sync_equivalent_to_async(monkeypatch, tmp_path):
    """同步入口与 async 入口行为一致。"""
    from app.workers.tasks.ingest_kb import ingest_document_sync

    fake_file = tmp_path / "sync.txt"
    fake_file.write_text("sync content")

    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(is_new=True)
    _patch_ingest_deps(monkeypatch, pool)

    doc_id = ingest_document_sync(str(fake_file), "text", str(fake_file))
    assert doc_id is not None


# ============ health probe ============

def test_celery_ping():
    """health.ping 任务可调用，返回 'pong'。"""
    from app.workers.celery_app import celery_app
    # 直接调用 task 函数本体（不进 Celery worker）
    ping_task = celery_app.tasks["health.ping"]
    assert ping_task() == "pong"
