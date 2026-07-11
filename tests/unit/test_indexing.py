"""indexing.py 单测（mock asyncpg）。

不依赖真实 PG；通过 FakePool 拦截 SQL，验证：
  - content_hash 一致性
  - halfvec literal 格式
  - store_document 的 ON CONFLICT 行为
  - index_chunks 的事务顺序与错误传播
  - 状态机（parsing/embedding/ready/failed）正确切换
"""
from __future__ import annotations

import hashlib
from uuid import uuid4

import numpy as np
import pytest

from app.core.errors import IndexingError
from app.providers.base import EmbeddingResult
from app.rag.chunking.parent_child import Chunk
from app.rag.parsing.base import NormalizedDocument, TextBlock

from tests.unit._asyncpg_mock import (
    FakePool,
    _make_chunk_row,
    _make_doc_row,
    _make_postgres_error,
    _row,
)


# ============ 辅助 ============

def _doc(title="t", texts=("hello", "world")):
    return NormalizedDocument(
        title=title,
        blocks=[TextBlock(text=t) for t in texts],
    )


def _parents(n=2):
    return [Chunk(text=f"p{i}", ordinal=i, parent_ordinal=None,
                  metadata={"kind": "text"}) for i in range(n)]


def _children(n=4, parents_=None):
    parents_ = parents_ or _parents(2)
    out = []
    for i in range(n):
        out.append(Chunk(
            text=f"c{i}", ordinal=i,
            parent_ordinal=parents_[i % len(parents_)].ordinal,
            metadata={"kind": "text", "char_offset": 0},
        ))
    return out


class _StubEmbedder:
    """返回固定 dim=4 的 EmbeddingResult。"""
    model_name = "mock"
    dim = 4

    async def embed_texts(self, texts):
        return [
            EmbeddingResult(
                dense=np.array([i * 0.1, 0, 0, 0], dtype=np.float32),
                model="mock", dim=4,
            )
            for i, _ in enumerate(texts)
        ]

    async def embed_one(self, text):
        return (await self.embed_texts([text]))[0]


# ============ 纯函数 ============

def test_content_hash_stable_for_same_doc():
    from app.rag.indexing import _compute_content_hash
    d1 = _doc(texts=("a", "b"))
    d2 = _doc(texts=("a", "b"))
    assert _compute_content_hash(d1) == _compute_content_hash(d2)


def test_content_hash_differs_for_different_doc():
    from app.rag.indexing import _compute_content_hash
    d1 = _doc(texts=("a", "b"))
    d2 = _doc(texts=("a", "X"))
    assert _compute_content_hash(d1) != _compute_content_hash(d2)


def test_content_hash_differs_for_title():
    from app.rag.indexing import _compute_content_hash
    d1 = _doc(title="A", texts=("a",))
    d2 = _doc(title="B", texts=("a",))
    assert _compute_content_hash(d1) != _compute_content_hash(d2)


def test_content_hash_returns_hex_sha256():
    from app.rag.indexing import _compute_content_hash
    h = _compute_content_hash(_doc())
    assert len(h) == 64
    int(h, 16)   # 必须是合法十六进制


def test_to_halfvec_literal_format():
    from app.rag.indexing import _to_halfvec_literal
    vec = np.array([0.123456789, 1.0, -0.5], dtype=np.float32)
    s = _to_halfvec_literal(vec)
    assert s.startswith("[") and s.endswith("]")
    body = s[1:-1]
    parts = body.split(",")
    assert len(parts) == 3
    # 精度 6 位
    assert parts[0] == "0.123457"
    assert parts[1] == "1.000000"
    assert parts[2] == "-0.500000"


def test_to_halfvec_literal_accepts_list():
    from app.rag.indexing import _to_halfvec_literal
    s = _to_halfvec_literal([0.0, 0.5, 1.0])
    assert "0.000000" in s and "0.500000" in s


def test_jsonb_handles_chinese():
    from app.rag.indexing import _jsonb
    import json
    s = _jsonb({"heading": "中文标题"})
    d = json.loads(s)
    assert d["heading"] == "中文标题"


# ============ store_document ============

async def test_store_document_inserts_new():
    from app.rag.indexing import store_document
    pool = FakePool()
    expected_id = uuid4()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(
        doc_id=expected_id, is_new=True
    )

    result = await store_document(pool, _doc(), "uri://x", "pdf")

    assert result.doc_id == expected_id
    assert result.is_new is True
    # 验证 SQL 含 ON CONFLICT
    sql = pool.conn.calls[-1].sql
    assert "ON CONFLICT" in sql
    assert "kb_documents" in sql


async def test_store_document_reuses_on_conflict():
    from app.rag.indexing import store_document
    pool = FakePool()
    existing_id = uuid4()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_doc_row(
        doc_id=existing_id, is_new=False
    )

    result = await store_document(pool, _doc(), "uri://x", "pdf")

    assert result.doc_id == existing_id
    assert result.is_new is False


async def test_store_document_wraps_pg_error():
    from app.rag.indexing import store_document
    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_documents"] = _make_postgres_error("constraint violation")

    with pytest.raises(IndexingError, match="store_document failed"):
        await store_document(pool, _doc(), "uri://x", "pdf")


# ============ index_chunks ============

async def test_index_chunks_empty_children_marks_ready():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()

    count = await index_chunks(pool, doc_id, parents=[], children=[], embedder=_StubEmbedder())

    assert count == 0
    # 必须有 set ready 的调用
    update_calls = [c for c in pool.conn.calls if "UPDATE kb_documents" in c.sql]
    assert any("ready" in c.args for c in update_calls)


async def test_index_chunks_full_pipeline():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()
    parents = _parents(2)
    children = _children(4, parents)

    # 父块 INSERT RETURNING id：按调用顺序返回不同的 UUID
    parent_ids = [uuid4() for _ in parents]
    call_idx = {"i": 0}

    def _next_id():
        i = call_idx["i"]
        call_idx["i"] += 1
        return _row(id=parent_ids[i])

    pool.conn.responses["INSERT INTO kb_chunks"] = _next_id

    count = await index_chunks(pool, doc_id, parents, children, _StubEmbedder())

    assert count == len(children)

    # 验证：父块 INSERT 调用次数 == 父块数
    parent_inserts = [c for c in pool.conn.calls
                      if c.op == "fetchrow" and "INSERT INTO kb_chunks" in c.sql
                      and "dense_embedding" not in c.sql]
    assert len(parent_inserts) == len(parents)

    # 验证：子块 executemany 调用 1 次（批量）
    child_inserts = [c for c in pool.conn.calls
                     if c.op == "executemany" and "dense_embedding" in c.sql]
    assert len(child_inserts) == 1

    # 验证：状态最终 ready
    ready_calls = [c for c in pool.conn.calls
                   if c.op == "execute" and "UPDATE kb_documents" in c.sql
                   and "ready" in c.args]
    assert len(ready_calls) >= 1


async def test_index_chunks_embedding_failure_marks_failed():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()
    parents = _parents(1)
    children = _children(2, parents)

    # 父块插入成功
    pool.conn.responses["INSERT INTO kb_chunks"] = lambda: _row(id=uuid4())

    class _BoomEmbedder:
        async def embed_texts(self, texts):
            raise RuntimeError("api down")

    with pytest.raises(IndexingError, match="embedding failed"):
        await index_chunks(pool, doc_id, parents, children, _BoomEmbedder())

    # 必须有标记 failed 的 UPDATE
    failed_calls = [c for c in pool.conn.calls
                    if c.op == "execute" and "UPDATE kb_documents" in c.sql
                    and "failed" in c.args]
    assert len(failed_calls) >= 1


async def test_index_chunks_count_mismatch_marks_failed():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()
    parents = _parents(1)
    children = _children(3, parents)

    pool.conn.responses["INSERT INTO kb_chunks"] = lambda: _row(id=uuid4())

    class _WrongCountEmbedder:
        async def embed_texts(self, texts):
            # 只返回 2 个，但调用方传了 3 个
            return [
                EmbeddingResult(dense=np.zeros(4, dtype=np.float32), model="x", dim=4)
                for _ in range(2)
            ]

    with pytest.raises(IndexingError, match="count mismatch"):
        await index_chunks(pool, doc_id, parents, children, _WrongCountEmbedder())


async def test_index_chunks_missing_parent_ordinal_raises():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()
    parents = _parents(1)
    # 子块 parent_ordinal 指向不存在的 99
    children = [Chunk(text="c", ordinal=0, parent_ordinal=99, metadata={})]

    pool.conn.responses["INSERT INTO kb_chunks"] = lambda: _row(id=uuid4())

    with pytest.raises(IndexingError, match="parent_ordinal=99 not found"):
        await index_chunks(pool, doc_id, parents, children, _StubEmbedder())


async def test_index_chunks_pg_error_during_parent_insert():
    from app.rag.indexing import index_chunks
    pool = FakePool()
    pool.conn.responses["INSERT INTO kb_chunks"] = _make_postgres_error("unique violation")

    with pytest.raises(IndexingError, match="insert parents failed"):
        await index_chunks(pool, uuid4(), _parents(1), _children(1, _parents(1)), _StubEmbedder())


async def test_index_chunks_status_transitions():
    """正常流程：parsing→embedding→ready。"""
    from app.rag.indexing import index_chunks
    pool = FakePool()
    doc_id = uuid4()
    pool.conn.responses["INSERT INTO kb_chunks"] = lambda: _row(id=uuid4())

    await index_chunks(pool, doc_id, _parents(1), _children(2, _parents(1)), _StubEmbedder())

    update_args_sequence = [
        c.args[1] for c in pool.conn.calls
        if c.op == "execute" and "UPDATE kb_documents" in c.sql
    ]
    # 至少包含 embedding 和 ready（parsing 在 store_document 里设过）
    assert "embedding" in update_args_sequence
    assert "ready" in update_args_sequence
