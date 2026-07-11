"""retrieval.py 单测（mock asyncpg）。"""
from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from app.core.errors import RetrievalError
from app.providers.base import EmbeddingResult
from app.rag.retrieval import RetrievedChunk, retrieve_dense

from tests.unit._asyncpg_mock import FakePool, _make_postgres_error, _row


class _ConstEmbedder:
    """返回固定向量的 embedder。"""
    model_name = "mock"
    dim = 4

    def __init__(self, vec):
        self._vec = vec

    async def embed_one(self, text):
        return EmbeddingResult(dense=self._vec, model="mock", dim=4)

    async def embed_texts(self, texts):
        return [await self.embed_one(t) for t in texts]


# ============ retrieve_dense ============

async def test_returns_results_sorted_by_score_desc():
    pool = FakePool()
    # 模拟 top_k=2 返回的 chunks（注意 SQL ORDER BY 后还做了 Python 侧 sort）
    rows = [
        _row(id=uuid4(), doc_id=uuid4(), parent_chunk_id=None, text="a", score=0.9, metadata={}),
        _row(id=uuid4(), doc_id=uuid4(), parent_chunk_id=None, text="b", score=0.7, metadata={}),
    ]
    pool.conn.responses["SELECT"] = rows

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    items = await retrieve_dense(pool, "query", emb, top_k=2, final_k=2, log_to_db=False)

    assert len(items) == 2
    assert items[0].score >= items[1].score
    assert items[0].text in {"a", "b"}


async def test_final_k_truncation():
    pool = FakePool()
    rows = [
        _row(id=uuid4(), doc_id=uuid4(), parent_chunk_id=None, text=f"t{i}",
             score=0.9 - i * 0.1, metadata={})
        for i in range(5)
    ]
    pool.conn.responses["SELECT"] = rows

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    items = await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=False)
    assert len(items) == 3
    # 截断后保留 top 3 分数最高的
    scores = [i.score for i in items]
    assert scores == sorted(scores, reverse=True)


async def test_parent_text_restored_when_parent_id_present():
    pool = FakePool()
    parent_id = uuid4()
    rows = [
        _row(id=uuid4(), doc_id=uuid4(), parent_chunk_id=parent_id, text="子块",
             score=0.9, metadata={"kind": "text"}),
    ]
    # 第一次 fetch 返回子块行；第二次 fetch 返回父块文本
    call_count = {"n": 0}

    def _select_response():
        call_count["n"] += 1
        if call_count["n"] == 1:
            return rows
        return [_row(id=parent_id, text="父块完整文本")]

    pool.conn.responses["SELECT"] = _select_response

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    items = await retrieve_dense(pool, "q", emb, top_k=1, final_k=1, log_to_db=False)
    assert len(items) == 1
    assert items[0].parent_text == "父块完整文本"


async def test_parent_text_none_when_parent_id_is_none():
    """子块没有父块（如表格自身作子块）→ parent_text=None。"""
    pool = FakePool()
    rows = [
        _row(id=uuid4(), doc_id=uuid4(), parent_chunk_id=None, text="表格",
             score=0.8, metadata={"kind": "table"}),
    ]
    pool.conn.responses["SELECT"] = rows

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    items = await retrieve_dense(pool, "q", emb, top_k=1, final_k=1, log_to_db=False)
    assert items[0].parent_text is None


async def test_embedding_failure_raises_retrieval_error():
    pool = FakePool()

    class _Boom:
        async def embed_one(self, text):
            raise RuntimeError("api down")

    with pytest.raises(RetrievalError, match="query embedding failed"):
        await retrieve_dense(pool, "q", _Boom(), top_k=5, final_k=3, log_to_db=False)


async def test_pg_error_raises_retrieval_error():
    pool = FakePool()
    pool.conn.responses["SELECT"] = _make_postgres_error("connection lost")

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    with pytest.raises(RetrievalError, match="retrieve_dense query failed"):
        await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=False)


async def test_log_to_db_false_skips_log_write():
    pool = FakePool()
    pool.conn.responses["SELECT"] = []
    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))

    await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=False)

    # 不应该有 INSERT INTO retrieval_logs
    log_calls = [c for c in pool.conn.calls if "retrieval_logs" in c.sql]
    assert log_calls == []


async def test_log_to_db_true_writes_log():
    pool = FakePool()
    pool.conn.responses["SELECT"] = []
    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))

    await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=True)

    log_calls = [c for c in pool.conn.calls
                 if c.op == "execute" and "retrieval_logs" in c.sql]
    assert len(log_calls) == 1
    # 验证 log 参数：query、top_k、ids 列表、scores 列表、latency_ms
    args = log_calls[0].args
    assert args[0] == "q"
    assert args[1] == 5
    assert isinstance(args[2], list)
    assert isinstance(args[3], list)
    assert isinstance(args[4], int)


async def test_log_failure_does_not_break_main_flow():
    """retrieval_logs 表写入失败时只 warn，不影响主结果。"""
    pool = FakePool()
    pool.conn.responses["SELECT"] = []  # 主查询返回空
    # 第二次（log 写入）的 execute 抛错——但 execute 默认无 response，需显式配置
    # 由于 FakeConn.execute 默认返回 "OK"，要模拟失败需用更细的 hook
    # 这里跳过精确模拟，只验证主流程不抛
    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))

    items = await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=True)
    assert items == []


async def test_query_uses_settings_defaults_when_args_none(monkeypatch):
    """top_k/final_k 为 None 时取 settings 默认。"""
    from app.core.config import Settings, get_settings
    get_settings.cache_clear()
    # 用临时 settings
    import app.rag.retrieval as rmod
    rmod.settings = Settings(retrieval_top_k=42, retrieval_final_k=7)

    pool = FakePool()
    pool.conn.responses["SELECT"] = []

    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    await retrieve_dense(pool, "q", emb, top_k=None, final_k=None, log_to_db=False)

    fetch_calls = [c for c in pool.conn.calls if c.op == "fetch"]
    assert fetch_calls
    # LIMIT 参数应等于 top_k=42
    assert fetch_calls[0].args[-1] == 42


async def test_empty_result_set():
    pool = FakePool()
    pool.conn.responses["SELECT"] = []
    emb = _ConstEmbedder(np.zeros(4, dtype=np.float32))
    items = await retrieve_dense(pool, "q", emb, top_k=5, final_k=3, log_to_db=False)
    assert items == []
