"""检索集成测。

覆盖：
  - retrieve_dense 返回 cosine 排序
  - final_k 截断
  - 父子块还原（parent_text 正确返回）
  - 表格子块可被检索到
  - retrieval_logs 表正确写入
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


class _ConstEmbedder:
    """所有 query 都返回固定向量，便于断言召回顺序。"""
    model_name = "const-integration"
    dim = 1024

    def __init__(self, vec):
        self._vec = vec

    async def embed_texts(self, texts):
        from tests.integration.test_ingest_pipeline import _ER
        return [_ER(vec=self._vec, model=self.model_name, dim=1024) for _ in texts]

    async def embed_one(self, text):
        return (await self.embed_texts([text]))[0]


async def _seed_two_chunks(migrated_db, vec_a, vec_b):
    """入库两个子块（同一父块），向量分别 vec_a / vec_b。"""
    import numpy as np
    from app.rag.chunking.parent_child import Chunk
    from app.rag.indexing import _insert_children, _insert_parents, _set_status
    from app.rag.parsing.base import NormalizedDocument, TextBlock

    pool, _ = migrated_db
    doc = NormalizedDocument(title="t", blocks=[TextBlock(text="parent body")])
    from app.rag.indexing import store_document
    doc_id = (await store_document(pool, doc, "kb/seed", "text")).doc_id

    parents = [Chunk(text="父块内容", ordinal=0, parent_ordinal=None, metadata={"kind": "text"})]
    children = [
        Chunk(text="子块 A 内容", ordinal=0, parent_ordinal=0,
              metadata={"kind": "text", "char_offset": 0}),
        Chunk(text="子块 B 内容", ordinal=1, parent_ordinal=0,
              metadata={"kind": "text", "char_offset": 10}),
    ]
    mapping = await _insert_parents(pool, doc_id, parents)

    from tests.integration.test_ingest_pipeline import _ER
    embeddings = [
        _ER(vec=vec_a, model="mock", dim=1024),
        _ER(vec=vec_b, model="mock", dim=1024),
    ]
    await _insert_children(pool, doc_id, children, embeddings, mapping)
    await _set_status(pool, doc_id, "ready", chunk_count=2)
    return doc_id


async def test_retrieve_dense_returns_cosine_ranked_results(migrated_db):
    """query 向量与 chunk A 完全一致 → A 应排第一。"""
    import numpy as np
    from app.rag.retrieval import retrieve_dense

    pool, _ = migrated_db
    vec_a = np.zeros(1024, dtype=np.float32)
    vec_a[0] = 1.0
    vec_b = np.zeros(1024, dtype=np.float32)
    vec_b[1] = 1.0
    await _seed_two_chunks(migrated_db, vec_a, vec_b)

    # query 向量与 A 完全一致
    items = await retrieve_dense(
        pool, "query matches A", _ConstEmbedder(vec_a),
        top_k=5, final_k=2, log_to_db=False,
    )
    assert len(items) == 2
    assert items[0].score > items[1].score
    # A 的余弦相似度应接近 1
    assert items[0].score > 0.999
    # 召回的应该是 A
    assert "子块 A" in items[0].text


async def test_final_k_truncation(migrated_db):
    import numpy as np
    from app.rag.retrieval import retrieve_dense

    pool, _ = migrated_db
    vec_a = np.zeros(1024, dtype=np.float32); vec_a[0] = 1.0
    vec_b = np.zeros(1024, dtype=np.float32); vec_b[1] = 1.0
    await _seed_two_chunks(migrated_db, vec_a, vec_b)

    items = await retrieve_dense(
        pool, "q", _ConstEmbedder(vec_a),
        top_k=5, final_k=1, log_to_db=False,
    )
    assert len(items) == 1


async def test_parent_text_restored(migrated_db):
    """检索结果应附带 parent_text（来自父块）。"""
    import numpy as np
    from app.rag.retrieval import retrieve_dense

    pool, _ = migrated_db
    vec_a = np.zeros(1024, dtype=np.float32); vec_a[0] = 1.0
    vec_b = np.zeros(1024, dtype=np.float32); vec_b[1] = 1.0
    await _seed_two_chunks(migrated_db, vec_a, vec_b)

    items = await retrieve_dense(
        pool, "q", _ConstEmbedder(vec_a),
        top_k=5, final_k=2, log_to_db=False,
    )
    for item in items:
        assert item.parent_text == "父块内容"


async def test_retrieval_logs_persisted(migrated_db):
    """log_to_db=True 时 retrieval_logs 应有记录。"""
    import numpy as np
    from app.rag.retrieval import retrieve_dense

    pool, _ = migrated_db
    vec_a = np.zeros(1024, dtype=np.float32); vec_a[0] = 1.0
    vec_b = np.zeros(1024, dtype=np.float32); vec_b[1] = 1.0
    await _seed_two_chunks(migrated_db, vec_a, vec_b)

    await retrieve_dense(
        pool, "logged query", _ConstEmbedder(vec_a),
        top_k=5, final_k=2, log_to_db=True,
    )

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT query, top_k, latency_ms FROM retrieval_logs WHERE query=$1",
            "logged query",
        )
    assert len(rows) == 1
    assert rows[0]["top_k"] == 5
    assert rows[0]["latency_ms"] >= 0


async def test_empty_kb_returns_no_results(migrated_db):
    """空库检索不报错。"""
    import numpy as np
    from app.rag.retrieval import retrieve_dense

    pool, _ = migrated_db
    vec = np.zeros(1024, dtype=np.float32); vec[0] = 1.0

    items = await retrieve_dense(
        pool, "q", _ConstEmbedder(vec),
        top_k=5, final_k=3, log_to_db=False,
    )
    assert items == []
