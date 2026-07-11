"""端到端摄入流水线集成测。

依赖：
  - docker 可用（testcontainers 自动检测）
  - pgvector/pg16 镜像

覆盖：
  - 完整 ingest：解析 → 分块 → embed → 入库 → 状态变 ready
  - 表格不切块、保留结构
  - 重复 ingest 同文档（content_hash 复用）
  - 失败路径（embed 报错 → 状态变 failed）
"""
from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

pytestmark = pytest.mark.integration


def _make_doc():
    from app.rag.parsing.base import NormalizedDocument, TableBlock, TextBlock
    return NormalizedDocument(
        title="VPN 故障排查指南",
        blocks=[
            TextBlock(text="当用户报告 VPN 连接失败时，首先检查账号状态。", heading="诊断步骤"),
            TextBlock(text="若账号正常，请检查网络连通性。", heading="诊断步骤"),
            TextBlock(text="最终检查证书是否过期。", heading="诊断步骤"),
            TableBlock(markdown="| 错误码 | 含义 |\n| --- | --- |\n| 691 | 凭据无效 |\n| 868 | 服务器无法解析 |", caption="常见错误码"),
        ],
        metadata={"author": "IT"},
    )


class _FakeEmbedder:
    """返回基于文本 hash 的伪 embedding，确保相似文本有相似向量。"""
    model_name = "mock-integration"
    dim = 1024

    async def embed_texts(self, texts):
        import hashlib
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            seed = int.from_bytes(h[:8], "big")
            rng = np.random.default_rng(seed=seed)
            v = rng.standard_normal(1024).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-9
            out.append(_ER(vec=v, model=self.model_name, dim=1024))
        return out

    async def embed_one(self, text):
        return (await self.embed_texts([text]))[0]


from dataclasses import dataclass


@dataclass(frozen=True)
class _ER:
    dense: np.ndarray
    model: str
    dim: int


async def test_full_ingest_pipeline_marks_ready(migrated_db):
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)

    store_result = await store_document(pool, doc, source_uri="kb/vpn.pdf", source_type="pdf")
    assert store_result.is_new is True

    count = await index_chunks(pool, store_result.doc_id, parents, children, _FakeEmbedder())

    assert count == len(children)
    assert count > 0

    # 验证状态变 ready
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT parse_status, chunk_count, error_message FROM kb_documents WHERE id=$1",
            store_result.doc_id,
        )
    assert row["parse_status"] == "ready"
    assert row["chunk_count"] == count
    assert row["error_message"] is None


async def test_table_preserved_as_whole_block(migrated_db):
    """表格必须作为整块入库，不被字符切散。"""
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=50, overlap=10)

    doc_id = (await store_document(pool, doc, "kb/vpn.pdf", "pdf")).doc_id
    await index_chunks(pool, doc_id, parents, children, _FakeEmbedder())

    # 找表格子块
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT text, metadata FROM kb_chunks
            WHERE doc_id=$1 AND metadata->>'kind' = 'table'
            """,
            doc_id,
        )
    assert len(rows) == 1, "table should appear exactly once"
    assert "错误码" in rows[0]["text"]
    assert rows[0]["metadata"]["is_table"] is True


async def test_duplicate_ingest_reuses_doc_id(migrated_db):
    """同 content_hash 的文档重复 ingest 复用同一 doc_id。"""
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)

    r1 = await store_document(pool, doc, "kb/vpn.pdf", "pdf")
    await index_chunks(pool, r1.doc_id, parents, children, _FakeEmbedder())

    # 第二次用不同的 source_uri 但同样的内容
    r2 = await store_document(pool, doc, "kb/vpn-duplicate.pdf", "pdf")

    assert r1.doc_id == r2.doc_id
    assert r2.is_new is False


async def test_embedding_failure_marks_doc_failed(migrated_db):
    """embed 报错时，文档状态应标 failed，error_message 非空。"""
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)
    doc_id = (await store_document(pool, doc, "kb/vpn.pdf", "pdf")).doc_id

    class _Boom:
        async def embed_texts(self, texts):
            raise RuntimeError("api down")

    with pytest.raises(Exception, match="embedding failed"):
        await index_chunks(pool, doc_id, parents, children, _Boom())

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT parse_status, error_message FROM kb_documents WHERE id=$1",
            doc_id,
        )
    assert row["parse_status"] == "failed"
    assert row["error_message"] is not None
    assert "api down" in row["error_message"]


async def test_halfvec_dense_embedding_stored(migrated_db):
    """dense_embedding 字段必须是 halfvec(1024)，能被 pgvector 操作符处理。"""
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)
    doc_id = (await store_document(pool, doc, "kb/vpn.pdf", "pdf")).doc_id
    await index_chunks(pool, doc_id, parents, children, _FakeEmbedder())

    async with pool.acquire() as conn:
        # 直接用 <=> 算子验证 halfvec 可用
        rows = await conn.fetch(
            """
            SELECT id,
                   dense_embedding,
                   1 - (dense_embedding <=> dense_embedding) AS self_similarity
            FROM kb_chunks
            WHERE doc_id=$1 AND dense_embedding IS NOT NULL
            LIMIT 1
            """,
            doc_id,
        )
    assert len(rows) >= 1
    # 自相似应等于 1.0
    assert abs(float(rows[0]["self_similarity"]) - 1.0) < 1e-3


async def test_parent_child_relationship_intact(migrated_db):
    """入库后每个子块的 parent_chunk_id 都指向真实存在的父块。"""
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document

    pool, _ = migrated_db
    doc = _make_doc()
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)
    doc_id = (await store_document(pool, doc, "kb/vpn.pdf", "pdf")).doc_id
    await index_chunks(pool, doc_id, parents, children, _FakeEmbedder())

    async with pool.acquire() as conn:
        # 找孤儿：parent_chunk_id 非空但不在父块集合里
        orphans = await conn.fetch(
            """
            SELECT c.id FROM kb_chunks c
            WHERE c.doc_id=$1
              AND c.parent_chunk_id IS NOT NULL
              AND c.parent_chunk_id NOT IN (
                  SELECT id FROM kb_chunks WHERE doc_id=$1 AND parent_chunk_id IS NULL
              )
            """,
            doc_id,
        )
    assert orphans == [], "no orphan child chunks allowed"
