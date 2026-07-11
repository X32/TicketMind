"""Dense 检索（Week 1）。

流程：
  query → embed → SELECT top_k chunks by cosine distance
       → 截断 final_k（Week 2 换 Reranker）
       → 批量查父块文本
       → 写 retrieval_logs
       → 返回 RetrievedChunk 列表

Week 2 替换点：
  ① 单路 dense → retrieve_dense + retrieve_sparse + rrf_fuse
  ② "top_k 截 final_k" → reranker.rerank(query, candidates, top_n=final_k)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import asyncpg

from app.core.config import settings
from app.core.errors import RetrievalError
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider
from app.rag.indexing import _to_halfvec_literal

log = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """检索结果项。

    Attributes:
        chunk_id: 子块 UUID
        doc_id: 所属文档 UUID
        parent_chunk_id: 父块 UUID（可能为 None，如表格自身作子块时）
        text: 子块文本
        score: cosine 相似度 [0, 1]，越大越相似
        metadata: 子块元数据
        parent_text: 还原后的父块文本（None 表示无父块或未找到）
    """
    chunk_id: UUID
    doc_id: UUID
    parent_chunk_id: UUID | None
    text: str
    score: float
    metadata: dict
    parent_text: str | None


async def retrieve_dense(
    pool: asyncpg.Pool,
    query: str,
    embedder: EmbeddingProvider,
    top_k: int | None = None,
    final_k: int | None = None,
    log_to_db: bool = True,
) -> list[RetrievedChunk]:
    """Week 1 dense 检索：cosine 相似度 + 父子块还原。

    Args:
        pool: asyncpg 连接池
        query: 用户查询文本
        embedder: embedding provider 实例
        top_k: 召回数（None 用 settings.retrieval_top_k）
        final_k: 最终返回数（None 用 settings.retrieval_final_k）
        log_to_db: 是否写 retrieval_logs 表（测试可关闭）

    Returns:
        RetrievedChunk 列表，按 score 降序，长度 ≤ final_k
    """
    top_k = top_k or settings.retrieval_top_k
    final_k = final_k or settings.retrieval_final_k
    t0 = time.perf_counter()

    try:
        q_emb = await embedder.embed_one(query)
    except Exception as e:
        raise RetrievalError(f"query embedding failed: {e}") from e

    q_literal = _to_halfvec_literal(q_emb.dense)

    try:
        async with pool.acquire() as conn:
            # —— pgvector cosine: 1 - (vec <=> query)
            # <=> 返回 cosine 距离 [0, 2]，越小越相似
            rows = await conn.fetch(
                """
                SELECT id, doc_id, parent_chunk_id, text, metadata,
                       1 - (dense_embedding <=> $1::halfvec) AS score
                FROM kb_chunks
                WHERE dense_embedding IS NOT NULL
                ORDER BY dense_embedding <=> $1::halfvec
                LIMIT $2
                """,
                q_literal, top_k,
            )

            # top_k → final_k（Week 2 这里换 Reranker）
            rows = sorted(rows, key=lambda r: r["score"], reverse=True)[:final_k]

            # —— 父子块还原：批量查父块文本
            parent_map = await _fetch_parent_texts(conn, rows)
    except asyncpg.PostgresError as e:
        raise RetrievalError(f"retrieve_dense query failed: {e}") from e

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    items = [
        RetrievedChunk(
            chunk_id=r["id"],
            doc_id=r["doc_id"],
            parent_chunk_id=r["parent_chunk_id"],
            text=r["text"],
            score=float(r["score"]),
            metadata=r["metadata"] or {},
            parent_text=parent_map.get(r["parent_chunk_id"]),
        )
        for r in rows
    ]

    log.info(
        "retrieve_done",
        query_len=len(query),
        top_k=top_k,
        final_k=final_k,
        returned=len(items),
        latency_ms=elapsed_ms,
    )

    if log_to_db:
        await _log_retrieval_safe(pool, query, top_k, items, elapsed_ms)

    return items


async def _fetch_parent_texts(
    conn: asyncpg.Connection,
    rows: list[asyncpg.Record],
) -> dict[UUID, str]:
    """批量查询父块文本，返回 {parent_id: text}。"""
    parent_ids = list({
        r["parent_chunk_id"] for r in rows
        if r["parent_chunk_id"] is not None
    })
    if not parent_ids:
        return {}

    parents = await conn.fetch(
        "SELECT id, text FROM kb_chunks WHERE id = ANY($1::uuid[])",
        parent_ids,
    )
    return {p["id"]: p["text"] for p in parents}


async def _log_retrieval_safe(
    pool: asyncpg.Pool,
    query: str,
    top_k: int,
    items: list[RetrievedChunk],
    latency_ms: int,
) -> None:
    """写 retrieval_logs 表。失败只 warn，不影响主流程。"""
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO retrieval_logs (query, top_k, retrieved_ids, scores, latency_ms)
                VALUES ($1, $2, $3::uuid[], $4::float[], $5)
                """,
                query, top_k,
                [i.chunk_id for i in items],
                [i.score for i in items],
                latency_ms,
            )
    except Exception as e:
        log.warning("retrieval_log_failed", error=str(e))
