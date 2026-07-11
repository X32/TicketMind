"""文档块入库。

流水线：
  NormalizedDocument + (parents, children)
    → 计算 content_hash
    → INSERT kb_documents (ON CONFLICT 复用)
    → 事务 A：插父块拿 UUID，建 ordinal→id 映射
    → 批量 embed 子块文本
    → 事务 B：批量 INSERT kb_chunks（含 dense_embedding + parent_chunk_id）
    → UPDATE kb_documents.parse_status='ready'

幂等保证：
  - content_hash 唯一约束：同文档重复入库不会创建新记录
  - 父子块表用 (doc_id, ordinal) 唯一约束：重复 INSERT 会冲突（Week 1 简化，
    假设同 doc_id 不重复 ingest；Week 2 改 INSERT ... ON CONFLICT DO UPDATE）
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import asyncpg

from app.core.errors import IndexingError
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider
from app.rag.chunking.parent_child import Chunk
from app.rag.parsing.base import NormalizedDocument

log = get_logger(__name__)


# ============ 辅助 ============

def _compute_content_hash(doc: NormalizedDocument) -> str:
    """对文档所有 block 做 SHA256。

    用 repr(block) 保证不同类型 TextBlock/TableBlock 哈希不同。
    """
    h = hashlib.sha256()
    h.update(doc.title.encode("utf-8"))
    for block in doc.blocks:
        h.update(repr(block).encode("utf-8"))
    return h.hexdigest()


def _to_halfvec_literal(vec: Any) -> str:
    """numpy array / list → '[v1,v2,...]' 字符串字面量。

    asyncpg 原生不支持 halfvec 类型，用字符串 + ::halfvec 类型转换。
    精度 6 位小数足够 cosine 相似度计算（halfvec 本身就是 16-bit float）。
    """
    import numpy as np
    arr = vec if isinstance(vec, np.ndarray) else __import__("numpy").asarray(vec)
    flat = arr.tolist()
    return "[" + ",".join(f"{x:.6f}" for x in flat) + "]"


def _jsonb(value: dict) -> str:
    """dict → JSONB 字符串（asyncpg 用 text 接收）。"""
    return json.dumps(value, ensure_ascii=False, default=str)


# ============ 主流程 ============

@dataclass
class StoreResult:
    doc_id: UUID
    is_new: bool


async def store_document(
    pool: asyncpg.Pool,
    doc: NormalizedDocument,
    source_uri: str,
    source_type: str,
    parser_name: str = "unstructured",
) -> StoreResult:
    """落 kb_documents，返回 (doc_id, is_new)。

    重复 content_hash → 复用已存在 doc_id，不重复 ingest。
    """
    digest = _compute_content_hash(doc)
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO kb_documents
                    (source_type, source_uri, title, content_hash, parser, parse_status)
                VALUES ($1, $2, $3, $4, $5, 'parsing')
                ON CONFLICT (content_hash) DO UPDATE
                    SET updated_at = now()
                RETURNING id, (xmax = 0) AS is_new
                """,
                source_type, source_uri, doc.title, digest, parser_name,
            )
    except asyncpg.PostgresError as e:
        raise IndexingError(f"store_document failed: {e}") from e

    return StoreResult(doc_id=row["id"], is_new=row["is_new"])


async def index_chunks(
    pool: asyncpg.Pool,
    doc_id: UUID,
    parents: list[Chunk],
    children: list[Chunk],
    embedder: EmbeddingProvider,
) -> int:
    """embed 子块并入库。返回入库子块数。

    流程：
      1. 事务 A：插父块（按 ordinal 排序），返回 ordinal → UUID 映射
      2. 批量 embed 子块文本（embedder 内部并发 + 重试）
      3. 事务 B：批量 INSERT 子块，带 dense_embedding + parent_chunk_id
      4. UPDATE kb_documents.parse_status='ready'
    """
    if not children:
        log.warning("no_chunks_to_index", doc_id=str(doc_id))
        await _set_status(pool, doc_id, "ready", chunk_count=0)
        return 0

    # —— 步骤 1：父块入库拿 UUID
    try:
        parent_ordinal_to_id = await _insert_parents(pool, doc_id, parents)
    except asyncpg.PostgresError as e:
        await _set_status_safe(pool, doc_id, "failed", error=str(e))
        raise IndexingError(f"insert parents failed: {e}") from e

    # —— 步骤 2：embed 子块
    await _set_status(pool, doc_id, "embedding")
    try:
        texts = [c.text for c in children]
        embeddings = await embedder.embed_texts(texts)
    except Exception as e:
        await _set_status_safe(pool, doc_id, "failed", error=str(e))
        raise IndexingError(f"embedding failed: {e}") from e

    if len(embeddings) != len(children):
        await _set_status_safe(
            pool, doc_id, "failed",
            error=f"embedding count mismatch: in={len(children)} out={len(embeddings)}",
        )
        raise IndexingError(
            f"embedding count mismatch: in={len(children)} out={len(embeddings)}"
        )

    # —— 步骤 3：子块入库
    try:
        await _insert_children(pool, doc_id, children, embeddings, parent_ordinal_to_id)
    except asyncpg.PostgresError as e:
        await _set_status_safe(pool, doc_id, "failed", error=str(e))
        raise IndexingError(f"insert children failed: {e}") from e

    # —— 步骤 4：标完成
    await _set_status(pool, doc_id, "ready", chunk_count=len(children))
    log.info("index_done", doc_id=str(doc_id), indexed=len(children))
    return len(children)


async def _insert_parents(
    pool: asyncpg.Pool,
    doc_id: UUID,
    parents: list[Chunk],
) -> dict[int, UUID]:
    """事务 A：批量插父块，返回 ordinal → UUID 映射。"""
    mapping: dict[int, UUID] = {}
    if not parents:
        return mapping

    async with pool.acquire() as conn:
        async with conn.transaction():
            # 按 ordinal 排序保证顺序与父块序列一致
            for p in sorted(parents, key=lambda c: c.ordinal):
                row = await conn.fetchrow(
                    """
                    INSERT INTO kb_chunks
                        (doc_id, parent_chunk_id, ordinal, text, char_count, metadata)
                    VALUES ($1, NULL, $2, $3, $4, $5::jsonb)
                    RETURNING id
                    """,
                    doc_id, p.ordinal, p.text, len(p.text), _jsonb(p.metadata),
                )
                mapping[p.ordinal] = row["id"]
    return mapping


async def _insert_children(
    pool: asyncpg.Pool,
    doc_id: UUID,
    children: list[Chunk],
    embeddings: list,    # list[EmbeddingResult]
    parent_ordinal_to_id: dict[int, UUID],
) -> None:
    """事务 B：批量插子块。"""
    args = []
    for c, e in zip(children, embeddings):
        parent_id = parent_ordinal_to_id.get(c.parent_ordinal)
        if parent_id is None:
            raise IndexingError(
                f"child chunk parent_ordinal={c.parent_ordinal} not found in parent map"
            )
        args.append((
            doc_id,
            parent_id,
            c.ordinal,
            c.text,
            len(c.text),
            _jsonb(c.metadata),
            _to_halfvec_literal(e.dense),
        ))

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(
                """
                INSERT INTO kb_chunks
                    (doc_id, parent_chunk_id, ordinal, text, char_count, metadata, dense_embedding)
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::halfvec)
                """,
                args,
            )


# ============ 状态维护 ============

async def _set_status(
    pool: asyncpg.Pool,
    doc_id: UUID,
    status: str,
    chunk_count: int | None = None,
    error: str | None = None,
) -> None:
    """更新 kb_documents.parse_status。"""
    async with pool.acquire() as conn:
        if error is not None:
            await conn.execute(
                """
                UPDATE kb_documents
                SET parse_status=$2, error_message=$3, updated_at=now()
                WHERE id=$1
                """,
                doc_id, status, error[:500],
            )
        elif chunk_count is not None:
            await conn.execute(
                """
                UPDATE kb_documents
                SET parse_status=$2, chunk_count=$3, updated_at=now()
                WHERE id=$1
                """,
                doc_id, status, chunk_count,
            )
        else:
            await conn.execute(
                "UPDATE kb_documents SET parse_status=$2, updated_at=now() WHERE id=$1",
                doc_id, status,
            )


async def _set_status_safe(pool: asyncpg.Pool, doc_id: UUID, status: str, error: str) -> None:
    """_set_status 的容错版：自己失败不抛（避免污染主异常）。"""
    try:
        await _set_status(pool, doc_id, status, error=error)
    except Exception as inner:
        log.error(
            "set_status_also_failed", doc_id=str(doc_id), status=status, error=str(inner),
        )


async def mark_failed_by_doc_id(pool: asyncpg.Pool, doc_id: UUID, error: str) -> None:
    """供 worker 调用的失败标记入口。"""
    await _set_status(pool, doc_id, "failed", error=error)
