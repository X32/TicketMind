"""KB 文档摄入 Celery 任务。

任务入口是同步的（Celery 不友好 asyncio），内部用 asyncio.run 跑全异步流水线。

流水线（_ingest_async）：
  parse → chunk → store_document → index_chunks → ready
                            ↓ 失败任何一步
                          failed

幂等：
  - 同 file_path 重复入队：store_document 走 content_hash ON CONFLICT 复用 doc_id
  - is_new=False 时跳过解析/分块/embed，直接返回已有 doc_id（节省配额）

状态机：
  pending（API 占位写入）→ parsing（store_document 时）→ embedding → ready
                          ↘ failed（任何异常 → mark_failed_by_doc_id）

测试：
  - _ingest_async 是 async 函数，可直连 mock pool/embedder 测；
  - ingest_document 是同步 wrapper，单测里 monkeypatch asyncio.run 跳过 Celery 上下文。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID

from celery import Task

from app.core.errors import IngestError, TicketMindError
from app.core.logging import get_logger
from app.rag.indexing import StoreResult, index_chunks, mark_failed_by_doc_id, store_document
from app.workers.celery_app import celery_app

log = get_logger(__name__)


# ============ Celery task 入口 ============

@celery_app.task(
    name="kb.ingest",
    bind=True,
    base=Task,
    autoretry_for=(TicketMindError,),
    retry_backoff=True,           # 指数退避：10s, 20s, 40s
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
)
def ingest_document(
    self: Task,
    file_path: str,
    source_type: str,
    source_uri: str | None = None,
) -> str:
    """异步摄入入口。

    Args:
        file_path: worker 本地文件路径（API 已下载到 data/uploads/）
        source_type: pdf/word/excel/ppt/confluence/web/email/text
        source_uri: 原始 URI（用于业务追溯，默认 = file_path）

    Returns:
        doc_id (UUID 字符串)
    """
    source_uri = source_uri or file_path
    try:
        doc_id = asyncio.run(_ingest_async(file_path, source_type, source_uri))
        return str(doc_id)
    except Exception as exc:
        log.exception("ingest_failed", file_path=file_path, source_uri=source_uri)
        # 失败标到 kb_documents（如果已经入库）
        # 注意：此时可能连 doc_id 都没有（如解析阶段就崩），_mark_failed_safe 会兜底
        try:
            asyncio.run(_mark_failed_safe(source_uri, str(exc)))
        except Exception as inner:
            log.error("mark_failed_also_failed", source_uri=source_uri, error=str(inner))
        # 抛出让 Celery 走 autoretry（如果是 TicketMindError）或 dead-letter
        raise


# ============ 异步实现（便于单测） ============

async def _ingest_async(file_path: str, source_type: str, source_uri: str) -> UUID:
    """异步摄入流水线。返回 doc_id。

    抛出 TicketMindError 子类时由上层 Celery autoretry；其他异常也会包装。
    """
    if not Path(file_path).exists():
        raise IngestError(f"file not found: {file_path}")

    # —— 延迟 import 避免单测期初始化全局 pool
    from app.core.db import get_pool
    from app.providers.registry import get_embedding_provider
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.parsing.factory import get_parser

    pool = await get_pool()
    parser = get_parser()
    embedder = get_embedding_provider()

    # 1. 解析（同步库，parser 内部用 asyncio.to_thread）
    try:
        doc = await parser.parse(file_path)
    except Exception as e:
        raise IngestError(f"parse failed: {e}") from e

    # 2. 分块
    parents, children = chunk_document(doc)

    # 3. store_document（落 kb_documents，状态 'parsing'，content_hash 去重）
    try:
        result = await store_document(pool, doc, source_uri, source_type, parser_name=parser.name)
    except Exception as e:
        raise IngestError(f"store_document failed: {e}") from e

    # 重复 ingest：content_hash 命中已存在记录 → 跳过解析/分块/embed
    if not result.is_new:
        log.info("ingest_skipped_duplicate", doc_id=str(result.doc_id), source_uri=source_uri)
        return result.doc_id

    # 4. embed + 入库（含状态机：parsing → embedding → ready/failed）
    try:
        await index_chunks(pool, result.doc_id, parents, children, embedder)
    except Exception:
        # index_chunks 内部已经把状态标成 failed 并抛 IndexingError
        log.error("index_chunks_failed", doc_id=str(result.doc_id))
        raise

    log.info("ingest_done", doc_id=str(result.doc_id), chunks=len(children))
    return result.doc_id


# ============ 工具：失败兜底 ============

async def _mark_failed_safe(source_uri: str, error_msg: str) -> None:
    """根据 source_uri 找最近的 pending/parsing 记录，标 failed。
    幂等：找不到也不抛。
    """
    from app.core.db import get_pool

    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id FROM kb_documents
            WHERE source_uri=$1 AND parse_status IN ('pending', 'parsing', 'embedding')
            ORDER BY updated_at DESC LIMIT 1
            """,
            source_uri,
        )
    if row is None:
        log.warning("mark_failed_no_target", source_uri=source_uri)
        return
    await mark_failed_by_doc_id(pool, row["id"], error_msg)


# ============ 同步 wrapper（供 API/CLI 直接调用，跳过 Celery） ============

def ingest_document_sync(file_path: str, source_type: str, source_uri: str | None = None) -> UUID:
    """同步摄入入口，绕过 Celery（适合 CLI 调试 / 单测）。

    与 ingest_document task 行为一致，只是不进 Redis 队列。
    """
    return asyncio.run(_ingest_async(file_path, source_type, source_uri or file_path))
