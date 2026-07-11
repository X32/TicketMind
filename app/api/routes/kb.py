"""KB 知识库 HTTP 路由（Week 1）。

3 个端点：
  POST   /v1/kb/documents          上传文档 → 异步摄入 → 202 + source_uri
  GET    /v1/kb/documents/{doc_id} 按 doc_id 查文档状态
  GET    /v1/kb/documents          按 source_uri 模糊查（list）
  POST   /v1/kb/search             检索测试（Week 1 dense-only）

设计：
  - 上传后立即返回，不阻塞等 ingest；doc_id 在 worker 里生成，客户端轮询 list 端点拿
  - 文件落地到 settings.upload_dir，路径含 uuid 防重名
  - source_type 用 Literal 限制 8 种取值（与 DB CHECK 约束一致）
  - 检索端点 log_to_db=False：API 是低 QPS 调试入口，日志由更上层 trace 统一处理
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.db import get_pool
from app.core.logging import get_logger
from app.rag.retrieval import retrieve_dense

log = get_logger(__name__)

router = APIRouter(prefix="/v1/kb", tags=["kb"])

SourceType = Literal[
    "pdf", "word", "excel", "ppt", "confluence", "web", "email", "text"
]


# ============ Schema ============

class DocumentResponse(BaseModel):
    """文档元数据 + 状态。"""
    id: UUID
    source_type: str
    source_uri: str
    title: str
    parse_status: str
    chunk_count: int
    error_message: str | None = None
    parser: str | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int


class UploadAcceptedResponse(BaseModel):
    """202 Accepted：任务已入队，客户端用 source_uri 轮询。"""
    source_uri: str
    saved_path: str
    status: str = "queued"
    message: str = "ingest task dispatched; poll GET /v1/kb/documents?source_uri=..."


class RetrievedItem(BaseModel):
    chunk_id: UUID
    doc_id: UUID
    parent_chunk_id: UUID | None = None
    text: str
    score: float
    parent_text: str | None = None
    metadata: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    top_k: int | None = Field(default=None, ge=1, le=500)
    final_k: int | None = Field(default=None, ge=1, le=100)


class SearchResponse(BaseModel):
    query: str
    top_k: int
    final_k: int
    items: list[RetrievedItem]
    latency_ms: int


# ============ 端点 ============

@router.post(
    "/documents",
    response_model=UploadAcceptedResponse,
    status_code=202,
    summary="上传文档并异步摄入",
)
async def upload_document(
    file: UploadFile = File(..., description="要上传的文档（pdf/word/excel/ppt/html/email/txt）"),
    source_type: SourceType = Form(default="text"),
    source_uri_override: str | None = Form(
        default=None,
        description="可选：覆盖默认 source_uri（默认用上传文件名）",
    ),
):
    """上传文件 → 落本地 → 推 Celery ingest 任务。

    返回 202 + source_uri。客户端用 `GET /documents?source_uri=...` 轮询 parse_status。
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="filename required")

    # 1. 落盘到 settings.upload_dir（filename 前加 uuid 防重名）
    save_dir = Path(settings.upload_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"{uuid.uuid4().hex}_{file.filename}"
    save_path = save_dir / saved_name

    try:
        with save_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"failed to save upload: {e}") from e
    finally:
        await file.close()

    source_uri = source_uri_override or file.filename

    # 2. 推 Celery 队列
    from app.workers.tasks.ingest_kb import ingest_document
    ingest_document.delay(str(save_path), source_type, source_uri)

    log.info(
        "upload_accepted",
        source_uri=source_uri,
        source_type=source_type,
        saved_path=str(save_path),
    )

    return UploadAcceptedResponse(
        source_uri=source_uri,
        saved_path=str(save_path),
    )


@router.get(
    "/documents/{doc_id}",
    response_model=DocumentResponse,
    summary="按 doc_id 查文档状态",
)
async def get_document(doc_id: UUID):
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, source_type, source_uri, title, parse_status,
                   chunk_count, error_message, parser
            FROM kb_documents WHERE id=$1
            """,
            doc_id,
        )
    if row is None:
        raise HTTPException(status_code=404, detail=f"document {doc_id} not found")
    return DocumentResponse(**dict(row))


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="按 source_uri 模糊查文档列表",
)
async def list_documents(
    source_uri: str | None = Query(default=None, description="精确匹配 source_uri"),
    parse_status: str | None = Query(default=None, description="按状态过滤"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """列表查询。至少传一个过滤条件（source_uri 或 parse_status）以防全表扫。"""
    if not source_uri and not parse_status:
        raise HTTPException(
            status_code=400,
            detail="must provide source_uri or parse_status filter",
        )

    pool = await get_pool()
    async with pool.acquire() as conn:
        # 用动态 WHERE 构建（参数化，无 SQL 注入风险）
        conditions = []
        params: list = []
        if source_uri:
            params.append(source_uri)
            conditions.append(f"source_uri = ${len(params)}")
        if parse_status:
            params.append(parse_status)
            conditions.append(f"parse_status = ${len(params)}")

        where_clause = " AND ".join(conditions)
        params.extend([limit, offset])

        rows = await conn.fetch(
            f"""
            SELECT id, source_type, source_uri, title, parse_status,
                   chunk_count, error_message, parser
            FROM kb_documents WHERE {where_clause}
            ORDER BY updated_at DESC
            LIMIT ${len(params) - 1} OFFSET ${len(params)}
            """,
            *params,
        )
        total = await conn.fetchval(
            f"SELECT count(*) FROM kb_documents WHERE {where_clause}",
            *params[:-2],
        )

    return DocumentListResponse(
        items=[DocumentResponse(**dict(r)) for r in rows],
        total=total if total is not None else 0,
    )


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="dense 检索测试（Week 1）",
)
async def search(req: SearchRequest):
    """Week 1 仅 dense cosine 检索。Week 2 升级为 hybrid + rerank。"""
    from app.providers.registry import get_embedding_provider

    pool = await get_pool()
    embedder = get_embedding_provider()

    # API 端关闭 retrieval_logs 写入：调试入口，QPS 低，trace 由 Langfuse 统一管
    items = await retrieve_dense(
        pool, req.query, embedder,
        top_k=req.top_k, final_k=req.final_k,
        log_to_db=False,
    )

    return SearchResponse(
        query=req.query,
        top_k=req.top_k or settings.retrieval_top_k,
        final_k=req.final_k or settings.retrieval_final_k,
        items=[
            RetrievedItem(
                chunk_id=i.chunk_id,
                doc_id=i.doc_id,
                parent_chunk_id=i.parent_chunk_id,
                text=i.text,
                score=round(i.score, 6),
                parent_text=i.parent_text,
                metadata=i.metadata,
            )
            for i in items
        ],
        latency_ms=0,  # retrieve_dense 内部已记录，这里 0 占位
    )
