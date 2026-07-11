"""TicketMind FastAPI 应用入口（Week 1）。

lifespan：
  startup → setup_logging + init_pool + (可选) provider warmup
  shutdown → close_pool + close_all_providers

路由：
  /v1/kb/*           知识库上传/查询/检索（app/api/routes/kb.py）
  /health            基础存活探针
  /health/ready      依赖（PG）就绪探针
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from pydantic import BaseModel

from app.api.routes import kb
from app.core.config import settings
from app.core.db import check_db, close_pool, init_pool
from app.core.logging import get_logger, setup_logging
from app.providers.registry import close_all_providers

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期：startup 初始化，shutdown 释放。"""
    setup_logging()
    log.info("app_starting", app_env=settings.app_env, log_level=settings.log_level)

    await init_pool()
    log.info("app_ready")

    try:
        yield
    finally:
        log.info("app_stopping")
        await close_all_providers()
        await close_pool()
        log.info("app_stopped")


app = FastAPI(
    title="TicketMind",
    version="0.1.0",
    description="Enterprise internal helpdesk multi-agent platform",
    lifespan=lifespan,
)

app.include_router(kb.router)


# ============ 健康检查 ============

class HealthResponse(BaseModel):
    status: str
    app_env: str
    version: str


class ReadinessResponse(BaseModel):
    status: str
    db: bool
    parser: str
    embedding_provider: str


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health():
    """存活探针：进程能响应 HTTP。"""
    return HealthResponse(status="ok", app_env=settings.app_env, version="0.1.0")


@app.get("/health/ready", response_model=ReadinessResponse, tags=["meta"])
async def readiness():
    """就绪探针：依赖（PG）可达 + provider 已初始化。"""
    db_ok = await check_db()
    parser = settings.parser
    provider = settings.emb_provider
    return ReadinessResponse(
        status="ready" if db_ok else "degraded",
        db=db_ok,
        parser=parser,
        embedding_provider=provider,
    )


@app.get("/", tags=["meta"])
async def root():
    """根路径：返回 API 入口列表。"""
    return {
        "name": "TicketMind",
        "version": "0.1.0",
        "docs": "/docs",
        "endpoints": {
            "upload": "POST /v1/kb/documents",
            "get_document": "GET /v1/kb/documents/{doc_id}",
            "list_documents": "GET /v1/kb/documents",
            "search": "POST /v1/kb/search",
            "health": "GET /health",
            "readiness": "GET /health/ready",
        },
    }
