"""KB API 路由单测（FastAPI + httpx ASGITransporter，不启真实服务）。

mock 策略：
  - get_pool → FakePool（unit/_asyncpg_mock.py）
  - get_embedding_provider → _ConstEmbedder
  - ingest_document.delay → 捕获入参，不实际入队
"""
from __future__ import annotations

import io
from uuid import uuid4

import pytest

from tests.unit._asyncpg_mock import FakePool, _make_chunk_row, _row


# ============ fixtures ============

@pytest.fixture
def fake_pool():
    return FakePool()


@pytest.fixture
def captured_ingest_args(monkeypatch):
    """捕获 ingest_document.delay 的调用参数。"""
    captured: list[dict] = []

    def fake_delay(*args, **kwargs):
        captured.append({"args": args, "kwargs": kwargs})
        # 模拟 Celery AsyncResult 的 .id
        class _FakeAsyncResult:
            id = uuid4().hex
        return _FakeAsyncResult()

    import app.workers.tasks.ingest_kb as task_mod
    monkeypatch.setattr(task_mod.ingest_document, "delay", fake_delay)
    return captured


@pytest.fixture
def patched_pool(monkeypatch, fake_pool):
    """把 app.core.db.get_pool 替换成 fake_pool。"""
    async def fake_get_pool():
        return fake_pool
    monkeypatch.setattr("app.api.routes.kb.get_pool", _import_get_pool())
    # 上面写法不对，下面用模块路径 patch
    import app.api.routes.kb as kb_mod
    monkeypatch.setattr(kb_mod, "get_pool", _async_pool(fake_pool))
    return fake_pool


def _async_pool(pool):
    async def _getter():
        return pool
    return _getter


def _import_get_pool():
    # 兼容老引用（占位）
    return None


@pytest.fixture
def patched_embedder(monkeypatch):
    """检索端点 mock embedding provider。"""
    from app.providers.base import EmbeddingResult
    import numpy as np

    class _ConstEmbedder:
        model_name = "mock-test"
        dim = 8
        async def embed_one(self, text):
            return EmbeddingResult(dense=np.zeros(8, dtype=np.float32), model="mock", dim=8)
        async def embed_texts(self, texts):
            return [await self.embed_one(t) for t in texts]

    embedder = _ConstEmbedder()
    import app.providers.registry as reg_mod
    monkeypatch.setattr(reg_mod, "get_embedding_provider", lambda: embedder)
    return embedder


# ============ /health ============

async def test_health_endpoint(patched_pool):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_env"] in {"dev", "staging", "prod"}


async def test_root_endpoint(patched_pool):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "TicketMind"
    assert "endpoints" in body


# ============ POST /documents ============

async def test_upload_document_accepted(patched_pool, captured_ingest_args, tmp_path, monkeypatch):
    """上传文件 → 202 + source_uri + 任务入队。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    # 重定向 upload_dir 到临时目录
    from app.core.config import settings
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))

    file_content = b"hello world"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/kb/documents",
            files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
            data={"source_type": "text"},
        )

    assert resp.status_code == 202
    body = resp.json()
    assert body["source_uri"] == "test.txt"
    assert body["status"] == "queued"
    assert "saved_path" in body

    # 验证 Celery 任务入队
    assert len(captured_ingest_args) == 1
    args = captured_ingest_args[0]["args"]
    assert args[1] == "text"           # source_type
    assert args[2] == "test.txt"        # source_uri

    # 文件落地了
    saved_path = body["saved_path"]
    import os
    assert os.path.exists(saved_path)


async def test_upload_rejects_missing_filename(patched_pool, captured_ingest_args, tmp_path, monkeypatch):
    """没有 filename → 400（FastAPI 自动处理，但我们要验证）。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    from app.core.config import settings
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/kb/documents",
            files={"file": ("", io.BytesIO(b"x"), "text/plain")},
            data={"source_type": "text"},
        )
    # FastAPI 对空 filename 抛 422（Pydantic 验证）
    assert resp.status_code in {400, 422}
    assert len(captured_ingest_args) == 0


async def test_upload_invalid_source_type(patched_pool, captured_ingest_args, tmp_path, monkeypatch):
    """source_type 不在白名单 → 422。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    from app.core.config import settings
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/kb/documents",
            files={"file": ("x.txt", io.BytesIO(b"x"), "text/plain")},
            data={"source_type": "unknown_type"},
        )
    assert resp.status_code == 422
    assert len(captured_ingest_args) == 0


# ============ GET /documents/{doc_id} ============

async def test_get_document_found(patched_pool):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    doc_id = uuid4()
    patched_pool.conn.responses["SELECT id, source_type"] = _row(
        id=doc_id,
        source_type="text",
        source_uri="x.txt",
        title="x",
        parse_status="ready",
        chunk_count=5,
        error_message=None,
        parser="mock",
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get(f"/v1/kb/documents/{doc_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == str(doc_id)
    assert body["parse_status"] == "ready"
    assert body["chunk_count"] == 5


async def test_get_document_not_found(patched_pool):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    patched_pool.conn.responses["SELECT id, source_type"] = None  # fetchrow 返回 None

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get(f"/v1/kb/documents/{uuid4()}")

    assert resp.status_code == 404


# ============ GET /documents ============

async def test_list_documents_requires_filter(patched_pool):
    """不传 source_uri / parse_status → 400。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/v1/kb/documents")
    assert resp.status_code == 400


async def test_list_documents_by_source_uri(patched_pool):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    patched_pool.conn.responses["SELECT id, source_type"] = [
        _row(id=uuid4(), source_type="text", source_uri="x.txt",
             title="x", parse_status="ready", chunk_count=3,
             error_message=None, parser="mock"),
    ]
    patched_pool.conn.responses["SELECT count(*)"] = 1

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/v1/kb/documents", params={"source_uri": "x.txt"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert len(body["items"]) == 1


# ============ POST /search ============

async def test_search_returns_items(patched_pool, patched_embedder):
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    doc_id = uuid4()
    patched_pool.conn.responses["SELECT id, doc_id"] = [
        _make_chunk_row(
            chunk_id=uuid4(), doc_id=doc_id, parent_id=None,
            text="匹配的子块", score=0.92, metadata={"kind": "text"},
        ),
    ]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/kb/search",
            json={"query": "测试查询", "top_k": 10, "final_k": 5},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "测试查询"
    assert len(body["items"]) == 1
    assert body["items"][0]["text"] == "匹配的子块"


async def test_search_rejects_empty_query(patched_pool, patched_embedder):
    """空 query → 422。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/v1/kb/search", json={"query": ""})

    assert resp.status_code == 422


async def test_search_rejects_invalid_top_k(patched_pool, patched_embedder):
    """top_k <= 0 → 422。"""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/v1/kb/search", json={"query": "x", "top_k": 0})

    assert resp.status_code == 422
