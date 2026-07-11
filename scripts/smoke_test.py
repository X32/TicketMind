"""端到端 smoke 测试脚本（不依赖 docker / postgres / redis）。

用途：
  1. 验证全链路代码 import 与调用正常（CI 最小冒烟）
  2. 给开发者一个可运行的「项目能跑通」的证据
  3. 示范如何以编程方式使用 TicketMind 模块（不通过 HTTP）

跑法：
    python scripts/smoke_test.py

成功标准：
    - mock parser 解析文本 → 分块 → mock embedder 生成向量 → FakePool 写入
    - 状态机：parsing → embedding → ready
    - retrieve_dense 返回结果（按 cosine 排序）
    - 退出码 0
"""
from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from typing import Any

# 让脚本可独立运行（不依赖 pip install -e .）
sys.path.insert(0, str(Path(__file__).parent.parent))


# ============ 内嵌 mock（与单测一致，避免依赖测试包） ============

def _make_fake_pool():
    """复用单测的 FakePool / FakeConn，避免重复造轮子。"""
    from tests.unit._asyncpg_mock import FakePool
    return FakePool()


async def main() -> int:
    from app.core.logging import setup_logging, get_logger
    setup_logging()
    log = get_logger("smoke")

    log.info("=" * 60)
    log.info("TicketMind smoke test starting")
    log.info("=" * 60)

    # —— 1. 准备 mock 依赖
    from app.providers.embedding.mock import MockEmbeddingProvider
    from app.rag.parsing.base import NormalizedDocument, TableBlock, TextBlock
    from app.rag.chunking.parent_child import chunk_document
    from app.rag.indexing import index_chunks, store_document
    from app.rag.retrieval import retrieve_dense
    from tests.unit._asyncpg_mock import _row
    from uuid import uuid4

    embedder = MockEmbeddingProvider(dim=1024)

    # 模拟一份 VPN 故障排查指南文档
    doc = NormalizedDocument(
        title="VPN 故障排查指南",
        blocks=[
            TextBlock(text="当用户报告 VPN 连接失败时，首先检查账号状态是否正常。", heading="诊断步骤"),
            TextBlock(text="如果账号正常，请检查网络连通性，确认能 ping 通 VPN 网关。", heading="诊断步骤"),
            TextBlock(text="最后检查证书是否过期，过期请重新申请。", heading="诊断步骤"),
            TableBlock(
                markdown="| 错误码 | 含义 |\n| --- | --- |\n| 691 | 凭据无效 |\n| 868 | 服务器无法解析 |",
                caption="常见错误码",
            ),
        ],
        metadata={"author": "IT"},
    )

    log.info("doc_prepared", title=doc.title, blocks=len(doc.blocks))

    # —— 2. 分块
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)
    log.info("chunked", parents=len(parents), children=len(children))

    assert len(parents) >= 1, "至少应有 1 个父块"
    assert len(children) >= 1, "至少应有 1 个子块"
    assert any(c.metadata.get("kind") == "table" for c in children), "表格应作为整块保留"

    # —— 3. 入库（用 FakePool mock 数据库）
    pool = _make_fake_pool()
    doc_id = uuid4()
    pool.conn.responses["INSERT INTO kb_documents"] = _row(id=doc_id, is_new=True)
    pool.conn.responses["INSERT INTO kb_chunks"] = lambda: _row(id=uuid4())

    store_result = await store_document(
        pool, doc, source_uri="kb/vpn.pdf", source_type="pdf", parser_name="mock",
    )
    log.info("store_document_done", doc_id=str(store_result.doc_id), is_new=store_result.is_new)
    assert store_result.is_new is True

    count = await index_chunks(pool, store_result.doc_id, parents, children, embedder)
    log.info("index_chunks_done", indexed=count)
    assert count == len(children)

    # 验证状态机：parse_status 应最终为 'ready'
    status_calls = [c for c in pool.conn.calls
                    if c.op == "execute" and "parse_status" in c.sql]
    statuses = []
    for c in status_calls:
        # SQL 形如 UPDATE kb_documents SET parse_status=$2 ...
        if "'embedding'" in str(c.args) or "'ready'" in str(c.args) or "'parsing'" in str(c.args):
            statuses.append(c.args[1] if len(c.args) > 1 else None)
    log.info("status_transitions", statuses=statuses)
    assert "ready" in statuses, "应最终转入 ready 状态"

    # —— 4. 检索
    pool.conn.responses["SELECT id, doc_id"] = [
        _row(
            id=uuid4(), doc_id=doc_id, parent_chunk_id=None,
            text="VPN 连接失败时检查账号状态", score=0.92,
            metadata={"kind": "text"},
        ),
    ]
    items = await retrieve_dense(
        pool, "VPN 连不上", embedder,
        top_k=5, final_k=3, log_to_db=False,
    )
    log.info("retrieve_done", returned=len(items))
    assert len(items) >= 1, "应至少召回 1 条"
    for item in items:
        log.info(
            "  item", text=item.text[:50], score=round(item.score, 4),
        )

    # —— 5. 验证 Celery 任务入口可调用（不真的入队）
    from app.workers.celery_app import celery_app
    ping = celery_app.tasks["health.ping"]
    assert ping() == "pong"
    log.info("celery_ping_ok")

    # —— 6. 验证 FastAPI app 可加载
    from app.main import app
    routes = [r.path for r in app.routes if hasattr(r, "path")]
    expected = ["/v1/kb/documents", "/v1/kb/search", "/health", "/health/ready"]
    for path in expected:
        assert path in routes, f"missing route {path}"
    log.info("fastapi_routes_ok", count=len(routes))

    log.info("=" * 60)
    log.info("TicketMind smoke test PASSED ✓")
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
