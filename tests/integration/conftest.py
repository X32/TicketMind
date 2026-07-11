"""集成测 fixture：用 testcontainers 起 pgvector/pg16 容器。

设计：
  - session 级别共用一个容器（启动 ~3s），加速多测试
  - 每个测试用唯一 schema（或前缀）隔离，跑完清理
  - 容器不可用（无 docker）时所有测试自动 skip
"""
from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import asyncio
import pytest
import pytest_asyncio


def _docker_available() -> bool:
    """docker CLI 存在且 daemon 在跑（ping docker info）才算可用。"""
    import shutil
    import subprocess
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            check=True,
            capture_output=True,
            timeout=5,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


def pytest_collection_modifyitems(config, items):
    """docker daemon 不可达时，自动 skip 集成测（避免 testcontainers 在 fixture 启动时报 ERROR）。
    只处理 integration 目录下的 items，避免影响 unit tests。"""
    if not _docker_available():
        skip_marker = pytest.mark.skip(reason="docker daemon not available; integration tests require testcontainers")
        for item in items:
            if "integration" in str(item.fspath):
                item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def pg_container():
    """启动 pgvector/pg16 容器，返回容器实例与连接 DSN。"""
    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError:
        pytest.skip("testcontainers not installed")

    # testcontainers 官方镜像没有 pgvector，需要指定 pgvector/pgvector
    container = PostgresContainer(
        image="pgvector/pgvector:pg16",
        username="ticketmind",
        password="ticketmind_dev",
        dbname="ticketmind",
    )
    container.start()
    yield container
    container.stop()


@pytest.fixture(scope="session")
def pg_dsn(pg_container) -> str:
    """返回 SQLAlchemy/asyncpg 通用格式 DSN：postgresql://user:pass@host:port/db。"""
    raw = pg_container.get_connection_url()
    # testcontainers 默认返回 sqlalchemy 格式 postgresql+psycopg://...
    # 转 asyncpg 通用格式
    if "+psycopg" in raw:
        raw = raw.replace("+psycopg", "")
    if "+asyncpg" in raw:
        raw = raw.replace("+asyncpg", "")
    return raw


@pytest_asyncio.fixture
async def migrated_db(pg_dsn) -> AsyncIterator[tuple]:
    """每个测试函数启动前：①建新 schema ②跑迁移 ③yield (pool, schema_name)。

    用 schema 隔离替代清表，避免跨测试污染且速度快。
    """
    import asyncpg

    schema_name = f"test_{uuid.uuid4().hex[:8]}"
    admin_dsn = pg_dsn

    # 用 admin 连接建 schema
    admin_conn = await asyncpg.connect(admin_dsn)
    try:
        await admin_conn.execute(f"CREATE SCHEMA {schema_name}")
        # 把扩展建在 schema 里（vector / pg_trgm）
        await admin_conn.execute(f"SET search_path TO {schema_name}")
        await admin_conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await admin_conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    finally:
        await admin_conn.close()

    # 跑迁移文件（直接执行 raw SQL，避免 alembic 依赖）
    migration_path = Path(__file__).parent.parent.parent / "alembic" / "versions" / "20260706_0001_kb_init.py"
    # 从迁移模块读出 SQL：通过 import 加载并调用 upgrade() 的等价操作
    # 但 alembic op.execute 需要上下文。简化：直接维护一份 SQL 副本。
    # 真实环境用 alembic upgrade head；测试环境用内嵌 SQL 保证速度。
    pool = await asyncpg.create_pool(
        dsn=admin_dsn,
        min_size=1,
        max_size=4,
        command_timeout=10,
        server_settings={"search_path": schema_name},
    )
    try:
        await _run_schema_sql(pool)
        yield pool, schema_name
    finally:
        await pool.close()
        # 清理 schema
        cleanup = await asyncpg.connect(admin_dsn)
        try:
            await cleanup.execute(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE")
        finally:
            await cleanup.close()


async def _run_schema_sql(pool) -> None:
    """执行 Week 1 初始 schema（与 alembic/versions/20260706_0001_kb_init.py 同步）。"""
    statements = [
        # kb_documents
        """
        CREATE TABLE kb_documents (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            source_type     TEXT NOT NULL CHECK (source_type IN
                                ('pdf','word','excel','ppt','confluence','web','email','text')),
            source_uri      TEXT NOT NULL,
            title           TEXT NOT NULL,
            content_hash    TEXT NOT NULL,
            parser          TEXT NOT NULL DEFAULT 'unstructured',
            parse_status    TEXT NOT NULL DEFAULT 'pending'
                            CHECK (parse_status IN
                                ('pending','parsing','chunking','embedding','ready','failed')),
            chunk_count     INT NOT NULL DEFAULT 0,
            error_message   TEXT,
            metadata        JSONB NOT NULL DEFAULT '{}',
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(content_hash)
        )
        """,
        "CREATE INDEX idx_kb_documents_status ON kb_documents(parse_status)",
        "CREATE INDEX idx_kb_documents_source_uri ON kb_documents(source_uri)",
        # kb_chunks
        """
        CREATE TABLE kb_chunks (
            id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            doc_id            UUID NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
            parent_chunk_id   UUID REFERENCES kb_chunks(id) ON DELETE CASCADE,
            ordinal           INT NOT NULL,
            text              TEXT NOT NULL,
            char_count        INT NOT NULL,
            dense_embedding   halfvec(1024),
            metadata          JSONB NOT NULL DEFAULT '{}',
            created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(doc_id, ordinal)
        )
        """,
        """
        CREATE INDEX idx_kb_chunks_dense ON kb_chunks
        USING hnsw (dense_embedding halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """,
        "CREATE INDEX idx_kb_chunks_doc_ordinal ON kb_chunks(doc_id, ordinal)",
        "CREATE INDEX idx_kb_chunks_parent ON kb_chunks(parent_chunk_id) WHERE parent_chunk_id IS NOT NULL",
        # retrieval_logs
        """
        CREATE TABLE retrieval_logs (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            query           TEXT NOT NULL,
            top_k           INT NOT NULL,
            retrieved_ids   UUID[] NOT NULL,
            scores          FLOAT[] NOT NULL,
            latency_ms      INT NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        "CREATE INDEX idx_retrieval_logs_created ON retrieval_logs(created_at)",
    ]
    async with pool.acquire() as conn:
        async with conn.transaction():
            for s in statements:
                await conn.execute(s)
