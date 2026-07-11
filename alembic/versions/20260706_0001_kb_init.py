"""create kb_documents, kb_chunks, retrieval_logs + extensions

Revision ID: 0001_kb_init
Revises:
Create Date: 2026-07-06

Week 1 schema：
  - kb_documents: 文档元数据
  - kb_chunks: 文档块（父子块 + dense 向量 + HNSW 索引）
  - retrieval_logs: 检索调试日志（Week 2 后由 Langfuse 接管）
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_kb_init"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # —— 扩展
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    # —— kb_documents
    op.execute(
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
        """
    )
    op.execute("CREATE INDEX idx_kb_documents_status ON kb_documents(parse_status)")
    op.execute("CREATE INDEX idx_kb_documents_source_uri ON kb_documents(source_uri)")

    # —— kb_chunks
    op.execute(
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
        """
    )
    # HNSW 索引：halfvec_cosine_ops 是 pgvector 提供的操作符类
    # 参数 m=16 / ef_construction=64 是召回率与构建速度的平衡点（pgvector 官方推荐）
    op.execute(
        """
        CREATE INDEX idx_kb_chunks_dense ON kb_chunks
        USING hnsw (dense_embedding halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )
    op.execute("CREATE INDEX idx_kb_chunks_doc_ordinal ON kb_chunks(doc_id, ordinal)")
    op.execute(
        "CREATE INDEX idx_kb_chunks_parent ON kb_chunks(parent_chunk_id) "
        "WHERE parent_chunk_id IS NOT NULL"
    )

    # —— retrieval_logs
    op.execute(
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
        """
    )
    op.execute("CREATE INDEX idx_retrieval_logs_created ON retrieval_logs(created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS retrieval_logs")
    op.execute("DROP TABLE IF EXISTS kb_chunks")
    op.execute("DROP TABLE IF EXISTS kb_documents")
    # 注意：扩展可能被其他表使用，downgrade 不删除扩展
