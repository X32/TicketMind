"""Alembic 环境配置。

DSN 解析逻辑：
  - 应用运行时（asyncpg）使用 POSTGRES_DSN，格式：postgresql://user:pass@host:port/db
  - Alembic 迁移（同步 SQLAlchemy + psycopg3）需要 postgresql+psycopg:// 前缀
  - 这里做一次透明转换，使 .env 一处配置即可。
"""
from __future__ import annotations

import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def _resolve_dsn() -> str:
    """从环境变量读 DSN，转成 SQLAlchemy 同步驱动格式。

    优先级：POSTGRES_DSN > ALEMBIC_DATABASE_URL > 默认本地
    """
    dsn = (
        os.getenv("POSTGRES_DSN")
        or os.getenv("ALEMBIC_DATABASE_URL")
        or "postgresql://ticketmind:ticketmind_dev@localhost:5432/ticketmind"
    )
    # asyncpg 用 postgresql://，psycopg3 需要 postgresql+psycopg://
    if dsn.startswith("postgresql+asyncpg://"):
        dsn = dsn.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
    elif dsn.startswith("postgresql://"):
        dsn = dsn.replace("postgresql://", "postgresql+psycopg://", 1)
    return dsn


config.set_main_option("sqlalchemy.url", _resolve_dsn())

# Week 1：无 SQLAlchemy 模型，target_metadata 留空，全部用 raw SQL/op.* 写迁移
target_metadata = None


def run_migrations_offline() -> None:
    """离线模式：生成 SQL 脚本不连库。"""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=False,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连库执行。"""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=False,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
