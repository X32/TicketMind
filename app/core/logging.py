"""结构化日志（structlog）。

dev 环境用 ConsoleRenderer（彩色可读），prod 用 JSONRenderer（便于 ELK / Langfuse 解析）。
所有模块统一通过 get_logger(__name__) 拿 logger。
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from app.core.config import settings


def setup_logging() -> None:
    """初始化 structlog 与 stdlib logging 的桥接。

    幂等：重复调用不会有副作用（structlog.configure 会覆盖旧配置）。
    """
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # stdlib root logger：所有第三方库（uvicorn / celery / asyncpg）的日志都走这里
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
        force=True,    # 覆盖 uvicorn/celery 自带的配置
    )

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=False)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        timestamper,
    ]

    if settings.is_dev:
        # 开发期：彩色控制台、可读性优先
        renderer = structlog.dev.ConsoleRenderer(colors=True)
    else:
        # 生产期：单行 JSON，便于日志聚合
        renderer = structlog.processors.JSONRenderer(ensure_ascii=False)

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> Any:
    """获取一个绑定了模块名的 structlog logger。

    用法：
        log = get_logger(__name__)
        log.info("kb_indexed", doc_id=str(doc_id), chunks=count)
        log.error("embedding_failed", model=model, error=str(e))
    """
    return structlog.get_logger(name) if name else structlog.get_logger()


def bind(**kwargs: Any) -> None:
    """把上下文变量绑定到当前任务（如 ticket_id / request_id）。
    所有后续 log 都会带上这些字段，直到 clear_bindings()。
    """
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_bindings() -> None:
    structlog.contextvars.clear_contextvars()
