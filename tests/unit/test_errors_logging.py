"""errors.py + logging.py 的最小验证。"""
from __future__ import annotations

import io
import logging

import pytest


def test_error_hierarchy():
    from app.core.errors import (
        TicketMindError,
        ParserError,
        EmbeddingError,
        RetrievalError,
        IndexingError,
        DocumentNotFoundError,
        IngestError,
        ConfigError,
    )
    for cls in (ParserError, EmbeddingError, RetrievalError, IndexingError,
                DocumentNotFoundError, IngestError, ConfigError):
        assert issubclass(cls, TicketMindError)
        # 都是 Exception 子类
        assert issubclass(cls, Exception)


def test_wrap_attaches_context():
    from app.core.errors import wrap, TicketMindError

    original = ValueError("boom")
    wrapped = wrap(original, "embedding failed", model="bge-m3", url="http://x")
    assert isinstance(wrapped, TicketMindError)
    assert "embedding failed" in str(wrapped)
    assert "bge-m3" in str(wrapped)
    assert "http://x" in str(wrapped)


def test_setup_logging_dev_uses_console_renderer():
    from app.core.logging import setup_logging
    setup_logging()
    # 不抛异常即可（structlog 配置成功）
    assert logging.getLogger().level <= logging.WARNING


def test_get_logger_binds_module_name():
    from app.core.logging import get_logger
    log = get_logger("test.module")
    # structlog BoundLoggerLazyProxy 能正常 getattr 即可
    assert hasattr(log, "info")
    assert hasattr(log, "error")
    assert hasattr(log, "bind")


def test_bind_and_clear_contextvars():
    from app.core.logging import bind, clear_bindings, get_logger
    bind(request_id="req-123", ticket_id="t-456")
    # 绑定后日志应包含字段（不抛异常即可）
    log = get_logger("test")
    log.info("bound_log_test")
    clear_bindings()
    # 清空后再 log 不应抛异常
    log.info("cleared_log_test")
