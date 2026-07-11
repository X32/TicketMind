"""Parser 工厂。

按 settings.parser 分发到具体实现。复用单例（parser 无状态，进程内共享一份即可）。
"""
from __future__ import annotations

from functools import lru_cache

from app.core.config import settings
from app.core.errors import ConfigError
from app.core.logging import get_logger

from .base import Parser

log = get_logger(__name__)

_VALID_PARSERS = {"unstructured", "docling", "mock"}


@lru_cache(maxsize=1)
def get_parser() -> Parser:
    """按 settings.parser 实例化解析器。

    单例缓存：进程内复用。测试用 get_parser.cache_clear() 重置。
    """
    name = settings.parser
    if name not in _VALID_PARSERS:
        raise ConfigError(
            f"PARSER={name!r} is invalid; expected one of {_VALID_PARSERS}. "
            "Settings validator should have caught this."
        )
    log.info("parser_initializing", parser=name)

    if name == "unstructured":
        from .unstructured_parser import UnstructuredParser
        parser = UnstructuredParser()
    elif name == "docling":
        from .docling_parser import DoclingParser
        parser = DoclingParser()
    elif name == "mock":
        from .mock_parser import MockParser
        parser = MockParser()
    else:
        raise ConfigError(f"unhandled parser: {name!r}")

    log.info("parser_ready", parser=name)
    return parser


def reset_parser() -> None:
    """测试用：清空单例缓存。"""
    get_parser.cache_clear()
