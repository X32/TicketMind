"""Parsing factory 单元测试。"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_factory():
    from app.rag.parsing.factory import get_parser
    get_parser.cache_clear()
    yield
    get_parser.cache_clear()


def test_returns_mock_parser_when_configured():
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="mock")
    parser = factory.get_parser()
    from app.rag.parsing.mock_parser import MockParser
    assert isinstance(parser, MockParser)


def test_returns_unstructured_parser_when_configured():
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="unstructured")
    parser = factory.get_parser()
    from app.rag.parsing.unstructured_parser import UnstructuredParser
    assert isinstance(parser, UnstructuredParser)


def test_returns_docling_stub_when_configured():
    """docling 当前是 stub，但 factory 应能正常实例化（parse 时才抛错）。"""
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="docling")
    parser = factory.get_parser()
    from app.rag.parsing.docling_parser import DoclingParser
    assert isinstance(parser, DoclingParser)


def test_singleton_returns_same_instance():
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="mock")
    a = factory.get_parser()
    b = factory.get_parser()
    assert a is b


def test_cache_clear_forces_reinit():
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="mock")
    a = factory.get_parser()
    factory.get_parser.cache_clear()
    factory.settings = Settings(parser="unstructured")
    b = factory.get_parser()
    assert a is not b
    assert a.name == "mock"
    assert b.name == "unstructured"


def test_docling_stub_raises_parser_error_on_parse():
    """docling stub 的 parse 调用直接抛 ParserError。"""
    import asyncio
    from app.rag.parsing import factory
    from app.core.config import Settings
    from app.rag.parsing.base import ParserError

    factory.settings = Settings(parser="docling")
    parser = factory.get_parser()

    with pytest.raises(ParserError, match="not implemented in Week 1"):
        asyncio.get_event_loop().run_until_complete(parser.parse("/tmp/x"))


def test_reset_parser_alias_works():
    from app.rag.parsing import factory
    from app.core.config import Settings

    factory.settings = Settings(parser="mock")
    factory.get_parser()
    assert factory.get_parser.cache_info().currsize == 1
    factory.reset_parser()
    assert factory.get_parser.cache_info().currsize == 0
