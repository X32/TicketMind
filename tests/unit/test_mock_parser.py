"""MockParser 单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def parser():
    from app.rag.parsing.mock_parser import MockParser
    return MockParser()


async def test_parse_basic_text_file(tmp_path: Path, parser):
    """普通文本：第一行作 title，其余作为 body 块。"""
    f = tmp_path / "doc.txt"
    f.write_text("文档标题\n第一段内容\n第二段内容", encoding="utf-8")

    doc = await parser.parse(str(f))

    assert doc.title == "文档标题"
    assert len(doc.blocks) == 1
    assert "第一段内容" in doc.blocks[0].text
    assert "第二段内容" in doc.blocks[0].text


async def test_parse_single_line(tmp_path: Path, parser):
    """单行文件：作为 title，无 body 块。"""
    f = tmp_path / "single.txt"
    f.write_text("only title", encoding="utf-8")

    doc = await parser.parse(str(f))

    assert doc.title == "only title"
    # 单行只有 title，没有额外 body
    assert len(doc.blocks) == 1


async def test_parse_empty_file(tmp_path: Path, parser):
    """空文件：title 落到文件名，blocks 为空。"""
    f = tmp_path / "empty.txt"
    f.write_text("", encoding="utf-8")

    doc = await parser.parse(str(f))

    assert doc.title == "empty.txt"
    assert doc.blocks == []


async def test_parse_missing_file_raises(parser):
    with pytest.raises(FileNotFoundError):
        await parser.parse("/nonexistent/path.txt")


async def test_parse_strips_blank_lines(tmp_path: Path, parser):
    """空行不计入 body。"""
    f = tmp_path / "blank.txt"
    f.write_text("标题\n\n  \n\n实际内容\n", encoding="utf-8")

    doc = await parser.parse(str(f))
    assert doc.title == "标题"
    assert len(doc.blocks) == 1
    assert doc.blocks[0].text == "实际内容"


async def test_parser_name(parser):
    assert parser.name == "mock"


async def test_metadata_contains_char_count(tmp_path: Path, parser):
    f = tmp_path / "doc.txt"
    f.write_text("标题\n正文", encoding="utf-8")

    doc = await parser.parse(str(f))

    assert doc.metadata["parser"] == "mock"
    assert doc.metadata["char_count"] > 0


async def test_parse_chinese_content(tmp_path: Path, parser):
    """中文 UTF-8 内容能正确读取。"""
    f = tmp_path / "cn.txt"
    f.write_text("知识库标题\n工单：VPN 无法连接\n原因：账号被锁定", encoding="utf-8")

    doc = await parser.parse(str(f))

    assert doc.title == "知识库标题"
    assert "工单" in doc.blocks[0].text
    assert "VPN" in doc.blocks[0].text
