"""UnstructuredParser 单元测试。

不依赖真实 PDF / poppler，通过 monkeypatch 替换 _partition 函数返回伪造的 element 列表。

测试覆盖：
  - 普通 TextBlock / TableBlock / Title 分类
  - 首个 Title 升为文档标题
  - 后续 Title 作为 heading
  - 空 element 列表
  - 图片元素跳过
  - 未识别 category 兜底为 text
  - 真实 _partition 失败 → ParserError
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


class _FakeElement:
    """伪造的 unstructured element，duck-typed。"""
    def __init__(self, text: str, category: str = "Text", page: int | None = 1):
        self._text = text
        self.metadata = SimpleNamespace(category=category, page_number=page)

    def __str__(self) -> str:
        return self._text


def _make_element(text: str, category: str = "Text", page: int | None = 1):
    """构造一个伪造的 unstructured element。"""
    return _FakeElement(text, category, page)


def _elements(*specs):
    """批量构造：[(text, category), ...] 或 [(text, category, page), ...]"""
    out = []
    for spec in specs:
        if len(spec) == 2:
            out.append(_make_element(spec[0], spec[1]))
        else:
            out.append(_make_element(spec[0], spec[1], spec[2]))
    return out


@pytest.fixture
def parser():
    from app.rag.parsing.unstructured_parser import UnstructuredParser
    return UnstructuredParser()


@pytest.fixture
def patch_partition(monkeypatch):
    """替换 unstructured_parser._partition 返回伪造 elements。"""
    def _apply(elements):
        import app.rag.parsing.unstructured_parser as mod
        monkeypatch.setattr(mod, "_partition", lambda path: elements)
    return _apply


async def test_parses_narrative_text(parser, patch_partition, tmp_path: Path):
    """NarrativeText category → TextBlock。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(("一段内容", "NarrativeText")))

    doc = await parser.parse(str(f))

    assert len(doc.blocks) == 1
    assert doc.blocks[0].text == "一段内容"
    assert doc.blocks[0].heading is None


async def test_first_title_becomes_document_title(parser, patch_partition, tmp_path: Path):
    """首个 Title 升为文档标题，文件名不再作为 title。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(
        ("VPN 配置指南", "Title"),
        ("正文段落", "Text"),
    ))

    doc = await parser.parse(str(f))

    assert doc.title == "VPN 配置指南"
    # Title 也作为一个 block（heading 指向自己）
    titles = [b for b in doc.blocks if b.text == "VPN 配置指南"]
    assert len(titles) == 1
    assert titles[0].heading == "VPN 配置指南"


async def test_subsequent_title_becomes_heading(parser, patch_partition, tmp_path: Path):
    """后续 Title 作为下一个块的 heading。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(
        ("第一章", "Title"),
        ("第一章的内容", "Text"),
        ("第二章", "Title"),
        ("第二章的内容", "Text"),
    ))

    doc = await parser.parse(str(f))

    blocks = [b for b in doc.blocks if b.heading is not None or b.text in ("第一章的内容", "第二章的内容")]
    # 找到带 heading 的 narrative block
    chap1 = next(b for b in doc.blocks if b.text == "第一章的内容")
    chap2 = next(b for b in doc.blocks if b.text == "第二章的内容")
    assert chap1.heading == "第一章"
    assert chap2.heading == "第二章"


async def test_table_block_isolated(parser, patch_partition, tmp_path: Path):
    """Table category → TableBlock，不挂 heading。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(
        ("| 列1 | 列2 |\n| --- | --- |\n| a | b |", "Table"),
    ))

    doc = await parser.parse(str(f))

    from app.rag.parsing.base import TableBlock
    tables = [b for b in doc.blocks if isinstance(b, TableBlock)]
    assert len(tables) == 1
    assert "列1" in tables[0].markdown


async def test_empty_elements_returns_empty_doc(parser, patch_partition, tmp_path: Path):
    """partition 返回空列表 → NormalizedDocument blocks 也为空，title 落文件名。"""
    f = tmp_path / "empty.pdf"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition([])

    doc = await parser.parse(str(f))

    assert doc.title == "empty.pdf"
    assert doc.blocks == []


async def test_image_block_skipped(parser, patch_partition, tmp_path: Path):
    """Image 元素 Week 1 跳过（避免空 caption 块）。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(
        ("正文 A", "Text"),
        ("", "Image"),     # 图片元素通常 __str__ 返回空
        ("正文 B", "Text"),
    ))

    doc = await parser.parse(str(f))

    assert len(doc.blocks) == 2
    assert all(b.text for b in doc.blocks)


async def test_unknown_category_falls_back_to_text(parser, patch_partition, tmp_path: Path):
    """未识别 category 兜底为 TextBlock。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(
        ("weird content", "SomeNewCategory"),
    ))

    doc = await parser.parse(str(f))

    from app.rag.parsing.base import TextBlock
    assert len(doc.blocks) == 1
    assert isinstance(doc.blocks[0], TextBlock)


async def test_empty_text_element_skipped(parser, patch_partition, tmp_path: Path):
    """空字符串 element 被跳过（strip 后为空）。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition([
        _make_element("   ", "Text"),
        _make_element("有效文本", "Text"),
    ])

    doc = await parser.parse(str(f))

    assert len(doc.blocks) == 1
    assert doc.blocks[0].text == "有效文本"


async def test_page_number_propagated(parser, patch_partition, tmp_path: Path):
    """page_number 从 element.metadata 传到 block.page。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition([_make_element("第5页内容", "Text", page=5)])

    doc = await parser.parse(str(f))

    assert doc.blocks[0].page == 5


async def test_partition_failure_wrapped_as_parser_error(parser, monkeypatch, tmp_path: Path):
    """真实 _partition 抛任意异常 → ParserError。"""
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")

    def _boom(path):
        raise RuntimeError("simulated poppler crash")

    import app.rag.parsing.unstructured_parser as mod
    monkeypatch.setattr(mod, "_partition", _boom)

    from app.rag.parsing.base import ParserError
    with pytest.raises(ParserError, match="unstructured parse failed"):
        await parser.parse(str(f))


async def test_missing_file_raises_filenotfound(parser):
    with pytest.raises(FileNotFoundError):
        await parser.parse("/no/such/file.pdf")


async def test_parser_name(parser):
    assert parser.name == "unstructured"


async def test_metadata_records_parser_name(parser, patch_partition, tmp_path: Path):
    f = tmp_path / "x.txt"
    f.write_text("placeholder", encoding="utf-8")
    patch_partition(_elements(("内容", "Text")))

    doc = await parser.parse(str(f))

    assert doc.metadata["parser"] == "unstructured"
