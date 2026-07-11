"""Parent-Child 分块单元测试。

覆盖边界：
  父块：表格保留、heading 强制断、target_size 累积、空文档、纯表格、ImageBlock 跳过
  子块：overlap 正确、表格不切、parent_ordinal 指向、空文本父块、child_size 校验
  端到端：chunk_document 整体流程
"""
from __future__ import annotations

from typing import Optional

import pytest

from app.rag.chunking.parent_child import (
    Chunk,
    chunk_document,
    split_child_chunks,
    split_parent_blocks,
)
from app.rag.parsing.base import (
    ImageBlock,
    NormalizedDocument,
    TableBlock,
    TextBlock,
)


# ============ 辅助构造 ============

def _doc(blocks, title: str = "test") -> NormalizedDocument:
    return NormalizedDocument(title=title, blocks=list(blocks))


def _text(text: str, heading: Optional[str] = None) -> TextBlock:
    return TextBlock(text=text, heading=heading)


def _table(markdown: str, caption: Optional[str] = None) -> TableBlock:
    return TableBlock(markdown=markdown, caption=caption)


def _ids(chunks: list[Chunk]) -> tuple[list[int], list[Optional[int]]]:
    """提取 (ordinals, parent_ordinals) 用于断言不变量。"""
    return (
        [c.ordinal for c in chunks],
        [c.parent_ordinal for c in chunks],
    )


# ============ split_parent_blocks ============

def test_empty_document_yields_no_parents():
    parents = split_parent_blocks(_doc([]))
    assert parents == []


def test_single_text_block_becomes_one_parent():
    parents = split_parent_blocks(_doc([_text("一段文字")]), target_size=1000)
    assert len(parents) == 1
    assert parents[0].text == "一段文字"
    assert parents[0].metadata["kind"] == "text"
    assert parents[0].parent_ordinal is None


def test_table_block_isolated_into_own_parent():
    """表格始终单独成块，不被并入相邻文本。"""
    parents = split_parent_blocks(
        _doc([
            _text("表格前的文本"),
            _table("| a | b |\n| --- | --- |\n| 1 | 2 |"),
            _text("表格后的文本"),
        ]),
        target_size=1000,
    )
    assert len(parents) == 3
    assert parents[0].metadata["kind"] == "text"
    assert parents[1].metadata["kind"] == "table"
    assert "a | b" in parents[1].text
    assert parents[2].metadata["kind"] == "text"


def test_heading_change_forces_new_parent():
    parents = split_parent_blocks(
        _doc([
            _text("第一章内容", heading="第一章"),
            _text("第二章内容", heading="第二章"),
        ]),
        target_size=1000,
    )
    assert len(parents) == 2
    assert parents[0].metadata["heading"] == "第一章"
    assert parents[1].metadata["heading"] == "第二章"
    assert "第一章内容" in parents[0].text
    assert "第二章内容" in parents[1].text


def test_accumulation_until_target_size():
    """多个 TextBlock 累积超 target_size 时分块。"""
    parents = split_parent_blocks(
        _doc([
            _text("A" * 100),
            _text("B" * 100),
            _text("C" * 100),
        ]),
        target_size=250,
    )
    # AB 累积=200 < 250 继续；C 进来后 200+100=300 > 250 → flush
    # 但 buffer 非空才会 flush，C 自己留下作第三个父块
    assert len(parents) == 2
    assert "AAAA" in parents[0].text
    assert "BBBB" in parents[0].text
    assert parents[1].text == "C" * 100


def test_text_with_same_heading_keeps_buffered():
    """相同 heading 的多个 TextBlock 累积到一个父块。"""
    parents = split_parent_blocks(
        _doc([
            _text("段落1", heading="章节A"),
            _text("段落2", heading="章节A"),
            _text("段落3", heading="章节A"),
        ]),
        target_size=1000,
    )
    assert len(parents) == 1
    assert "段落1" in parents[0].text
    assert "段落2" in parents[0].text
    assert "段落3" in parents[0].text


def test_table_forces_flush_of_pending_text():
    """表格出现时，前面累积的文本必须先 flush 成父块。"""
    parents = split_parent_blocks(
        _doc([
            _text("待刷新的文本1"),
            _text("待刷新的文本2"),
            _table("| x |"),
        ]),
        target_size=1000,
    )
    assert len(parents) == 2
    assert parents[0].metadata["kind"] == "text"
    assert "待刷新的文本1" in parents[0].text
    assert parents[1].metadata["kind"] == "table"


def test_image_block_ignored_in_parent_split():
    """ImageBlock Week 1 不参与父块切分（parsing 阶段已过滤，这里兜底）。"""
    parents = split_parent_blocks(
        _doc([
            ImageBlock(caption="图1"),
            _text("正文"),
        ]),
        target_size=1000,
    )
    # ImageBlock 被忽略，只剩一个 text 父块
    assert len(parents) == 1
    assert parents[0].text == "正文"


def test_parents_ordinals_are_sequential():
    parents = split_parent_blocks(
        _doc([_text(f"text {i}") for i in range(5)]),
        target_size=10,
    )
    ordinals, parent_ordinals = _ids(parents)
    assert ordinals == list(range(len(parents)))
    assert all(p is None for p in parent_ordinals)


def test_table_caption_propagated_to_metadata():
    parents = split_parent_blocks(
        _doc([_table("| a |", caption="表1：销售额")]),
    )
    assert parents[0].metadata["caption"] == "表1：销售额"


# ============ split_child_chunks ============

def test_child_split_basic_text_parent():
    parents = split_parent_blocks(_doc([_text("abcdefghij")]), target_size=1000)
    children = split_child_chunks(parents, child_size=4, overlap=0)

    assert len(children) == 3   # 10 字符 / 4 字符 = 2.5 → ceil(10/4) = 3
    assert children[0].text == "abcd"
    assert children[1].text == "efgh"
    assert children[2].text == "ij"
    assert children[0].parent_ordinal == parents[0].ordinal


def test_child_overlap_creates_shared_chars():
    """overlap=2 时相邻子块共享 2 字符。"""
    parents = split_parent_blocks(_doc([_text("abcdefghij")]), target_size=1000)
    children = split_child_chunks(parents, child_size=4, overlap=2)

    # abcdefghij, size=4, overlap=2 → start: 0, 2, 4, 6
    # [0:4]=abcd, [2:6]=cdef, [4:8]=efgh, [6:10]=ghij
    assert len(children) == 4
    assert children[0].text == "abcd"
    assert children[1].text == "cdef"   # 与 abcd 共享 cd
    assert children[2].text == "efgh"   # 与 cdef 共享 ef
    assert children[3].text == "ghij"


def test_table_parent_not_split_acts_as_child():
    """表格父块不切，自身作子块，metadata 标 is_table=True。"""
    parents = split_parent_blocks(
        _doc([_table("| a | b |\n| --- | --- |\n| 1 | 2 |")]),
    )
    children = split_child_chunks(parents, child_size=10, overlap=2)

    assert len(children) == 1
    assert children[0].text == parents[0].text
    assert children[0].metadata["is_table"] is True
    assert children[0].metadata["kind"] == "table"


def test_child_metadata_records_char_offset():
    parents = split_parent_blocks(_doc([_text("abcdefghij")]), target_size=1000)
    children = split_child_chunks(parents, child_size=4, overlap=0)

    assert children[0].metadata["char_offset"] == 0
    assert children[1].metadata["char_offset"] == 4
    assert children[2].metadata["char_offset"] == 8


def test_empty_parents_yields_no_children():
    assert split_child_chunks([], child_size=10, overlap=0) == []


def test_empty_text_parent_skipped():
    """如果父块文本为空（不应该发生但兜底），子块跳过。"""
    empty_parent = Chunk(text="", ordinal=0, parent_ordinal=None, metadata={"kind": "text"})
    children = split_child_chunks([empty_parent], child_size=10, overlap=0)
    assert children == []


def test_child_size_must_be_positive():
    parents = split_parent_blocks(_doc([_text("x")]))
    with pytest.raises(ValueError, match="child_size"):
        split_child_chunks(parents, child_size=0)


def test_overlap_must_be_lt_child_size():
    parents = split_parent_blocks(_doc([_text("x" * 100)]))
    with pytest.raises(ValueError, match="overlap"):
        split_child_chunks(parents, child_size=10, overlap=10)
    with pytest.raises(ValueError, match="overlap"):
        split_child_chunks(parents, child_size=10, overlap=-1)


def test_child_ordinals_sequential_across_parents():
    """多个父块时，子块 ordinal 跨父块连续递增。"""
    parents = split_parent_blocks(
        _doc([_text("aaaaaaaaaa"), _text("bbbbbbbbbb")]),
        target_size=5,    # 触发分两个父块
    )
    children = split_child_chunks(parents, child_size=3, overlap=0)

    ordinals = [c.ordinal for c in children]
    assert ordinals == list(range(len(children)))
    # 每个 ordinal 唯一
    assert len(set(ordinals)) == len(ordinals)


def test_children_parent_ordinal_points_to_correct_parent():
    parents = split_parent_blocks(
        _doc([
            _text("第一章" + "A" * 50, heading="1"),
            _table("| x |"),
            _text("第二章" + "B" * 50, heading="2"),
        ]),
        target_size=1000,
    )
    assert len(parents) == 3
    children = split_child_chunks(parents, child_size=20, overlap=0)

    # 所有子块的 parent_ordinal 必须在父块 ordinal 集合内
    parent_ord_set = {p.ordinal for p in parents}
    for c in children:
        assert c.parent_ordinal in parent_ord_set


# ============ chunk_document 端到端 ============

def test_chunk_document_returns_parents_and_children():
    doc = _doc([
        _text("文档引言", heading="引言"),
        _text("正文 " + "X" * 200, heading="正文"),
        _table("| a | b |"),
    ])
    parents, children = chunk_document(doc, target_size=300, child_size=100, overlap=20)

    assert len(parents) >= 2
    assert all(p.parent_ordinal is None for p in parents)
    assert len(children) >= len(parents)
    # 表格父块的子块应保留 is_table 标记
    table_children = [c for c in children if c.metadata.get("is_table")]
    assert len(table_children) == 1
    assert "a | b" in table_children[0].text


def test_chunk_document_with_default_settings_uses_config():
    """不传参数时走 settings 默认。"""
    doc = _doc([_text("一段中文文本用于测试默认参数生效")])
    parents, children = chunk_document(doc)

    assert len(parents) == 1
    # 文本远小于 parent_chunk_size，应该只有一个父块
    # 文本小于 child_chunk_size，应该只有一个子块
    assert len(children) == 1


def test_chunk_document_idempotent_on_same_doc():
    """同一文档两次切分结果完全一致。"""
    doc = _doc([_text("abcdefghij", heading="h1")])
    p1, c1 = chunk_document(doc, target_size=5, child_size=3, overlap=0)
    p2, c2 = chunk_document(doc, target_size=5, child_size=3, overlap=0)
    assert [p.text for p in p1] == [p.text for p in p2]
    assert [c.text for c in c1] == [c.text for c in c2]


def test_chunk_document_handles_mixed_blocks():
    """混合 text + table + heading 切换。"""
    doc = _doc([
        _text("引言内容", heading="引言"),
        _text("正文A", heading="正文"),
        _text("正文B", heading="正文"),   # 同 heading，并入
        _table("| k | v |\n| - | - |\n| 1 | 2 |"),
        _text("结论", heading="结论"),
    ])
    parents, children = chunk_document(doc, target_size=100, child_size=50, overlap=10)

    # 5 个 block 预期 4 个父块：引言、正文(A+B)、表格、结论
    assert len(parents) == 4
    kinds = [p.metadata["kind"] for p in parents]
    assert kinds == ["text", "text", "table", "text"]
    # 子块 parent_ordinal 不重复指向错位
    assert all(c.parent_ordinal is not None for c in children)


def test_chunk_text_shorter_than_child_size_keeps_full_text():
    """父块文本短于 child_size 时，整段作为一个子块。"""
    doc = _doc([_text("短")])
    _, children = chunk_document(doc, target_size=100, child_size=100, overlap=0)
    assert len(children) == 1
    assert children[0].text == "短"
