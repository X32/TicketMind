"""Parent-Child 分块策略。

设计原理：
  - 父块（~1500 字）：按章节/自然段切，提供上下文
  - 子块（~300 字）：在父块内按字符滑窗切，带 overlap
  - 表格作为整体保留（不切）
  - 检索时召回子块、还原父块给 LLM（small-to-big）

调用链：
  NormalizedDocument
    → split_parent_blocks（按 heading + 表格 + size 累积）
    → split_child_chunks（按字符 + overlap）
    → 返回 (parents, children)

Week 2 升级路径：
  把 split_child_chunks 内"按字符切"换成 SemanticChunker
  （基于相邻句 embedding 相似度断块），接口签名不变。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.core.config import settings
from app.rag.parsing.base import NormalizedDocument, TableBlock, TextBlock


@dataclass
class Chunk:
    """统一的 chunk 数据结构（父子块共用）。

    Attributes:
        text: 块文本
        ordinal: 块在所属序列（父序列/子序列）中的全局序号
        parent_ordinal: 指向父块 ordinal；None 表示自己就是父块
        metadata: 块级元数据（kind: text|table, heading, char_offset 等）
    """
    text: str
    ordinal: int
    parent_ordinal: Optional[int]
    metadata: dict = field(default_factory=dict)


def split_parent_blocks(
    doc: NormalizedDocument,
    target_size: Optional[int] = None,
) -> list[Chunk]:
    """第一步：把文档切成父块。

    规则（按优先级）：
      1. TableBlock 始终单独成父块（kind=table），强制刷新当前文本缓冲
      2. TextBlock 遇到新 heading（block.heading != current_heading）→ 强制刷新
      3. TextBlock 累积超过 target_size 且缓冲非空 → 强制刷新
      4. 否则并入当前缓冲

    Args:
        doc: 解析器输出的归一化文档
        target_size: 父块目标字符数；None 时取 settings.parent_chunk_size

    Returns:
        父块列表（ordinal 从 0 递增，parent_ordinal 全为 None）
    """
    if target_size is None:
        target_size = settings.parent_chunk_size

    parents: list[Chunk] = []
    buffer: list[str] = []
    buffer_size = 0
    current_heading: Optional[str] = None

    def _flush() -> None:
        nonlocal buffer, buffer_size
        if buffer:
            parents.append(Chunk(
                text="\n\n".join(buffer),
                ordinal=len(parents),
                parent_ordinal=None,
                metadata={"kind": "text", "heading": current_heading},
            ))
            buffer = []
            buffer_size = 0

    for block in doc.blocks:
        if isinstance(block, TableBlock):
            # 表格强制独立成块
            _flush()
            parents.append(Chunk(
                text=block.markdown,
                ordinal=len(parents),
                parent_ordinal=None,
                metadata={
                    "kind": "table",
                    "caption": block.caption,
                    "page": block.page,
                },
            ))
            continue

        if isinstance(block, TextBlock):
            # heading 变化 → 强制刷新
            if block.heading is not None and block.heading != current_heading:
                _flush()
                current_heading = block.heading

            # 累积超 size → 刷新（避免超大父块）
            if buffer and buffer_size + len(block.text) > target_size:
                _flush()

            buffer.append(block.text)
            buffer_size += len(block.text)
            continue

        # ImageBlock Week 1 不参与父块切分（parsing 阶段已过滤）
        # 但保留兜底：未知块类型忽略

    _flush()
    return parents


def split_child_chunks(
    parents: list[Chunk],
    child_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> list[Chunk]:
    """第二步：父块内切子块。

    规则：
      1. 表格父块不切，自身作为子块（保证表格可被直接召回）
      2. 文本父块按字符滑窗切，相邻子块共享 overlap 字符
      3. 子块 metadata.parent_ordinal 指向父块 ordinal（不变量）
      4. 子块 ordinal 在子块序列内全局递增

    Args:
        parents: split_parent_blocks 的输出
        child_size: 子块目标字符数；None 时取 settings.child_chunk_size
        overlap: 相邻子块重叠字符数；None 时取 settings.child_chunk_overlap

    Returns:
        子块列表
    """
    if child_size is None:
        child_size = settings.child_chunk_size
    if overlap is None:
        overlap = settings.child_chunk_overlap

    if child_size <= 0:
        raise ValueError(f"child_size must be > 0, got {child_size}")
    if overlap < 0 or overlap >= child_size:
        raise ValueError(f"overlap must be in [0, child_size), got overlap={overlap} child_size={child_size}")

    children: list[Chunk] = []

    for parent in parents:
        # 表格父块：自身作子块，metadata 标记 is_table
        if parent.metadata.get("kind") == "table":
            children.append(Chunk(
                text=parent.text,
                ordinal=len(children),
                parent_ordinal=parent.ordinal,
                metadata={**parent.metadata, "is_table": True},
            ))
            continue

        # 文本父块：字符滑窗
        text = parent.text
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + child_size, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                children.append(Chunk(
                    text=chunk_text,
                    ordinal=len(children),
                    parent_ordinal=parent.ordinal,
                    metadata={
                        **parent.metadata,
                        "char_offset": start,
                        "char_length": end - start,
                    },
                ))
            if end >= len(text):
                break
            start = end - overlap

    return children


def chunk_document(
    doc: NormalizedDocument,
    target_size: Optional[int] = None,
    child_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> tuple[list[Chunk], list[Chunk]]:
    """主入口：归一化文档 → (父块, 子块)。

    参数都可选，方便测试覆盖；不传则走 settings 默认。
    """
    parents = split_parent_blocks(doc, target_size=target_size)
    children = split_child_chunks(parents, child_size=child_size, overlap=overlap)
    return parents, children
