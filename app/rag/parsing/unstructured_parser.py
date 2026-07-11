"""基于 unstructured.io 的通用解析器。

特性：
  - 支持 PDF / Word / Excel / PPT / HTML / 邮件 等 64+ 格式
  - CPU 可跑，Apache-2.0
  - 表格自动转 Markdown（保留结构）
  - 系统依赖：poppler-utils / tesseract-ocr / libmagic1（见 Dockerfile）

设计要点：
  1. 懒加载 unstructured：避免启动时拖慢（unstructured import 较重）
  2. asyncio.to_thread 包装同步 partition，不阻塞事件循环
  3. element → Block 映射规则集中在一处便于调整
"""
from __future__ import annotations

import asyncio
import os

from app.core.logging import get_logger

from .base import (
    NormalizedDocument,
    Parser,
    ParserError,
    TableBlock,
    TextBlock,
)

log = get_logger(__name__)


# unstructured element category → 我们的 Block 类型映射规则
# 完整 category 列表见 unstructured.documents.elements
_TITLE_CATEGORIES = {"Title", "Header"}
_TABLE_CATEGORIES = {"Table"}
_NARRATIVE_CATEGORIES = {"NarrativeText", "Text", "ListItem", "BulletText", "Address"}
_IMAGE_CATEGORIES = {"Image", "Picture"}    # Week 1 暂不深入处理


class UnstructuredParser(Parser):
    """基于 unstructured.partition.auto 的通用解析器。"""

    @property
    def name(self) -> str:
        return "unstructured"

    async def parse(self, file_path: str, mime_type: str | None = None) -> NormalizedDocument:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"file not found: {file_path}")

        try:
            elements = await asyncio.to_thread(_partition, file_path)
        except Exception as e:
            # 统一包装成 ParserError，避免上层处理多种异常
            raise ParserError(f"unstructured parse failed for {file_path}: {e}") from e

        if not elements:
            log.warning("parser_returned_empty", file=file_path)
            return NormalizedDocument(
                title=os.path.basename(file_path),
                blocks=[],
                metadata={"parser": self.name},
            )

        title = os.path.basename(file_path)
        blocks: list = []
        current_heading: str | None = None

        for el in elements:
            text = str(el).strip()
            if not text:
                continue

            category = _get_category(el)
            page = _get_page_number(el)

            if category in _TABLE_CATEGORIES:
                # 表格作为独立块，不挂 heading（表格自带上下文）
                blocks.append(TableBlock(markdown=text, page=page))
            elif category in _TITLE_CATEGORIES:
                # 首个 Title 作为文档标题；后续 Title 作为 heading
                if title == os.path.basename(file_path):
                    title = text
                current_heading = text
                blocks.append(TextBlock(text=text, heading=current_heading, page=page))
            elif category in _IMAGE_CATEGORIES:
                # Week 1：跳过图片元素（caption 缺失，不存空块）
                # Week 3+：接 Qwen3-VL 生成 caption
                log.debug("skip_image_block", page=page)
                continue
            elif category in _NARRATIVE_CATEGORIES:
                blocks.append(TextBlock(text=text, heading=current_heading, page=page))
            else:
                # 未识别 category 默认当文本处理
                blocks.append(TextBlock(text=text, heading=current_heading, page=page))

        log.info(
            "parse_done",
            file=file_path,
            title=title,
            blocks=len(blocks),
            **_block_type_counts(blocks),
        )
        return NormalizedDocument(
            title=title,
            blocks=blocks,
            metadata={"parser": self.name},
        )


def _block_type_counts(blocks: list) -> dict:
    """统计返回的 block 类型，用于日志。"""
    counts = {"text_blocks": 0, "table_blocks": 0}
    for b in blocks:
        if isinstance(b, TableBlock):
            counts["table_blocks"] += 1
        else:
            counts["text_blocks"] += 1
    return counts


def _get_category(el) -> str:
    """安全地从 unstructured element 取 category。"""
    md = getattr(el, "metadata", None)
    if md is None:
        return ""
    cat = getattr(md, "category", None)
    if cat is None:
        # 部分 element 直接在 .category 属性上
        cat = getattr(el, "category", "")
    return str(cat) if cat else ""


def _get_page_number(el) -> int | None:
    """安全地从 unstructured element 取页码。"""
    md = getattr(el, "metadata", None)
    if md is None:
        return None
    page = getattr(md, "page_number", None)
    return int(page) if page is not None else None


def _partition(file_path: str):
    """同步函数，被 asyncio.to_thread 调用。

    单独成函数便于：
      1. 单测 monkeypatch（替换为 fake 实现，不依赖真实 PDF）
      2. 懒加载 unstructured 避免启动时拖慢
    """
    from unstructured.partition.auto import partition

    return partition(filename=file_path)
