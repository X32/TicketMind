"""Docling Parser —— Week 1 stub。

设计目的：
  1. 让 factory 的分发逻辑完整（PARSERS 集合包含 "docling"）；
  2. 占位 Week 3 接入点（Docling MIT 协议、TableFormer 表格还原强）；
  3. 当前调用直接抛 NotImplementedError，提示用户切回 unstructured/mock。

Week 3 启用时的实现要点：
  - 安装：pip install docling
  - 核心类：from docling.document_converter import DocumentConverter
  - 输出 DoclingDocument JSON，自带 tables / pictures / texts 三种 element
  - 转 NormalizedDocument 时注意：表格保留原生 Markdown，picture 仅存 caption
"""
from __future__ import annotations

from .base import NormalizedDocument, Parser, ParserError


class DoclingParser(Parser):
    """Docling 解析器占位实现。

    Week 1 阶段所有 parse 调用都抛 ParserError，
    防止 PARSER=docling 时静默失败。
    """

    @property
    def name(self) -> str:
        return "docling"

    async def parse(self, file_path: str, mime_type: str | None = None) -> NormalizedDocument:
        raise ParserError(
            "DoclingParser is not implemented in Week 1. "
            "Set PARSER=unstructured (default) or PARSER=mock to proceed. "
            "Docling integration is planned for Week 3."
        )
