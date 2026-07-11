"""Mock Parser —— 测试 / CI / 离线环境用。

行为：
  - 把传入文件路径当纯文本读取
  - 整篇作为一个 TextBlock（不做章节切分）
  - 用于在不依赖 unstructured/poppler 的情况下验证 pipeline 端到端

不适合：
  - 真实多格式文档解析（用 UnstructuredParser）
  - 表格保留测试（mock 不识别表格）
"""
from __future__ import annotations

import os

from app.core.logging import get_logger

from .base import NormalizedDocument, Parser, ParserError, TextBlock

log = get_logger(__name__)


class MockParser(Parser):
    """读纯文本文件为单个 TextBlock。"""

    @property
    def name(self) -> str:
        return "mock"

    async def parse(self, file_path: str, mime_type: str | None = None) -> NormalizedDocument:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"file not found: {file_path}")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            # 二进制文件兜底：用 latin-1 强读（不会失败但内容可能乱码）
            log.warning("mock_parser_fallback_encoding", file=file_path)
            with open(file_path, "r", encoding="latin-1") as f:
                text = f.read()
        except OSError as e:
            raise ParserError(f"mock parser failed to read {file_path}: {e}") from e

        # 简单分行：把第一行非空作为标题，剩下的当一个文本块
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title = lines[0] if lines else os.path.basename(file_path)
        body = "\n".join(lines[1:]) if len(lines) > 1 else (lines[0] if lines else "")

        blocks: list[TextBlock] = []
        if body:
            blocks.append(TextBlock(text=body, heading=None))

        log.info("mock_parse_done", file=file_path, title=title, blocks=len(blocks))
        return NormalizedDocument(
            title=title,
            blocks=blocks,
            metadata={"parser": self.name, "char_count": len(text)},
        )
