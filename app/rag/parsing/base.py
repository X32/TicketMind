"""Parser 抽象基类与归一化文档结构。

设计要点：
  1. 所有解析器（unstructured / docling / mineru）输出统一为 NormalizedDocument；
  2. Block 三种类型：TextBlock / TableBlock / ImageBlock；
  3. 表格作为整体保留（不切块），由下游 chunking 模块尊重这个约定；
  4. ImageBlock Week 1 仅存 caption，Week 3+ 接多模态后填充 image_uri。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Union

# py3.9 兼容：用 Union 而非 X | Y；Optional 用 X | None 在 3.10+ 才支持，
# 这里走 __future__ annotations 让运行时容许，但 dataclass 字段类型注解
# 在 3.9 上仍需 Union 形式。pyproject.toml 已声明 requires-python 3.12，
# docker 镜像用 3.12，本机 3.9 仅用于跑测试。

try:
    from typing import Optional  # noqa: F401  # 旧式 typing 兼容
except ImportError:
    pass


@dataclass
class TextBlock:
    """普通文本块。

    Attributes:
        text: 文本内容（已 strip）
        heading: 所属章节标题；None 表示文档头部或无章节
        page: 来源页码（PDF/Word 适用），None 表示无法确定
    """
    text: str
    heading: str | None = None
    page: int | None = None


@dataclass
class TableBlock:
    """表格块：保留结构化 Markdown，不切块。

    Attributes:
        markdown: 表格的 Markdown 表示（| col1 | col2 |）
        caption: 表格上方/下方的标题文本（如有）
        page: 来源页码
    """
    markdown: str
    caption: str | None = None
    page: int | None = None


@dataclass
class ImageBlock:
    """图片块：Week 1 仅存 caption 文本，image_uri 占位。

    Week 3+ 接 Qwen3-VL 后会填充 caption（由模型生成）和 image_uri（对象存储路径）。
    """
    caption: str
    image_uri: str | None = None
    page: int | None = None


Block = Union[TextBlock, TableBlock, ImageBlock]


@dataclass
class NormalizedDocument:
    """所有解析器输出的归一化文档结构。

    下游分块器只依赖这个类型，不直接 import 解析器实现，
    使得 Unstructured/Docling/MinerU 可热切换。
    """
    title: str
    blocks: list[Block]
    metadata: dict = field(default_factory=dict)
    # TOC: [(层级, 标题)]，Week 1 可为 None
    toc: list[tuple[int, str]] | None = None

    def block_count_by_type(self) -> dict[str, int]:
        """统计各类型块数，用于日志和调试。"""
        counts: dict[str, int] = {"text": 0, "table": 0, "image": 0}
        for b in self.blocks:
            if isinstance(b, TextBlock):
                counts["text"] += 1
            elif isinstance(b, TableBlock):
                counts["table"] += 1
            elif isinstance(b, ImageBlock):
                counts["image"] += 1
        return counts


class ParserError(Exception):
    """解析失败（文件损坏、格式不支持、底层库异常等）。"""


class Parser(ABC):
    """文档解析器抽象基类。

    子类契约：
      - parse 是 async，内部对同步 IO 用 asyncio.to_thread 包装
      - 失败抛 ParserError，不让底层异常穿透
      - 输出 NormalizedDocument，blocks 顺序与原文档阅读顺序一致
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """解析器名（如 'unstructured'），用于 trace 和 kb_documents.parser 字段。"""

    @abstractmethod
    async def parse(self, file_path: str, mime_type: str | None = None) -> NormalizedDocument:
        """解析文档。

        Args:
            file_path: 本地文件路径
            mime_type: 可选 MIME 提示（如 'application/pdf'），子类可选择忽略

        Returns:
            NormalizedDocument

        Raises:
            ParserError: 任何解析失败场景
            FileNotFoundError: 文件不存在
        """
