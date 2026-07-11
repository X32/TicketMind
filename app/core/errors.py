"""TicketMind 自定义异常体系。

设计原则：
  - 所有业务/技术错误都继承 TicketMindError，便于上层 catch-all 与统一日志处理；
  - 错误粒度按模块分（ParserError / EmbeddingError / RetrievalError 等）；
  - 每个错误带 message + 可选 cause，不强制要求错误码（小项目阶段）。
"""
from __future__ import annotations

from typing import Any


class TicketMindError(Exception):
    """所有自定义异常基类。"""


class ConfigError(TicketMindError):
    """配置错误（环境变量缺失、格式错误、未知 provider 等）。"""


class ParserError(TicketMindError):
    """文档解析失败（文件损坏、不支持的格式、解析超时等）。"""


class EmbeddingError(TicketMindError):
    """Embedding 服务调用失败（API 错误、维度不匹配、批量超限等）。"""


class RetrievalError(TicketMindError):
    """检索失败（向量库不可用、查询超时、维度不匹配等）。"""


class IndexingError(TicketMindError):
    """入库失败（事务冲突、外键违反、halfvec 解析错误等）。"""


class DocumentNotFoundError(TicketMindError):
    """资源不存在（doc_id / chunk_id 找不到）。"""


class IngestError(TicketMindError):
    """摄入流水线整体失败（Celery 任务抛出）。"""


def wrap(exc: Exception, msg: str, **context: Any) -> TicketMindError:
    """把第三方异常包装成 TicketMindError，附带上下文。

    用法：
        try:
            await client.post(...)
        except httpx.HTTPError as e:
            raise wrap(e, "embedding api call failed", url=url, model=model) from e
    """
    formatted = msg
    if context:
        ctx_str = " ".join(f"{k}={v!r}" for k, v in context.items())
        formatted = f"{msg} ({ctx_str})"
    return TicketMindError(formatted)
