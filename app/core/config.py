"""应用配置（Pydantic Settings v2）。

加载优先级（高 → 低）：
  1. 进程环境变量（CI、docker-compose 注入）
  2. 项目根目录 .env 文件
  3. 本文件中的字段默认值

dev/prod 切换：复制 .env.example 为 .env.prod，改 EMB_PROVIDER / EMB_API_BASE / PARSER，
代码零改动。
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# 已知的 embedding provider 与 parser 取值；其他值在启动时报错（fail-fast）
EMB_PROVIDERS = {"openai_compat", "mock"}
PARSERS = {"unstructured", "docling", "mock"}
APP_ENVS = {"dev", "staging", "prod"}


class Settings(BaseSettings):
    """全局配置单例。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    # —— 应用
    app_env: str = Field(default="dev")
    log_level: str = "INFO"
    upload_dir: str = "data/uploads"

    # —— 基础设施
    # 默认 localhost，docker-compose 内由 environment 覆盖为服务名
    postgres_dsn: str = "postgresql://ticketmind:ticketmind_dev@localhost:5432/ticketmind"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # —— Embedding Provider
    emb_provider: str = "openai_compat"
    emb_model: str = "BAAI/bge-m3"
    emb_api_base: str = "https://api.siliconflow.cn/v1"
    emb_api_key: SecretStr = SecretStr("")
    emb_dim: int = 1024
    emb_batch_size: int = 32
    emb_timeout_sec: float = 60.0

    # —— 文档解析
    parser: str = "unstructured"

    # —— 分块
    parent_chunk_size: int = 1500
    child_chunk_size: int = 300
    child_chunk_overlap: int = 50
    semantic_chunk_threshold: float = 0.5  # Week 2 启用

    # —— 检索
    retrieval_top_k: int = 50
    retrieval_final_k: int = 5

    # —— DB 连接池
    db_min_size: int = 2
    db_max_size: int = 10
    db_command_timeout: float = 30.0

    # —— Langfuse（可选；不填则禁用 trace）
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    # —— 校验
    @field_validator("app_env")
    @classmethod
    def _check_app_env(cls, v: str) -> str:
        if v not in APP_ENVS:
            raise ValueError(f"APP_ENV must be one of {APP_ENVS}, got {v!r}")
        return v

    @field_validator("emb_provider")
    @classmethod
    def _check_emb_provider(cls, v: str) -> str:
        if v not in EMB_PROVIDERS:
            raise ValueError(f"EMB_PROVIDER must be one of {EMB_PROVIDERS}, got {v!r}")
        return v

    @field_validator("parser")
    @classmethod
    def _check_parser(cls, v: str) -> str:
        if v not in PARSERS:
            raise ValueError(f"PARSER must be one of {PARSERS}, got {v!r}")
        return v

    @field_validator("emb_dim")
    @classmethod
    def _check_dim(cls, v: int) -> int:
        if v <= 0 or v > 4096:
            raise ValueError(f"EMB_DIM must be in (0, 4096], got {v}")
        return v

    @field_validator("child_chunk_size")
    @classmethod
    def _check_child_lt_parent(cls, v: int, info) -> int:
        # Pydantic v2 默认按字段定义顺序校验，parent_chunk_size 此时已可用
        parent = info.data.get("parent_chunk_size", 1500)
        if v >= parent:
            raise ValueError(
                f"CHILD_CHUNK_SIZE ({v}) must be < PARENT_CHUNK_SIZE ({parent})"
            )
        return v

    @field_validator("retrieval_final_k")
    @classmethod
    def _check_final_k(cls, v: int, info) -> int:
        top_k = info.data.get("retrieval_top_k", 50)
        if v > top_k:
            raise ValueError(
                f"RETRIEVAL_FINAL_K ({v}) must be <= RETRIEVAL_TOP_K ({top_k})"
            )
        return v

    # —— 便捷派生
    @property
    def is_dev(self) -> bool:
        return self.app_env == "dev"

    @property
    def is_prod(self) -> bool:
        return self.app_env == "prod"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_host and self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """单例工厂。测试可通过 get_settings.cache_clear() 重置。"""
    return Settings()


# 模块级便捷别名（直接 from app.core.config import settings）
# 注意：在测试里 monkeypatch.setenv 后必须 cache_clear() 才生效
settings = get_settings()
