"""Celery 应用实例。

设计要点：
  1. broker/backend 都用 Redis（docker-compose.dev.yml 起的 redis:7-alpine）
  2. task_time_limit=600：单个摄入任务 10 分钟硬超时（PDF 解析 + embedding 通常 < 1 分钟）
  3. task_acks_late=True：任务执行成功才 ack，worker 崩溃时任务自动重入队列
  4. worker_max_tasks_per_child=20：子进程回收，避免 unstructured/poppler 内存泄漏累积
  5. 不在 import 时连 Redis / DB —— 用 lazy 初始化（worker 启动后第一次执行 task 才建池）

Week 5 会扩到多队列：kb.ingest / tickets.process / reports.generate。
"""
from __future__ import annotations

from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "ticketmind",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks.ingest_kb"],
)

celery_app.conf.update(
    # 序列化
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # 时区
    timezone="UTC",
    enable_utc=True,
    # 执行
    task_track_started=True,
    task_time_limit=600,         # 硬超时
    task_soft_time_limit=540,    # 软超时（抛 SoftTimeLimitExceeded，可被 catch）
    task_acks_late=True,
    # 重试
    task_default_max_retries=3,
    task_default_retry_delay=10,
    # worker
    worker_max_tasks_per_child=20,
    worker_prefetch_multiplier=1,  # 长任务避免单 worker 抢占多任务
    # 日志
    worker_hijack_root_logger=False,
    worker_log_format="[%(asctime)s: %(levelname)s/%(processName)s] %(message)s",
)


@celery_app.task(name="health.ping")
def ping() -> str:
    """健康探针：worker 进程能正常 import 并执行。"""
    return "pong"
