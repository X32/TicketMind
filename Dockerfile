# TicketMind 应用镜像（Week 1：CPU 版，不含 vLLM/TEI）
# 同时供 app 和 worker 使用

FROM python:3.12-slim AS base

# —— 系统依赖
# unstructured 解析 PDF 需要 poppler-utils（pdftotext）和 tesseract-ocr（OCR）
# libmagic1 用于文件类型探测（python-magic）
# libgl1 和 libglib2.0-0 是一些 PDF/图像库的间接依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils \
        tesseract-ocr \
        libmagic1 \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# —— 先装依赖（利用 Docker 层缓存）
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir -e ".[dev]"

# —— 拷贝 alembic（迁移用）
COPY alembic ./alembic
COPY alembic.ini ./

# —— 健康检查（FastAPI /health 端点）
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

EXPOSE 8000

# 默认启动 API；worker 通过 docker-compose 覆盖 command
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
