# TicketMind — 企业级智能服务台 Agent 平台

> 企业级智能服务台 Agent 平台。
>
>
>> 定位：**企业内部知识库 + 工单（IT/HR/Ops Helpdesk）** 的多智能体系统
>> 交付目标：① 真实可落地（完整架构 +代码骨架+本地部署文档）
>>
>
> ---
>
> ## 0. 一句话讲清这个项目
>
>> 设计并落地一套**企业内部智能服务台**：用 **复杂 RAG** 把企业知识库（Wiki/Runbook/历史工单）检索准确率做到可用，用 **LangGraph 多 Agent**（分诊→检索→解决→质检）把工单的**自动解决率（autonomous resolution）做到 ~55%**，用 **vLLM + AWQ-INT4 本地量化部署**（Qwen3-14B）把**单工单推理成本压到 API 方案的 1/8**，同时满足**企业数据不出内网**的合规要求。
>>

---

## 文档


---

## 架构概览

```
┌─────────────────────────────────────────────────────────────────┐
│                          客户端                                  │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP
┌────────────────────────────▼────────────────────────────────────┐
│                  FastAPI (app/main.py)                           │
│   POST /v1/kb/documents   GET /v1/kb/documents/{id}             │
│   GET  /v1/kb/documents   POST /v1/kb/search                    │
│   GET /health   GET /health/ready                                │
└──────┬───────────────────────────┬──────────────────────────────┘
       │ dispatch                  │ direct call
       ▼                           ▼
┌──────────────────────┐                ┌─────────────────────────┐
│  Celery worker       │                │ retrieve_dense (dense)  │
│  ingest_document     │                └────────────┬────────────┘
│                      │                             │
│  parse → chunk →     │                             │
│  embed → index       │                             │
└──────┬───────────────┘                             │
       │                                             │
       ▼                                             ▼
┌─────────────────────────────────────────────────────────────────┐
│             Provider 抽象层（EmbeddingProvider）                 │
│   OpenAICompatProvider (远程) / MockEmbeddingProvider (本地)     │
└────────────────────────────┬────────────────────────────────────┘
                             │ SQL + vector
┌────────────────────────────▼────────────────────────────────────┐
│           PostgreSQL + PGVector (halfvec(1024) + HNSW)           │
│           kb_documents / kb_chunks / retrieval_logs              │
└─────────────────────────────────────────────────────────────────┘
```

**关键设计**：

- **Provider 抽象层** 让 dev（远程 API）/ prod（vLLM/TEI）切换只改 `.env`，代码零改动
- **父子块结构**：子块用于精准召回（cosine 检索），父块用于上下文还原（避免答案被截断）
- **表格整块保留**：表格作为整体入库，不被字符切散
- **HNSW + halfvec**：pgvector 推荐，召回高、显存减半

---

## 快速开始（Docker 一键起）

需要：Docker Desktop 或 OrbStack 已启动。

```bash
# 1. 复制环境变量模板，填入 SiliconFlow / GLM / OpenAI API Key
cp .env.example .env
# 编辑 .env 把 EMB_API_KEY 改成真实值

# 2. 一键启动 postgres + redis + app + worker
docker compose -f docker-compose.dev.yml up --build

# 另开终端：跑数据库迁移
docker compose -f docker-compose.dev.yml exec app alembic upgrade head

# 3. 上传一个 PDF
curl -F "file=@your.pdf" -F "source_type=pdf" \
     http://localhost:8000/v1/kb/documents
# → 202 {"source_uri":"your.pdf","saved_path":"/data/uploads/xxx_your.pdf","status":"queued"}

# 4. 轮询 ingest 状态
curl "http://localhost:8000/v1/kb/documents?source_uri=your.pdf"
# → {"items":[{"parse_status":"ready","chunk_count":N,...}],"total":1}

# 5. 检索
curl -X POST http://localhost:8000/v1/kb/search \
     -H "Content-Type: application/json" \
     -d '{"query":"VPN 怎么连","top_k":20,"final_k":5}'
```

API 文档（Swagger）：http://localhost:8000/docs

完整 API 端点、配置项、测试方法见 [`log/week1.md`](log/week1.md)。

---

## 本地开发（不要 Docker）

适合改代码 + 跑单测场景。需要本机有 Python 3.12+ 和 PostgreSQL 15+（可选，集成测才需要）。

```bash
# 安装依赖
pip install -e ".[dev]"

# 跑冒烟脚本（不依赖任何外部服务）
python scripts/smoke_test.py

# 跑所有单测
EMB_PROVIDER=mock pytest tests/unit -v

# 跑集成测（需要 docker daemon 起着）
docker start           # 启动 Docker Desktop
pytest tests/integration -v -m integration
```

---

## 项目结构

```
ticketmind/
├── app/
│   ├── main.py                      # FastAPI 入口 + lifespan + /health
│   ├── api/routes/kb.py             # KB 端点
│   ├── core/
│   │   ├── config.py                # Pydantic Settings
│   │   ├── db.py                    # asyncpg pool
│   │   ├── errors.py                # 异常体系
│   │   └── logging.py               # structlog
│   ├── providers/
│   │   ├── base.py                  # EmbeddingProvider ABC
│   │   ├── registry.py              # 工厂单例
│   │   └── embedding/
│   │       ├── openai_compat.py     # 远程 API
│   │       └── mock.py              # 测试用
│   ├── rag/
│   │   ├── parsing/                 # Parser ABC + Unstructured + Mock + factory
│   │   ├── chunking/parent_child.py # 父子分块
│   │   ├── indexing.py              # 入库 + 状态机
│   │   └── retrieval.py             # dense 检索
│   └── workers/
│       ├── celery_app.py            # Celery 实例
│       └── tasks/ingest_kb.py       # kb.ingest 任务
├── alembic/
│   ├── env.py                       # DSN 改写为同步驱动
│   └── versions/
│       └── 20260706_0001_kb_init.py # 初始 schema
├── tests/
│   ├── unit/                        # 单测（FastPool / respx / monkeypatch）
│   └── integration/                 # 集成测（testcontainers）
├── scripts/
│   └── smoke_test.py                # 端到端冒烟脚本
├── docker-compose.dev.yml           # postgres + redis + app + worker
├── Dockerfile                       # Python 3.12-slim + poppler + tesseract
├── pyproject.toml                   # 依赖与 ruff/pytest/mypy 配置
└── .env.example                     # 环境变量模板
```

---

## License

Apache-2.0
