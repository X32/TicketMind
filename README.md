# TicketMind — 企业级智能服务台 Agent 平台

> 企业级智能服务台 Agent 平台。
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
│   OpenAICompatProvider (Infinity / 远程 API) / Mock (测试)       │
└────────────────────────────┬────────────────────────────────────┘
                             │ SQL + vector
┌────────────────────────────▼────────────────────────────────────┐
│           PostgreSQL + PGVector (halfvec(1024) + HNSW)           │
│           kb_documents / kb_chunks / retrieval_logs              │
└─────────────────────────────────────────────────────────────────┘
```

**关键设计**：

- **Provider 抽象层** 让 dev（本地 Infinity / 远程 API）/ prod（vLLM + Infinity）切换只改 `.env`，代码零改动
- **父子块结构**：子块用于精准召回（cosine 检索），父块用于上下文还原（避免答案被截断）
- **表格整块保留**：表格作为整体入库，不被字符切散
- **HNSW + halfvec**：pgvector 推荐，召回高、显存减半

---

## 快速开始（Docker 一键起）

需要：Docker Desktop 或 OrbStack 已启动。

```bash
# 1. 复制环境变量模板
cp .env.example .env
# Embedding 默认走本地 Infinity（无需 API Key，首次会下载 bge-m3 ~2.3GB）
# 如改用远程 API：把 EMB_API_BASE 指向 SiliconFlow / GLM / OpenAI 并填 EMB_API_KEY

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

## 单卡部署（24G GPU 生产环境）

> **当前状态**：dev 环境已起本地 Infinity 跑 bge-m3（dense，CPU）；LLM 推理（vLLM）仍为 Week 3+ 目标。以下为单卡 GPU 生产部署方案——embedding 选 Infinity（dense 已可用，sparse / ColBERT 走 Week 2 混合检索），LLM 选 vLLM。

### 显存预算（单张 RTX 4090 / A10 24G）

| 组件                | 显存                                      |
| ------------------- | ----------------------------------------- |
| bge-m3（embedding） | ~2.5 GB                                   |
| bge-reranker-v2-m3  | ~2.5 GB                                   |
| 检索小计            | ~5 GB                                     |
| Qwen3-14B AWQ-INT4  | ~9 GB                                     |
| KV cache + 激活     | ~6-8 GB                                   |
| **合计**      | **~20-22 GB ✅ 单张 4090/A10 可装** |

### 显存估算公式

```
VRAM(GB) ≈ params(B) × bytes_per_param × (1.15~1.3)
           FP16=2 │ INT8/FP8=1 │ INT4=0.5
           (短上下文 +15~30% 开销；长上下文/高并发再加 30~50%)

INT4 实测总量（权重 + KV cache + 激活）：
   7-8B  INT4 ≈ 6~7 GB     → 8GB+ 卡 / 4090 余量充足
   14B   INT4 ≈ 9~10 GB    → 4090/A10 24G 轻松
   32B   INT4 ≈ 22 GB      → 4090 极限（需压 max_model_len）
   70B   INT4 ≈ 46 GB      → 单卡需 L40S 48G / 或 2 卡
```

对比：Qwen3-14B FP16 = 28 GB 权重，24G 卡塞不下 → **量化的必要性**。

### vLLM 部署（LLM 推理）

```bash
vllm serve Qwen/Qwen3-14B-AWQ \
  --quantization awq \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --tool-call-parser hermes
```

- **PagedAttention**：KV cache 分页管理，消除碎片
- **Continuous Batching**：请求动态拼批，吞吐数倍于静态批
- **Prefix Caching**：RAG 场景 system prompt + 检索 context 高度重复，命中后 TTFT 显著下降
- **FP8 KV cache**：同显存放 ~2x 上下文

### Infinity 部署（Embedding + Rerank）

```bash
# Embedding（bge-m3，OpenAI 兼容 POST /v1/embeddings）
docker run -d --gpus all -p 7997:7997 \
  -v $PWD/hf_cache:/root/.cache/huggingface \
  michaelfeil/infinity:latest \
  v2 --model-id BAAI/bge-m3 --port 7997

# Reranker
docker run -d --gpus all -p 7998:7998 \
  -v $PWD/hf_cache:/root/.cache/huggingface \
  michaelfeil/infinity:latest \
  v2 --model-id BAAI/bge-reranker-v2-m3 --port 7998
```

- **Infinity 选型理由**：Rust 动态批处理核心 + Python 模型层，OpenAI 兼容端点开箱即用；模型覆盖广（embedding / rerank / classification / image），对 bge-m3 有专门优化（GPU 2–3× 提速）；Apache 2.0
- **为什么不用 TEI**：TEI 拿不到 bge-m3 的 sparse / ColBERT 多路输出；Infinity 是目前最接近支持三路的开源后端（sparse 仍在迭代，落地前需核实当前版本）
- **避坑**：不要用 `sentence-transformers + FastAPI` 上生产（无动态批处理、GIL 瓶颈、无背压）
- **bge-m3 隐藏价值**：一个模型同时出 dense + sparse + ColBERT，中文 KB 产品编号/人名/数字等精确词匹配特别需要 sparse 路（Week 2 混合检索启用）

### 性能目标与成本对比

| 指标                 | 含义          | 目标                                                                 |
| -------------------- | ------------- | -------------------------------------------------------------------- |
| **TTFT**       | 首 token 延迟 | < 300 ms（prefix cache 命中时）                                      |
| **TPOT**       | 每 token 延迟 | 单卡扛 N 并发工单                                                    |
| **Throughput** | tokens/s      | vLLM 自带`benchmark_throughput.py` / `benchmark_serving.py` 实测 |

**成本对比**：本地 INT4 单卡 vs 按 token 调 API，**单工单推理成本 ≈ 1/8**。

### 配套可观测

- **Prometheus + Grafana**：采 vLLM `/metrics`（TTFT / TPOT / KV cache 占用 / prefix cache 命中率）
- **Langfuse**（自建）：`@observe()` 给 Agent 每步打 span，看一条工单的完整 trace
- **LiteLLM 网关**：放 vLLM 前面，按 token（TPM）而非请求数限流 + 成本归集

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
├── docker-compose.dev.yml           # postgres + redis + infinity + app + worker
├── Dockerfile                       # Python 3.12-slim + poppler + tesseract
├── pyproject.toml                   # 依赖与 ruff/pytest/mypy 配置
└── .env.example                     # 环境变量模板
```

---

## License

Apache-2.0
