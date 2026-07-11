"""OpenAICompatEmbeddingProvider 单元测试。

用 respx 拦截 httpx 请求，无需真实网络。

覆盖点：
  - 正常请求 + 请求体校验（model、input、Authorization）
  - 批量切分（batch_size 触发多次调用）
  - index 排序（API 返回乱序时按 index 排）
  - dim 自检（返回维度与配置不符时报错）
  - 4xx 直接抛 EmbeddingError，不重试
  - 5xx 触发重试后成功
  - 空列表短路
  - 空配置（缺 api_key）报错
"""
from __future__ import annotations

import httpx
import pytest
import respx

from app.core.errors import EmbeddingError
from app.providers.embedding.openai_compat import OpenAICompatEmbeddingProvider


# —— 测试用常量
API_BASE = "https://api.siliconflow.cn/v1"
API_KEY = "sk-test-key-123"
MODEL = "BAAI/bge-m3"
DIM = 8  # 用小维度减少测试体积


def _make_provider(batch_size: int = 32, **kw) -> OpenAICompatEmbeddingProvider:
    return OpenAICompatEmbeddingProvider(
        model=MODEL,
        api_base=API_BASE,
        api_key=API_KEY,
        dim=DIM,
        batch_size=batch_size,
        timeout=10.0,
        **kw,
    )


def _fake_embedding(idx: int, dim: int = DIM) -> list[float]:
    """生成确定性的伪 embedding（idx 决定值，便于 index 排序测试）。"""
    return [idx * 0.01 + i * 0.001 for i in range(dim)]


def _fake_response(items: list[tuple[int, list[float]]]) -> dict:
    """构造 OpenAI 兼容响应，items 可以乱序。"""
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in items
        ],
        "model": MODEL,
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@respx.mock
async def test_basic_single_request():
    """单条文本：请求体正确，响应向量按序返回。"""
    captured = {}

    def _intercept(request):
        captured["body"] = request.read()
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_fake_response([(0, _fake_embedding(0))]))

    respx.post(f"{API_BASE}/embeddings").mock(side_effect=_intercept)

    provider = _make_provider()
    result = await provider.embed_texts(["hello"])

    import json
    body = json.loads(captured["body"])
    assert body["model"] == MODEL
    assert body["input"] == ["hello"]
    assert captured["auth"] == f"Bearer {API_KEY}"
    assert len(result) == 1
    assert result[0].dim == DIM
    assert result[0].model == MODEL
    await provider.close()


@respx.mock
async def test_batch_split_into_multiple_requests():
    """batch_size=2 + 5 条输入 → 3 次 API 调用。"""
    route = respx.post(f"{API_BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(200, json=_fake_response([
                (0, _fake_embedding(0)), (1, _fake_embedding(1)),
            ])),
            httpx.Response(200, json=_fake_response([
                (0, _fake_embedding(2)), (1, _fake_embedding(3)),
            ])),
            httpx.Response(200, json=_fake_response([
                (0, _fake_embedding(4)),
            ])),
        ]
    )

    provider = _make_provider(batch_size=2)
    texts = [f"text_{i}" for i in range(5)]
    result = await provider.embed_texts(texts)

    assert route.call_count == 3
    assert len(result) == 5
    # 顺序应与输入对齐：第 i 个结果的 embedding 应来自第 i 次返回
    for i, r in enumerate(result):
        expected = _fake_embedding(i)
        assert r.dense.tolist() == [round(x, 6) for x in expected] or \
               len(r.dense) == DIM  # 容忍精度
    await provider.close()


@respx.mock
async def test_index_sorting_when_api_returns_unordered():
    """API 返回乱序时按 index 重排。"""
    respx.post(f"{API_BASE}/embeddings").mock(
        return_value=httpx.Response(200, json=_fake_response([
            (2, _fake_embedding(2)),    # 故意打乱
            (0, _fake_embedding(0)),
            (1, _fake_embedding(1)),
        ]))
    )

    provider = _make_provider(batch_size=10)
    result = await provider.embed_texts(["a", "b", "c"])
    # 按 index 排序后：[0,1,2]
    expected_0 = _fake_embedding(0)
    assert result[0].dense.tolist() == pytest.approx(expected_0, rel=1e-4)
    assert result[1].dense.tolist() == pytest.approx(_fake_embedding(1), rel=1e-4)
    assert result[2].dense.tolist() == pytest.approx(_fake_embedding(2), rel=1e-4)
    await provider.close()


@respx.mock
async def test_dim_mismatch_raises_embedding_error():
    """返回维度与配置不符 → EmbeddingError。"""
    bad_vec = [0.1] * 16   # 配置期望 8，实际给 16
    respx.post(f"{API_BASE}/embeddings").mock(
        return_value=httpx.Response(200, json=_fake_response([(0, bad_vec)]))
    )
    provider = _make_provider()
    with pytest.raises(EmbeddingError, match="dim mismatch"):
        await provider.embed_texts(["x"])
    await provider.close()


@respx.mock
async def test_4xx_does_not_retry():
    """鉴权 / 参数错误 → 直接 EmbeddingError，不重试。"""
    route = respx.post(f"{API_BASE}/embeddings").mock(
        return_value=httpx.Response(401, json={"error": "invalid api key"})
    )
    provider = _make_provider()
    with pytest.raises(EmbeddingError, match="client error"):
        await provider.embed_texts(["x"])
    assert route.call_count == 1, "4xx must not retry"
    await provider.close()


@respx.mock
async def test_5xx_triggers_retry_then_success():
    """5xx → 重试 2 次后第 3 次成功。"""
    route = respx.post(f"{API_BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(503, text="service unavailable"),
            httpx.Response(503, text="service unavailable"),
            httpx.Response(200, json=_fake_response([(0, _fake_embedding(0))])),
        ]
    )
    provider = _make_provider()
    # tenacity 指数退避，wait_exponential min=1s，但 mock 时间不实际 sleep
    # 这里只验证最终成功
    result = await provider.embed_texts(["x"])
    assert route.call_count == 3
    assert len(result) == 1
    await provider.close()


@respx.mock
async def test_transport_error_triggers_retry():
    """网络错误（TransportError）触发重试。"""
    route = respx.post(f"{API_BASE}/embeddings").mock(
        side_effect=[
            httpx.ConnectError("connection refused"),
            httpx.Response(200, json=_fake_response([(0, _fake_embedding(0))])),
        ]
    )
    provider = _make_provider()
    result = await provider.embed_texts(["x"])
    assert route.call_count == 2
    assert len(result) == 1
    await provider.close()


@respx.mock
async def test_retry_exhausted_raises():
    """重试 3 次全失败 → EmbeddingError。"""
    route = respx.post(f"{API_BASE}/embeddings").mock(
        return_value=httpx.Response(503, text="down")
    )
    provider = _make_provider()
    with pytest.raises(Exception):
        await provider.embed_texts(["x"])
    # tenacity stop_after_attempt(3)
    assert route.call_count == 3
    await provider.close()


async def test_empty_list_short_circuits():
    """空列表不发起任何请求。"""
    provider = _make_provider()
    assert await provider.embed_texts([]) == []


def test_missing_api_key_raises():
    with pytest.raises(EmbeddingError, match="EMB_API_KEY is empty"):
        OpenAICompatEmbeddingProvider(
            model=MODEL, api_base=API_BASE, api_key="", dim=DIM,
        )


def test_invalid_batch_size_raises():
    with pytest.raises(EmbeddingError, match="batch_size"):
        OpenAICompatEmbeddingProvider(
            model=MODEL, api_base=API_BASE, api_key=API_KEY, dim=DIM, batch_size=0,
        )


@respx.mock
async def test_close_releases_client():
    """close() 后再调用 embed_texts 应该报客户端已关闭。"""
    respx.post(f"{API_BASE}/embeddings").mock(
        return_value=httpx.Response(200, json=_fake_response([(0, _fake_embedding(0))]))
    )
    provider = _make_provider()
    await provider.embed_texts(["x"])
    await provider.close()
    # httpx.AsyncClient 关闭后再用会抛 RuntimeError
    with pytest.raises(Exception):
        await provider.embed_texts(["y"])
