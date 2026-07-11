"""MockEmbeddingProvider 单元测试。

覆盖点：
  - 确定性（相同输入 → 相同输出）
  - L2 归一化
  - 不同输入 → 不同输出
  - 空列表
  - 单条便捷方法
  - 不同 seed → 不同向量
"""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def embedder():
    from app.providers.embedding.mock import MockEmbeddingProvider
    return MockEmbeddingProvider(dim=128, seed=42)


async def test_empty_list_returns_empty(embedder):
    assert await embedder.embed_texts([]) == []


async def test_determinism_same_text_same_vector(embedder):
    """相同文本 → 完全相同向量（用于测试可重复性）。"""
    a = await embedder.embed_texts(["VPN 连不上"])
    b = await embedder.embed_texts(["VPN 连不上"])
    assert len(a) == len(b) == 1
    np.testing.assert_array_equal(a[0].dense, b[0].dense)
    assert a[0].model == "mock"
    assert a[0].dim == 128


async def test_different_texts_yield_different_vectors(embedder):
    """不同文本必须产生可区分的向量。"""
    res = await embedder.embed_texts(["VPN 连不上", "如何重置密码", "报销流程"])
    assert len(res) == 3
    assert not np.allclose(res[0].dense, res[1].dense)
    assert not np.allclose(res[0].dense, res[2].dense)
    assert not np.allclose(res[1].dense, res[2].dense)


async def test_vectors_are_l2_normalized(embedder):
    """L2 归一化后 cosine = dot product。"""
    res = await embedder.embed_texts(["一段文本"])
    norm = float(np.linalg.norm(res[0].dense))
    assert abs(norm - 1.0) < 1e-5, f"norm should be ~1.0, got {norm}"


async def test_self_similarity_is_one(embedder):
    """cosine(同文本) == 1。"""
    res = await embedder.embed_texts(["hello"])
    cosine = float(np.dot(res[0].dense, res[0].dense))
    assert abs(cosine - 1.0) < 1e-4


async def test_single_via_embed_one(embedder):
    """embed_one = embed_texts 长度 1 的便捷方法。"""
    a = await embedder.embed_one("单条测试")
    res = await embedder.embed_texts(["单条测试"])
    b = res[0]
    np.testing.assert_array_equal(a.dense, b.dense)


async def test_order_preserved(embedder):
    """输出顺序与输入一致。"""
    inputs = [f"text_{i}" for i in range(10)]
    results = await embedder.embed_texts(inputs)
    assert len(results) == len(inputs)
    # 通过单独 embed 验证一致性
    single = [await embedder.embed_one(t) for t in inputs]
    for r, s in zip(results, single):
        np.testing.assert_array_equal(r.dense, s.dense)


async def test_different_seed_yields_different_vector():
    """不同 seed 应产生不同向量。"""
    from app.providers.embedding.mock import MockEmbeddingProvider
    a = MockEmbeddingProvider(dim=64, seed=42)
    b = MockEmbeddingProvider(dim=64, seed=9999)
    va = await a.embed_one("相同文本")
    vb = await b.embed_one("相同文本")
    assert not np.allclose(va.dense, vb.dense)


async def test_dim_attribute_consistent():
    from app.providers.embedding.mock import MockEmbeddingProvider
    e = MockEmbeddingProvider(dim=256)
    r = await e.embed_one("x")
    assert e.dim == 256
    assert r.dim == 256
    assert r.dense.shape == (256,)


async def test_result_is_frozen():
    """EmbeddingResult 是 frozen dataclass，字段不可改。"""
    from app.providers.embedding.mock import MockEmbeddingProvider
    e = MockEmbeddingProvider(dim=64)
    r = await e.embed_one("x")
    with pytest.raises(Exception):
        r.model = "tampered"  # type: ignore[misc]


async def test_wrong_dtype_in_result_rejected():
    """EmbeddingResult 拒绝非 float32 的输入（基类后置校验）。"""
    from app.providers.base import EmbeddingResult
    import numpy as np
    bad = np.zeros(8, dtype=np.float64)
    with pytest.raises(TypeError):
        EmbeddingResult(dense=bad, model="x", dim=8)


async def test_dim_mismatch_in_result_rejected():
    from app.providers.base import EmbeddingResult
    import numpy as np
    vec = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError):
        EmbeddingResult(dense=vec, model="x", dim=16)  # 声明 16，实际 8
