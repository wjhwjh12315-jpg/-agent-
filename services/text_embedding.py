"""Embedding 与向量匹配工具。

三个要点：
1. **归一化**：索引前统一 `faiss.normalize_L2()`，内积才等于余弦相似度，分数才可比
2. **进程内缓存**：同一段文本重复 embed 直接命中字典，避免重复调用接口
3. **可降级**：未配置凭据时抛 `EmbeddingUnavailable`，由上层决定退化为关键词检索
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import faiss
import numpy as np

from config.model_provider import create_embedding_model, is_embedding_configured

logger = logging.getLogger(__name__)

# 进程内 embedding 缓存：{文本: 向量}
_EMBED_CACHE: Dict[str, List[float]] = {}
_CACHE_HIT = 0
_CACHE_MISS = 0


class EmbeddingUnavailable(RuntimeError):
    """embedding 服务不可用（未配置或调用失败）。"""


def clear_embedding_cache() -> None:
    global _CACHE_HIT, _CACHE_MISS
    _EMBED_CACHE.clear()
    _CACHE_HIT = 0
    _CACHE_MISS = 0


def embedding_cache_stats() -> Dict[str, int]:
    return {
        "size": len(_EMBED_CACHE),
        "hit": _CACHE_HIT,
        "miss": _CACHE_MISS,
    }


def embed_input(text: str, use_cache: bool = True) -> List[float]:
    """把文本转成向量（带缓存）。"""
    global _CACHE_HIT, _CACHE_MISS

    if not text:
        raise EmbeddingUnavailable("空文本无法生成向量")

    if not is_embedding_configured():
        raise EmbeddingUnavailable("未配置 EMBEDDING_API_KEY / LLM_API_KEY")

    if use_cache and text in _EMBED_CACHE:
        _CACHE_HIT += 1
        return _EMBED_CACHE[text]

    _CACHE_MISS += 1
    try:
        vector = create_embedding_model().embed_query(text)
    except Exception as exc:  # 网络 / 配额 / 鉴权
        raise EmbeddingUnavailable(f"embedding 调用失败: {exc}") from exc

    vector = [float(x) for x in vector]
    if use_cache:
        _EMBED_CACHE[text] = vector
    return vector


def embed_batch(texts: List[str], use_cache: bool = True) -> List[List[float]]:
    return [embed_input(t, use_cache=use_cache) for t in texts]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2 归一化（原地），使内积等价于余弦相似度。"""
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    faiss.normalize_L2(vectors)
    return vectors


def build_index(vectors: List[List[float]]) -> Optional[faiss.Index]:
    """构建归一化后的内积索引（= 余弦相似度）。"""
    if not vectors:
        return None
    matrix = normalize(np.array(vectors, dtype="float32"))
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def search_index(
    index: Optional[faiss.Index], query_vector: List[float], top_k: int
) -> List[tuple]:
    """返回 [(相似度, 位置下标), ...]，相似度已归一化到 [-1, 1]。"""
    if index is None or index.ntotal == 0:
        return []
    query = normalize(np.array([query_vector], dtype="float32"))
    k = min(top_k, index.ntotal)
    scores, indices = index.search(query, k)
    return [
        (float(score), int(idx))
        for score, idx in zip(scores[0], indices[0])
        if idx >= 0
    ]


def find_best_match_indices(text: str, candidates: List[str]) -> List[int]:
    """按相似度返回候选下标（用于"按专长描述找相似护航员"）。

    原实现每次都全量重算候选 embedding；现在命中缓存后只 embed 一次。
    """
    if not candidates:
        return []
    try:
        candidate_vectors = embed_batch(candidates)
        index = build_index(candidate_vectors)
        results = search_index(index, embed_input(text), len(candidates))
        return [idx for _, idx in results]
    except EmbeddingUnavailable as exc:
        logger.warning("向量匹配降级为顺序返回: %s", exc)
        return list(range(len(candidates)))
