"""护航员相似度推荐：指定的人约不上时，按"专长"找替补。

为什么要 Embedding 而不是只按标签过滤
------------------------------------
规则过滤只能保证"模式对、地图对"，但客户要的可能是"稳、带新人不嫌烦、话少"这种
**描述性需求**，标签里没有。把护航员的专长文本和客户需求文本都编码成向量，
余弦相似度就能把"打法偏稳健"和"想要稳一点的"对上。

降级
----
没有 Embedding 凭据时退化为**词面重叠打分**（专长文本 vs 需求文本的 token 交集），
排序质量下降但不会不可用——和知识检索的降级策略保持一致。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from .text_embedding import EmbeddingUnavailable, embed_input, normalize

logger = logging.getLogger(__name__)

# 只取最有辨识度的字段拼成"专长文本"
_PROFILE_FIELDS = ("modes", "maps", "play_style", "tier", "rank_tier")


def build_profile_text(escort: Dict) -> str:
    """把护航员档案拼成一段可编码的文本。"""
    parts: List[str] = [str(escort.get("name") or "")]
    for field in _PROFILE_FIELDS:
        value = escort.get(field)
        if isinstance(value, (list, tuple)):
            parts.extend(str(item) for item in value if item)
        elif value:
            parts.append(str(value))
    if escort.get("gender"):
        parts.append(f"性别{escort['gender']}")
    if escort.get("bio"):
        parts.append(str(escort["bio"]))
    return " ".join(parts)


def build_query_text(
    mode: Optional[str] = None,
    map_name: Optional[str] = None,
    package: Optional[str] = None,
    requirement: Optional[str] = None,
    gender: Optional[str] = None,
) -> str:
    """把客户需求拼成查询文本。"""
    parts = [part for part in (mode, map_name, package, requirement) if part]
    if gender:
        parts.append(f"{gender}护航员")
    return " ".join(parts) or "护航"


def _cosine(a: List[float], b: List[float]) -> float:
    import numpy as np

    left = np.asarray(a, dtype="float32")
    right = np.asarray(b, dtype="float32")
    if left.size != right.size or left.size == 0:
        return 0.0
    left = normalize(left.reshape(1, -1))[0]
    right = normalize(right.reshape(1, -1))[0]
    return float(left @ right)


def _lexical_score(query: str, profile: str) -> float:
    """无 Embedding 时的兜底：按 2-gram 重叠率打分。"""
    def grams(text: str) -> set:
        text = (text or "").replace(" ", "")
        return {text[i : i + 2] for i in range(len(text) - 1)} or {text}

    query_grams = grams(query)
    profile_grams = grams(profile)
    if not query_grams:
        return 0.0
    return len(query_grams & profile_grams) / len(query_grams)


def rank_escorts(
    query_text: str,
    escorts: Sequence[Dict],
    top_n: int = 3,
    exclude_ids: Optional[Sequence[int]] = None,
) -> List[Dict]:
    """给候选护航员按"与需求的相似度"排序，返回带 similarity 的新列表。"""
    exclude = {int(i) for i in (exclude_ids or [])}
    candidates = [e for e in escorts if int(e.get("id", 0)) not in exclude]
    if not candidates:
        return []

    profiles = [build_profile_text(e) for e in candidates]

    vectors: List[List[float]] = []
    try:
        query_vector = embed_input(query_text)
        vectors = [embed_input(profile) for profile in profiles]
        scores = [_cosine(query_vector, vector) for vector in vectors]
        method = "embedding"
    except EmbeddingUnavailable as exc:
        logger.info("护航员相似度退回词面打分：%s", exc)
        scores = [_lexical_score(query_text, profile) for profile in profiles]
        method = "lexical"

    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)

    results: List[Dict] = []
    for escort, score in ranked[: max(1, top_n)]:
        item = dict(escort)
        item["similarity"] = round(float(score), 4)
        item["similarity_method"] = method
        results.append(item)
    return results
