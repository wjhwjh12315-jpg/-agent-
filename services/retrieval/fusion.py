"""RRF（Reciprocal Rank Fusion）融合。

为什么用 RRF 而不是"分数加权求和"
--------------------------------
稠密检索的分数是余弦相似度（0~1），稀疏检索是 BM25 分数（0~20+），
两者**量纲不同**，直接加权求和必须先做归一化，
而归一化会随语料变化漂移——今天调的权重，明天换一批知识就失效了。

RRF 只用**排名**，不看分数：

    score(d) = Σ_channels  w_c / (k + rank_c(d))

k 通常取 60：它的作用是把"第 1 名"和"第 2 名"的差距压平
（1/61 vs 1/62），避免某一路的第 1 名直接决定最终结果。
这正是我们要的：**两路投票，而不是一路说了算**。

参考：Cormack et al., 2009, "Reciprocal Rank Fusion outperforms Condorcet
and individual Rank Learning Methods"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

DEFAULT_RRF_K = 60


@dataclass
class FusedHit:
    doc_id: str
    score: float
    ranks: Dict[str, int] = field(default_factory=dict)

    @property
    def channels(self) -> List[str]:
        """命中了哪几路（按排名先后）。"""
        return [name for name, _ in sorted(self.ranks.items(), key=lambda kv: kv[1])]

    def to_dict(self) -> Dict[str, object]:
        return {"score": round(self.score, 6), "ranks": dict(self.ranks)}


def rrf_fuse(
    channels: Mapping[str, Sequence[str]],
    k: int = DEFAULT_RRF_K,
    weights: Optional[Mapping[str, float]] = None,
    top_n: Optional[int] = None,
) -> List[FusedHit]:
    """把多路排名融合成一路。

    channels: {"dense": [doc_id, ...], "sparse": [doc_id, ...]}，每路按相关性降序
    weights:  可选，给某一路加权（例如更信任稠密检索就 dense=1.2）
    top_n:    截断长度
    """
    weights = weights or {}
    scores: Dict[str, float] = {}
    ranks: Dict[str, Dict[str, int]] = {}

    for name, ids in channels.items():
        weight = float(weights.get(name, 1.0))
        if weight <= 0:
            continue
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            ranks.setdefault(doc_id, {})[name] = rank

    hits = [FusedHit(doc_id=doc_id, score=score, ranks=ranks[doc_id]) for doc_id, score in scores.items()]

    # 排序必须确定：分数相同则"最好排名更靠前"的优先，再按 id 兜底
    hits.sort(key=lambda hit: (-hit.score, min(hit.ranks.values()), hit.doc_id))
    return hits[:top_n] if top_n else hits


def channel_names(channels: Iterable[str]) -> str:
    """给日志/接口用的可读描述，例如 "dense+sparse"。"""
    return "+".join(sorted(set(channels)))
