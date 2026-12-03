"""BM25 稀疏检索（纯 Python，内存态）。

为什么用 BM25 而不是"关键词命中数"
---------------------------------
关键词命中数（旧实现）有三个硬伤：
1. 长文档天然占优（关键词多）；BM25 用文档长度归一化抵掉这个偏差；
2. 常见词（"价格"）和稀有词（"曼德尔砖"）权重一样；BM25 的 IDF 会压制常见词；
3. 词频饱和缺失：出现 5 次和出现 1 次权重相同；BM25 有 k1 饱和。

为什么自己写而不是上 elasticsearch / rank_bm25
---------------------------------------------
语料 26 条、单机、只读为主。一个 60 行的实现足够，且零依赖、可单测。
真正需要 ES 的场景是百万级语料 + 复杂聚合查询，不是这里。

公式（BM25 Okapi）：

    score(q, d) = Σ_t IDF(t) · (tf · (k1 + 1)) / (tf + k1 · (1 - b + b · |d| / avgdl))

    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .tokenizer import tokenize

DEFAULT_K1 = 1.5   # 词频饱和点：越大越"容忍"高频词
DEFAULT_B = 0.75   # 长度归一化强度：0 = 完全不归一，1 = 完全按长度惩罚


class BM25Index:
    """不可变索引：构建一次，之后只读（重建由上层触发）。"""

    def __init__(
        self,
        documents: Sequence[Tuple[str, str]],
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        """
        documents: [(doc_id, text), ...]，text 建议拼上关键词字段一起索引。
        """
        self.doc_ids: List[str] = []
        self._term_freqs: List[Dict[str, int]] = []
        self._lengths: List[int] = []
        self._idf: Dict[str, float] = {}

        total_length = 0
        doc_freq: Dict[str, int] = {}

        for doc_id, text in documents:
            tokens = tokenize(text)
            freqs: Dict[str, int] = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.doc_ids.append(doc_id)
            self._term_freqs.append(freqs)
            self._lengths.append(len(tokens))
            total_length += len(tokens)
            for token in freqs:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        self._n_docs = len(self.doc_ids)
        self._avg_length = (total_length / self._n_docs) if self._n_docs else 0.0
        self.k1 = k1
        self.b = b

        # IDF：+0.5 与 ln(1+·) 保证非负，避免常见词得负分把结果压没
        for token, df in doc_freq.items():
            self._idf[token] = math.log(
                1 + (self._n_docs - df + 0.5) / (df + 0.5)
            )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._n_docs

    def score(self, query: str, index: int) -> float:
        """单篇文档的 BM25 分数。"""
        freqs = self._term_freqs[index]
        length = self._lengths[index] or 1
        denominator_len = 1 - self.b + self.b * (length / (self._avg_length or 1))

        total = 0.0
        for token in tokenize(query):
            tf = freqs.get(token)
            if not tf:
                continue
            idf = self._idf.get(token, 0.0)
            total += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * denominator_len)
        return total

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """返回 [(doc_id, score)]，按分数降序；0 分的候选直接丢弃。

        丢弃 0 分很重要：完全不相干的查询应该返回空列表，
        而不是"全库按 0 分排序"——后者会让上层误以为检索成功。
        """
        scored: List[Tuple[str, float]] = []
        for index, doc_id in enumerate(self.doc_ids):
            value = self.score(query, index)
            if value > 0:
                scored.append((doc_id, value))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, int(top_k))]
