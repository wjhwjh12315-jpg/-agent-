"""检索参数（可用环境变量覆盖，不用改代码）。

为什么要做成配置
----------------
召回宽度、融合 k、精排条数这些都是**要按语料调**的参数：
知识 26 条时 top_k=20 就是全库，知识 2000 条时同样的值会明显变慢。
放环境变量，运营/部署时可调，不用发版。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict

DEFAULTS = {
    "RAG_DENSE_TOP_K": "20",
    "RAG_SPARSE_TOP_K": "20",
    "RAG_RRF_K": "60",
    "RAG_FUSE_TOP_K": "12",
    "RAG_FINAL_TOP_K": "3",
    "RAG_RERANK": "auto",
    "RAG_RERANK_MODEL": "BAAI/bge-reranker-base",
    "RAG_DENSE_WEIGHT": "1.0",
    "RAG_SPARSE_WEIGHT": "1.0",
}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, DEFAULTS.get(name, default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, DEFAULTS.get(name, default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_k: int = 20      # 稠密召回宽度
    sparse_top_k: int = 20     # 稀疏召回宽度
    rrf_k: int = 60            # RRF 平滑常数
    fuse_top_k: int = 12       # 融合后进精排的条数
    final_top_k: int = 3       # 最终返回条数
    rerank_mode: str = "auto"  # auto / cross / lexical / off
    rerank_model: str = "BAAI/bge-reranker-base"
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    def channel_weights(self) -> Dict[str, float]:
        return {"dense": self.dense_weight, "sparse": self.sparse_weight}

    def describe(self) -> Dict[str, object]:
        return {
            "dense_top_k": self.dense_top_k,
            "sparse_top_k": self.sparse_top_k,
            "rrf_k": self.rrf_k,
            "fuse_top_k": self.fuse_top_k,
            "final_top_k": self.final_top_k,
            "rerank_mode": self.rerank_mode,
            "rerank_model": self.rerank_model,
            "weights": self.channel_weights(),
        }


@lru_cache(maxsize=1)
def get_retrieval_config() -> RetrievalConfig:
    return RetrievalConfig(
        dense_top_k=_int("RAG_DENSE_TOP_K", 20),
        sparse_top_k=_int("RAG_SPARSE_TOP_K", 20),
        rrf_k=_int("RAG_RRF_K", 60),
        fuse_top_k=_int("RAG_FUSE_TOP_K", 12),
        final_top_k=_int("RAG_FINAL_TOP_K", 3),
        rerank_mode=os.getenv("RAG_RERANK", DEFAULTS["RAG_RERANK"]).strip().lower(),
        rerank_model=os.getenv("RAG_RERANK_MODEL", DEFAULTS["RAG_RERANK_MODEL"]),
        dense_weight=_float("RAG_DENSE_WEIGHT", 1.0),
        sparse_weight=_float("RAG_SPARSE_WEIGHT", 1.0),
    )


def reset_retrieval_config() -> None:
    """测试用：改了环境变量后重新读取。"""
    get_retrieval_config.cache_clear()
