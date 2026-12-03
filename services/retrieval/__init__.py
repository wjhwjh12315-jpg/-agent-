"""检索子包：稠密 + 稀疏 → RRF 融合 → 重排。

为什么单独成一个子包
--------------------
知识库服务（`knowledge_service.py`）负责"库"的事（存取、索引生命周期、降级），
检索算法（分词、BM25、融合、重排）是另一类关注点，混在一起会让两边都难改。

分层：

    tokenizer  ← 中文没有空格，先解决"怎么切"
    bm25       ← 稀疏检索（词频/逆文档频率），擅长精确词与专有名词
    fusion     ← RRF，把两路排名合成一路（只用排名，不用分数）
    rerank     ← 交叉编码器重排（可选），对 top-N 做精细打分

每一层都可以单独测试，也都可以单独关掉退化成上一版行为。
"""

from .bm25 import BM25Index
from .fusion import rrf_fuse
from .rerank import Reranker, build_reranker
from .tokenizer import tokenize

__all__ = ["BM25Index", "rrf_fuse", "Reranker", "build_reranker", "tokenize"]
