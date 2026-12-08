"""重排（rerank）。

三个实现，按可用性自动降级
--------------------------
| 实现 | 依赖 | 何时用 | 效果 |
|---|---|---|---|
| `CrossEncoderReranker` | `sentence-transformers` + 模型权重 | 装了依赖且能加载模型 | 最好，query 与 doc 逐对编码，能处理同义改写 |
| `NullReranker` | 无 | **默认兜底**：没有模型时 | 不重排，保留 RRF 顺序 |
| `LexicalReranker` | 无 | 显式开启（`RAG_RERANK=lexical`） | 无同义词能力，实测会破坏 RRF 顺序 |

为什么"没有模型就不重排"，而不是"用词法凑一个"
--------------------------------------------
词法重排只看字符/词重叠，处理不了同义改写。实测在 26 条知识上，
它会把"双护怎么算钱"的正确条目挤到第 2 位（因为"下单流程"里也出现了"双护"）。
**排序层加噪声比不加更糟**——所以默认宁可不重排，把决定权交给 RRF 的两路投票。
`lexical` 保留为显式开关，用于对比实验。

为什么真的需要 CrossEncoder
-------------------------
RRF 的分数粒度很粗（1/61 与 1/62 几乎相等），融合后的前 10 条区分度不足。
CrossEncoder 把 (query, doc) 拼在一起编码，能判断语义相关性，
是 RRF 之后最有效的精排手段。代价是延迟（CPU 上 12 对约 100~300ms）
和模型体积（几百 MB），所以设计成可选。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .tokenizer import tokenize

logger = logging.getLogger(__name__)

DEFAULT_CROSS_ENCODER_MODEL = "BAAI/bge-reranker-base"

RerankItem = Tuple[str, str]   # (doc_id, text)


class Reranker:
    """重排器接口：输入 (query, 候选)，输出按新分数排序的 doc_id。"""

    name = "none"

    def rerank(
        self, query: str, candidates: Sequence[RerankItem], top_n: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class NullReranker(Reranker):
    """不重排：保留融合顺序（分数置 0，由上层用 RRF 分）。"""

    name = "none"

    def rerank(self, query, candidates, top_n=None):
        items = [(doc_id, 0.0) for doc_id, _ in candidates]
        return items[:top_n] if top_n else items


class LexicalReranker(Reranker):
    """词法重排：只在候选集内建一个微型 BM25，做配对级打分。

    注意这是**在候选内**计算，IDF 反映的是"这个词在候选里有多区分"，
    而不是全库统计——这是有意的：重排只关心候选之间谁更相关。
    """

    name = "lexical"

    def rerank(self, query, candidates, top_n=None):
        if not candidates:
            return []
        index = BM25Index([(doc_id, text) for doc_id, text in candidates])
        query_tokens = set(tokenize(query))
        scored: List[Tuple[str, float]] = []
        for position, (doc_id, _text) in enumerate(candidates):
            base = index.score(query, position)
            # 覆盖率加成：query 里的不同词命中越多越好（BM25 本身不直接编码覆盖率）
            doc_text = candidates[position][1]
            doc_tokens = set(tokenize(doc_text))
            coverage = (
                len(query_tokens & doc_tokens) / len(query_tokens) if query_tokens else 0.0
            )
            scored.append((doc_id, base * (1 + coverage)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n] if top_n else scored


class CrossEncoderReranker(Reranker):
    """交叉编码器重排：把 (query, doc) 拼接后过一遍模型，得到相关性分数。"""

    name = "cross-encoder"

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _is_cached(self) -> bool:
        """模型权重是否已经在本地缓存里。

        有缓存就不要让 huggingface_hub 去 HEAD 检查版本——断网时那个请求会
        重试 5 次、每次退避，实测能把一次检索卡成 7 分钟。
        """
        import os
        from pathlib import Path

        hf_home = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        folder = self.model_name.replace("/", "--")
        return (Path(hf_home) / "hub" / f"models--{folder}").exists()

    def _load(self):
        if self._model is not None:
            return self._model

        cached = self._is_cached()
        if cached:
            # 关键：HF_HUB_OFFLINE 是 huggingface_hub **导入时**读取的常量，
            # 必须在 import sentence_transformers 之前设。
            # 只在构造参数上给 local_files_only 不够——sentence-transformers 自己会去
            # HEAD `modules.json`，断网时重试 5 次、每次退避（实测首字被拖到 2 分钟）。
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        else:
            # 没缓存要下载：给 HEAD / 下载各自短超时，别让网络抖动拖死请求线程
            os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

        # 延迟导入：没装 sentence-transformers 时不影响其它重排器
        from sentence_transformers import CrossEncoder  # type: ignore

        logger.info("加载重排模型（%s）：%s", "本地缓存" if cached else "首次下载", self.model_name)
        self._model = CrossEncoder(self.model_name, local_files_only=cached)
        return self._model

    def rerank(self, query, candidates, top_n=None):
        if not candidates:
            return []
        model = self._load()
        pairs = [[query, text] for _, text in candidates]
        scores = model.predict(pairs)

        scored = [
            (doc_id, float(score))
            for (doc_id, _), score in zip(candidates, scores)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n] if top_n else scored

    def describe(self) -> str:
        return f"cross-encoder:{self.model_name}"


def build_reranker(mode: Optional[str] = None, model_name: Optional[str] = None) -> Reranker:
    """按环境变量/参数选择重排器，失败一律降级。

    mode:
      * `auto`（默认）—— 有 CrossEncoder 就用；没有就**不做重排**（保留 RRF 顺序）
      * `cross`        —— 明确要 CrossEncoder；不可用时退到词法重排
      * `lexical`      —— 只用语法重排（用于 A/B 对比或没有模型时的实验）
      * `off`          —— 关闭

    `auto` 为什么降级到"不重排"而不是"词法重排"
    ------------------------------------------------
    实测（26 条知识、20 个客户口语问法）：词法重排在同义改写上会**破坏 RRF 顺序**。
    典型反例——"双护怎么算钱"，正确条目是"单护和双护价格不同…"，
    但词法重排因为"怎么/算钱"的字符重叠把"下单流程"那条顶到了第 1 位。
    同义词（算钱 ↔ 价格）正是词法方法的盲区，而 CrossEncoder 能处理。

    结论：**没有语义重排能力时，宁可不重排**。RRF 的两路投票已经比单路好，
    强行加一层噪声更大的排序只会更差。这不是偷懒，是实测后的取舍。
    """
    mode = (mode or os.getenv("RAG_RERANK", "auto")).strip().lower()
    model_name = model_name or os.getenv("RAG_RERANK_MODEL", DEFAULT_CROSS_ENCODER_MODEL)

    if mode == "off":
        return NullReranker()
    if mode == "lexical":
        return LexicalReranker()

    # auto / cross：先试着上交叉编码器
    try:
        reranker = CrossEncoderReranker(model_name)
        reranker._load()          # 主动触发一次加载，把失败暴露在这里而不是首次请求时
        return reranker
    except Exception as exc:      # 没装依赖 / 下不动模型 / 显存不足
        if mode == "cross":
            # 明确要 cross 的人通常是想"尽量上模型"，退到词法还能起点作用
            logger.warning("交叉编码器不可用（%s），已降级为词法重排", exc)
            return LexicalReranker()
        logger.info(
            "未检测到交叉编码器（%s），本次不做重排，直接使用 RRF 融合顺序。"
            "需要精排请安装 sentence-transformers 并设置 RAG_RERANK_MODEL。",
            exc,
        )
        return NullReranker()
