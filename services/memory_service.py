"""分层记忆。

三层结构（对应简历第 3 条）
--------------------------
| 层 | 存哪 | 生命周期 | 用途 |
|---|---|---|---|
| 短期 | 会话内最近 N 轮消息 | 会话级 | 多轮对话的上下文 |
| 摘要 | memory_items(kind=summary) | 长期 | 窗口占用 60% 时把旧消息压缩成一条 |
| 长期 | memory_items(fact/preference/event) | 长期 | 跨会话召回 |

召回打分
--------
    score = 语义相似度 × 0.6 + 时效 × 0.3 + 重要度 × 0.1

为什么是这个权重：客户说"上次那个女护航员不错"，语义最关键；
但三个月前的偏好和昨天的偏好不该同权，所以要有时效；
重要度作为兜底（比如"不接受上号"这种红线，再旧也要能召回）。

降级：没有 Embedding 时语义分用 2-gram 重叠替代，排序仍可用。
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from db.db_router import DatabaseRouter, resolve_db
from config.time_config import time_config

logger = logging.getLogger(__name__)

WEIGHT_SEMANTIC = 0.6
WEIGHT_RECENCY = 0.3
WEIGHT_IMPORTANCE = 0.1

DEFAULT_TOP_K = 5
RECENCY_HALF_LIFE_DAYS = 30.0

# 短期窗口与摘要触发比例：占满 60% 就开始滚动压缩
HISTORY_WINDOW_MESSAGES = 20
SUMMARY_TRIGGER_RATIO = 0.6
SUMMARY_MAX_CHARS = 400


class MemoryService:
    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.repo = self.db.memory

    # ------------------------------------------------------------------
    def remember(
        self,
        content: str,
        customer_id: str = "default_customer",
        kind: str = "fact",
        importance: int = 3,
        session_id: str = "",
    ) -> int:
        """写入一条长期记忆（顺手做向量化，失败就只存文本）。"""
        content = (content or "").strip()
        if not content:
            raise ValueError("记忆内容不能为空")

        embedding = None
        try:
            from .text_embedding import embed_input

            embedding = embed_input(content)
        except Exception as exc:  # 没有 Embedding 凭据也要能记
            logger.info("记忆未向量化（%s），召回时退化为词面匹配", exc)

        return self.repo.add(
            customer_id=customer_id,
            content=content,
            kind=kind,
            importance=importance,
            session_id=session_id,
            embedding=embedding,
        )

    # ------------------------------------------------------------------
    def recall(
        self,
        query: str,
        customer_id: str = "default_customer",
        top_k: int = DEFAULT_TOP_K,
    ) -> List[Dict[str, Any]]:
        """按三因子打分召回 Top-K。"""
        items = self.repo.list_by_customer(customer_id)
        if not items:
            return []

        query_vector = self._embed(query)
        # 与落库口径一致（北京时间 naive）；用 datetime.now() 在 UTC 机器上会算错时效分
        now = time_config.now_naive()

        scored: List[Dict[str, Any]] = []
        for item in items:
            semantic = self._semantic_score(query, query_vector, item)
            recency = self._recency_score(item.get("created_at"), now)
            importance = (max(1, min(int(item.get("importance") or 3), 5)) - 1) / 4
            score = (
                WEIGHT_SEMANTIC * semantic
                + WEIGHT_RECENCY * recency
                + WEIGHT_IMPORTANCE * importance
            )
            item = dict(item)
            item["score"] = round(score, 4)
            item["factors"] = {
                "semantic": round(semantic, 4),
                "recency": round(recency, 4),
                "importance": round(importance, 4),
            }
            scored.append(item)

        scored.sort(key=lambda it: it["score"], reverse=True)
        top = scored[: max(1, int(top_k))]
        for item in top:
            try:
                self.repo.touch(item["id"])
            except Exception:
                pass
        return top

    def build_prompt_block(
        self, query: str, customer_id: str = "default_customer", top_k: int = DEFAULT_TOP_K
    ) -> str:
        """把召回结果拼成提示词片段；没有记忆返回空串。"""
        items = self.recall(query, customer_id, top_k)
        if not items:
            return ""
        lines = ["【长期记忆】（可能过时，与客户当前说法冲突时以当前为准）"]
        for item in items:
            lines.append(f"- [{item['kind']}] {item['content']}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def maybe_summarize(
        self,
        messages: Sequence[Any],
        customer_id: str = "default_customer",
        session_id: str = "",
        window: int = HISTORY_WINDOW_MESSAGES,
        ratio: float = SUMMARY_TRIGGER_RATIO,
    ) -> Optional[Dict[str, Any]]:
        """窗口占用超过 60% 时，把最早的几条压成一条摘要记忆。

        抽取式摘要（不调模型）：对每条旧消息取前 60 字拼接。
        好处是零成本、可复现；代价是不如生成式通顺——但这个场景够用。
        """
        if not messages:
            return None

        trigger = max(2, int(window * ratio))
        if len(messages) < trigger:
            return None

        keep_recent = max(2, window - trigger)      # 保留最近几条不压
        old = list(messages)[: max(0, len(messages) - keep_recent)]
        if not old:
            return None

        parts: List[str] = []
        for message in old:
            text = (getattr(message, "content", "") or "").strip().replace("\n", " ")
            if text:
                parts.append(text[:60])

        summary = "此前聊过：" + "；".join(parts)
        summary = summary[:SUMMARY_MAX_CHARS]

        item_id = self.remember(
            content=summary,
            customer_id=customer_id,
            kind="summary",
            importance=4,
            session_id=session_id,
        )
        return {"id": item_id, "summary": summary, "compressed": len(old)}

    # ------------------------------------------------------------------
    @staticmethod
    def _embed(text: str) -> Optional[List[float]]:
        if not text:
            return None
        try:
            from .text_embedding import embed_input

            return embed_input(text)
        except Exception:
            return None

    def _semantic_score(
        self, query: str, query_vector: Optional[List[float]], item: Dict[str, Any]
    ) -> float:
        item_vector = item.get("embedding")
        if query_vector and item_vector:
            import numpy as np

            from .text_embedding import normalize

            left = np.asarray(query_vector, dtype="float32").reshape(1, -1)
            right = np.asarray(item_vector, dtype="float32").reshape(1, -1)
            if left.shape == right.shape:
                cosine = float((normalize(left) @ normalize(right).T)[0][0])
                return max(0.0, min(1.0, cosine))
        return self._lexical_score(query, item.get("content") or "")

    @staticmethod
    def _lexical_score(query: str, content: str) -> float:
        def grams(text: str) -> set:
            text = (text or "").replace(" ", "")
            return {text[i : i + 2] for i in range(len(text) - 1)} or {text}

        query_grams = grams(query)
        if not query_grams:
            return 0.0
        return len(query_grams & grams(content)) / len(query_grams)

    @staticmethod
    def _recency_score(created_at: Optional[str], now: datetime) -> float:
        """半衰期 30 天的指数衰减。"""
        if not created_at:
            return 0.0
        try:
            created = datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return 0.0
        days = max(0.0, (now - created).total_seconds() / 86400)
        return math.exp(-days * math.log(2) / RECENCY_HALF_LIFE_DAYS)

    # ------------------------------------------------------------------
    def stats(self, customer_id: Optional[str] = None) -> Dict[str, Any]:
        items = self.repo.list_by_customer(customer_id or "default_customer")
        by_kind: Dict[str, int] = {}
        for item in items:
            by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
        return {
            "total": len(items),
            "by_kind": by_kind,
            "weights": {
                "semantic": WEIGHT_SEMANTIC,
                "recency": WEIGHT_RECENCY,
                "importance": WEIGHT_IMPORTANCE,
            },
            "window": HISTORY_WINDOW_MESSAGES,
            "summary_trigger": SUMMARY_TRIGGER_RATIO,
        }


def recent_cutoff(days: int) -> datetime:
    return datetime.now() - timedelta(days=days)
