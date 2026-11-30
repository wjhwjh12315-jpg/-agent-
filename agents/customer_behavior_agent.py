"""客户行为 Agent。

职责边界：画像判定交给 PatternAnalyzer（纯逻辑），召回候选交给
RecommendationService（规则），本 Agent 只负责把结论组织成话术。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from config.model_provider import create_chat_model, is_llm_configured
from config.settings import settings

from .customer_behavior import BehaviorRecorder, PatternAnalyzer, PreferenceManager

logger = logging.getLogger(__name__)


class CustomerBehaviorAgent:
    """客户画像与召回 Agent。"""

    def __init__(self, db=None, customer_id: Optional[str] = None):
        from services.customer_behavior_service import CustomerBehaviorService
        from services.escort_service import EscortService
        from services.recommendation_service import RecommendationService

        self.customer_id = customer_id or settings.default_customer_id
        self._db = db

        self.behavior_service = CustomerBehaviorService(db=db)
        self.escort_service = EscortService(db=db)
        self.recommendation_service = RecommendationService(db=db)

        self.pattern_analyzer = PatternAnalyzer(self.behavior_service, self.escort_service)
        self.behavior_recorder = BehaviorRecorder(self.behavior_service)
        self.preference_manager = PreferenceManager(self.behavior_service)

        self.llm = create_chat_model(temperature=0.7) if is_llm_configured() else None

    # ------------------------------------------------------------------
    def get_profile(self, customer_id: Optional[str] = None) -> Dict[str, Any]:
        return self.pattern_analyzer.analyze(customer_id or self.customer_id)

    def get_preferences(self, customer_id: Optional[str] = None) -> Dict[str, Any]:
        return self.preference_manager.summary(customer_id or self.customer_id)

    def get_statistics(self, customer_id: Optional[str] = None, days_back: int = 30):
        return self.pattern_analyzer.statistics(customer_id or self.customer_id, days_back)

    def get_behaviors(self, customer_id: Optional[str] = None, limit: int = 20):
        return self.pattern_analyzer.behaviors(customer_id or self.customer_id, limit)

    # ------------------------------------------------------------------
    def build_recall_candidates(self, customer_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.recommendation_service.build_candidates(customer_id or self.customer_id)

    async def generate_recall(self, customer_id: Optional[str] = None) -> Dict[str, Any]:
        """生成一条召回消息（LLM 可选）。"""
        cid = customer_id or self.customer_id
        candidates = self.build_recall_candidates(cid)
        if not candidates:
            return {"has_message": False, "message": "", "reason": "当前没有触发召回条件"}

        top = candidates[0]
        content = top["content"]
        if self.llm:
            polished = self.recommendation_service._polish(content)
            if polished:
                content = polished

        rec_id = self.behavior_service.repo.create_recommendation(
            customer_id=cid,
            recommendation_type=top["type"],
            content=content,
            escort_id=top.get("escort_id"),
        )
        return {
            "has_message": True,
            "recommendation_id": rec_id,
            "type": top["type"],
            "message": content,
        }

    def mark_sent(self, recommendation_id: int) -> bool:
        return self.behavior_service.repo.mark_recommendation_sent(recommendation_id)

    # ------------------------------------------------------------------
    def record_order(self, order: Dict[str, Any], amount: float = 0.0, session_id: str = "") -> bool:
        return self.behavior_recorder.record_order(self.customer_id, order, amount, session_id)

    def record_consultation(self, question: str, docs=None, session_id: str = "") -> bool:
        return self.behavior_recorder.record_consultation(
            self.customer_id, question, docs, session_id
        )
