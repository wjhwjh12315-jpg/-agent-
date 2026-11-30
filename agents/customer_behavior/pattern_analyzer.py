"""模式分析器：把行为流水汇总成画像结论。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services.customer_behavior_service import CustomerBehaviorService
from services.escort_service import EscortService

logger = logging.getLogger(__name__)


class PatternAnalyzer:
    """客户画像分析。"""

    def __init__(
        self,
        behavior_service: CustomerBehaviorService,
        escort_service: Optional[EscortService] = None,
    ):
        self.service = behavior_service
        self.escort_service = escort_service

    def analyze(self, customer_id: str) -> Dict[str, Any]:
        profile = self.service.analyze(customer_id)
        escort_id = self.service.get_preferences(customer_id).get("escort")
        if escort_id and self.escort_service:
            try:
                escort = self.escort_service.get_by_id(int(escort_id))
                if escort:
                    profile["favorite_escort"] = escort["name"]
                    profile["favorite_escort_status"] = escort.get("status")
            except (TypeError, ValueError):
                pass
        return profile

    def preferences(self, customer_id: str) -> Dict[str, str]:
        return self.service.get_preferences(customer_id)

    def statistics(self, customer_id: str, days_back: int = 30) -> Dict[str, Any]:
        return self.service.get_statistics(customer_id, days_back)

    def behaviors(self, customer_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        return self.service.get_behaviors(customer_id)[:limit]
