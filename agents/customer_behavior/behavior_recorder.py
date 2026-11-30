"""行为记录器：把领域事件翻译成行为记录。"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from services.customer_behavior_service import CustomerBehaviorService

logger = logging.getLogger(__name__)


class BehaviorRecorder:
    """只负责"记下来"，不做分析。"""

    def __init__(self, behavior_service: CustomerBehaviorService):
        self.service = behavior_service

    def record_order(
        self, customer_id: str, order: Dict[str, Any], amount: float = 0.0, session_id: str = ""
    ) -> bool:
        return self.service.record_order(customer_id, order, amount, session_id)

    def record_consultation(
        self,
        customer_id: str,
        question: str,
        docs: Optional[list] = None,
        session_id: str = "",
    ) -> bool:
        return self.service.record_consultation(customer_id, question, docs, session_id)

    def record_aftersale(
        self, customer_id: str, order_no: str, reason: str, session_id: str = ""
    ) -> bool:
        return self.service.record_aftersale(customer_id, order_no, reason, session_id)

    def get_behaviors(self, customer_id: str, action_type: Optional[str] = None):
        return self.service.get_behaviors(customer_id, action_type)
