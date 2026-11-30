"""偏好管理器：读取与展示客户偏好。"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from services.customer_behavior_service import CustomerBehaviorService

logger = logging.getLogger(__name__)


class PreferenceManager:
    """偏好的读写与人类可读摘要。"""

    def __init__(self, behavior_service: CustomerBehaviorService):
        self.service = behavior_service

    def get_preferences(self, customer_id: str) -> Dict[str, str]:
        return self.service.get_preferences(customer_id)

    def get_escort_id(self, customer_id: str) -> Optional[int]:
        value = self.get_preferences(customer_id).get("escort")
        try:
            return int(value) if value else None
        except (TypeError, ValueError):
            return None

    def summary(self, customer_id: str) -> Dict[str, Any]:
        prefs = self.get_preferences(customer_id)
        labels = {
            "escort": "常点护航员",
            "mode": "偏好模式",
            "map": "偏好地图",
            "time_period": "常约时段",
            "budget": "预算档位",
            "play_style": "打法偏好",
        }
        return {
            "raw": prefs,
            "readable": {
                labels.get(k, k): v for k, v in prefs.items() if v
            },
        }

    def clear(self, customer_id: str, preference_type: str) -> bool:
        return self.service.clear_preference(customer_id, preference_type)

    def refresh_from_order(self, customer_id: str, order: Dict[str, Any]) -> None:
        """由订单反推偏好（正常路径在 Service 内部已自动做，这里供补偿调用）。"""
        try:
            self.service._refresh_preferences(customer_id, order)
        except Exception as exc:
            logger.warning("刷新偏好失败: %s", exc)
