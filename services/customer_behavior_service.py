"""客户行为与画像服务。

结构：记录 → 偏好 → 画像 → 召回。
偏好只保留有业务意义的类型（护航员 / 模式 / 地图 / 时段 / 预算 / 打法），
画像计算抽成纯函数，便于单测。
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from config.constants import BehaviorAction
from config.time_config import time_config
from db.db_router import DatabaseRouter, resolve_db

logger = logging.getLogger(__name__)

# 多久没下单算"沉睡"
RECALL_THRESHOLD_DAYS = 14


class CustomerBehaviorService:
    """客户行为服务。"""

    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.repo = self.db.customers

    # ------------------------------------------------------------------
    # 记录
    # ------------------------------------------------------------------
    def record_order(
        self,
        customer_id: str,
        order: Dict[str, Any],
        amount: float = 0.0,
        session_id: str = "",
    ) -> bool:
        """记录一次下单，并顺带刷新偏好。"""
        try:
            self.repo.record_behavior(
                customer_id=customer_id,
                action_type=BehaviorAction.ORDER.value,
                action_data={
                    "order_no": order.get("order_no"),
                    "mode": order.get("mode"),
                    "package": order.get("package"),
                    "map_name": order.get("map_name"),
                    "rounds": order.get("rounds"),
                    "start_time": str(order.get("start_time")),
                    "amount": amount,
                },
                escort_id=order.get("escort_id"),
                session_id=session_id,
            )
            self._refresh_preferences(customer_id, order)
            return True
        except Exception as exc:
            logger.warning("记录下单行为失败: %s", exc)
            return False

    def record_consultation(
        self,
        customer_id: str,
        question: str,
        knowledge_docs: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "",
    ) -> bool:
        try:
            self.repo.record_behavior(
                customer_id=customer_id,
                action_type=BehaviorAction.CONSULT.value,
                action_data={
                    "question": (question or "")[:500],
                    "hit_count": len(knowledge_docs or []),
                    "categories": sorted(
                        {d.get("category", "") for d in (knowledge_docs or []) if d.get("category")}
                    ),
                },
                session_id=session_id,
            )
            return True
        except Exception as exc:
            logger.warning("记录咨询行为失败: %s", exc)
            return False

    def record_aftersale(
        self, customer_id: str, order_no: str, reason: str, session_id: str = ""
    ) -> bool:
        try:
            self.repo.record_behavior(
                customer_id=customer_id,
                action_type=BehaviorAction.AFTERSALE.value,
                action_data={"order_no": order_no, "reason": (reason or "")[:200]},
                session_id=session_id,
            )
            return True
        except Exception as exc:
            logger.warning("记录售后行为失败: %s", exc)
            return False

    def _refresh_preferences(self, customer_id: str, order: Dict[str, Any]) -> None:
        if order.get("escort_id"):
            self.repo.update_preference(customer_id, "escort", str(order["escort_id"]))
        if order.get("mode"):
            self.repo.update_preference(customer_id, "mode", order["mode"])
        if order.get("map_name"):
            self.repo.update_preference(customer_id, "map", order["map_name"])

        start_time = order.get("start_time")
        if isinstance(start_time, datetime):
            self.repo.update_preference(customer_id, "time_period", self._period_of(start_time))

        amount = order.get("total_amount")
        if amount:
            self.repo.update_preference(customer_id, "budget", self._budget_band(float(amount)))

    @staticmethod
    def _period_of(dt: datetime) -> str:
        hour = dt.hour
        if 12 <= hour < 18:
            return "下午"
        if 18 <= hour < 23:
            return "晚上"
        if hour >= 23 or hour < 3:
            return "深夜"
        return "上午"

    @staticmethod
    def _budget_band(amount: float) -> str:
        if amount < 80:
            return "经济"
        if amount < 200:
            return "常规"
        return "高预算"

    # ------------------------------------------------------------------
    # 查询与画像
    # ------------------------------------------------------------------
    def get_preferences(self, customer_id: str) -> Dict[str, str]:
        """把偏好列表压成 {类型: 最高置信度的值}。"""
        rows = self.repo.get_preferences(customer_id)
        best: Dict[str, str] = {}
        for row in rows:  # 已按 confidence 降序
            best.setdefault(row["preference_type"], row["preference_value"])
        return best

    def analyze(self, customer_id: str, days_back: int = 90) -> Dict[str, Any]:
        """生成客户画像。"""
        orders = self.repo.get_behaviors(customer_id, BehaviorAction.ORDER.value, days_back)
        consults = self.repo.get_behaviors(
            customer_id, BehaviorAction.CONSULT.value, days_back
        )
        preferences = self.get_preferences(customer_id)

        if not orders:
            return {
                "customer_id": customer_id,
                "has_history": False,
                "total_orders": 0,
                "consultations": len(consults),
                "preferences": preferences,
                "should_recall": False,
            }

        escort_counter = Counter(
            b.get("escort_name") for b in orders if b.get("escort_name")
        )
        mode_counter = Counter(
            (b.get("action_data") or {}).get("mode")
            for b in orders
            if (b.get("action_data") or {}).get("mode")
        )
        map_counter = Counter(
            (b.get("action_data") or {}).get("map_name")
            for b in orders
            if (b.get("action_data") or {}).get("map_name")
        )
        hour_counter = Counter()
        for b in orders:
            raw = (b.get("action_data") or {}).get("start_time")
            if not raw:
                continue
            try:
                hour_counter[datetime.fromisoformat(str(raw)).hour] += 1
            except (ValueError, TypeError):
                continue

        last_order_at = orders[0]["created_at"] if orders else None
        days_since = None
        if last_order_at:
            delta = time_config.now() - time_config.to_aware(last_order_at)
            days_since = max(0, delta.days)

        return {
            "customer_id": customer_id,
            "has_history": True,
            "total_orders": len(orders),
            "consultations": len(consults),
            "favorite_escort": escort_counter.most_common(1)[0][0] if escort_counter else None,
            "favorite_mode": mode_counter.most_common(1)[0][0] if mode_counter else None,
            "favorite_map": map_counter.most_common(1)[0][0] if map_counter else None,
            "favorite_hour": hour_counter.most_common(1)[0][0] if hour_counter else None,
            "preferences": preferences,
            "days_since_last_order": days_since,
            "should_recall": bool(
                days_since is not None and days_since >= RECALL_THRESHOLD_DAYS
            ),
            "recall_threshold_days": RECALL_THRESHOLD_DAYS,
        }

    def get_statistics(self, customer_id: str, days_back: int = 30) -> Dict[str, Any]:
        return self.repo.get_statistics(customer_id, days_back)

    def get_behaviors(
        self,
        customer_id: str,
        action_type: Optional[str] = None,
        days_back: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self.repo.get_behaviors(customer_id, action_type, days_back)

    def clear_preference(self, customer_id: str, preference_type: str) -> bool:
        return self.repo.clear_preference(customer_id, preference_type)
