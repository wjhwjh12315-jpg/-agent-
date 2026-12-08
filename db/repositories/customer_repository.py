"""客户行为 / 偏好 / 召回数据访问对象。"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from ..base.interfaces import BaseCustomerRepository
from ..base.session_manager import SessionManager
from ..models import CustomerBehavior, CustomerPreference, CustomerRecommendation, Escort
from config.time_config import time_config

_PREFERENCE_TYPES = {
    "escort", "mode", "map", "time_period", "budget", "play_style", "duration",
}


class CustomerRepository(BaseCustomerRepository):
    """客户侧数据访问对象"""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    # ------------------------------------------------------------------
    # 行为
    # ------------------------------------------------------------------
    def record_behavior(
        self,
        customer_id: str,
        action_type: str,
        action_data: Optional[Dict[str, Any]] = None,
        escort_id: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> int:
        with self.session_manager.session_scope() as session:
            row = CustomerBehavior(
                customer_id=customer_id,
                action_type=action_type,
                action_data=action_data,
                escort_id=escort_id,
                session_id=session_id,
            )
            session.add(row)
            session.flush()
            return row.id

    def get_behaviors(
        self,
        customer_id: str,
        action_type: Optional[str] = None,
        days_back: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            query = session.query(CustomerBehavior).filter(
                CustomerBehavior.customer_id == customer_id
            )
            if action_type:
                query = query.filter(CustomerBehavior.action_type == action_type)
            if days_back:
                cutoff = time_config.now_naive() - timedelta(days=days_back)
                query = query.filter(CustomerBehavior.created_at >= cutoff)
            rows = query.order_by(CustomerBehavior.created_at.desc()).all()
            return [self._behavior_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 偏好
    # ------------------------------------------------------------------
    def update_preference(
        self, customer_id: str, preference_type: str, preference_value: str
    ) -> bool:
        if preference_type not in _PREFERENCE_TYPES:
            return False
        with self.session_manager.session_scope() as session:
            row = (
                session.query(CustomerPreference)
                .filter(
                    CustomerPreference.customer_id == customer_id,
                    CustomerPreference.preference_type == preference_type,
                    CustomerPreference.preference_value == preference_value,
                )
                .first()
            )
            if row:
                row.confidence_score = (row.confidence_score or 0) + 1
                row.last_updated = time_config.now_naive()
            else:
                session.add(
                    CustomerPreference(
                        customer_id=customer_id,
                        preference_type=preference_type,
                        preference_value=preference_value,
                        confidence_score=1,
                    )
                )
            return True

    def decay_preference(
        self, customer_id: str, preference_type: str, preference_value: str, delta: int = 1
    ) -> bool:
        """降低某条偏好的置信度（下限 1）。用于冲突时给旧值降权。"""
        with self.session_manager.session_scope() as session:
            row = (
                session.query(CustomerPreference)
                .filter(
                    CustomerPreference.customer_id == customer_id,
                    CustomerPreference.preference_type == preference_type,
                    CustomerPreference.preference_value == preference_value,
                )
                .first()
            )
            if not row:
                return False
            row.confidence_score = max(1, int(row.confidence_score or 1) - max(1, delta))
            row.last_updated = time_config.now_naive()
            return True

    def get_preferences(
        self, customer_id: str, preference_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            query = session.query(CustomerPreference).filter(
                CustomerPreference.customer_id == customer_id
            )
            if preference_type:
                query = query.filter(CustomerPreference.preference_type == preference_type)
            rows = query.order_by(CustomerPreference.confidence_score.desc()).all()
            return [self._preference_to_dict(r) for r in rows]

    def clear_preference(self, customer_id: str, preference_type: str) -> bool:
        with self.session_manager.session_scope() as session:
            session.query(CustomerPreference).filter(
                CustomerPreference.customer_id == customer_id,
                CustomerPreference.preference_type == preference_type,
            ).delete()
            return True

    # ------------------------------------------------------------------
    # 召回
    # ------------------------------------------------------------------
    def create_recommendation(
        self,
        customer_id: str,
        recommendation_type: str,
        content: str,
        escort_id: Optional[int] = None,
    ) -> int:
        with self.session_manager.session_scope() as session:
            row = CustomerRecommendation(
                customer_id=customer_id,
                recommendation_type=recommendation_type,
                content=content,
                escort_id=escort_id,
            )
            session.add(row)
            session.flush()
            return row.id

    def get_pending_recommendations(self, customer_id: str) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(CustomerRecommendation)
                .filter(
                    CustomerRecommendation.customer_id == customer_id,
                    CustomerRecommendation.is_sent == 0,
                )
                .order_by(CustomerRecommendation.created_at.desc())
                .all()
            )
            return [self._recommendation_to_dict(r) for r in rows]

    def mark_recommendation_sent(self, recommendation_id: int) -> bool:
        with self.session_manager.session_scope() as session:
            row = session.get(CustomerRecommendation, recommendation_id)
            if not row:
                return False
            row.is_sent = 1
            row.sent_at = time_config.now_naive()
            return True

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def get_statistics(self, customer_id: str, days_back: int = 30) -> Dict[str, Any]:
        with self.session_manager.session_scope() as session:
            cutoff = time_config.now_naive() - timedelta(days=days_back)

            def _count(action_type: str) -> int:
                return (
                    session.query(CustomerBehavior)
                    .filter(
                        CustomerBehavior.customer_id == customer_id,
                        CustomerBehavior.action_type == action_type,
                        CustomerBehavior.created_at >= cutoff,
                    )
                    .count()
                )

            favorite = (
                session.query(
                    CustomerBehavior.escort_id,
                    Escort.name,
                    func_count(CustomerBehavior.escort_id),
                )
                .join(Escort, Escort.id == CustomerBehavior.escort_id)
                .filter(
                    CustomerBehavior.customer_id == customer_id,
                    CustomerBehavior.action_type == "order",
                )
                .group_by(CustomerBehavior.escort_id, Escort.name)
                .order_by(func_count(CustomerBehavior.escort_id).desc())
                .first()
            )

            last = (
                session.query(CustomerBehavior)
                .filter(
                    CustomerBehavior.customer_id == customer_id,
                    CustomerBehavior.action_type == "order",
                )
                .order_by(CustomerBehavior.created_at.desc())
                .first()
            )

            return {
                "total_behaviors": (
                    session.query(CustomerBehavior)
                    .filter(
                        CustomerBehavior.customer_id == customer_id,
                        CustomerBehavior.created_at >= cutoff,
                    )
                    .count()
                ),
                "order_count": _count("order"),
                "consultation_count": _count("consultation"),
                "favorite_escort_id": favorite[0] if favorite else None,
                "favorite_escort_name": favorite[1] if favorite else None,
                "favorite_escort_orders": favorite[2] if favorite else 0,
                "last_order_date": time_config.to_aware(last.created_at) if last else None,
                "days_since_last_order": (
                    (time_config.now_naive() - last.created_at).days if last else None
                ),
                "period_days": days_back,
            }

    # ------------------------------------------------------------------
    def _behavior_to_dict(self, row: CustomerBehavior) -> Dict[str, Any]:
        return {
            "id": row.id,
            "customer_id": row.customer_id,
            "action_type": row.action_type,
            "action_data": row.action_data,
            "escort_id": row.escort_id,
            "escort_name": row.escort.name if row.escort else None,
            "session_id": row.session_id,
            "created_at": time_config.to_aware(row.created_at),
        }

    def _preference_to_dict(self, row: CustomerPreference) -> Dict[str, Any]:
        return {
            "id": row.id,
            "customer_id": row.customer_id,
            "preference_type": row.preference_type,
            "preference_value": row.preference_value,
            "confidence_score": row.confidence_score,
            "last_updated": time_config.to_aware(row.last_updated),
        }

    def _recommendation_to_dict(self, row: CustomerRecommendation) -> Dict[str, Any]:
        return {
            "id": row.id,
            "customer_id": row.customer_id,
            "recommendation_type": row.recommendation_type,
            "content": row.content,
            "escort_id": row.escort_id,
            "is_sent": bool(row.is_sent),
            "created_at": time_config.to_aware(row.created_at),
            "sent_at": time_config.to_aware(row.sent_at),
        }


def func_count(column):
    """小工具：避免在模块顶层重复导入 sqlalchemy.func。"""
    from sqlalchemy import func

    return func.count(column)
