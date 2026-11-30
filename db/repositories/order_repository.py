"""约局订单数据访问对象。"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from ..base.interfaces import BaseOrderRepository
from ..base.session_manager import SessionManager
from ..models import Escort, Order
from config.time_config import time_config

_ORDER_UPDATABLE = {
    "escort_id", "escort_ids", "escort_names", "escort_count",
    "mode", "package", "map_name", "rounds", "target_w", "platform", "slots",
    "start_time", "end_time", "quote_snapshot", "total_amount",
    "deposit_status", "status", "remark",
}

# 创建时允许写入的字段 = 可更新字段 + 创建期一次性字段
_ORDER_CREATABLE = _ORDER_UPDATABLE | {"order_no", "customer_id", "session_id"}


class OrderRepository(BaseOrderRepository):
    """订单数据访问对象"""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    def create_order(self, **fields) -> int:
        payload = {k: v for k, v in fields.items() if k in _ORDER_CREATABLE}
        for key in ("start_time", "end_time"):
            if payload.get(key) is not None:
                payload[key] = time_config.to_naive(payload[key])
        with self.session_manager.session_scope() as session:
            order = Order(**payload)
            session.add(order)
            session.flush()
            return order.id

    def get_order(self, order_id: int) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            order = session.get(Order, order_id)
            return self._to_dict(order) if order else None

    def get_order_by_no(self, order_no: str) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            order = session.query(Order).filter(Order.order_no == order_no).first()
            return self._to_dict(order) if order else None

    def list_orders(
        self,
        status: Optional[str] = None,
        customer_id: Optional[str] = None,
        escort_id: Optional[int] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            query = session.query(Order)
            if status:
                query = query.filter(Order.status == status)
            if customer_id:
                query = query.filter(Order.customer_id == customer_id)
            if escort_id is not None:
                query = query.filter(Order.escort_id == escort_id)
            rows = query.order_by(Order.created_at.desc()).limit(limit).all()
            return [self._to_dict(o) for o in rows]

    def get_orders_by_period(
        self, start_time: datetime, end_time: datetime
    ) -> List[Dict[str, Any]]:
        """取开局时间落在区间内的订单（用于档期看板 / 通知）。"""
        start_naive = time_config.to_naive(start_time)
        end_naive = time_config.to_naive(end_time)
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(Order)
                .filter(Order.start_time >= start_naive, Order.start_time < end_naive)
                .order_by(Order.start_time)
                .all()
            )
            return [self._to_dict(o) for o in rows]

    def update_order(self, order_id: int, **fields) -> bool:
        payload = {k: v for k, v in fields.items() if k in _ORDER_UPDATABLE}
        if not payload:
            return False
        for key in ("start_time", "end_time"):
            if payload.get(key) is not None:
                payload[key] = time_config.to_naive(payload[key])
        with self.session_manager.session_scope() as session:
            order = session.get(Order, order_id)
            if not order:
                return False
            for key, value in payload.items():
                setattr(order, key, value)
            return True

    def count_orders(self, status: Optional[str] = None) -> int:
        with self.session_manager.session_scope() as session:
            query = session.query(Order)
            if status:
                query = query.filter(Order.status == status)
            return query.count()

    def _to_dict(self, order: Order) -> Dict[str, Any]:
        return {
            "id": order.id,
            "order_no": order.order_no,
            "customer_id": order.customer_id,
            "escort_id": order.escort_id,
            "escort_ids": order.escort_ids or ([order.escort_id] if order.escort_id else []),
            "escort_name": order.escort_names or (order.escort.name if order.escort else None),
            "escort_names": order.escort_names,
            "escort_count": order.escort_count or 1,
            "mode": order.mode,
            "package": order.package,
            "map_name": order.map_name,
            "rounds": order.rounds,
            "target_w": order.target_w,
            "platform": order.platform,
            "slots": order.slots,
            "start_time": time_config.to_aware(order.start_time),
            "end_time": time_config.to_aware(order.end_time),
            "quote_snapshot": order.quote_snapshot,
            "total_amount": order.total_amount,
            "deposit_status": order.deposit_status,
            "status": order.status,
            "remark": order.remark,
            "session_id": order.session_id,
            "created_at": time_config.to_aware(order.created_at),
            "updated_at": time_config.to_aware(order.updated_at),
        }
