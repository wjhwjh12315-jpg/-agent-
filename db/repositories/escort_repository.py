"""护航员与档期数据访问对象。"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from ..base.interfaces import BaseAvailabilityRepository, BaseEscortRepository
from ..base.session_manager import SessionManager
from ..models import Escort, EscortAvailability
from config.time_config import time_config

# 允许通过 update_escort 修改的字段白名单，避免把 id / created_at 改坏
_ESCORT_UPDATABLE = {
    "name", "nickname", "gender", "modes", "maps", "rank_tier", "play_style",
    "tier", "accepts_account_share", "concurrent_limit", "rating",
    "status", "bio",
}


class EscortRepository(BaseEscortRepository, BaseAvailabilityRepository):
    """护航员 + 档期数据访问对象"""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    # ------------------------------------------------------------------
    # 护航员
    # ------------------------------------------------------------------
    def add_escort(self, name: str, **kwargs) -> int:
        with self.session_manager.session_scope() as session:
            escort = Escort(name=name, **{
                k: v for k, v in kwargs.items() if k in _ESCORT_UPDATABLE
            })
            session.add(escort)
            session.flush()
            return escort.id

    def get_escort_by_id(self, escort_id: int) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            escort = session.get(Escort, escort_id)
            return self._to_dict(escort) if escort else None

    def get_escort_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            escort = session.query(Escort).filter(Escort.name == name).first()
            return self._to_dict(escort) if escort else None

    def get_all_escorts(self) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            return [self._to_dict(e) for e in session.query(Escort).order_by(Escort.id).all()]

    def get_all_tiers(self) -> List[str]:
        with self.session_manager.session_scope() as session:
            rows = session.query(Escort.tier).distinct().all()
            return [r[0] for r in rows if r[0]]

    def update_escort(self, escort_id: int, **updates) -> bool:
        with self.session_manager.session_scope() as session:
            escort = session.get(Escort, escort_id)
            if not escort:
                return False
            for key, value in updates.items():
                if key in _ESCORT_UPDATABLE:
                    setattr(escort, key, value)
            return True

    def delete_escort(self, escort_id: int) -> bool:
        with self.session_manager.session_scope() as session:
            escort = session.get(Escort, escort_id)
            if not escort:
                return False
            session.delete(escort)
            return True

    def count_escorts(self) -> int:
        with self.session_manager.session_scope() as session:
            return session.query(Escort).count()

    # ------------------------------------------------------------------
    # 档期
    # ------------------------------------------------------------------
    def add_availability(
        self,
        escort_id: int,
        start_time: datetime,
        end_time: datetime,
        slots: int = 1,
        order_id: Optional[int] = None,
        status: str = "busy",
    ) -> int:
        with self.session_manager.session_scope() as session:
            row = EscortAvailability(
                escort_id=escort_id,
                start_time=time_config.to_naive(start_time),
                end_time=time_config.to_naive(end_time),
                slots=slots,
                order_id=order_id,
                status=status,
            )
            session.add(row)
            session.flush()
            return row.id

    def get_availabilities_by_date(
        self, escort_id: int, date: datetime
    ) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            start = datetime(date.year, date.month, date.day)
            end = start + timedelta(days=1)
            rows = (
                session.query(EscortAvailability)
                .filter(
                    EscortAvailability.escort_id == escort_id,
                    EscortAvailability.start_time < end,
                    EscortAvailability.end_time > start,
                )
                .order_by(EscortAvailability.start_time)
                .all()
            )
            return [self._availability_to_dict(r) for r in rows]

    def get_overlapping(
        self, escort_id: int, start_time: datetime, end_time: datetime
    ) -> List[Dict[str, Any]]:
        """取与该时段有重叠的占用行（半开区间语义：[start, end)）。"""
        start_naive = time_config.to_naive(start_time)
        end_naive = time_config.to_naive(end_time)
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(EscortAvailability)
                .filter(
                    EscortAvailability.escort_id == escort_id,
                    EscortAvailability.start_time < end_naive,
                    EscortAvailability.end_time > start_naive,
                )
                .all()
            )
            return [self._availability_to_dict(r) for r in rows]

    def occupied_slots(
        self, escort_id: int, start_time: datetime, end_time: datetime
    ) -> int:
        """该时段已被占用的席位数。"""
        return sum(row["slots"] for row in self.get_overlapping(escort_id, start_time, end_time))

    def set_status_by_order(self, order_id: int, status: str) -> bool:
        """按订单更新占用行状态（hold → busy）。"""
        with self.session_manager.session_scope() as session:
            changed = (
                session.query(EscortAvailability)
                .filter(EscortAvailability.order_id == order_id)
                .update({"status": status})
            )
            return changed > 0

    def delete_by_order(self, order_id: int) -> bool:
        with self.session_manager.session_scope() as session:
            deleted = (
                session.query(EscortAvailability)
                .filter(EscortAvailability.order_id == order_id)
                .delete()
            )
            return deleted > 0

    # ------------------------------------------------------------------
    def _to_dict(self, escort: Escort) -> Dict[str, Any]:
        return {
            "id": escort.id,
            "name": escort.name,
            "nickname": escort.nickname,
            "gender": escort.gender or "男",
            "modes": escort.modes or [],
            "maps": escort.maps or [],
            "rank_tier": escort.rank_tier,
            "play_style": escort.play_style,
            "tier": escort.tier,
            "accepts_account_share": bool(escort.accepts_account_share),
            "concurrent_limit": escort.concurrent_limit or 1,
            "rating": escort.rating,
            "status": escort.status,
            "bio": escort.bio or "",
        }

    def _availability_to_dict(self, row: EscortAvailability) -> Dict[str, Any]:
        return {
            "id": row.id,
            "escort_id": row.escort_id,
            "start_time": time_config.to_aware(row.start_time),
            "end_time": time_config.to_aware(row.end_time),
            "status": row.status,
            "slots": row.slots or 1,
            "order_id": row.order_id,
        }
