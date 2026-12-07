"""长期记忆仓储。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..base.session_manager import SessionManager
from ..models import MemoryItem
from config.time_config import time_config


class MemoryRepository:
    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    def add(
        self,
        customer_id: str,
        content: str,
        kind: str = "fact",
        importance: int = 3,
        session_id: str = "",
        embedding: Optional[List[float]] = None,
    ) -> int:
        with self.session_manager.session_scope() as session:
            row = MemoryItem(
                customer_id=customer_id,
                session_id=session_id,
                kind=kind,
                content=content,
                importance=max(1, min(int(importance or 3), 5)),
                embedding=embedding,
            )
            session.add(row)
            session.flush()
            return int(row.id)

    def list_by_customer(self, customer_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(MemoryItem)
                .filter(MemoryItem.customer_id == customer_id)
                .order_by(MemoryItem.id.desc())
                .limit(max(1, min(limit, 1000)))
                .all()
            )
            return [self._to_dict(row) for row in rows]

    def touch(self, item_id: int) -> None:
        """召回后更新 last_used_at（时效分靠它，也便于统计哪些记忆有用）。"""
        with self.session_manager.session_scope() as session:
            row = session.query(MemoryItem).filter(MemoryItem.id == item_id).first()
            if row:
                row.last_used_at = time_config.now_naive()

    def count(self, customer_id: Optional[str] = None) -> int:
        with self.session_manager.session_scope() as session:
            query = session.query(MemoryItem)
            if customer_id:
                query = query.filter(MemoryItem.customer_id == customer_id)
            return query.count()

    def delete(self, item_id: int) -> bool:
        with self.session_manager.session_scope() as session:
            deleted = session.query(MemoryItem).filter(MemoryItem.id == item_id).delete()
            return deleted > 0

    # ------------------------------------------------------------------
    @staticmethod
    def _to_dict(row: MemoryItem) -> Dict[str, Any]:
        return {
            "id": row.id,
            "customer_id": row.customer_id,
            "session_id": row.session_id,
            "kind": row.kind,
            "content": row.content,
            "importance": row.importance,
            "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S") if row.created_at else None,
            "last_used_at": row.last_used_at.strftime("%Y-%m-%d %H:%M:%S") if row.last_used_at else None,
        }
