"""AutoDream 运行记录仓储（任务锁 + 检查点）。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from ..base.session_manager import SessionManager
from ..models import DreamRun
from config.time_config import time_config


class DreamRepository:
    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    # ------------------------------------------------------------------
    def try_lock(self, customer_id: str, ttl_minutes: int = 10) -> Optional[int]:
        """尝试拿任务锁。已有未超时的 running 记录就返回 None。"""
        now = time_config.now_naive()
        deadline = now - timedelta(minutes=ttl_minutes)

        with self.session_manager.session_scope() as session:
            running = (
                session.query(DreamRun)
                .filter(
                    DreamRun.customer_id == customer_id,
                    DreamRun.status == "running",
                    DreamRun.started_at >= deadline,
                )
                .first()
            )
            if running is not None:
                return None

            # 死锁（超时的 running）直接标失败，避免永久卡住
            session.query(DreamRun).filter(
                DreamRun.customer_id == customer_id,
                DreamRun.status == "running",
                DreamRun.started_at < deadline,
            ).update({"status": "failed", "error": "锁超时自动释放", "finished_at": now})

            row = DreamRun(customer_id=customer_id, status="running", started_at=now)
            session.add(row)
            session.flush()
            return int(row.id)

    def finish(
        self,
        run_id: int,
        status: str,
        checkpoint_id: int = 0,
        processed: int = 0,
        applied: int = 0,
        skipped: int = 0,
        conflicts: int = 0,
        error: Optional[str] = None,
    ) -> None:
        with self.session_manager.session_scope() as session:
            row = session.query(DreamRun).filter(DreamRun.id == run_id).first()
            if not row:
                return
            row.status = status
            row.checkpoint_id = int(checkpoint_id or 0)
            row.processed = int(processed or 0)
            row.applied = int(applied or 0)
            row.skipped = int(skipped or 0)
            row.conflicts = int(conflicts or 0)
            row.finished_at = time_config.now_naive()
            row.error = error

    # ------------------------------------------------------------------
    def last_success(self, customer_id: str) -> Optional[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            row = (
                session.query(DreamRun)
                .filter(DreamRun.customer_id == customer_id, DreamRun.status == "succeeded")
                .order_by(DreamRun.id.desc())
                .first()
            )
            return self._to_dict(row) if row else None

    def list_runs(self, customer_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(DreamRun)
                .filter(DreamRun.customer_id == customer_id)
                .order_by(DreamRun.id.desc())
                .limit(max(1, min(limit, 100)))
                .all()
            )
            return [self._to_dict(row) for row in rows]

    def count(self, customer_id: Optional[str] = None) -> int:
        with self.session_manager.session_scope() as session:
            query = session.query(DreamRun)
            if customer_id:
                query = query.filter(DreamRun.customer_id == customer_id)
            return query.count()

    # ------------------------------------------------------------------
    @staticmethod
    def _to_dict(row: DreamRun) -> Dict[str, Any]:
        def fmt(value: Optional[datetime]) -> Optional[str]:
            return value.strftime("%Y-%m-%d %H:%M:%S") if value else None

        return {
            "id": row.id,
            "customer_id": row.customer_id,
            "status": row.status,
            "checkpoint_id": row.checkpoint_id,
            "processed": row.processed,
            "applied": row.applied,
            "skipped": row.skipped,
            "conflicts": row.conflicts,
            "started_at": fmt(row.started_at),
            "finished_at": fmt(row.finished_at),
            "error": row.error,
        }
