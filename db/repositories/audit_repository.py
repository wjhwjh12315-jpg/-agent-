"""审计日志仓储。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..base.session_manager import SessionManager
from ..models import AuditLog


class AuditRepository:
    """工具调用审计的读写。"""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager

    # ------------------------------------------------------------------
    def add(
        self,
        trace_id: str,
        action: str,
        risk: str = "",
        ok: bool = True,
        args_digest: str = "",
        detail: str = "",
        elapsed_ms: int = 0,
        actor: str = "supervisor",
        tokens: int = 0,
    ) -> int:
        with self.session_manager.session_scope() as session:
            row = AuditLog(
                trace_id=trace_id,
                actor=actor,
                action=action,
                risk=risk,
                ok=1 if ok else 0,
                args_digest=args_digest,
                detail=detail,
                elapsed_ms=int(elapsed_ms or 0),
                tokens=int(tokens or 0),
            )
            session.add(row)
            session.flush()
            return int(row.id)

    def list_recent(
        self, limit: int = 50, trace_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        with self.session_manager.session_scope() as session:
            query = session.query(AuditLog)
            if trace_id:
                query = query.filter(AuditLog.trace_id == trace_id)
            rows = query.order_by(AuditLog.id.desc()).limit(max(1, min(limit, 500))).all()
            return [self._to_dict(row) for row in rows]

    def list_for_metrics(self, limit: int = 2000) -> List[Dict[str, Any]]:
        """按 id 倒序取一批记录，供指标聚合使用（限制上限防止全表扫描）。"""
        with self.session_manager.session_scope() as session:
            rows = (
                session.query(AuditLog)
                .order_by(AuditLog.id.desc())
                .limit(max(1, min(limit, 10000)))
                .all()
            )
            return [self._to_dict(row) for row in rows]

    def count(self, trace_id: Optional[str] = None) -> int:
        with self.session_manager.session_scope() as session:
            query = session.query(AuditLog)
            if trace_id:
                query = query.filter(AuditLog.trace_id == trace_id)
            return query.count()

    # ------------------------------------------------------------------
    @staticmethod
    def _to_dict(row: AuditLog) -> Dict[str, Any]:
        return {
            "id": row.id,
            "trace_id": row.trace_id,
            "ts": row.ts.strftime("%Y-%m-%d %H:%M:%S") if row.ts else None,
            "actor": row.actor,
            "action": row.action,
            "risk": row.risk,
            "ok": bool(row.ok),
            "args_digest": row.args_digest,
            "detail": row.detail,
            "elapsed_ms": row.elapsed_ms,
            "tokens": row.tokens or 0,
        }
