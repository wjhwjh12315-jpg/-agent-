"""审计服务：把工具调用写进 `audit_logs`。

为什么审计要在 Service 层做一层薄封装
------------------------------------
* 仓储只管 SQL，**摘要/截断**这类"安全策略"属于业务关注点；
* 上层（ReAct 调度台、API）不应该关心"参数要不要脱敏、存多长"；
* 审计失败**绝不能影响主流程**——所以这里吞异常并降级为日志。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from db.db_router import DatabaseRouter, resolve_db

logger = logging.getLogger(__name__)

MAX_DIGEST_CHARS = 300
MAX_DETAIL_CHARS = 300


class AuditService:
    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.repo = self.db.audit

    # ------------------------------------------------------------------
    def record(
        self,
        *,
        trace_id: str,
        action: str,
        risk: str = "",
        ok: bool = True,
        args: Optional[Dict[str, Any]] = None,
        detail: str = "",
        elapsed_ms: int = 0,
        actor: str = "supervisor",
    ) -> None:
        """记一条审计。失败只打日志，不抛。"""
        try:
            self.repo.add(
                trace_id=trace_id,
                action=action,
                risk=risk,
                ok=ok,
                args_digest=self._digest(args),
                detail=(detail or "")[:MAX_DETAIL_CHARS],
                elapsed_ms=elapsed_ms,
                actor=actor,
            )
        except Exception as exc:  # 审计不能拖垮业务
            logger.warning("审计写入失败（已忽略）：%s", exc)

    def list_recent(
        self, limit: int = 50, trace_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        try:
            return self.repo.list_recent(limit=limit, trace_id=trace_id)
        except Exception as exc:
            logger.warning("审计查询失败：%s", exc)
            return []

    def count(self, trace_id: Optional[str] = None) -> int:
        try:
            return self.repo.count(trace_id)
        except Exception:
            return 0

    # ------------------------------------------------------------------
    @staticmethod
    def _digest(args: Optional[Dict[str, Any]]) -> str:
        """参数摘要：JSON 序列化 + 截断。不存原文全文，避免把长对话塞进库。"""
        if not args:
            return ""
        try:
            text = json.dumps(args, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(args)
        return text[:MAX_DIGEST_CHARS]
