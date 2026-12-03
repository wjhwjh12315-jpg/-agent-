"""系统状态聚合：给运维和 MCP 工具用。

把"这座服务现在能不能用、缺什么"一次说清，避免运维一点点去问。
所有子查询都做了兜底，任何一项失败都不影响整体返回。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from config.model_provider import is_embedding_configured, is_llm_configured
from config.time_config import time_config
from db.db_router import DatabaseRouter

from .game_calendar import get_calendar


class SystemStatusService:
    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = db or DatabaseRouter(db_path=db_path)

    def snapshot(self) -> Dict[str, Any]:
        calendar = get_calendar()
        now = time_config.now()
        maintenance = calendar.maintenance_schedule(days=7)

        return {
            "now": time_config.format_datetime(now),
            "app_version": calendar.app_version,
            "game": calendar.game,
            "business_hours": {
                "open": time_config.is_business_time(now),
                "range": "12:00 至次日 02:00",
            },
            "dependencies": {
                "llm_configured": is_llm_configured(),
                "embedding_configured": is_embedding_configured(),
            },
            "database": self._database_stats(),
            "retrieval": self._retrieval_status(),
            "maintenance": {
                "active": maintenance["active"],
                "next": maintenance["upcoming"][0] if maintenance["upcoming"] else None,
                "message": maintenance["message"],
            },
            "degraded": self._degraded_reasons(),
        }

    # ------------------------------------------------------------------
    def _database_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        try:
            stats["orders"] = self.db.orders.count_orders()
        except Exception:
            stats["orders"] = None
        try:
            from .escort_service import EscortService

            stats["escorts"] = EscortService(db=self.db).count()
        except Exception:
            stats["escorts"] = None
        try:
            from .knowledge_service import get_knowledge_service

            stats["knowledge_documents"] = get_knowledge_service().count()
        except Exception:
            stats["knowledge_documents"] = None
        stats["ok"] = all(
            stats.get(key) is not None
            for key in ("escorts", "knowledge_documents")
        )
        return stats

    @staticmethod
    def _retrieval_status() -> Dict[str, Any]:
        """检索链路状态（稠密/稀疏/重排）。"""
        try:
            from .knowledge_service import get_knowledge_service

            return get_knowledge_service().retrieval_status()
        except Exception as exc:
            return {"error": str(exc)}

    def _degraded_reasons(self) -> list:
        """缺什么会降级成什么样，直接说人话。"""
        reasons = []
        if not is_llm_configured():
            reasons.append("未配置模型凭据：对话与咨询不可用，报价、订单、知识库正常")
        if not is_embedding_configured():
            reasons.append("未配置 Embedding：知识检索退化为关键词匹配")
        return reasons
