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
        tokens: int = 0,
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
                tokens=tokens,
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
    def metrics(self, limit: int = 2000) -> Dict[str, Any]:
        """按 trace 聚合出成功率 / P50 / P95 / token / 最大步数。

        没有配置模型、或还没跑过规划时返回 `trace_count=0`，
        而不是伪造一个好看的数字——指标必须能追溯到真实记录。
        """
        rows = self._safe_list(limit)
        if not rows:
            return self._empty_metrics()

        traces: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            key = row.get("trace_id") or "unknown"
            item = traces.setdefault(
                key,
                {"elapsed_ms": 0, "tokens": 0, "steps": 0, "ok": True, "actions": []},
            )
            item["elapsed_ms"] += int(row.get("elapsed_ms") or 0)
            item["tokens"] += int(row.get("tokens") or 0)
            item["steps"] += 1
            if not row.get("ok", True):
                item["ok"] = False
            item["actions"].append(row.get("action") or "")

        # 成功判据：整条 trace 没有失败步骤，且出现过 final 收尾。
        # 注意不能看「最后一行是不是 final」——仓储按 id 倒序返回，行顺序是反的。
        successes = sum(
            1
            for item in traces.values()
            if item["ok"] and "final" in item["actions"]
        )

        latencies = sorted(item["elapsed_ms"] for item in traces.values())
        token_values = [item["tokens"] for item in traces.values()]

        return {
            "trace_count": len(traces),
            "success_count": successes,
            "success_rate": round(successes / len(traces), 4),
            "latency_ms": {
                "p50": self._percentile(latencies, 50),
                "p95": self._percentile(latencies, 95),
                "max": latencies[-1],
            },
            "tokens": {
                "total": sum(token_values),
                "avg_per_trace": round(sum(token_values) / len(token_values), 1),
            },
            "max_steps": max((item["steps"] for item in traces.values()), default=0),
            "window": len(rows),
            "note": "只统计 audit_logs 里的真实记录；没有跑过规划时 trace_count=0",
        }

    def _safe_list(self, limit: int) -> List[Dict[str, Any]]:
        try:
            return self.repo.list_for_metrics(limit)
        except Exception as exc:
            logger.warning("指标查询失败：%s", exc)
            return []

    @staticmethod
    def _empty_metrics() -> Dict[str, Any]:
        return {
            "trace_count": 0,
            "success_count": 0,
            "success_rate": 0.0,
            "latency_ms": {"p50": 0, "p95": 0, "max": 0},
            "tokens": {"total": 0, "avg_per_trace": 0.0},
            "max_steps": 0,
            "window": 0,
            "note": "还没有审计记录",
        }

    @staticmethod
    def _percentile(sorted_values: List[int], percentile: int) -> int:
        """最近秩法取分位（样本少时比分位插值更直观）。"""
        if not sorted_values:
            return 0
        rank = max(1, int(round(percentile / 100 * len(sorted_values) + 0.4999)))
        return sorted_values[min(rank, len(sorted_values)) - 1]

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
