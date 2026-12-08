"""AutoDream：离线回放行为事件，沉淀成偏好。

对应简历第 4 条。四个要素缺一不可：

* **触发**：累计 5 次会话 且 距上次成功 ≥ 24 小时
* **增量回放**：用 checkpoint（最后处理的行为 id）保证只处理新事件 → 幂等
* **结构化抽取 + 去重 + 冲突降权**：同 type+value 视为重复；同 type 不同 value 记为冲突
* **任务锁 + 检查点**：running 状态 + 10 分钟 TTL 防止并发重复跑

为什么不在请求链路上做：回放会扫一批行为记录，属于后台批处理。
放在对话里会拖慢响应，也没必要实时。
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from db.db_router import DatabaseRouter, resolve_db
from config.time_config import time_config

logger = logging.getLogger(__name__)

MIN_SESSIONS = 5            # 累计 5 次会话才值得沉淀
INTERVAL_HOURS = 24         # 两次沉淀至少间隔 24 小时
LOCK_TTL_MINUTES = 10       # running 状态超过这个时间视为死锁
MAX_BEHAVIORS = 500         # 单次回放上限，避免一次扫太多
SIMILARITY_THRESHOLD = 0.9  # 语义去重阈值（余弦 ≥ 0.9 视为同一偏好）

STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


class DreamService:
    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.runs = self.db.dream
        self.customers = self.db.customers

    # ------------------------------------------------------------------
    def state(self, customer_id: str) -> Dict[str, Any]:
        """当前是否具备沉淀条件。"""
        behaviors = self.customers.get_behaviors(customer_id)
        sessions = {b.get("session_id") for b in behaviors if b.get("session_id")}
        last = self.runs.last_success(customer_id)
        return {
            "customer_id": customer_id,
            "sessions": len(sessions),
            "behaviors": len(behaviors),
            "last_success": last,
            "min_sessions": MIN_SESSIONS,
            "interval_hours": INTERVAL_HOURS,
        }

    def should_run(self, customer_id: str, now: Optional[datetime] = None) -> Tuple[bool, str]:
        # 必须用业务时区（北京时间 naive）：落库的 finished_at 就是这个口径。
        # 用 datetime.now() 会在 UTC 服务器上慢 8 小时，导致「间隔 24h」判断错。
        now = now or time_config.now_naive()
        state = self.state(customer_id)

        if state["sessions"] < MIN_SESSIONS:
            return False, f"会话数不足（{state['sessions']}/{MIN_SESSIONS}）"

        last = state["last_success"]
        if last and last.get("finished_at"):
            try:
                finished = datetime.strptime(last["finished_at"], "%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError):
                finished = None
            if finished and now - finished < timedelta(hours=INTERVAL_HOURS):
                remaining = INTERVAL_HOURS - (now - finished).total_seconds() / 3600
                return False, f"距上次沉淀不足 {INTERVAL_HOURS} 小时（还差 {remaining:.1f} 小时）"

        return True, "可以沉淀"

    # ------------------------------------------------------------------
    def run(self, customer_id: str = "default_customer", force: bool = False) -> Dict[str, Any]:
        """跑一次沉淀。返回执行摘要（含 processed/applied/skipped/conflicts）。"""
        if not force:
            ok, reason = self.should_run(customer_id)
            if not ok:
                return {"status": STATUS_SKIPPED, "reason": reason}

        lock = self.runs.try_lock(customer_id, ttl_minutes=LOCK_TTL_MINUTES)
        if lock is None:
            return {"status": STATUS_SKIPPED, "reason": "已有沉淀任务在跑（任务锁）"}

        run_id = lock
        try:
            last = self.runs.last_success(customer_id)
            checkpoint = int((last or {}).get("checkpoint_id") or 0)

            behaviors = [
                b for b in self.customers.get_behaviors(customer_id)
                if int(b.get("id") or 0) > checkpoint
            ][:MAX_BEHAVIORS]
            behaviors.sort(key=lambda b: int(b.get("id") or 0))

            applied = skipped = conflicts = 0
            for behavior in behaviors:
                for pref_type, pref_value in self._extract(behavior):
                    if self._is_duplicate(customer_id, pref_type, pref_value):
                        skipped += 1
                        continue
                    if self._has_conflict(customer_id, pref_type, pref_value):
                        conflicts += 1
                        # 冲突降权：同类型但值不同的旧偏好，置信度 -1（不低于 1）。
                        # 只计数不降权的话，两条偏好会一直同权，排序永远五五开。
                        self._decay_conflicting(customer_id, pref_type, pref_value)
                    self.customers.update_preference(customer_id, pref_type, pref_value)
                    applied += 1

            new_checkpoint = (
                int(behaviors[-1]["id"]) if behaviors else checkpoint
            )
            self.runs.finish(
                run_id,
                status=STATUS_SUCCEEDED,
                checkpoint_id=new_checkpoint,
                processed=len(behaviors),
                applied=applied,
                skipped=skipped,
                conflicts=conflicts,
            )
            return {
                "status": STATUS_SUCCEEDED,
                "run_id": run_id,
                "checkpoint": new_checkpoint,
                "processed": len(behaviors),
                "applied": applied,
                "skipped": skipped,
                "conflicts": conflicts,
            }
        except Exception as exc:
            logger.exception("AutoDream 执行失败")
            self.runs.finish(run_id, status=STATUS_FAILED, error=str(exc))
            return {"status": STATUS_FAILED, "run_id": run_id, "error": str(exc)}

    # ------------------------------------------------------------------
    @staticmethod
    def _extract(behavior: Dict[str, Any]) -> List[Tuple[str, str]]:
        """从一条行为里抽偏好。只抽有业务含义的（对应 preference_type 白名单）。"""
        action = behavior.get("action_type")
        data = behavior.get("action_data") or {}
        result: List[Tuple[str, str]] = []

        if action == "order":
            if data.get("mode"):
                result.append(("mode", str(data["mode"])))
            if data.get("map_name"):
                result.append(("map", str(data["map_name"])))
            if behavior.get("escort_id") and data.get("escort_name"):
                result.append(("escort", str(data["escort_name"])))
            if data.get("package"):
                result.append(("budget", str(data["package"])))
        return result

    def _is_duplicate(self, customer_id: str, pref_type: str, value: str) -> bool:
        """同类型下：完全相同 或 语义相似（余弦 ≥ 0.9）都算重复。

        「长弓溪谷」和「长弓溪谷地图」这种表述差异，靠字符串永远判不出来，
        所以有 Embedding 时再做一层语义判重；没有就退回精确匹配。
        """
        for row in self.customers.get_preferences(customer_id):
            if row["preference_type"] != pref_type:
                continue
            if row["preference_value"] == value:
                return True
            if self._is_semantically_same(row["preference_value"], value):
                return True
        return False

    @staticmethod
    def _is_semantically_same(left: str, right: str) -> bool:
        try:
            import numpy as np

            from services.text_embedding import embed_input, normalize

            a = np.asarray(embed_input(left), dtype="float32").reshape(1, -1)
            b = np.asarray(embed_input(right), dtype="float32").reshape(1, -1)
            if a.shape != b.shape:
                return False
            return float((normalize(a) @ normalize(b).T)[0][0]) >= SIMILARITY_THRESHOLD
        except Exception:
            return False

    def _decay_conflicting(self, customer_id: str, pref_type: str, value: str) -> int:
        """把同类型、不同值的旧偏好各降 1 级置信度。返回降了几条。"""
        decayed = 0
        for row in self.customers.get_preferences(customer_id):
            if row["preference_type"] != pref_type:
                continue
            if row["preference_value"] == value:
                continue
            try:
                if self.customers.decay_preference(
                    customer_id, pref_type, row["preference_value"], delta=1
                ):
                    decayed += 1
            except Exception as exc:
                logger.warning("冲突降权失败（已忽略）：%s", exc)
        return decayed

    def _has_conflict(self, customer_id: str, pref_type: str, value: str) -> bool:
        """同类型但值不同 → 记为一次冲突（保留两条，靠 confidence 排序）。"""
        for row in self.customers.get_preferences(customer_id):
            if row["preference_type"] == pref_type and row["preference_value"] != value:
                return True
        return False

    # ------------------------------------------------------------------
    def history(self, customer_id: str = "default_customer", limit: int = 20) -> List[Dict[str, Any]]:
        return self.runs.list_runs(customer_id, limit=limit)
