"""召回与推荐服务。

规则判定（沉睡天数、偏好护航员是否在线、赛季节奏）是代码；
LLM 只负责把结论说得像人话，模型不可用时回落模板。
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta
from typing import Any, Dict, List, Optional

try:  # schedule 是可选依赖，缺了也不影响主链路
    import schedule
except ImportError:  # pragma: no cover
    schedule = None

from config.model_provider import create_chat_model, is_llm_configured
from config.time_config import time_config
from db.db_router import DatabaseRouter, resolve_db

from .customer_behavior_service import CustomerBehaviorService
from .escort_service import EscortService

logger = logging.getLogger(__name__)


class RecommendationService:
    """召回与推荐服务。"""

    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.customer_service = CustomerBehaviorService(self.db)
        self.escort_service = EscortService(self.db)
        self.is_running = False
        self.scheduler_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # 规则判定（纯逻辑，可单测）
    # ------------------------------------------------------------------
    def build_candidates(self, customer_id: str) -> List[Dict[str, Any]]:
        """根据画像产出候选召回项（无 LLM）。"""
        profile = self.customer_service.analyze(customer_id)
        candidates: List[Dict[str, Any]] = []

        if not profile.get("has_history"):
            return candidates

        favorite_escort_name = profile.get("favorite_escort")
        escort = (
            self.escort_service.get_by_name(favorite_escort_name)
            if favorite_escort_name
            else None
        )

        # 1. 沉睡召回 + 偏好护航员在线
        if profile.get("should_recall"):
            if escort and escort.get("status") == "online":
                candidates.append(
                    {
                        "type": "escort_online",
                        "escort_id": escort["id"],
                        "content": (
                            f"你常点的{escort['name']}现在在线，"
                            f"距上次找 TA 打已经 {profile.get('days_since_last_order')} 天了，"
                            f"要不要约一局{profile.get('favorite_mode') or '烽火地带'}？"
                        ),
                    }
                )
            else:
                candidates.append(
                    {
                        "type": "customer_recall",
                        "escort_id": escort["id"] if escort else None,
                        "content": (
                            f"你有 {profile.get('days_since_last_order')} 天没打了，"
                            f"新赛季的段位重置也快到了，需要提前约档期吗？"
                        ),
                    }
                )

        # 2. 偏好护航员上线但未到沉睡阈值，也值得提示一次
        elif escort and escort.get("status") == "online" and profile.get("total_orders", 0) >= 2:
            candidates.append(
                {
                    "type": "escort_online",
                    "escort_id": escort["id"],
                    "content": (
                        f"{escort['name']}今天在岗，"
                        f"想接着约{profile.get('favorite_mode') or '烽火地带'}的话早点说，档期容易被占。"
                    ),
                }
            )

        return candidates

    def generate_for_customer(self, customer_id: str, use_llm: bool = True) -> List[Dict[str, Any]]:
        """生成并持久化召回消息。"""
        candidates = self.build_candidates(customer_id)
        results = []
        for item in candidates:
            content = item["content"]
            if use_llm and is_llm_configured():
                content = self._polish(content) or content
            rec_id = self.db.customers.create_recommendation(
                customer_id=customer_id,
                recommendation_type=item["type"],
                content=content,
                escort_id=item.get("escort_id"),
            )
            results.append({"id": rec_id, **item, "content": content})
        return results

    def _polish(self, text: str) -> Optional[str]:
        """让 LLM 把结构化文案改得更自然（失败则用原文）。"""
        try:
            llm = create_chat_model(temperature=0.7)
            prompt = (
                "下面是一条给游戏护航客户的召回消息草稿。请改写成 60 字以内、"
                "像真人客服发的、不油腻不催促的口语化消息。只输出消息内容。\n\n"
                f"草稿：{text}"
            )
            response = llm.invoke(prompt)
            content = getattr(response, "content", "") or ""
            return content.strip() or None
        except Exception as exc:
            logger.warning("LLM 润色召回消息失败，使用模板: %s", exc)
            return None

    def get_pending(self, customer_id: str) -> List[Dict[str, Any]]:
        return self.db.customers.get_pending_recommendations(customer_id)

    def mark_sent(self, recommendation_id: int) -> bool:
        return self.db.customers.mark_recommendation_sent(recommendation_id)

    # ------------------------------------------------------------------
    # 定时调度
    # ------------------------------------------------------------------
    def run_once(self) -> List[Dict[str, Any]]:
        """跑一轮召回（当前为单客户场景，接入登录后改为遍历客户表）。"""
        from config.settings import settings

        try:
            generated = self.generate_for_customer(settings.default_customer_id)
            if generated:
                logger.info("生成 %s 条召回消息", len(generated))
            return generated
        except Exception as exc:
            logger.error("召回任务执行失败: %s", exc)
            return []

    def start_scheduler(self) -> bool:
        if schedule is None:
            logger.warning("未安装 schedule，跳过定时召回")
            return False
        if self.is_running:
            return False

        schedule.clear()
        schedule.every().day.at("13:00").do(self.run_once)
        schedule.every().day.at("19:00").do(self.run_once)
        schedule.every().day.at("23:00").do(self.run_once)

        self.is_running = True

        def _loop():
            while self.is_running:
                schedule.run_pending()
                time.sleep(60)

        self.scheduler_thread = threading.Thread(target=_loop, daemon=True)
        self.scheduler_thread.start()
        logger.info("召回调度器已启动（13:00 / 19:00 / 23:00）")
        return True

    def stop_scheduler(self) -> bool:
        self.is_running = False
        if schedule is not None:
            schedule.clear()
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "is_running": self.is_running,
            "thread_alive": bool(self.scheduler_thread and self.scheduler_thread.is_alive()),
            "next_run": str(schedule.next_run()) if (schedule and schedule.jobs) else None,
            "jobs": len(schedule.jobs) if schedule else 0,
        }
