"""护航员与档期服务。

核心业务约束
------------
护航员不是"一人一时段只服务一人"：一个护航员一局里可以同时带 2–4 位老板
（俗称一车多座）。所以可用性判断是双维的：

    可接单 ⟺ 该时段已占席位 + 本单席位 ≤ escort.concurrent_limit

时段重叠本身不是冲突，席位超限才是冲突。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import logging

from config.constants import GameMode
from config.time_config import time_config
from db.db_router import DatabaseRouter, resolve_db

logger = logging.getLogger(__name__)

# 单局预计时长（分钟），用于由局数推导结束时间
ROUND_MINUTES = {
    GameMode.HAZARD.value: 30,
    GameMode.WARFARE.value: 25,
}
DEFAULT_ROUND_MINUTES = 30

# 种子护航员：贴合三角洲行动的真实分层（模式 / 地图 / 段位 / 打法 / 档位）
DEFAULT_ESCORTS: List[Dict[str, Any]] = [
    {
        "name": "疾风",
        "gender": "男",
        "nickname": "风哥",
        "modes": ["烽火地带"],
        "maps": ["零号大坝", "长弓溪谷"],
        "rank_tier": "传奇",
        "play_style": "稳健",
        "tier": "精英",
        "accepts_account_share": 0,
        "concurrent_limit": 3,
        "rating": 4.9,
        "status": "online",
        "bio": "烽火地带老手，熟悉零号大坝与长弓溪谷的资源点与撤离路线，节奏稳，会主动让物资，适合第一次打烽火、怕被蹲的老板。",
    },
    {
        "name": "老黑",
        "gender": "男",
        "nickname": "黑哥",
        "modes": ["烽火地带", "全面战场"],
        "maps": ["零号大坝", "巴克什", "临界点"],
        "rank_tier": "传奇",
        "play_style": "刚枪",
        "tier": "明星",
        "accepts_account_share": 1,
        "concurrent_limit": 2,
        "rating": 4.8,
        "status": "online",
        "bio": "枪法硬、敢接团，适合想打遭遇战、想提升对枪能力的老板。保底局经验多，但节奏快，不适合要求全程静音的客户。",
    },
    {
        "name": "阿七",
        "gender": "女",
        "nickname": "七号",
        "modes": ["全面战场"],
        "maps": ["临界点", "攀升"],
        "rank_tier": "钻石",
        "play_style": "指挥",
        "tier": "普通",
        "accepts_account_share": 0,
        "concurrent_limit": 4,
        "rating": 4.6,
        "status": "online",
        "bio": "全面战场指挥位，擅长报点、集火与节奏控制，适合想认真上分、愿意听指挥的排位客户。",
    },
    {
        "name": "白狼",
        "gender": "男",
        "nickname": "狼",
        "modes": ["烽火地带"],
        "maps": ["航天基地", "巴克什"],
        "rank_tier": "传奇",
        "play_style": "稳健",
        "tier": "精英",
        "accepts_account_share": 1,
        "concurrent_limit": 2,
        "rating": 4.7,
        "status": "busy",
        "bio": "擅长高风险点位与高价值物资路线，接上号代打，全程录屏留证。适合冲保底收益、没时间自己打的老板。",
    },
    {
        "name": "小满",
        "gender": "女",
        "nickname": "满姐",
        "modes": ["烽火地带", "全面战场"],
        "maps": ["零号大坝", "长弓溪谷", "临界点"],
        "rank_tier": "黄金",
        "play_style": "温和",
        "tier": "普通",
        "accepts_account_share": 0,
        "concurrent_limit": 4,
        "rating": 5.0,
        "status": "online",
        "bio": "话多耐心，专门带新手：教操作、讲点位、不催不喷。适合第一次点护航、想边玩边学的老板。",
    },
    {
        "name": "雷公",
        "gender": "男",
        "nickname": "雷",
        "modes": ["全面战场"],
        "maps": ["临界点", "攀升"],
        "rank_tier": "大师",
        "play_style": "刚枪",
        "tier": "精英",
        "accepts_account_share": 0,
        "concurrent_limit": 3,
        "rating": 4.5,
        "status": "online",
        "bio": "突击位，突破与压制能力强，排位冲段单的稳定选择。开局节奏偏快，建议能跟上沟通。",
    },
    {
        "name": "阿泽",
        "gender": "男",
        "nickname": "泽",
        "modes": ["烽火地带"],
        "maps": ["长弓溪谷", "航天基地"],
        "rank_tier": "钻石",
        "play_style": "任务流",
        "tier": "普通",
        "accepts_account_share": 0,
        "concurrent_limit": 3,
        "rating": 4.7,
        "status": "offline",
        "bio": "专做赛季任务与撤离任务，熟悉任务点位与前置条件，接单前会先确认任务进度。",
    },
    {
        "name": "夜鹰",
        "gender": "女",
        "nickname": "鹰",
        "modes": ["烽火地带"],
        "maps": ["零号大坝", "巴克什", "航天基地"],
        "rank_tier": "传奇",
        "play_style": "稳健",
        "tier": "明星",
        "accepts_account_share": 1,
        "concurrent_limit": 2,
        "rating": 4.9,
        "status": "online",
        "bio": "夜间主力，保底撤离单的招牌。全程语音指挥、撤退纪律严格，适合怕掉物资、追求稳定收益的老板。",
    },
]


class EscortService:
    """护航员与档期服务。"""

    def __init__(self, db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None):
        self.db = resolve_db(db, db_path)
        self.repo = self.db.escorts

    # ------------------------------------------------------------------
    # 种子数据
    # ------------------------------------------------------------------
    def ensure_seed_data(self) -> int:
        """首次启动时写入种子护航员，已存在则跳过。"""
        if self.repo.count_escorts() > 0:
            return 0
        created = 0
        for data in DEFAULT_ESCORTS:
            try:
                self.repo.add_escort(**data)
                created += 1
            except Exception as exc:  # 单条失败不影响整体初始化
                logger.error("护航员 %s 初始化失败: %s", data.get("name"), exc)
        logger.info("护航员种子数据初始化完成，新增 %s 位", created)
        return created

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get_all(self) -> List[Dict[str, Any]]:
        return self.repo.get_all_escorts()

    def get_by_id(self, escort_id: int) -> Optional[Dict[str, Any]]:
        return self.repo.get_escort_by_id(escort_id)

    def get_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        if not name:
            return None
        return self.repo.get_escort_by_name(name.strip())

    def count(self) -> int:
        return self.repo.count_escorts()

    def find_by_skill(
        self,
        mode: Optional[str] = None,
        map_name: Optional[str] = None,
        gender: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """按模式 / 地图 / 性别做硬过滤。命中不了就是命中不了，不做"凑合推荐"。"""
        escorts = self.repo.get_all_escorts()
        result = []
        for escort in escorts:
            if mode and mode not in (escort.get("modes") or []):
                continue
            if map_name and map_name not in (escort.get("maps") or []):
                continue
            if gender and escort.get("gender") != gender:
                continue
            result.append(escort)
        return result

    def get_available_escorts(
        self,
        start_time: datetime,
        end_time: datetime,
        mode: Optional[str] = None,
        map_name: Optional[str] = None,
        slots: int = 1,
        exclude_ids: Optional[List[int]] = None,
        gender: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """返回该时段可接单的护航员，按"技能命中 → 评分"排序。"""
        exclude_ids = set(exclude_ids or [])
        candidates = [
            e
            for e in self.find_by_skill(mode, map_name, gender=gender)
            if e["id"] not in exclude_ids
        ]
        available = [
            e
            for e in candidates
            if self.check_availability(e["id"], start_time, end_time, slots)[0]
        ]
        available.sort(key=lambda e: (e.get("rating") or 0), reverse=True)
        return available

    # ------------------------------------------------------------------
    # 可用性：时段 × 席位
    # ------------------------------------------------------------------
    def check_availability(
        self,
        escort_id: int,
        start_time: datetime,
        end_time: datetime,
        slots: int = 1,
    ) -> Tuple[bool, Optional[str]]:
        """返回 (是否可接, 不可接的原因)。"""
        escort = self.repo.get_escort_by_id(escort_id)
        if not escort:
            return False, "护航员不存在"

        if escort.get("status") == "offline":
            return False, f"{escort['name']}当前不在线"

        if start_time >= end_time:
            return False, "结束时间必须晚于开始时间"

        if not time_config.is_business_time(start_time):
            return False, "该时间不在接单时段内"

        limit = int(escort.get("concurrent_limit") or 1)
        occupied = self.repo.occupied_slots(escort_id, start_time, end_time)
        if occupied + max(1, slots) > limit:
            return (
                False,
                f"{escort['name']}该时段已带 {occupied} 位老板（上限 {limit} 人）",
            )
        return True, None

    def is_available(
        self, escort_id: int, start_time: datetime, end_time: datetime, slots: int = 1
    ) -> bool:
        return self.check_availability(escort_id, start_time, end_time, slots)[0]

    # ------------------------------------------------------------------
    # 档期占用
    # ------------------------------------------------------------------
    def lock(
        self,
        escort_id: int,
        start_time: datetime,
        end_time: datetime,
        slots: int,
        order_id: int,
        hold: bool = True,
    ) -> int:
        """占用档期。hold=True 表示待确认占位（未付定金）。"""
        return self.repo.add_availability(
            escort_id=escort_id,
            start_time=start_time,
            end_time=end_time,
            slots=max(1, slots),
            order_id=order_id,
            status="hold" if hold else "busy",
        )

    def confirm_lock(self, order_id: int) -> bool:
        """把占位（hold）转成正式占用（busy）。"""
        return self.repo.set_status_by_order(order_id, "busy")

    def release(self, order_id: int) -> bool:
        """释放订单占用的档期。"""
        return self.repo.delete_by_order(order_id)

    # ------------------------------------------------------------------
    # 看板
    # ------------------------------------------------------------------
    @staticmethod
    def round_minutes(mode: Optional[str]) -> int:
        return ROUND_MINUTES.get(mode or "", DEFAULT_ROUND_MINUTES)

    @staticmethod
    def duration_minutes(target_w: float, package: str) -> int:
        """按保底收益估算要占用多久档期。"""
        from services.price_table import estimate_duration_minutes

        return estimate_duration_minutes(target_w or 1000, package or "")

    @classmethod
    def estimate_end_time(cls, start_time: datetime, duration_minutes: int) -> datetime:
        """开始时间 + 预计时长 = 结束时间。"""
        return start_time + timedelta(minutes=max(15, int(duration_minutes)))

    def today_board(self) -> List[Dict[str, Any]]:
        """今日档期看板：每位护航员的占用段。"""
        today = time_config.today()
        board = []
        for escort in self.repo.get_all_escorts():
            rows = self.repo.get_availabilities_by_date(escort["id"], today)
            board.append(
                {
                    "escort_id": escort["id"],
                    "escort_name": escort["name"],
                    "tier": escort.get("tier"),
                    "status": escort.get("status"),
                    "concurrent_limit": escort.get("concurrent_limit"),
                    "busy_periods": [
                        {
                            "start": time_config.format_datetime(r["start_time"], "%H:%M"),
                            "end": time_config.format_datetime(r["end_time"], "%H:%M"),
                            "slots": r["slots"],
                            "order_id": r["order_id"],
                            "state": r["status"],
                        }
                        for r in rows
                    ],
                }
            )
        return board

    def workload(self, escort_id: int, date: Optional[datetime] = None) -> int:
        """某天累计占用席位（分钟加权简化为席位和），用于产能统计。"""
        date = date or time_config.today()
        rows = self.repo.get_availabilities_by_date(escort_id, date)
        return sum(r["slots"] for r in rows)
