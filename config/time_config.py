"""时间配置。

统一时间基准：**业务层一律用带时区的北京时间，只有 SQLite 存取时才是 naive**。
两边混用会直接抛 "can't compare offset-naive and offset-aware"。
"""

from datetime import datetime, timezone, timedelta
from typing import Optional, Tuple

from .constants import BUSINESS_HOURS, FREE_RESCHEDULE_HOURS


class TimeConfig:
    """时间配置类"""

    BEIJING_TZ = timezone(timedelta(hours=8))

    # ------------------------------------------------------------------
    # 取当前时间
    # ------------------------------------------------------------------
    @classmethod
    def now(cls) -> datetime:
        """当前北京时间（带 tzinfo）"""
        return datetime.now(timezone.utc).astimezone(cls.BEIJING_TZ)

    @classmethod
    def today(cls) -> datetime:
        """今天 00:00（北京时间）"""
        return cls.now().replace(hour=0, minute=0, second=0, microsecond=0)

    @classmethod
    def now_naive(cls) -> datetime:
        """当前北京时间，去掉 tzinfo。

        SQLite 的 DATETIME 列不保存时区，写入带 tz 的值再读出来会丢 tz。
        为了让"写进去"和"读出来"完全一致，落库统一用本方法。
        """
        return cls.now().replace(tzinfo=None)

    # ------------------------------------------------------------------
    # 格式化 / 解析
    # ------------------------------------------------------------------
    @classmethod
    def current_date_str(cls, format_str: str = "%Y年%m月%d日") -> str:
        return cls.now().strftime(format_str)

    @classmethod
    def current_datetime_str(cls, format_str: str = "%Y-%m-%d %H:%M") -> str:
        return cls.now().strftime(format_str)

    @classmethod
    def parse_datetime(
        cls, date_str: str, format_str: str = "%Y-%m-%d %H:%M"
    ) -> Optional[datetime]:
        """解析字符串为北京时间 datetime，失败返回 None。"""
        if not date_str:
            return None
        try:
            dt = datetime.strptime(date_str.strip(), format_str)
        except (ValueError, AttributeError):
            return None
        return dt.replace(tzinfo=cls.BEIJING_TZ)

    @classmethod
    def format_datetime(cls, dt: Optional[datetime], format_str: str = "%Y-%m-%d %H:%M") -> str:
        if dt is None:
            return ""
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=cls.BEIJING_TZ)
        else:
            dt = dt.astimezone(cls.BEIJING_TZ)
        return dt.strftime(format_str)

    @classmethod
    def to_naive(cls, dt: datetime) -> datetime:
        """把任意 datetime 归一成"北京时间的 naive 值"，用于落库。"""
        if dt.tzinfo is None:
            return dt
        return dt.astimezone(cls.BEIJING_TZ).replace(tzinfo=None)

    @classmethod
    def to_aware(cls, dt: Optional[datetime]) -> Optional[datetime]:
        """把库里的 naive 值还原成带时区的北京时间。

        约定：**业务层一律用 aware，只有 SQLite 存取时才是 naive。**
        两边混用会直接抛 "can't compare offset-naive and offset-aware"。
        """
        if dt is None:
            return None
        if dt.tzinfo is not None:
            return dt.astimezone(cls.BEIJING_TZ)
        return dt.replace(tzinfo=cls.BEIJING_TZ)

    # ------------------------------------------------------------------
    # 营业时间
    # ------------------------------------------------------------------
    @classmethod
    def get_business_hours(cls) -> Tuple[int, int]:
        """返回 (开始小时, 结束小时)，结束小时可能 > 24 表示跨夜。"""
        return BUSINESS_HOURS

    @classmethod
    def is_business_time(cls, dt: Optional[datetime] = None) -> bool:
        """是否为可接单时段（支持跨夜营业，如 12:00–次日 02:00）。"""
        dt = dt or cls.now()
        start, end = cls.get_business_hours()
        hour = dt.hour
        if end <= 24:
            return start <= hour < end
        # 跨夜：12..23 或 0..(end-24)
        return hour >= start or hour < (end - 24)

    @classmethod
    def hours_until(cls, dt: datetime, now: Optional[datetime] = None) -> float:
        """距离目标时间还有多少小时（可为负）。"""
        now = now or cls.now()
        target = dt if dt.tzinfo else dt.replace(tzinfo=cls.BEIJING_TZ)
        return (target - now).total_seconds() / 3600.0

    @classmethod
    def can_reschedule_free(cls, start_time: datetime, now: Optional[datetime] = None) -> bool:
        """开局前是否还在免费改约窗口内。"""
        return cls.hours_until(start_time, now) > FREE_RESCHEDULE_HOURS


time_config = TimeConfig()
