"""赛季、版本与维护日历。

数据放在 `config/game_calendar.json`，官方出公告后只改数据不改代码。

设计要点
--------
* 所有函数都能注入 `now`，日历逻辑可以脱离系统时间单测
* 时间一律按**北京时间 naive** 比较（与库里存时间的口径一致）
* 维护窗口有四种状态：active / upcoming / finished / 无
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.time_config import time_config

CALENDAR_PATH = Path(__file__).resolve().parent.parent / "config" / "game_calendar.json"

DATETIME_FORMAT = "%Y-%m-%d %H:%M"


@dataclass(frozen=True)
class Season:
    code: str
    name: str
    start: date
    end: date
    changes: List[str] = field(default_factory=list)

    @property
    def days_total(self) -> int:
        return max(1, (self.end - self.start).days + 1)

    def days_left(self, today: date) -> int:
        return max(0, (self.end - today).days)

    def progress(self, today: date) -> float:
        """赛季进度 0~1，用于"过半了"这类判断。"""
        elapsed = (today - self.start).days
        return round(min(1.0, max(0.0, elapsed / self.days_total)), 3)


@dataclass(frozen=True)
class MaintenanceWindow:
    id: str
    start: datetime
    end: datetime
    scope: str
    impact: str
    reason: str

    def status(self, now: datetime) -> str:
        if now < self.start:
            return "upcoming"
        if now < self.end:
            return "active"
        return "finished"


class GameCalendar:
    """日历查询入口。"""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else CALENDAR_PATH
        self._data: Dict[str, Any] = {}
        self.reload()

    # ------------------------------------------------------------------
    def reload(self) -> None:
        with open(self.path, encoding="utf-8") as handle:
            self._data = json.load(handle)

    # ------------------------------------------------------------------
    @property
    def game(self) -> str:
        return self._data.get("game", "")

    @property
    def app_version(self) -> str:
        return self._data.get("app_version", "0.0.0")

    def version_info(self) -> Dict[str, Any]:
        version = self._data.get("version", {})
        next_version = self._data.get("next_version", {})
        return {
            "game": self.game,
            "app_version": self.app_version,
            "current": version,
            "next": next_version,
            "note": "游戏版本号以官方公告为准，这里只维护工作室关心的部分",
        }

    # ------------------------------------------------------------------
    def seasons(self) -> List[Season]:
        result: List[Season] = []
        for raw in self._data.get("seasons", []):
            result.append(
                Season(
                    code=raw["code"],
                    name=raw.get("name", raw["code"]),
                    start=date.fromisoformat(raw["start"]),
                    end=date.fromisoformat(raw["end"]),
                    changes=list(raw.get("changes", [])),
                )
            )
        return sorted(result, key=lambda item: item.start)

    def current_season(self, today: Optional[date] = None) -> Optional[Season]:
        today = today or time_config.now_naive().date()
        for season in self.seasons():
            if season.start <= today <= season.end:
                return season
        return None

    def next_season(self, today: Optional[date] = None) -> Optional[Season]:
        today = today or time_config.now_naive().date()
        for season in self.seasons():
            if season.start > today:
                return season
        return None

    def season_status(self, today: Optional[date] = None) -> Dict[str, Any]:
        """当前赛季状态：剩余天数、进度、下赛季预告。"""
        today = today or time_config.now_naive().date()
        current = self.current_season(today)
        upcoming = self.next_season(today)

        if current is None:
            return {
                "today": today.isoformat(),
                "season": None,
                "message": "当前不在任何已登记的赛季区间内，建议核对赛季日历",
                "next": self._season_brief(upcoming) if upcoming else None,
            }

        return {
            "today": today.isoformat(),
            "season": self._season_brief(current),
            "days_left": current.days_left(today),
            "days_total": current.days_total,
            "progress": current.progress(today),
            "phase": self._phase(current, today),
            "next": self._season_brief(upcoming) if upcoming else None,
            "days_to_next": (upcoming.start - today).days if upcoming else None,
        }

    @staticmethod
    def _phase(season: Season, today: date) -> str:
        progress = season.progress(today)
        if progress < 0.25:
            return "赛季初期"
        if progress < 0.75:
            return "赛季中期"
        return "赛季末期"

    @staticmethod
    def _season_brief(season: Optional[Season]) -> Optional[Dict[str, Any]]:
        if season is None:
            return None
        return {
            "code": season.code,
            "name": season.name,
            "start": season.start.isoformat(),
            "end": season.end.isoformat(),
        }

    def season_changes(self, code: Optional[str] = None) -> Dict[str, Any]:
        """某个赛季的更新要点；不传就看当前赛季。"""
        seasons = {item.code.upper(): item for item in self.seasons()}
        if code:
            target = seasons.get(code.upper())
            if target is None:
                return {
                    "found": False,
                    "code": code,
                    "available": list(seasons.keys()),
                    "message": f"没有登记赛季 {code}，可用值：{', '.join(seasons.keys())}",
                }
        else:
            target = self.current_season()
            if target is None:
                return {"found": False, "message": "当前不在任何赛季区间内"}

        return {
            "found": True,
            "code": target.code,
            "name": target.name,
            "start": target.start.isoformat(),
            "end": target.end.isoformat(),
            "changes": list(target.changes),
        }

    # ------------------------------------------------------------------
    def maintenance_windows(self) -> List[MaintenanceWindow]:
        result: List[MaintenanceWindow] = []
        for raw in self._data.get("maintenance_windows", []):
            result.append(
                MaintenanceWindow(
                    id=raw["id"],
                    start=datetime.strptime(raw["start"], DATETIME_FORMAT),
                    end=datetime.strptime(raw["end"], DATETIME_FORMAT),
                    scope=raw.get("scope", "全站"),
                    impact=raw.get("impact", ""),
                    reason=raw.get("reason", ""),
                )
            )
        return sorted(result, key=lambda item: item.start)

    def maintenance_schedule(
        self, days: int = 14, now: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """未来 N 天内的维护窗口 + 是否有正在进行的维护。"""
        now = now or time_config.now_naive()
        horizon = now + timedelta(days=max(1, int(days)))

        windows = []
        active = None
        for window in self.maintenance_windows():
            state = window.status(now)
            if state == "active":
                active = self._window_dict(window, now, state)
            if window.end < now:
                continue
            if window.start > horizon:
                continue
            windows.append(self._window_dict(window, now, state))

        return {
            "now": now.strftime(DATETIME_FORMAT),
            "days": days,
            "active": active,
            "upcoming": windows,
            "count": len(windows),
            "message": self._maintenance_message(active, windows),
        }

    @staticmethod
    def _window_dict(
        window: MaintenanceWindow, now: datetime, state: str
    ) -> Dict[str, Any]:
        return {
            "id": window.id,
            "start": window.start.strftime(DATETIME_FORMAT),
            "end": window.end.strftime(DATETIME_FORMAT),
            "scope": window.scope,
            "impact": window.impact,
            "reason": window.reason,
            "status": state,
            "hours": round((window.end - window.start).total_seconds() / 3600, 2),
            "hours_until_start": round((window.start - now).total_seconds() / 3600, 1),
        }

    @staticmethod
    def _maintenance_message(active: Optional[Dict[str, Any]], upcoming: List[Dict[str, Any]]) -> str:
        if active:
            return (
                f"正在维护中：{active['scope']}｜{active['impact']}，"
                f"预计 {active['end']} 恢复（{active['reason']}）"
            )
        if not upcoming:
            return "近期没有计划内维护"
        first = upcoming[0]
        return (
            f"最近一次维护：{first['start']} 起 {first['hours']} 小时，"
            f"影响 {first['scope']}（{first['impact']}）"
        )


_calendar: Optional[GameCalendar] = None


def get_calendar() -> GameCalendar:
    """进程内单例，避免每次调用都读文件。"""
    global _calendar
    if _calendar is None:
        _calendar = GameCalendar()
    return _calendar
