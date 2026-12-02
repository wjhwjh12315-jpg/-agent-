"""MCP 资源：客户端可以像读文件一样读这些只读快照。"""

from __future__ import annotations

import json
from typing import Any, Dict

from services.game_calendar import get_calendar


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def season_current() -> str:
    return _dumps(get_calendar().season_status())


def version_current() -> str:
    return _dumps(get_calendar().version_info())


def maintenance_upcoming() -> str:
    return _dumps(get_calendar().maintenance_schedule(days=14))


RESOURCES: Dict[str, Dict[str, Any]] = {
    "delta://season/current": {
        "name": "当前赛季",
        "description": "当前赛季名称、起止时间、剩余天数与下赛季预告",
        "mimeType": "application/json",
        "reader": season_current,
    },
    "delta://version/current": {
        "name": "当前版本",
        "description": "游戏版本号、更新时间与更新要点",
        "mimeType": "application/json",
        "reader": version_current,
    },
    "delta://maintenance/upcoming": {
        "name": "维护计划",
        "description": "未来 14 天的计划内维护窗口",
        "mimeType": "application/json",
        "reader": maintenance_upcoming,
    },
}
