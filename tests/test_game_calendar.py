"""赛季 / 版本 / 维护日历的纯逻辑测试（不依赖系统时间）。"""

import json
from datetime import date, datetime

import pytest

from services.game_calendar import GameCalendar, MaintenanceWindow


# ---------------------------------------------------------------------------
# 赛季
# ---------------------------------------------------------------------------
def test_current_season_by_injected_date(calendar):
    season = calendar.current_season(date(2026, 12, 2))
    assert season is not None
    assert season.code == "S5"


def test_no_season_inside_gap(calendar):
    """赛季之间有间隙时不能硬算。"""
    assert calendar.current_season(date(2030, 1, 1)) is None


def test_season_days_left_and_progress(calendar):
    season = calendar.current_season(date(2026, 12, 2))
    assert season.days_left(date(2026, 12, 2)) == 14
    assert 0 <= season.progress(date(2026, 12, 2)) <= 1
    assert season.days_left(date(2026, 12, 16)) == 0


def test_next_season(calendar):
    upcoming = calendar.next_season(date(2026, 12, 2))
    assert upcoming is not None
    assert upcoming.code == "S6"


def test_season_status_shape(calendar, monkeypatch):
    monkeypatch.setattr(
        "services.game_calendar.time_config.now_naive",
        lambda: datetime(2026, 12, 2, 12, 0),
    )
    status = calendar.season_status()
    assert status["season"]["code"] == "S5"
    assert status["days_left"] == 14
    assert status["phase"] == "赛季末期"
    assert status["next"]["code"] == "S6"
    assert status["days_to_next"] == 15


def test_season_changes_current_and_explicit(calendar):
    current = calendar.season_changes()
    assert current["found"] is True
    assert current["changes"]

    explicit = calendar.season_changes("S6")
    assert explicit["found"] is True
    assert any("潮汐监狱" in item for item in explicit["changes"])


def test_season_changes_unknown_code_lists_available(calendar):
    result = calendar.season_changes("S99")
    assert result["found"] is False
    assert "S5" in result["available"]


# ---------------------------------------------------------------------------
# 维护窗口
# ---------------------------------------------------------------------------
def _window(start, end):
    return MaintenanceWindow(
        id="mw-test",
        start=datetime.fromisoformat(start),
        end=datetime.fromisoformat(end),
        scope="全站",
        impact="只读",
        reason="测试",
    )


def test_maintenance_status_transitions():
    window = _window("2026-12-03 02:00", "2026-12-03 05:00")
    assert window.status(datetime(2026, 12, 3, 1, 0)) == "upcoming"
    assert window.status(datetime(2026, 12, 3, 3, 0)) == "active"
    assert window.status(datetime(2026, 12, 3, 6, 0)) == "finished"


def test_maintenance_schedule_filters_window(calendar):
    now = datetime(2026, 12, 2, 12, 0)

    soon = calendar.maintenance_schedule(days=3, now=now)
    assert soon["count"] >= 1
    assert all(window["status"] != "finished" for window in soon["upcoming"])
    assert "维护" in soon["message"]

    wide = calendar.maintenance_schedule(days=30, now=now)
    assert wide["count"] >= soon["count"]


def test_active_maintenance_reported(calendar):
    during = datetime(2026, 12, 3, 3, 0)
    payload = calendar.maintenance_schedule(days=7, now=during)
    assert payload["active"] is not None
    assert payload["active"]["scope"] == "下单与改约"
    assert "正在维护中" in payload["message"]


def test_maintenance_schedule_empty_period(calendar):
    """很久以后没有登记维护时要给出明确答复，而不是空列表糊弄。"""
    payload = calendar.maintenance_schedule(days=7, now=datetime(2030, 1, 1, 10, 0))
    assert payload["count"] == 0
    assert payload["active"] is None
    assert "没有计划内维护" in payload["message"]


# ---------------------------------------------------------------------------
# 版本
# ---------------------------------------------------------------------------
def test_version_info(calendar):
    info = calendar.version_info()
    assert info["game"] == "三角洲行动"
    assert info["current"]["version"]
    assert info["next"]["version"]


def test_calendar_loads_custom_file(tmp_path):
    data = {
        "game": "测试游戏",
        "app_version": "9.9.9",
        "version": {"version": "0.1"},
        "seasons": [
            {"code": "T1", "start": "2026-01-01", "end": "2026-01-31", "changes": ["x"]}
        ],
        "maintenance_windows": [],
    }
    path = tmp_path / "calendar.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    calendar = GameCalendar(path)
    assert calendar.game == "测试游戏"
    assert calendar.current_season(date(2026, 1, 15)).code == "T1"
    assert calendar.maintenance_schedule(days=7, now=datetime(2026, 1, 15))["count"] == 0


@pytest.fixture()
def calendar():
    from services.game_calendar import get_calendar

    return get_calendar()
