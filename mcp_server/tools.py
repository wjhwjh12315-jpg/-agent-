"""MCP 工具定义。

每个工具返回 `(给人看的中文文本, 结构化数据)`：
* 文本给模型直接复述
* 结构化数据给客户端程序化消费（`structuredContent`）

工具分三类：
1. 赛季 / 版本 / 维护（读 `config/game_calendar.json`）
2. 系统状态（依赖、库内数据量、降级原因）
3. 复用业务能力：报价试算、某时段谁有空
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.game_calendar import get_calendar


# ---------------------------------------------------------------------------
# 赛季 / 版本 / 维护
# ---------------------------------------------------------------------------
def get_season_status() -> tuple:
    status = get_calendar().season_status()
    season = status.get("season")

    if not season:
        return status.get("message", "当前不在任何赛季区间内"), status

    lines = [
        f"当前是 {season['name']}（{season['code']}），"
        f"{season['start']} 至 {season['end']}。",
        f"已经进行到{status['phase']}，还剩 {status['days_left']} 天"
        f"（共 {status['days_total']} 天，进度 {int(status['progress'] * 100)}%）。",
    ]
    nxt = status.get("next")
    if nxt:
        lines.append(
            f"下个赛季 {nxt['name']} 将于 {nxt['start']} 开启，还有 {status['days_to_next']} 天。"
        )
    return "\n".join(lines), status


def list_seasons(include_past: bool = False) -> tuple:
    calendar = get_calendar()
    current = calendar.current_season()
    rows: List[Dict[str, Any]] = []

    for season in calendar.seasons():
        if not include_past and current and season.end < current.start:
            continue
        rows.append(
            {
                "code": season.code,
                "name": season.name,
                "start": season.start.isoformat(),
                "end": season.end.isoformat(),
                "current": bool(current and season.code == current.code),
                "changes": list(season.changes),
            }
        )

    lines = ["赛季列表："]
    for row in rows:
        flag = "（当前）" if row["current"] else ""
        lines.append(f"· {row['name']} {row['code']}：{row['start']} ~ {row['end']}{flag}")
    return "\n".join(lines), {"seasons": rows, "count": len(rows)}


def get_season_changes(season_code: Optional[str] = None) -> tuple:
    payload = get_calendar().season_changes(season_code)
    if not payload.get("found"):
        return payload.get("message", "没有找到该赛季"), payload

    lines = [
        f"{payload['name']}（{payload['code']}）{payload['start']} ~ {payload['end']} 主要变化："
    ]
    lines.extend(f"· {item}" for item in payload["changes"])
    if not payload["changes"]:
        lines.append("· 暂无登记的变化")
    return "\n".join(lines), payload


def get_version_info() -> tuple:
    info = get_calendar().version_info()
    current = info["current"]
    nxt = info.get("next") or {}

    lines = [
        f"当前游戏版本 {current.get('version', '未知')}"
        f"（{current.get('released_at', '日期未记')} 更新，{current.get('title', '')}）。"
    ]
    for item in current.get("highlights", []):
        lines.append(f"· {item}")
    if nxt.get("version"):
        lines.append(
            f"下个版本 {nxt['version']} 计划 {nxt.get('released_at', '待定')} 上线"
            f"，{nxt.get('title', '')}。"
        )
    return "\n".join(lines), info


def get_maintenance_schedule(days: int = 14) -> tuple:
    payload = get_calendar().maintenance_schedule(days=days)
    lines = [payload["message"]]

    if payload.get("active"):
        active = payload["active"]
        lines.append(f"⚠ 维护进行中：{active['start']} ~ {active['end']}，{active['reason']}")

    for window in payload.get("upcoming", []):
        if window["status"] == "active":
            continue
        lines.append(
            f"· {window['start']} ~ {window['end']}"
            f"（{window['hours']} 小时｜影响 {window['scope']}：{window['impact']}｜{window['reason']}）"
        )
    return "\n".join(lines), payload


# ---------------------------------------------------------------------------
# 系统状态
# ---------------------------------------------------------------------------
def get_system_status() -> tuple:
    from services.system_status_service import SystemStatusService

    payload = SystemStatusService().snapshot()
    deps = payload["dependencies"]
    db = payload["database"]
    hours = payload["business_hours"]

    retrieval = payload.get("retrieval") or {}
    lines = [
        f"系统版本 {payload['app_version']}，当前时间 {payload['now']}。",
        f"接单时段：{'营业中' if hours['open'] else '已打烊'}（{hours['range']}）。",
        f"数据：订单 {db.get('orders')} 单，护航员 {db.get('escorts')} 位，"
        f"知识 {db.get('knowledge_documents')} 条。",
        f"模型：{'已配置' if deps['llm_configured'] else '未配置'}；"
        f"Embedding：{'已配置' if deps['embedding_configured'] else '未配置'}。",
    ]

    if retrieval:
        channel = []
        if retrieval.get("dense_ready"):
            channel.append("稠密")
        if retrieval.get("sparse_ready"):
            channel.append(f"稀疏({retrieval.get('sparse_documents')} 条)")
        lines.append(f"检索：{' + '.join(channel) or '未就绪'}，重排 {retrieval.get('reranker')}。")

    if payload.get("degraded"):
        lines.append("降级情况：")
        lines.extend(f"· {item}" for item in payload["degraded"])

    maintenance = payload.get("maintenance") or {}
    if maintenance.get("message"):
        lines.append(f"维护：{maintenance['message']}")

    return "\n".join(lines), payload


# ---------------------------------------------------------------------------
# 复用业务能力
# ---------------------------------------------------------------------------
def quote_escort_order(
    package: str = "新客特惠累计单",
    target_w: Optional[float] = None,
    platform: str = "手游",
    escort_count: int = 1,
) -> tuple:
    from services.price_table import requires_target_w
    from services.quote_service import QuoteService

    if requires_target_w(package) and not target_w:
        return (
            f"「{package}」需要先确定保底收益（单位万哈夫币，例如 1000 表示 1000W）。",
            {"ok": False, "reason": "missing_target_w", "package": package},
        )

    quote = QuoteService().quote(
        package=package,
        target_w=target_w,
        platform=platform,
        escort_count=escort_count,
    )
    return quote.explain(), {"ok": True, "snapshot": quote.to_snapshot()}


def check_escort_availability(
    start_time: str,
    slots: int = 1,
    mode: Optional[str] = None,
    minutes: int = 120,
) -> tuple:
    from config.time_config import time_config
    from services.escort_service import EscortService

    start = time_config.parse_datetime(start_time)
    if start is None:
        return (
            f"时间格式不对：{start_time}，应为「YYYY-MM-DD HH:MM」。",
            {"ok": False, "reason": "bad_time"},
        )

    service = EscortService()
    end = service.estimate_end_time(start, minutes)
    escorts = service.get_available_escorts(start, end, mode=mode, slots=slots)

    if not escorts:
        return (
            f"{start_time} 起的 {minutes} 分钟内没有可接单的护航员"
            f"（模式：{mode or '不限'}，需 {slots} 个席位）。",
            {"ok": True, "start": start_time, "end": end.strftime("%Y-%m-%d %H:%M"), "escorts": []},
        )

    lines = [f"{start_time} 起可接单的护航员共 {len(escorts)} 位："]
    for escort in escorts[:8]:
        lines.append(
            f"· {escort['name']}（{escort.get('gender', '')}｜{escort.get('tier', '')}｜"
            f"{escort.get('rank_tier', '')}）"
        )
    return "\n".join(lines), {
        "ok": True,
        "start": start_time,
        "end": end.strftime("%Y-%m-%d %H:%M"),
        "escorts": escorts,
    }


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
TOOLS: Dict[str, Dict[str, Any]] = {
    "get_season_status": {
        "description": "查当前赛季：赛季名称、起止日期、还剩多少天、进度、下个赛季何时开。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "handler": get_season_status,
    },
    "list_seasons": {
        "description": "列出已登记的赛季及其起止时间。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_past": {
                    "type": "boolean",
                    "description": "是否包含已结束的赛季，默认 false",
                }
            },
            "additionalProperties": False,
        },
        "handler": list_seasons,
    },
    "get_season_changes": {
        "description": "查某个赛季的更新要点（地图、平衡、机制）。不传 season_code 则查当前赛季。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "season_code": {
                    "type": "string",
                    "description": "赛季代号，例如 S5、S6",
                }
            },
            "additionalProperties": False,
        },
        "handler": get_season_changes,
    },
    "get_version_info": {
        "description": "查当前游戏版本号、更新时间、更新要点，以及下个版本的计划。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "handler": get_version_info,
    },
    "get_maintenance_schedule": {
        "description": "查计划内维护：是否正在维护、未来若干天的维护窗口、影响范围与原因。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "description": "往后看几天，默认 14，范围 1-60",
                    "minimum": 1,
                    "maximum": 60,
                }
            },
            "additionalProperties": False,
        },
        "handler": get_maintenance_schedule,
    },
    "get_system_status": {
        "description": "查系统健康状态：接单时段、订单/护航员/知识条数、模型与检索是否就绪、降级原因。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "handler": get_system_status,
    },
    "quote_escort_order": {
        "description": "按保底收益试算护航价格（不创建订单）。返回逐项报价明细。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "package": {
                    "type": "string",
                    "description": "套餐：新客特惠累计单 / 单局赌约单 / 清图单 / 监狱单 / 特色赌红单 / 连撤赌约单 / 排位冲段",
                    "default": "新客特惠累计单",
                },
                "target_w": {
                    "type": "number",
                    "description": "保底收益，单位万哈夫币（1000 = 1000W）。固定档套餐可省略",
                },
                "platform": {"type": "string", "enum": ["手游", "PC"], "default": "手游"},
                "escort_count": {
                    "type": "integer",
                    "enum": [1, 2],
                    "description": "1=单护 2=双护",
                    "default": 1,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        "handler": quote_escort_order,
    },
    "check_escort_availability": {
        "description": "查某个时段有没有可接单的护航员（考虑席位并发）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_time": {
                    "type": "string",
                    "description": "开始时间，格式 YYYY-MM-DD HH:MM",
                },
                "slots": {
                    "type": "integer",
                    "description": "本单要占几个席位（同一车带几位老板），默认 1",
                    "default": 1,
                },
                "mode": {"type": "string", "enum": ["烽火地带", "全面战场"]},
                "minutes": {
                    "type": "integer",
                    "description": "预计占用时长（分钟），默认 120",
                    "default": 120,
                },
            },
            "required": ["start_time"],
            "additionalProperties": False,
        },
        "handler": check_escort_availability,
    },
}
