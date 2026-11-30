"""约局流程处理器：逐项收集 → 生成待确认摘要 → 客户确认后才建单。

为什么改成"先确认后建单"
----------------------
之前只要模式和时间齐了就直接下单，其余字段用默认值填。对客户来说这是**擅自决定**：
没说打几局、没说套餐、没说要不要指定护航员，订单却已经建出来了。

现在的流程是严格的"槽位 + 确认"：

    逐项追问（模式 → 时间 → 局数 → 套餐 → 护航员偏好）
         ↓ 全部齐了
    生成待确认摘要（含推荐护航员 + 可解释报价）
         ↓ 客户回"可以"
    建单 + 锁档期

追问一次一个，没答上来最多再问一次，之后才用默认值——并且默认值会在摘要里
显式标出来，客户确认时能看见。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from config.constants import (
    ESCORT_COUNT_LABELS,
    MAX_ESCORTS_PER_ORDER,
    GameMode,
    PackageType,
)
from config.time_config import time_config
from services.guard_service import ComplianceGuard
from services.order_service import OrderRequest, OrderService, normalize_start_time

from .escort_finder import EscortFinder
from .message_builder import MessageBuilder

logger = logging.getLogger(__name__)

# 收集顺序：定玩法 → 时间 → 单/双护 → 套餐 → 具体档位 → 端 → 保底收益 → 护航员偏好
SLOT_ORDER = (
    "mode", "start_time", "escort_count", "package",
    "tier_option", "platform", "target_w", "rounds", "escort_preference",
)

# 问过一次还不答就用默认值（摘要里会标注）
MAX_ASKS = {
    "escort_count": 1,
    "tier_option": 1,
    "platform": 1,
    "target_w": 1,
    "rounds": 1,
    "package": 1,
    "escort_preference": 1,
}

# 模式和时间不能默认，必须问到
REQUIRED_SLOTS = ("mode", "start_time")


def new_draft() -> Dict[str, Any]:
    """一份空的约局草稿。"""
    return {
        # 槽位
        "mode": None,
        "package": None,
        "map_name": None,
        "rounds": None,
        "target_w": None,        # 保底收益目标（万哈夫币），烽火地带按此计价
        "platform": None,        # 手游 / PC
        "tier_index": None,      # 多档套餐：客户选的档位下标
        "tier_choice": None,     # 多档套餐：客户选的那档说明
        "start_time": None,
        "escort_name": None,
        "gender": None,          # 客户指定的护航员性别（男/女），不指定为 None
        "escort_count": None,    # 1=单护 2=双护，未回答时由 MAX_ASKS 回落为 1
        "slots": 1,
        "remark": "",
        "wants_account_share": False,
        "risk_ack": False,
        "customer_age": None,
        # 是否接受"由系统推荐护航员"
        "prefer_any_escort": False,
        # 追问次数与最近一次问的槽位
        "ask_counts": {},
        "asked_slot": None,
        # 默认值标记（用于在摘要里如实告知）
        "package_defaulted": False,
        "rounds_defaulted": False,
        # 待确认状态
        "awaiting_order_confirmation": False,
        "preview": None,
    }


class OrderProcessor:
    """约局编排器。"""

    def __init__(
        self,
        escort_finder: EscortFinder,
        message_builder: MessageBuilder,
        order_service: OrderService,
        guard: Optional[ComplianceGuard] = None,
    ):
        self.finder = escort_finder
        self.messages = message_builder
        self.order_service = order_service
        self.guard = guard or ComplianceGuard()

    # ------------------------------------------------------------------
    # 草稿更新
    # ------------------------------------------------------------------
    def update_from_data(self, draft: Dict[str, Any], data: Dict[str, Any]) -> None:
        """把解析结果合并进草稿（只覆盖有新值的字段）。"""
        for field in ("mode", "package", "map_name", "escort_name", "start_time", "remark"):
            value = data.get(field)
            if value:
                draft[field] = value
                if field == "package":
                    draft["package_defaulted"] = False
                if field == "escort_name":
                    draft["prefer_any_escort"] = False

        if data.get("rounds"):
            draft["rounds"] = data["rounds"]
            draft["rounds_defaulted"] = False
        if data.get("target_w"):
            draft["target_w"] = float(data["target_w"])
            draft["target_w_defaulted"] = False
        if data.get("platform"):
            draft["platform"] = data["platform"]
            draft["platform_defaulted"] = False
        if data.get("escort_count"):
            draft["escort_count"] = max(
                1, min(int(data["escort_count"]), MAX_ESCORTS_PER_ORDER)
            )
        if data.get("gender"):
            draft["gender"] = data["gender"]
        if data.get("slots"):
            draft["slots"] = data["slots"]

        for flag in ("wants_account_share", "risk_ack"):
            if data.get(flag):
                draft[flag] = True

        if data.get("customer_age"):
            draft["customer_age"] = data["customer_age"]

        # 客户说了"没有/随便/你推荐"这类，视为接受系统挑人
        if data.get("escort_preference") == "none" or data.get("accept_recommendation"):
            draft["prefer_any_escort"] = True


    # ------------------------------------------------------------------
    # 槽位询问
    # ------------------------------------------------------------------
    @staticmethod
    def _slot_filled(draft: Dict[str, Any], slot: str) -> bool:
        rank_mode = draft.get("package") == PackageType.RANK_UP.value

        if slot == "escort_preference":
            # 点名了人、说了"随便你挑"、或指定了性别，都算已经表达过偏好
            return bool(
                draft.get("escort_name")
                or draft.get("prefer_any_escort")
                or draft.get("gender")
            )
        if slot == "target_w":
            # 全面战场没有哈夫币产出；固定档套餐（不出一直打 / 打到没枪声）也不用客户报 W
            if rank_mode:
                return True
            from services.price_table import requires_target_w

            if not requires_target_w(str(draft.get("package") or "")):
                return True
            return bool(draft.get("target_w"))
        if slot == "tier_option":
            from services.price_table import needs_option_choice

            package = str(draft.get("package") or "")
            if not needs_option_choice(package):
                return True
            # 已经选了、或直接报了 W/具体物资，都算表达过
            return bool(
                draft.get("tier_choice")
                or draft.get("tier_index") is not None
                or draft.get("target_w")
            )
        if slot == "rounds":
            # 只有按局计价的套餐才需要局数
            return bool(draft.get("rounds")) if rank_mode else True
        if slot == "platform":
            return bool(draft.get("platform"))
        return bool(draft.get(slot))

    def _apply_fallback(self, draft: Dict[str, Any], slot: str) -> None:
        """追问无果后的默认值（摘要里会标注）。"""
        if slot == "escort_count" and not draft.get("escort_count"):
            draft["escort_count"] = 1
            draft["escort_count_defaulted"] = True
        elif slot == "tier_option":
            from services.price_table import tier_options

            options = tier_options(str(draft.get("package") or ""))
            if options and not draft.get("tier_choice"):
                draft["tier_index"] = 0
                draft["tier_choice"] = options[0].option_label or options[0].label
                draft["tier_defaulted"] = True
                if not draft.get("target_w"):
                    draft["target_w"] = options[0].min_w
        elif slot == "platform" and not draft.get("platform"):
            draft["platform"] = "手游"
            draft["platform_defaulted"] = True
        elif slot == "target_w" and not draft.get("target_w"):
            draft["target_w"] = 1000.0
            draft["target_w_defaulted"] = True
        elif slot == "rounds" and not draft.get("rounds"):
            draft["rounds"] = 3
            draft["rounds_defaulted"] = True
        elif slot == "package" and not draft.get("package"):
            draft["package"] = self.default_package(draft.get("mode") or "")
            draft["package_defaulted"] = True
        elif slot == "escort_preference":
            draft["prefer_any_escort"] = True

    @staticmethod
    def default_package(mode: str) -> str:
        return (
            PackageType.RANK_UP.value
            if mode == GameMode.WARFARE.value
            else PackageType.NEW_CUSTOMER.value
        )

    def apply_option_choice(self, draft: Dict[str, Any], user_input: str) -> bool:
        """客户回答了"要哪种"时，把选择落到草稿上。"""
        from services.price_table import match_option, needs_option_choice, tier_options

        package = str(draft.get("package") or "")
        if not needs_option_choice(package) or draft.get("tier_choice"):
            return False

        index = match_option(package, user_input)
        if index is None:
            return False

        tier = tier_options(package)[index]
        draft["tier_index"] = index
        draft["tier_choice"] = tier.option_label or tier.label
        draft["tier_defaulted"] = False
        draft["target_w"] = tier.min_w
        return True

    # ------------------------------------------------------------------
    def next_questions(self, draft: Dict[str, Any]) -> List[str]:
        """返回本轮要追问的槽位列表（一批问完）。

        一次把缺的都说清楚，而不是一问一答耗四轮：
        客户看到"还差时间、局数、套餐"可以一句话回全。
        """
        counts = draft.setdefault("ask_counts", {})
        pending: List[str] = []

        for slot in SLOT_ORDER:
            if self._slot_filled(draft, slot):
                continue

            limit = MAX_ASKS.get(slot)
            if limit is not None and counts.get(slot, 0) >= limit:
                self._apply_fallback(draft, slot)
                if self._slot_filled(draft, slot):
                    continue

            pending.append(slot)

        for slot in pending:
            counts[slot] = counts.get(slot, 0) + 1

        draft["asked_slot"] = pending[0] if pending else None
        return pending

    # ------------------------------------------------------------------
    # 待确认摘要
    # ------------------------------------------------------------------
    def build_preview(self, draft: Dict[str, Any], customer_id: str) -> Dict[str, Any]:
        """匹配护航员 + 算价，产出待确认摘要（此时**不下单**）。"""
        start_time, adjusted, error = normalize_start_time(draft.get("start_time"))
        if error == "past":
            draft["awaiting_order_confirmation"] = False
            draft["preview"] = None
            draft["start_time"] = None
            draft["ask_counts"]["start_time"] = 0
            return {
                "status": "rejected",
                "message": (
                    f"「{time_config.format_datetime(draft.get('start_time'))}」已经过去了。"
                    "想现在开打就说「现在」，或者给我一个后面的时间？"
                ),
            }
        if error == "missing":
            return {"status": "rejected", "message": "你想几点开打？"}

        if adjusted:
            draft["start_time"] = start_time
            if not time_config.is_business_time(start_time):
                hint = EscortFinder.next_slot_hint(
                    self.finder.escort_service, draft.get("mode")
                )
                return {
                    "status": "not_found",
                    "message": (
                        "现在离今天的接单时段结束没几分钟了（营业到次日 02:00），"
                        f"开不了新局。最早能约 {hint}，要不要我按那个时间给你排？"
                    ),
                }

        match = self.finder.find(draft)
        if match["status"] == "not_found":
            hint = EscortFinder.next_slot_hint(
                self.finder.escort_service, draft.get("mode")
            )
            draft["awaiting_order_confirmation"] = False
            draft["preview"] = None
            reason = (match.get("reason") or "").strip()
            message = f"{reason}。{self.messages.not_found(hint)}" if reason else self.messages.not_found(hint)
            return {"status": "not_found", "message": message}

        escorts = match.get("escorts") or []
        if not escorts:
            return {"status": "not_found", "message": self.messages.not_found("明天中午")}

        swap_note = None
        if match["status"] == "need_alternative":
            original = match.get("original")
            if original and escorts:
                swap_note = (
                    f"{match.get('reason') or '那个时段约不上'}，"
                    f"给你换成 {escorts[0]['name']}"
                )
                draft["escort_name"] = escorts[0]["name"]
            else:
                swap_note = match.get("reason")

        quote = self.order_service.quote_service.quote(
            package=draft.get("package") or self.default_package(draft.get("mode") or ""),
            target_w=draft.get("target_w") or 1000,
            platform=draft.get("platform") or "手游",
            escort_count=len(escorts),
            slots=draft.get("slots") or 1,
            mode=draft.get("mode"),
            rounds=draft.get("rounds"),
        )

        draft["preview"] = {
            "escort_ids": [e["id"] for e in escorts],
            "escort_names": " / ".join(e["name"] for e in escorts),
            "escorts": escorts,
            "quote": quote.to_snapshot(),
            "total": quote.total,
            "adjusted": adjusted,
            "swap_note": swap_note,
        }
        # 固定档套餐的保底 W 是报价算出来的，回填进草稿，摘要与订单都用它
        if quote.target_w:
            draft["target_w"] = quote.target_w
        draft["awaiting_order_confirmation"] = True

        return {
            "status": "preview",
            "message": self.messages.order_preview(draft, escorts, quote, swap_note, adjusted),
            "escorts": escorts,
            "quote": quote.to_snapshot(),
        }

    # ------------------------------------------------------------------
    # 确认后建单
    # ------------------------------------------------------------------
    def commit(self, draft: Dict[str, Any], customer_id: str, session_id: str = "") -> Dict[str, Any]:
        """客户确认后真正建单。"""
        preview = draft.get("preview") or {}
        if not preview:
            return {"status": "rejected", "message": "这单还没确认好，我重新给你核对一下。"}

        start_time, adjusted, error = normalize_start_time(draft.get("start_time"))
        if error:
            draft["awaiting_order_confirmation"] = False
            draft["preview"] = None
            return {
                "status": "rejected",
                "message": "这个时间已经过了，你想改成几点？",
                "keep_draft": True,
            }
        draft["start_time"] = start_time

        duplicate = self._find_recent_duplicate(draft, customer_id)
        if duplicate:
            return {
                "status": "duplicate",
                "message": self.messages.acknowledge(duplicate),
                "order": duplicate,
            }

        escort_ids = preview.get("escort_ids") or []
        request = OrderRequest(
            customer_id=customer_id,
            mode=draft["mode"],
            package=draft.get("package"),
            map_name=draft.get("map_name"),
            rounds=draft.get("rounds") or 3,
            target_w=draft.get("target_w") or 1000,
            platform=draft.get("platform") or "手游",
            start_time=start_time,
            escort_id=escort_ids[0] if escort_ids else None,
            escort_ids=escort_ids,
            slots=draft.get("slots") or 1,
            remark=draft.get("remark") or "",
            session_id=session_id,
            customer_age=draft.get("customer_age"),
            wants_account_share=draft.get("wants_account_share", False),
            risk_ack=draft.get("risk_ack", False),
            time_normalized=True,
        )

        result = self.order_service.create_order(request)
        if not result.ok:
            draft["awaiting_order_confirmation"] = False
            draft["preview"] = None
            return {
                "status": "rejected",
                "message": result.message,
                "guard": result.guard,
                "keep_draft": True,
            }

        draft["awaiting_order_confirmation"] = False
        draft["preview"] = None
        return {
            "status": "created",
            "message": result.message,
            "order": result.order,
            "quote": result.quote,
        }

    # ------------------------------------------------------------------
    # 售后
    # ------------------------------------------------------------------
    def _find_recent_duplicate(
        self, draft: Dict[str, Any], customer_id: str, window_minutes: int = 10
    ) -> Optional[Dict[str, Any]]:
        """同一客户、同一模式、同一开局时间，短时间内重复下单 → 判定为重复。"""
        start = draft.get("start_time")
        if not start:
            return None

        now = time_config.now()
        for order in self.order_service.list_orders(customer_id=customer_id, limit=20):
            if order["status"] not in {"pending", "dispatched"}:
                continue
            if order["mode"] != draft.get("mode"):
                continue
            order_start = order.get("start_time")
            if order_start is None:
                continue
            if abs((order_start - start).total_seconds()) > 60:
                continue
            created_at = order.get("created_at")
            if created_at and (now - created_at).total_seconds() > window_minutes * 60:
                continue
            return order
        return None

    @staticmethod
    def _looks_like_reschedule(text: str) -> bool:
        """判断客户是不是真的在要求改约（而不是顺口提了个时间）。"""
        hints = (
            "改到", "改约", "改时间", "改一下时间", "换到", "换时间",
            "推到", "挪到", "推迟", "往后", "提前到", "调整到", "改期",
        )
        return any(hint in (text or "") for hint in hints)

    def handle_aftersale(
        self,
        user_input: str,
        customer_id: str,
        new_start: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """查询最近一单并给出可执行建议；如果客户给了新时间，直接执行改约。"""
        orders = self.order_service.list_orders(customer_id=customer_id, limit=1)
        if not orders:
            return {"status": "no_order", "message": self.messages.aftersale_no_order()}

        order = orders[0]

        # 只有当客户**明确表达了改约动作**，才把解析出的时间当成新开局时间。
        # 否则"明天打不了"这种顺口提到的时间会把订单误改掉。
        if new_start and self._looks_like_reschedule(user_input):
            result = self.order_service.reschedule(order["id"], new_start)
            if result.get("ok"):
                updated = result.get("order") or order
                return {
                    "status": "rescheduled",
                    "message": (
                        f"{result['message']}\n"
                        f"单号 {updated['order_no']}，"
                        f"{time_config.format_datetime(updated['start_time'])} 开局，"
                        f"{updated.get('rounds')} 局。"
                    ),
                    "order": updated,
                }
            return {
                "status": "aftersale",
                "message": result.get("message", "改约没成功"),
                "order": order,
            }

        info = self.messages.aftersale_order_info(order)
        guidance = self.messages.aftersale_guidance(order)
        return {
            "status": "aftersale",
            "message": f"{info}\n{guidance}",
            "order": order,
        }
