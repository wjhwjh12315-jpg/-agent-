"""约局订单服务：状态机 + 报价 + 合规 + 档期锁。

    PENDING ──dispatch──> DISPATCHED ──start──> ONGOING ──complete──> COMPLETED
       │                       │                   │                    │
       └──cancel──> CANCELLED  └──cancel──> CANCELLED └──aftersale──> AFTERSALE

每次状态变化都过 `ORDER_TRANSITIONS` 白名单，杜绝"已完成又改回待确认"。
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from config.constants import (
    ESCORT_COUNT_LABELS,
    MAX_ESCORTS_PER_ORDER,
    ORDER_STATUS_LABELS,
    ORDER_TRANSITIONS,
    DepositStatus,
    OrderStatus,
    PackageType,
)
from config.time_config import time_config
from db.db_router import DatabaseRouter, resolve_db

from . import escort_similarity
from .escort_service import EscortService
from .guard_service import ComplianceGuard
from .quote_service import QuoteService

logger = logging.getLogger(__name__)

# 客户说"现在""马上"时，模型给出的时间往往就是当前时刻，执行到校验时已经过去几秒。
# 这个容差内的"过去"按"立刻开局"处理，而不是报错。
EARLY_TOLERANCE = timedelta(minutes=15)

# 立刻开局要给护航员一点准备时间（上线、进队），向后取整到 5 分钟
MIN_LEAD = timedelta(minutes=5)


def normalize_start_time(
    start: Optional[datetime], now: Optional[datetime] = None
) -> tuple[Optional[datetime], bool, Optional[str]]:
    """把开局时间归一成"可执行"的值。

    返回 (时间, 是否被顺延, 错误码)。

    * 明显在过去（超过容差）→ 返回错误码 `past`，由上层给出可操作提示
    * 刚刚过去或就在眼前 → 顺延到 now + MIN_LEAD（只为可执行，不加价）

    这条规则来自业务：护航单里"现在就能打吗"是最常见的诉求，
    把它当非法输入拒掉，等于把最常见的成单机会推走。
    """
    if start is None:
        return None, False, "missing"

    now = now or time_config.now()

    if start < now - EARLY_TOLERANCE:
        return None, False, "past"

    if start < now + MIN_LEAD:
        return now + MIN_LEAD, True, None

    return start, False, None


@dataclass
class OrderRequest:
    """下单请求（Agent 解析后填这个结构）。"""

    customer_id: str = "default_customer"
    mode: str = "烽火地带"
    package: Optional[str] = None
    map_name: Optional[str] = None
    target_w: Optional[float] = None   # 固定档套餐可不填，由报价决定
    platform: str = "手游"
    start_time: Optional[datetime] = None
    escort_id: Optional[int] = None
    escort_ids: List[int] = field(default_factory=list)
    escort_name: Optional[str] = None
    slots: int = 1
    remark: str = ""
    session_id: str = ""
    duration_minutes: Optional[int] = None

    # 上层（Agent）是否已经做过开局时间归一。
    # True 时 Service 不再二次顺延——否则同一次下单会被顺延两遍，
    # 客户还会收到两条几乎重复的"已为你调整时间"提示。
    time_normalized: bool = False

    # 合规相关
    customer_age: Optional[int] = None
    wants_account_share: bool = False
    risk_ack: bool = False


@dataclass
class CreateResult:
    """下单结果。"""

    ok: bool = False
    order: Optional[Dict[str, Any]] = None
    quote: Optional[Dict[str, Any]] = None
    message: str = ""
    guard: Dict[str, Any] = field(default_factory=dict)
    needs_confirmation: bool = False
    alternatives: List[Dict[str, Any]] = field(default_factory=list)


class OrderService:
    """订单业务服务。"""

    def __init__(
        self,
        db: Optional[DatabaseRouter] = None,
        db_path: Optional[str] = None,
    ):
        self.db = resolve_db(db, db_path)
        self.repo = self.db.orders
        self.escort_service = EscortService(self.db)
        self.quote_service = QuoteService()
        self.guard = ComplianceGuard()

    # ------------------------------------------------------------------
    # 下单
    # ------------------------------------------------------------------
    def create_order(self, req: OrderRequest) -> CreateResult:
        """创建订单：校验 → 报价 → 合规 → 档期 → 落库。"""
        # 1. 开局时间归一（"现在""马上"这类要能成单）
        if req.time_normalized and req.start_time:
            start_time, adjusted, error = req.start_time, False, None
        else:
            start_time, adjusted, error = normalize_start_time(req.start_time)
        if error == "missing":
            return CreateResult(ok=False, message="缺少开局时间，你打算几点开打？")
        if error == "past":
            return CreateResult(
                ok=False,
                message=(
                    f"「{time_config.format_datetime(req.start_time)}」已经过去了。"
                    "想现在就打的话直接说「现在」，或者给我一个后面点的时间？"
                ),
            )
        req.start_time = start_time

        # 2. 解析护航员（单护 1 位 / 双护 2 位）
        escorts = self._resolve_escorts(req)
        if not escorts and (req.escort_id or req.escort_ids or req.escort_name):
            names = req.escort_name or "、".join(str(i) for i in (req.escort_ids or [req.escort_id]))
            return CreateResult(
                ok=False,
                message=f"未找到护航员「{names}」，可以先看下有哪些在岗的",
                alternatives=self._skill_alternatives(req),
            )

        if escorts and req.wants_account_share and not all(
            e.get("accepts_account_share") for e in escorts
        ):
            return CreateResult(
                ok=False,
                message="其中一位不接上号代打，需要换人或改为全程语音带队",
                alternatives=self._skill_alternatives(req),
            )

        # 3. 报价（先算钱，合规校验要用金额）
        end_time = self._compute_end_time(req)
        quote = self.quote_service.quote(
            package=req.package or PackageType.NEW_CUSTOMER.value,
            target_w=req.target_w,
            platform=req.platform,
            escort_count=len(escorts) or 1,
            slots=req.slots,
            mode=req.mode,
        )

        # 报价可能替固定档套餐定下保底 W，回填给后续链路
        req.target_w = quote.target_w or 0

        # 全面战场没有哈夫币产出，不做自助报价：转人工，别让客户对着 0 元下单
        if not quote.quotable:
            return CreateResult(
                ok=False,
                message=(
                    "全面战场（排位冲段）不做自助报价：这个玩法没有哈夫币产出，"
                    "按局定价也没有行情依据。请让客服确认段位目标和时长后人工给方案。"
                ),
            )

        # 4. 合规校验（硬门槛，代码层拦截）
        guard_result = self.guard.check_order(
            {
                "customer_age": req.customer_age,
                "wants_account_share": req.wants_account_share,
                "risk_ack": req.risk_ack,
                "amount": quote.total,
                "start_time": req.start_time,
                "slots": req.slots,
            }
        )
        if guard_result.blocked:
            return CreateResult(
                ok=False,
                message=guard_result.summary(),
                guard=guard_result.to_dict(),
            )

        # 5. 档期校验（单护校验 1 位，双护两位都要能接）
        if escorts:
            busy = None
            for escort in escorts:
                ok, reason = self.escort_service.check_availability(
                    escort["id"], req.start_time, end_time, req.slots
                )
                if not ok:
                    busy = (escort, reason)
                    break
            if busy:
                exclude = [e["id"] for e in escorts]
                available = self.escort_service.get_available_escorts(
                    req.start_time,
                    end_time,
                    mode=req.mode,
                    map_name=req.map_name,
                    slots=req.slots,
                    exclude_ids=exclude,
                )
                return CreateResult(
                    ok=False,
                    message=(
                        f"{busy[1]}。"
                        + (
                            f"可以换一位：{available[0]['name']}"
                            if available
                            else "该时段暂时没有可接单的护航员，可以约晚一点。"
                        )
                    ),
                    needs_confirmation=bool(available),
                    alternatives=available,
                    quote=quote.to_snapshot(),
                    guard=guard_result.to_dict(),
                )

        # 6. 落库
        order_no = self._generate_order_no()
        order_id = self.repo.create_order(
            order_no=order_no,
            customer_id=req.customer_id,
            escort_id=escorts[0]["id"] if escorts else None,
            escort_ids=[e["id"] for e in escorts] or None,
            escort_names=" / ".join(e["name"] for e in escorts) if escorts else None,
            escort_count=len(escorts) or 1,
            mode=req.mode,
            package=req.package,
            map_name=req.map_name,
            target_w=req.target_w,
            platform=req.platform,
            slots=max(1, req.slots),
            start_time=time_config.to_naive(req.start_time),
            end_time=time_config.to_naive(end_time),
            quote_snapshot=quote.to_snapshot(),
            total_amount=quote.total,
            deposit_status=DepositStatus.UNPAID.value,
            status=OrderStatus.PENDING.value,
            remark=req.remark,
            session_id=req.session_id,
        )

        for escort in escorts:
            self.escort_service.lock(
                escort["id"], req.start_time, end_time, req.slots, order_id, hold=True
            )

        order = self.repo.get_order(order_id)
        self._record_behavior(req, order, quote.total)

        message = self._build_created_message(order, quote, adjusted=adjusted)
        if guard_result.requires_human:
            message += "\n（本单金额较大，客服会再和你确认一次）"

        return CreateResult(
            ok=True,
            order=order,
            quote=quote.to_snapshot(),
            message=message,
            guard=guard_result.to_dict(),
            needs_confirmation=False,
        )

    # ------------------------------------------------------------------
    # 状态流转
    # ------------------------------------------------------------------
    def transition(self, order_id: int, target: str, reason: str = "") -> Dict[str, Any]:
        """按白名单迁移订单状态。"""
        order = self.repo.get_order(order_id)
        if not order:
            return {"ok": False, "message": f"订单 {order_id} 不存在"}

        current = order["status"]
        allowed = ORDER_TRANSITIONS.get(current, set())
        if target not in allowed:
            return {
                "ok": False,
                "message": (
                    f"订单当前为「{ORDER_STATUS_LABELS.get(current, current)}」，"
                    f"不能直接变成「{ORDER_STATUS_LABELS.get(target, target)}」"
                ),
                "order": order,
            }

        self.repo.update_order(order_id, status=target)

        # 副作用
        if target == OrderStatus.DISPATCHED.value:
            self.repo.update_order(order_id, deposit_status=DepositStatus.PAID.value)
            self.escort_service.confirm_lock(order_id)
        elif target in {OrderStatus.CANCELLED.value}:
            self.escort_service.release(order_id)
            if order.get("deposit_status") == DepositStatus.PAID.value:
                self.repo.update_order(order_id, deposit_status=DepositStatus.REFUNDED.value)

        updated = self.repo.get_order(order_id)
        return {
            "ok": True,
            "order": updated,
            "message": f"订单 {updated['order_no']} 已更新为「{ORDER_STATUS_LABELS.get(target, target)}」",
        }

    def dispatch(self, order_id: int) -> Dict[str, Any]:
        """定金到位 → 派单。"""
        return self.transition(order_id, OrderStatus.DISPATCHED.value)

    def start(self, order_id: int) -> Dict[str, Any]:
        return self.transition(order_id, OrderStatus.ONGOING.value)

    def complete(self, order_id: int) -> Dict[str, Any]:
        result = self.transition(order_id, OrderStatus.COMPLETED.value)
        if result.get("ok"):
            self.escort_service.release(order_id)
        return result

    def cancel(self, order_id: int, reason: str = "") -> Dict[str, Any]:
        order = self.repo.get_order(order_id)
        if not order:
            return {"ok": False, "message": "订单不存在"}
        if reason:
            self.repo.update_order(order_id, remark=f"{order.get('remark') or ''}\n取消原因：{reason}".strip())
        return self.transition(order_id, OrderStatus.CANCELLED.value)

    def mark_aftersale(self, order_id: int) -> Dict[str, Any]:
        return self.transition(order_id, OrderStatus.AFTERSALE.value)

    def resolve_aftersale(self, order_id: int, compensate_amount: float = 0.0) -> Dict[str, Any]:
        """售后处置：补局或结案。"""
        order = self.repo.get_order(order_id)
        if not order:
            return {"ok": False, "message": "订单不存在"}
        if compensate_amount > 0:
            self.repo.update_order(
                order_id,
                total_amount=max(0.0, float(order.get("total_amount") or 0) - compensate_amount),
                remark=f"{order.get('remark') or ''}\n售后补偿 {compensate_amount:.2f} 元".strip(),
            )
        return self.transition(order_id, OrderStatus.COMPLETED.value)

    # ------------------------------------------------------------------
    # 改约
    # ------------------------------------------------------------------
    def reschedule(self, order_id: int, new_start: datetime) -> Dict[str, Any]:
        order = self.repo.get_order(order_id)
        if not order:
            return {"ok": False, "message": "订单不存在"}

        check = self.guard.check_reschedule(order, new_start)
        if not check.passed:
            return {"ok": False, "message": check.summary()}

        new_start, adjusted, error = normalize_start_time(new_start)
        if error == "past":
            return {"ok": False, "message": "这个时间已经过去了，说个后面的时间？"}
        if error == "missing":
            return {"ok": False, "message": "缺少新时间"}

        duration = order["end_time"] - order["start_time"]
        new_end = new_start + duration

        escort_ids = order.get("escort_ids") or (
            [order["escort_id"]] if order.get("escort_id") else []
        )
        hold_as_pending = order["status"] == OrderStatus.PENDING.value

        if escort_ids:
            # 先释放原档期再校验新档期，避免"自己占着自己"
            self.escort_service.release(order_id)

            for escort_id in escort_ids:
                ok, reason = self.escort_service.check_availability(
                    escort_id, new_start, new_end, order["slots"]
                )
                if not ok:
                    # 回滚：按原时间把占位恢复回来
                    for eid in escort_ids:
                        self.escort_service.lock(
                            eid, order["start_time"], order["end_time"],
                            order["slots"], order_id, hold=hold_as_pending,
                        )
                    return {"ok": False, "message": f"新时间约不上：{reason}"}

            self.repo.update_order(
                order_id,
                start_time=time_config.to_naive(new_start),
                end_time=time_config.to_naive(new_end),
            )
            for escort_id in escort_ids:
                self.escort_service.lock(
                    escort_id, new_start, new_end, order["slots"], order_id,
                    hold=hold_as_pending,
                )
        else:
            self.repo.update_order(
                order_id,
                start_time=time_config.to_naive(new_start),
                end_time=time_config.to_naive(new_end),
            )

        updated = self.repo.get_order(order_id)
        return {
            "ok": True,
            "order": updated,
            "message": (
                f"已改约到 {time_config.format_datetime(new_start)}"
                + ("" if check.requires_human else "，未收取手续费")
            ),
            "fee_required": check.requires_human,
        }

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get_order(self, order_id: int) -> Optional[Dict[str, Any]]:
        return self.repo.get_order(order_id)

    def get_by_no(self, order_no: str) -> Optional[Dict[str, Any]]:
        return self.repo.get_order_by_no(order_no)

    def list_orders(
        self,
        status: Optional[str] = None,
        customer_id: Optional[str] = None,
        escort_id: Optional[int] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        return self.repo.list_orders(status, customer_id, escort_id, limit)

    def board_summary(self) -> Dict[str, Any]:
        """订单看板统计。"""
        rows = self.repo.list_orders(limit=200)
        by_status: Dict[str, int] = {}
        amount = 0.0
        for row in rows:
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
            if row["status"] != OrderStatus.CANCELLED.value:
                amount += row.get("total_amount") or 0
        return {
            "total": len(rows),
            "by_status": {
                ORDER_STATUS_LABELS.get(k, k): v for k, v in by_status.items()
            },
            "gmv": round(amount, 2),
        }

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _resolve_escorts(self, req: OrderRequest) -> List[Dict[str, Any]]:
        """解析本单的护航员（0~2 位）。"""
        escorts: List[Dict[str, Any]] = []

        if req.escort_ids:
            seen = set()
            for escort_id in req.escort_ids:
                if len(escorts) >= MAX_ESCORTS_PER_ORDER:
                    break
                escort_id = int(escort_id)
                if escort_id in seen:
                    continue
                seen.add(escort_id)
                escort = self.escort_service.get_by_id(escort_id)
                if escort:
                    escorts.append(escort)
            return escorts

        if req.escort_id:
            escort = self.escort_service.get_by_id(req.escort_id)
            return [escort] if escort else []

        if req.escort_name:
            escort = self.escort_service.get_by_name(req.escort_name)
            return [escort] if escort else []

        return escorts

    def _compute_end_time(self, req: OrderRequest) -> datetime:
        if req.duration_minutes:
            return self.escort_service.estimate_end_time(
                req.start_time, int(req.duration_minutes)
            )
        if req.package == PackageType.RANK_UP.value:
            # 排位冲段转人工报价：时长由客服确认，这里先按最小可排时长占位
            minutes = 60
        else:
            minutes = self.escort_service.duration_minutes(
                req.target_w or 1000, req.package or PackageType.NEW_CUSTOMER.value
            )
        return self.escort_service.estimate_end_time(req.start_time, minutes)

    def _skill_alternatives(self, req: OrderRequest) -> List[Dict[str, Any]]:
        """按模式/地图找替补，并按「专长相似度」排序（不校验档期）。"""
        if not req.start_time:
            candidates = self.escort_service.find_by_skill(req.mode, req.map_name)
        else:
            end_time = self._compute_end_time(req)
            candidates = self.escort_service.get_available_escorts(
                req.start_time, end_time,
                mode=req.mode, map_name=req.map_name, slots=req.slots,
            )
        if not candidates:
            return []

        # 指定的人约不上时，用专长文本做相似度排序：标签过滤只保证"模式对"，
        # 客户嘴里的"稳一点""带新人不嫌烦"只能靠语义匹配。
        query_text = escort_similarity.build_query_text(
            mode=req.mode, map_name=req.map_name, package=req.package
        )
        return escort_similarity.rank_escorts(query_text, candidates)

    @staticmethod
    def _generate_order_no() -> str:
        stamp = time_config.now().strftime("%Y%m%d")
        return f"DE{stamp}{secrets.token_hex(2).upper()}"

    def _build_created_message(
        self, order: Dict[str, Any], quote, adjusted: bool = False
    ) -> str:
        escort_name = order.get("escort_name") or "待安排"
        count = order.get("escort_count") or 1
        count_label = ESCORT_COUNT_LABELS.get(count, f"{count} 位")
        lines = []
        if adjusted:
            lines.append("按「立刻开打」安排，开局时间顺延到最快可接的档位：")
        if order.get("package") == PackageType.RANK_UP.value:
            content = f"{order['mode']} {order.get('package') or ''} 保底 {order.get('target_w') or 0:g}W"
        else:
            content = (
                f"{order['mode']} {order.get('package') or ''} "
                f"保底 {order.get('target_w') or 0:g}W · {order.get('platform') or '手游'}"
            )

        lines += [
            f"订单已创建：{order['order_no']}",
            f"护航员（{count_label}）：{escort_name}",
            f"内容：{content}"
            + (f"｜地图 {order['map_name']}" if order.get("map_name") else ""),
            f"开局：{time_config.format_datetime(order['start_time'])}"
            f"（预计 {time_config.format_datetime(order['end_time'], '%H:%M')} 结束）",
            quote.explain(),
        ]
        lines.append("付定金后即锁定档期，开局前 2 小时以上可免费改约。")

        # 会打到营业时间之外的，提前讲清楚，别等客户发现打不完
        if not time_config.is_business_time(order["end_time"] - timedelta(minutes=1)):
            lines.append(
                f"提示：这单预计打到 "
                f"{time_config.format_datetime(order['end_time'], '%H:%M')}，"
                "已经超出常规接单时段，可能打不满，建议改约白天。"
            )
        return "\n".join(lines)

    def _record_behavior(self, req: OrderRequest, order: Dict[str, Any], amount: float) -> None:
        try:
            from .customer_behavior_service import CustomerBehaviorService

            CustomerBehaviorService(self.db).record_order(
                customer_id=req.customer_id,
                order=order,
                amount=amount,
                session_id=req.session_id,
            )
        except Exception as exc:  # 行为记录失败不影响下单
            logger.warning("记录下单行为失败: %s", exc)
