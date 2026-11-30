"""报价服务：按「撤离保底收益（W）」计价。

与原实现的区别
--------------
* 旧：局数 × 单价 × 档位系数（18 元/局）
* 新：**保底收益档位价** × 端系数（手游 / PC）× 护数系数（单护 / 双护）

为什么必须可解释：价目表本身是黑盒，客户最容易被"为什么这单 138 那单 368"劝退。
所以报价永远输出「命中哪个档位 + 为什么是这个价」的逐项明细，并写进订单快照。

双护 > 单护：价目表给的都是双护价，单护按 7 折（`SINGLE_ESCORT_RATE`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.constants import PackageType
from config.time_config import time_config

from .price_table import (
    DEFAULT_PC_RATE,
    PLATFORMS,
    SINGLE_ESCORT_RATE,
    default_tier,
    estimate_rounds,
    requires_target_w,
    resolve_tier,
)

EXTRA_SEAT_DISCOUNT_RATE = 0.05   # 车队第 2 位老板起，每位 -5%

# 全面战场（无哈夫币产出）仍按局计价
RANK_UNIT_PRICE = 22.0

QUOTE_VERSION = "v3"


@dataclass
class QuoteItem:
    """报价明细行。"""

    label: str
    amount: float
    kind: str = "surcharge"  # base / surcharge / discount

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "amount": round(self.amount, 2), "kind": self.kind}


@dataclass
class Quote:
    """一次报价结果。"""

    items: List[QuoteItem] = field(default_factory=list)
    subtotal: float = 0.0
    total: float = 0.0
    package: str = ""
    target_w: float = 0.0
    platform: str = "手游"
    escort_count: int = 1
    tier_label: str = ""
    rounds_estimate: int = 1
    currency: str = "CNY"
    notes: List[str] = field(default_factory=list)
    factors: Dict[str, Any] = field(default_factory=dict)

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "version": QUOTE_VERSION,
            "currency": self.currency,
            "package": self.package,
            "target_w": self.target_w,
            "platform": self.platform,
            "escort_count": self.escort_count,
            "tier_label": self.tier_label,
            "rounds_estimate": self.rounds_estimate,
            "subtotal": round(self.subtotal, 2),
            "total": round(self.total, 2),
            "items": [item.to_dict() for item in self.items],
            "notes": list(self.notes),
            "factors": self.factors,
            "quoted_at": time_config.format_datetime(time_config.now(), "%Y-%m-%d %H:%M:%S"),
        }

    def explain(self) -> str:
        """逐项解释，可直接当客服话术。"""
        head = f"报价明细（{self.platform} · {self.escort_count} 位护航员 · 保底 {self.target_w:g}W）："
        lines = [head]
        for item in self.items:
            sign = "-" if item.amount < 0 else "+"
            lines.append(f"  {item.label}：{sign}{abs(item.amount):.2f}")
        lines.append(f"  合计：{self.total:.2f} 元")
        for note in self.notes:
            lines.append(f"  注：{note}")
        return "\n".join(lines)


class QuoteService:
    """计价服务。"""

    def quote(
        self,
        *,
        package: str,
        target_w: Optional[float] = None,
        platform: str = "手游",
        escort_count: int = 1,
        slots: int = 1,
        mode: Optional[str] = None,
        rounds: Optional[int] = None,
    ) -> Quote:
        """报价。

        * 烽火地带：按**保底收益 `target_w`（万哈夫币）**查价目表档位
        * 全面战场：没有哈夫币产出，按局数 `rounds` 计价

        两者都会输出逐项明细并写入快照，保证可回放。
        """
        if package == PackageType.RANK_UP.value:
            return self._quote_by_rounds(
                rounds=rounds or 3,
                escort_count=escort_count,
                slots=slots,
                mode=mode,
                platform=platform,
            )
        return self._quote_by_w(
            package=package,
            target_w=target_w,
            platform=platform,
            escort_count=escort_count,
            slots=slots,
            mode=mode,
        )

    # ------------------------------------------------------------------
    def _quote_by_w(
        self,
        *,
        package: str,
        target_w: Optional[float],
        platform: str,
        escort_count: int,
        slots: int,
        mode: Optional[str],
    ) -> Quote:
        slots = max(1, int(slots or 1))
        escort_count = 1 if int(escort_count or 1) <= 1 else 2
        platform = platform if platform in PLATFORMS else "手游"

        notes: List[str] = []
        fixed_package = not requires_target_w(package)

        if fixed_package and not target_w:
            # 固定档套餐（不出一直打 / 打到没枪声）：客户不用报 W，按默认档
            tier = default_tier(package)
            if tier is None:
                target_w = 1000.0
                tier, _ = resolve_tier(PackageType.NEW_CUSTOMER.value, target_w)
                notes.append(f"未知套餐「{package}」，暂按新客特惠累计单计价，需人工确认")
            else:
                target_w = tier.min_w
                notes.append(f"「{package}」是固定档，按默认档 {tier.range_text} 计价")
        else:
            target_w = max(1.0, float(target_w or 1000))
            tier, tier_note = resolve_tier(package, target_w)
            if tier is None:
                tier, _ = resolve_tier(PackageType.NEW_CUSTOMER.value, target_w)
                notes.append(f"未知套餐「{package}」，暂按新客特惠累计单计价，需人工确认")
            elif tier_note:
                notes.append(tier_note)

        if platform == "PC":
            base = tier.pc if tier.pc else round(tier.mobile * DEFAULT_PC_RATE, 2)
        else:
            base = tier.mobile

        items = [
            QuoteItem(
                label=f"价目表档位：{tier.label}（{platform}·双护）",
                amount=base,
                kind="base",
            )
        ]
        subtotal = base

        if escort_count == 1:
            discount = -base * (1 - SINGLE_ESCORT_RATE)
            items.append(
                QuoteItem(
                    label=f"单护折算（双护价的 {int(SINGLE_ESCORT_RATE * 100)}%）",
                    amount=discount,
                    kind="discount",
                )
            )
            subtotal += discount

        if slots > 1:
            seat = -subtotal * EXTRA_SEAT_DISCOUNT_RATE * (slots - 1)
            items.append(
                QuoteItem(
                    label=f"车队拼车优惠（{slots} 位老板）", amount=seat, kind="discount"
                )
            )
            subtotal += seat

        return Quote(
            items=items,
            subtotal=round(base, 2),
            total=max(0.0, round(subtotal, 2)),
            package=package,
            target_w=target_w,
            platform=platform,
            escort_count=escort_count,
            tier_label=tier.label,
            rounds_estimate=estimate_rounds(target_w, package),
            notes=notes,
            factors={
                "package": package,
                "target_w": target_w,
                "platform": platform,
                "escort_count": escort_count,
                "slots": slots,
                "mode": mode or "",
                "pricing": "by_w",
                "tier_label": tier.label,
                "tier_mobile": tier.mobile,
                "tier_pc": tier.pc,
                "single_escort_rate": SINGLE_ESCORT_RATE,
            },
        )

    def _quote_by_rounds(
        self,
        *,
        rounds: int,
        escort_count: int,
        slots: int,
        mode: Optional[str],
        platform: str,
    ) -> Quote:
        """全面战场：按局计价（该玩法没有哈夫币产出）。"""
        rounds = max(1, int(rounds or 1))
        slots = max(1, int(slots or 1))
        escort_count = 1 if int(escort_count or 1) <= 1 else 2

        base = RANK_UNIT_PRICE * rounds
        items = [
            QuoteItem(
                label=f"按局计价：排位冲段 {rounds} 局 × {RANK_UNIT_PRICE:.0f} 元",
                amount=base,
                kind="base",
            )
        ]
        subtotal = base

        if escort_count == 2:
            fee = base * SINGLE_ESCORT_RATE
            items.append(
                QuoteItem(
                    label=f"双护（第二位按 {int(SINGLE_ESCORT_RATE * 100)}%）", amount=fee
                )
            )
            subtotal += fee

        if slots > 1:
            seat = -subtotal * EXTRA_SEAT_DISCOUNT_RATE * (slots - 1)
            items.append(
                QuoteItem(label=f"车队拼车优惠（{slots} 位老板）", amount=seat, kind="discount")
            )
            subtotal += seat

        return Quote(
            items=items,
            subtotal=round(base, 2),
            total=max(0.0, round(subtotal, 2)),
            package=PackageType.RANK_UP.value,
            target_w=0.0,
            platform=platform if platform in PLATFORMS else "手游",
            escort_count=escort_count,
            tier_label=f"排位冲段 {rounds} 局",
            rounds_estimate=rounds,
            notes=["全面战场没有哈夫币产出，按局计价"],
            factors={
                "package": PackageType.RANK_UP.value,
                "rounds": rounds,
                "platform": platform,
                "escort_count": escort_count,
                "slots": slots,
                "mode": mode or "",
                "pricing": "by_rounds",
                "unit_price": RANK_UNIT_PRICE,
            },
        )

    def replay(self, snapshot: Dict[str, Any]) -> Quote:
        """按快照里的因子重算，用于对账与测试（结果必须一致）。"""
        factors = snapshot.get("factors", {})
        return self.quote(
            package=factors.get("package") or snapshot.get("package") or PackageType.NEW_CUSTOMER.value,
            target_w=factors.get("target_w") or snapshot.get("target_w"),
            platform=factors.get("platform") or snapshot.get("platform") or "手游",
            escort_count=factors.get("escort_count") or snapshot.get("escort_count") or 1,
            slots=factors.get("slots", 1),
            mode=factors.get("mode"),
            rounds=factors.get("rounds"),
        )
