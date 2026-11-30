"""合规与风控校验。

设计原则：**放在 Service 层入口，而不是靠提示词约束**。提示词可以被绕过，代码不会。
任何创建订单的路径都必须先过 `ComplianceGuard.check_order()`。

覆盖四类风险：未成年人、上号代打未告知、绝对化承诺话术、大额订单转人工。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.time_config import time_config

# 未成年人禁止下单（游戏防沉迷 + 平台规则）
MIN_ADULT_AGE = 18

# 单笔金额转人工阈值（元）
MANUAL_REVIEW_AMOUNT = 2000.0

# 绝对化用语：出现在对外话术里就是违规宣传
ABSOLUTE_PROMISE_PATTERNS = [
    r"百分百",
    r"100\s*%",
    r"必定?出",
    r"包上?分",
    r"保证(?:上分|胜利|出金)",
    r"稳(?:定|赚|上分)",
    r"绝(?:对|无)(?:无)?风险",
]

# 深夜时段（小时）：未成年人即使已成年校验也需要额外确认
LATE_NIGHT_RANGE = (0, 8)


@dataclass
class Violation:
    """一条拦截/复核原因。"""

    code: str
    message: str
    level: str = "block"  # block（直接拒绝） / review（转人工）

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "level": self.level}


@dataclass
class GuardResult:
    """校验结果。"""

    passed: bool = True
    violations: List[Violation] = field(default_factory=list)

    @property
    def requires_human(self) -> bool:
        return any(v.level == "review" for v in self.violations)

    @property
    def blocked(self) -> bool:
        return any(v.level == "block" for v in self.violations)

    def summary(self) -> str:
        if self.passed and not self.violations:
            return ""
        return "；".join(v.message for v in self.violations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "requires_human": self.requires_human,
            "violations": [v.to_dict() for v in self.violations],
        }


class ComplianceGuard:
    """订单前后的合规校验器。"""

    # ------------------------------------------------------------------
    # 下单前校验
    # ------------------------------------------------------------------
    def check_order(self, request: Dict[str, Any]) -> GuardResult:
        """校验下单请求。

        request 可包含：
            customer_age        客户年龄（None 表示未知）
            wants_account_share 是否要求上号代打
            risk_ack            是否已确认风险告知
            amount              本单金额
            start_time          开局时间（datetime）
            slots               本单席位
        """
        violations: List[Violation] = []

        age = request.get("customer_age")
        if age is not None:
            try:
                age = int(age)
            except (TypeError, ValueError):
                age = None
        if age is not None and age < MIN_ADULT_AGE:
            violations.append(
                Violation(
                    code="minor_not_allowed",
                    message=f"未满 {MIN_ADULT_AGE} 周岁不支持线上自助下单，请联系人工客服",
                )
            )

        if request.get("wants_account_share"):
            if not request.get("risk_ack"):
                violations.append(
                    Violation(
                        code="account_share_no_ack",
                        message="上号代打需先确认账号风险告知（封号风险由客户自行承担）",
                    )
                )

        amount = request.get("amount")
        if amount is not None and float(amount) > MANUAL_REVIEW_AMOUNT:
            violations.append(
                Violation(
                    code="amount_manual_review",
                    message=f"单笔金额超过 {int(MANUAL_REVIEW_AMOUNT)} 元，需人工复核",
                    level="review",
                )
            )

        start_time = request.get("start_time")
        if start_time is not None and age is not None and age < MIN_ADULT_AGE:
            hour = start_time.hour
            if LATE_NIGHT_RANGE[0] <= hour < LATE_NIGHT_RANGE[1]:
                violations.append(
                    Violation(
                        code="minor_late_night",
                        message="未成年人不支持深夜时段服务",
                    )
                )

        return GuardResult(
            passed=not any(v.level == "block" for v in violations),
            violations=violations,
        )

    # ------------------------------------------------------------------
    # 话术校验
    # ------------------------------------------------------------------
    def check_message(self, text: str) -> GuardResult:
        """检查将要发给客户的话术里有没有绝对化承诺。"""
        if not text:
            return GuardResult(passed=True)
        violations: List[Violation] = []
        for pattern in ABSOLUTE_PROMISE_PATTERNS:
            if re.search(pattern, text):
                violations.append(
                    Violation(
                        code="absolute_promise",
                        message="话术包含绝对化收益承诺，已拦截",
                    )
                )
                break
        return GuardResult(passed=not violations, violations=violations)

    def sanitize(self, text: str) -> str:
        """把绝对化表述替换成合规说法（不拦截，只改写）。"""
        if not text:
            return text
        replacements = {
            r"百分百": "大概率",
            r"100\s*%": "多数情况下",
            r"必定?出": "有机会拿到",
            r"包上?分": "有助于上分",
            r"保证(?:上分|胜利|出金)": "提升成功率",
            r"稳(?:定|赚|上分)": "相对稳定",
            r"绝(?:对|无)风险": "风险可控",
        }
        for pattern, repl in replacements.items():
            text = re.sub(pattern, repl, text)
        return text

    # ------------------------------------------------------------------
    # 改约 / 退款规则
    # ------------------------------------------------------------------
    def check_reschedule(self, order: Dict[str, Any], new_start=None) -> GuardResult:
        """校验改约是否可行，返回是否收费等提示。"""
        violations: List[Violation] = []
        status = order.get("status")
        if status in {"ongoing", "completed", "cancelled"}:
            violations.append(
                Violation(
                    code="reschedule_invalid_status",
                    message="该订单当前状态不支持改约，如需调整请联系人工",
                )
            )
            return GuardResult(passed=False, violations=violations)

        start_time = order.get("start_time")
        if start_time and not time_config.can_reschedule_free(start_time):
            violations.append(
                Violation(
                    code="reschedule_late",
                    message="距离开局不足 2 小时，改约将收取手续费",
                    level="review",
                )
            )
        return GuardResult(passed=True, violations=violations)

    def check_refund(self, order: Dict[str, Any]) -> GuardResult:
        """退款前置校验：已开局订单不走自助退款。"""
        violations: List[Violation] = []
        if order.get("status") in {"ongoing", "completed"}:
            violations.append(
                Violation(
                    code="refund_not_self_service",
                    message="已开局/已完成的订单请走售后流程人工处理",
                )
            )
        return GuardResult(passed=not violations, violations=violations)
