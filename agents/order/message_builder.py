"""话术构建器：所有对外文案集中在这里。

好处是合规审查只用一个文件——`ComplianceGuard.sanitize()` 可以统一过一遍，
不用满仓库搜 f-string。
"""

from typing import Any, Dict, List, Optional

from config.constants import ESCORT_COUNT_LABELS, ORDER_STATUS_LABELS, PackageType
from config.time_config import time_config

MISSING_PROMPTS = {
    "mode": "你是打烽火地带还是全面战场？",
    "start_time": "想几点开打？说个大概时间就行，比如「今晚九点」。",
    "rounds": "打算打几局？烽火地带一局大约 30 分钟。",
    "map": "有想打的地图吗？没有的话我按你选的模式安排。",
}

# 逐项追问的话术（一次只问一个，避免一口气抛一堆问题）
SLOT_PROMPTS = {
    "mode": "你是打烽火地带还是全面战场？",
    "start_time": "想几点开打？说个大概时间就行，比如「今晚九点」。",
    "escort_count": (
        "要单护还是双护？单护 = 1 位护航员带你，双护 = 2 位一起带（双护价更高，但更稳）。"
    ),
    "package": (
        "套餐想选哪种？\n"
        "· 新客特惠累计单（按累计保底收益算，最便宜）\n"
        "· 单局赌约单（一局定输赢，不出一直打）\n"
        "· 清图单 / 监狱单（打到没枪声为止）\n"
        "· 特色赌红单（包出指定物资）\n"
        "· 连撤赌约单（包出曼德尔砖）\n"
        "不确定就说你的目标，我帮你挑。"
    ),
    "platform": "你是手游还是 PC？两边价格不一样，PC 通常贵一些。",
    "target_w": (
        "保底想要多少哈夫币？按 W 说就行，比如 1000W、2000W。\n"
        "价目表是按保底档位定价的，报得越准我算得越准。"
    ),
    "tier_option": "具体要哪一种？",
    "rounds": "打算打几局？全面战场按局计价。",
    "escort_preference": (
        "有想点的护航员吗？想指定男女也可以，比如「要个女护航员」。\n"
        "没有的话我按你的模式和地图挑。"
    ),
}


class MessageBuilder:
    """约局相关话术。"""

    def __init__(self, missing_prompts: Optional[Dict[str, str]] = None):
        self.missing_prompts = missing_prompts or dict(MISSING_PROMPTS)

    # ------------------------------------------------------------------
    # 追问 / 待确认摘要
    # ------------------------------------------------------------------
    def slot_question(self, slot: str, draft: Optional[dict] = None) -> str:
        """按槽位给出追问话术（单条）。"""
        if slot == "tier_option" and draft:
            return self.tier_options_prompt(str(draft.get("package") or ""))
        return SLOT_PROMPTS.get(slot) or f"请补充{slot}"

    def tier_options_prompt(self, package: str) -> str:
        """多档套餐：把可选档位列出来让客户选。"""
        from services.price_table import tier_options

        options = tier_options(package)
        if len(options) < 2:
            return SLOT_PROMPTS.get("tier_option", "选哪种？")

        lines = [f"{package}有 {len(options)} 种，你要哪种（价格是手游双护价，PC 和单护会另算）：", ""]
        for index, tier in enumerate(options, start=1):
            label = tier.option_label or tier.label
            lines.append(f"{index}. {label} —— {tier.mobile:.0f} 元")
        lines.append("")
        lines.append("回编号，或者直接说物资名都行。")
        return "\n".join(lines)

    def slot_questions(self, slots: List[str], draft: Optional[dict] = None) -> str:
        """把多个缺失项一次性问完。

        """
        if not slots:
            return ""
        if len(slots) == 1:
            return self.slot_question(slots[0], draft)

        lines = ["还差几个信息，麻烦一起说一下：", ""]
        for i, slot in enumerate(slots, start=1):
            lines.append(f"{i}. {self.slot_question(slot, draft)}")
        return "\n".join(lines)

    def order_preview(
        self,
        draft: dict,
        escorts: list,
        quote,
        swap_note: str | None = None,
        adjusted: bool = False,
    ) -> str:
        """下单前的待确认摘要：把人、时间、钱都摆出来让客户点头。"""
        start = draft.get("start_time")
        count = len(escorts)
        count_label = ESCORT_COUNT_LABELS.get(count, f"{count} 位")
        lines = ["先跟你核对一遍：", ""]
        lines.append(f"· 模式：{draft.get('mode')}")
        if draft.get("map_name"):
            lines.append(f"· 地图：{draft['map_name']}")

        platform_note = "（你没说，先按手游算）" if draft.get("platform_defaulted") else ""
        lines.append(f"· 端：{draft.get('platform') or '手游'}{platform_note}")

        if start:
            lines.append(f"· 开局：{time_config.format_datetime(start)}")
            if adjusted:
                lines.append(
                    f"  （按最快 {time_config.format_datetime(start, '%H:%M')} 开局给你排）"
                )

        package = draft.get("package") or "待定"
        package_note = "（你没说，先按这个算）" if draft.get("package_defaulted") else ""
        lines.append(f"· 套餐：{package}{package_note}")

        if draft.get("package") == PackageType.RANK_UP.value:
            rounds = draft.get("rounds") or 3
            rounds_note = "（你没说，先按 3 局算）" if draft.get("rounds_defaulted") else ""
            lines.append(f"· 局数：{rounds} 局{rounds_note}")
        else:
            target_w = draft.get("target_w") or 1000
            w_note = "（你没说，先按 1000W 算）" if draft.get("target_w_defaulted") else ""
            lines.append(f"· 保底收益：{target_w:g}W{w_note}")

        count_note = "（你没说，先按单护算）" if draft.get("escort_count_defaulted") else ""
        lines.append(f"· 护航员（{count_label}）{count_note}：")
        for index, escort in enumerate(escorts):
            detail = "｜".join(
                filter(
                    None,
                    [
                        escort.get("gender"),
                        escort.get("tier"),
                        escort.get("rank_tier"),
                        "、".join((escort.get("maps") or [])[:2]),
                    ],
                )
            )
            role = "主护" if index == 0 else "副手"
            lines.append(f"   - {role}：{escort['name']}" + (f"（{detail}）" if detail else ""))

        if swap_note:
            lines.append(f"  {swap_note}")

        lines.append("")
        lines.append(quote.explain())
        lines.append("")
        lines.append("没问题就回「可以」，我马上建单并锁档期；要改哪一项直接说。")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 追问
    # ------------------------------------------------------------------
    def missing_info_questions(self, missing: List[str]) -> str:
        if not missing:
            return ""
        questions = [self.missing_prompts.get(f, f"请补充{f}") for f in missing]
        if len(questions) == 1:
            return questions[0]
        return "还差两个信息：" + " ".join(questions)

    def parse_failed(self) -> str:
        return "我没太听明白，能再说具体点吗？比如「今晚九点，烽火地带，打三局，保底」。"

    # ------------------------------------------------------------------
    # 下单结果
    # ------------------------------------------------------------------
    def order_created(self, result) -> str:
        return result.message

    def order_created_brief(self, order: Dict[str, Any]) -> str:
        return (
            f"单号 {order['order_no']}，"
            f"{time_config.format_datetime(order['start_time'])} 开局，"
            f"{order.get('rounds')} 局。"
        )

    def need_alternative(self, finder_result: Dict[str, Any]) -> str:
        """点名的人约不上时的推荐话术。"""
        original = finder_result.get("original")
        escort = finder_result.get("escort")
        reason = finder_result.get("reason") or "这个时段约不上"

        if not escort:
            return f"{reason}，这个时段也确实没有其他合适的护航员。要不要换个时间？告诉我大概几点，我帮你查。"

        name = f"「{original['name']}」" if original else ""
        lines = [f"{name}{reason}。"]
        lines.append(
            f"同档位可以换 -> {escort['name']}（{escort.get('tier')}｜{escort.get('rank_tier')}）"
        )
        bio = (escort.get("bio") or "").strip()
        if bio:
            lines.append(f"TA 的特点：{bio[:60]}…" if len(bio) > 60 else f"TA 的特点：{bio}")
        lines.append("换成这位可以吗？回「可以」我就直接给你锁档期，说「不要」我再帮你找。")
        return "\n".join(lines)

    def not_found(self, hint: str) -> str:
        return (
            f"这个时段暂时没有能接单的护航员。最早能约的是 {hint}，"
            "要不要我按那个时间给你看看有谁在？"
        )

    def confirmation_yes(self) -> str:
        return "好的，正在安排。"

    def confirmation_unclear(self) -> str:
        return "回我「可以」或者「不要」就行，我好继续安排。"

    # ------------------------------------------------------------------
    # 寒暄 / 确认
    # ------------------------------------------------------------------
    def acknowledge(self, order: Optional[Dict[str, Any]] = None) -> str:
        """客户只回一句"可以/好的"时的回应。

        关键区别：**这不是新一轮约局**。刚成单就说"还差两个信息：模式、开局时间"，
        客户会觉得系统失忆了。
        """
        if order:
            if order.get("package") == PackageType.RANK_UP.value:
                content = f"{order.get('rounds')} 局"
            else:
                content = (
                    f"保底 {order.get('target_w') or 0:g}W"
                    f"（{order.get('platform') or '手游'}）"
                )
            return (
                f"好的，这单 {order['order_no']} 已经建好了 —— "
                f"{content}，"
                f"{time_config.format_datetime(order['start_time'])} 开局。"
                "付定金后锁定档期，开局前 2 小时以上可免费改约。要再约一单随时说。"
            )
        return (
            "好的。要约局的话直接把模式和时间告诉我，"
            "比如「今晚九点，烽火地带，三局」。"
        )

    # ------------------------------------------------------------------
    # 售后
    # ------------------------------------------------------------------
    def aftersale_no_order(self) -> str:
        return "我这边没查到你名下的订单。方便把单号发我一下吗？或者告诉我大概哪天开的局。"

    def aftersale_order_info(self, order: Dict[str, Any]) -> str:
        status_label = ORDER_STATUS_LABELS.get(order["status"], order["status"])
        return (
            f"查到了：单号 {order['order_no']}，状态「{status_label}」，"
            f"{time_config.format_datetime(order['start_time'])} 开局，"
            f"{order.get('rounds')} 局，金额 {order.get('total_amount'):.2f} 元。"
        )

    def aftersale_guidance(self, order: Dict[str, Any]) -> str:
        """给出可执行的下一步，而不是空泛的"请联系客服"。"""
        status = order["status"]
        if status == "pending":
            return "这单还没付定金。改时间是免费的，要把新时间告诉我吗？"
        if status == "dispatched":
            free_window = time_config.can_reschedule_free(order["start_time"])
            if free_window:
                return "还没开局，改时间免费。把新时间告诉我，我直接帮你挪档期。"
            return "离开局不足 2 小时了，改约会收一点手续费。要改的话我先帮你确认能不能挪。"
        if status == "ongoing":
            return "已经开局了，改不了时间。如果是护航员迟到或掉线，告诉我具体情况，我按规则给你补局。"
        if status == "completed":
            return "这单已经完成。如果对局结果有异议（比如没达到约定），告诉我，我走售后核实对局记录。"
        if status == "aftersale":
            return "这单正在售后处理中，客服核实完对局记录后会联系你，补局优先于退款。"
        return "这单已取消。要重新约一局吗？"

    # ------------------------------------------------------------------
    # 帮助
    # ------------------------------------------------------------------
    def greeting(self) -> str:
        return (
            "这里是护航工作室。你可以直接说需求，比如：\n"
            "「今晚九点，烽火地带，保底三局」\n"
            "「全面战场冲段，五局，找个稳一点的」\n"
            "套餐、价格、能不能退，也都可以问。"
        )
