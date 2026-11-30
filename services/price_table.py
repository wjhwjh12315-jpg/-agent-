"""价目表：按「撤离保底收益（万哈夫币，W）」计价。

为什么改
--------
原来按局数计价（18 元/局），但真实接单价目表是按**保底收益额度**报价的：
客户买的是"这单能带出多少 W"，不是"打几局"。所以计价主变量改成 `target_w`。

数据来源
--------
照搬参考价目表（手游 / PC 双端价），全部为「双护」价格。单护按 `SINGLE_ESCORT_RATE`
折算——价目表没有单护，但业务上单护必须存在，且**必须低于双护**。

结构
----
每个套餐类型有一组 W 档位；每个档位给出（手游价, PC 价）。报价时：
1. 按套餐 + target_w 找命中档位
2. 取对应端的价格
3. 乘单护系数
4. 产出逐项明细，写进快照，可回放
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PriceTier:
    """一个价目表档位。"""

    min_w: float          # 保底收益下限（万哈夫币）
    max_w: float          # 上限
    mobile: float         # 手游价（双护）
    pc: float             # PC 价（双护）
    label: str            # 档位说明，直接用于报价明细
    option_label: str = ""       # 给客户看的一句话选项（多档套餐用）
    option_keywords: tuple = ()  # 客户可能怎么描述这一档

    @property
    def range_text(self) -> str:
        if self.min_w == self.max_w:
            return f"{self.min_w:g}W"
        return f"{self.min_w:g}W–{self.max_w:g}W"


# 单护相对双护的系数。价目表只给双护，单护按 7 折——
# 保证「双护 > 单护」，同时单护仍有基本收入。
SINGLE_ESCORT_RATE = 0.70

# 需要客户报「保底收益」的套餐。其余套餐是固定档（不出一直打 / 打到没枪声），
# 客户不用报 W，按该套餐的默认档计价。
W_REQUIRED_PACKAGES = ("新客特惠累计单",)


def requires_target_w(package: str) -> bool:
    return package in W_REQUIRED_PACKAGES


def default_tier(package: str):
    """固定档套餐的默认档位（价目表第一档）。"""
    tiers = PACKAGE_TIERS.get(package)
    return tiers[0] if tiers else None


# 端系数只在档位没给 PC 价时兜底
DEFAULT_PC_RATE = 1.20

PLATFORMS = ("手游", "PC")

# 套餐类型 → 档位表
PACKAGE_TIERS: Dict[str, List[PriceTier]] = {
    "新客特惠累计单": [
        PriceTier(708, 1088, 45, 65, "新客首单 保底 708W–1088W"),
        PriceTier(768, 1088, 58, 78, "新客特惠 累计保底 768W–1088W"),
        PriceTier(1000, 1888, 68, 89, "新客特惠 累计收益 1000W–1888W"),
        PriceTier(1088, 2088, 90, 109, "新客特惠 累计 1088W–2088W"),
        PriceTier(2000, 2888, 138, 220, "新客特惠 累计收益 2000W–2888W"),
        PriceTier(5000, 6888, 368, 540, "新客特惠 累计收益 5000W–6888W"),
        PriceTier(10000, 13000, 728, 1030, "新客特惠 累计收益 1 亿–1.3 亿"),
    ],
    "单局赌约单": [
        PriceTier(
            1000, 1000, 199, 228, "单局 1000W（不出一直打）",
            option_label="单局 1000W，不出一直打",
            option_keywords=("1000", "一千", "普通单局"),
        ),
        PriceTier(
            1314, 1314, 588, 598, "单局 1314W 含头甲（不出一直打）",
            option_label="单局 1314W，含头甲，不出一直打",
            option_keywords=("1314", "头甲", "带头甲"),
        ),
    ],
    "清图单": [
        PriceTier(
            428, 1098, 100, 110, "绝密清图 428W–1098W（打到没枪声）",
            option_label="绝密清图，至少保底 428W，打到没枪声",
            option_keywords=("绝密", "普通清图", "428"),
        ),
        PriceTier(
            608, 1098, 100, 130, "监狱清图 608W–1098W（打到没枪声）",
            option_label="监狱清图，至少保底 608W，打到没枪声",
            option_keywords=("监狱", "608"),
        ),
    ],
    "监狱单": [
        PriceTier(
            608, 1098, 100, 130, "绝密监狱清图 608W–1098W",
            option_label="绝密监狱清图，保底 608W",
            option_keywords=("清图", "608"),
        ),
        PriceTier(
            758, 1598, 79, 99, "监狱累计 758W–1598W（输一局 +85W）",
            option_label="监狱累计 758W–1598W，输一局补 85W",
            option_keywords=("累计", "打收益", "758", "85"),
        ),
    ],
    "特色赌红单": [
        PriceTier(
            1388, 1388, 338, 380, "包出火箭燃料 + 1388W 保底",
            option_label="包出火箭燃料 + 1388W 保底",
            option_keywords=("火箭燃料", "燃料", "1388"),
        ),
        PriceTier(
            1500, 1500, 488, 498, "赛进口满红和金 + 1500W 保底",
            option_label="赛进口满红和金 + 1500W 保底",
            option_keywords=("红和金", "满红", "1500"),
        ),
        PriceTier(
            1999, 1999, 379, 410, "包出浮力设备 + 1999W 保底",
            option_label="包出浮力设备 + 1999W 保底",
            option_keywords=("浮力设备", "浮力", "1999"),
        ),
    ],
    "连撤赌约单": [
        PriceTier(
            1288, 1288, 268, 268, "带出 1 个猩红曼德尔砖 + 1288W 保底",
            option_label="1 个猩红曼德尔砖 + 1288W 保底",
            option_keywords=("1个", "一块", "一个", "1288"),
        ),
        PriceTier(
            2588, 2588, 580, 580, "带出 2 个猩红曼德尔砖 + 2588W 保底",
            option_label="2 个猩红曼德尔砖 + 2588W 保底",
            option_keywords=("2个", "两块", "两个", "2588"),
        ),
        PriceTier(
            4500, 4500, 888, 888, "带出 3 个猩红曼德尔砖 + 4500W 保底",
            option_label="3 个猩红曼德尔砖 + 4500W 保底",
            option_keywords=("3个", "三块", "三个", "4500"),
        ),
        PriceTier(
            6888, 6888, 1388, 1388, "带出 5 个猩红曼德尔砖 + 6888W 保底",
            option_label="5 个猩红曼德尔砖 + 6888W 保底",
            option_keywords=("5个", "五块", "五个", "6888"),
        ),
    ],
}

PACKAGE_LABELS = list(PACKAGE_TIERS.keys())

# 这些套餐有多个「不同商品」的档位（不只是价格区间），
# 需要问客户具体要哪一种，否则只能按最便宜/第一档估。
OPTION_PACKAGES = (
    "单局赌约单",
    "清图单",
    "监狱单",
    "特色赌红单",
    "连撤赌约单",
)

_CN_ORDINAL = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}


def tier_options(package: str) -> List[PriceTier]:
    """该套餐可供客户选择的档位（多档时用于追问）。"""
    return list(PACKAGE_TIERS.get(package) or [])


def needs_option_choice(package: str) -> bool:
    return package in OPTION_PACKAGES and len(tier_options(package)) > 1


def match_option(package: str, text: str) -> Optional[int]:
    """从客户的一句话里判断他选了哪一档。

    先按关键词（"浮力设备""两块砖""头甲"）匹配，再退到序号（"第一个""2"）。
    匹配不到返回 None，由上层继续追问或取默认档。
    """
    import re

    tiers = tier_options(package)
    if len(tiers) < 2:
        return None

    raw = (text or "").strip()
    if not raw:
        return None
    lowered = raw.lower()

    # 1) 关键词：取命中最长的一个，避免"燃料"和"火箭燃料"互相干扰
    best_index: Optional[int] = None
    best_len = 0
    for index, tier in enumerate(tiers):
        for keyword in tier.option_keywords:
            if keyword and keyword.lower() in lowered and len(keyword) > best_len:
                best_index, best_len = index, len(keyword)
    if best_index is not None:
        return best_index

    # 2) 序号：整句只是一个数字
    if re.fullmatch(r"\s*[1-9]\s*", raw):
        index = int(raw.strip()) - 1
        return index if 0 <= index < len(tiers) else None

    # 3) 序号：第 N 个 / 第 N 档
    match = re.search(r"第\s*([1-9一二两三四五])\s*(?:个|档|种)?", raw)
    if match:
        token = match.group(1)
        index = (int(token) if token.isdigit() else _CN_ORDINAL.get(token, 0)) - 1
        if 0 <= index < len(tiers):
            return index

    return None

# 每 300W 保底折算约 30 分钟；单局赌约固定一局时长
MINUTES_PER_300W = 30
MIN_DURATION_MINUTES = 60
MAX_DURATION_MINUTES = 240


def resolve_tier(package: str, target_w: float) -> Tuple[Optional[PriceTier], str]:
    """给套餐 + 目标收益找档位。

    价目表里档位区间是**重叠**的（如 708–1088、768–1088、1000–1888 并存，
    分别对应首单、累计保底、累计收益）。所以匹配规则是：
    在所有覆盖目标的档位里，取**下限最高**的那一档——它最贴近客户的目标。

    完全覆盖不到时退到距离最近的一档，并提示需要人工确认。
    """
    tiers = PACKAGE_TIERS.get(package)
    if not tiers:
        return None, "未知套餐"

    containing = [t for t in tiers if t.min_w <= target_w <= t.max_w]
    if containing:
        return max(containing, key=lambda t: t.min_w), ""

    nearest = min(
        tiers,
        key=lambda t: min(abs(t.min_w - target_w), abs(t.max_w - target_w)),
    )
    return nearest, (
        f"目标 {target_w:g}W 不在价目表档位内，暂按最接近的"
        f"「{nearest.range_text}」计价，下单后客服会再确认"
    )


def estimate_duration_minutes(target_w: float, package: str) -> int:
    """按保底收益估算需要占用的档期时长。

    没有"局数"这个概念了，但排期仍然需要时间块：
    保底越高、需要的时间越长。
    """
    if package == "单局赌约单":
        return 90
    raw = math.ceil(max(target_w, 1) / 300) * MINUTES_PER_300W
    return max(MIN_DURATION_MINUTES, min(raw, MAX_DURATION_MINUTES))


def estimate_rounds(target_w: float, package: str) -> int:
    """粗略折算局数，仅用于展示（例如"预计 3 局左右"）。"""
    if package == "单局赌约单":
        return 1
    return max(1, math.ceil(max(target_w, 1) / 300))
