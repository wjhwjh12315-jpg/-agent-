"""护航员匹配器。

匹配策略
--------
1. **点名优先**：客户指定了护航员，先查这个人
2. **性别过滤**：客户说"要女的/男的"时，只在对应性别里选
3. **技能过滤**：按 模式 + 地图 硬过滤，命中不了绝不放进来
4. **偏好排序**：客户说"想找个话少的""要会讲点位的"，用向量相似度在简介上排序

单护 / 双护
-----------
`escort_count=2` 时要凑出 2 位可用的人：先选评分最高的，再在剩下的人里选第二；
点名了一位时，另一位自动补同技能的人。凑不齐就明确告诉客户"双护排不上"，
而不是悄悄降成单护。
"""

from __future__ import annotations

import logging

from datetime import timedelta
from typing import Any, Dict, List, Optional

from config.constants import MAX_ESCORTS_PER_ORDER, PackageType
from config.time_config import time_config
from services.escort_service import EscortService
from services.text_embedding import find_best_match_indices

logger = logging.getLogger(__name__)


class EscortFinder:
    """按需求检索可接单的护航员。"""

    def __init__(self, escort_service: EscortService):
        self.escort_service = escort_service

    # ------------------------------------------------------------------
    def find(self, draft: Dict[str, Any]) -> Dict[str, Any]:
        """返回匹配结果。

        status:
            found            直接可用（escorts 有 1~2 位）
            need_alternative 点名的人不可用，已给出替补
            not_found        凑不齐（单护一人、双护两人的要求）
        """
        start_time = draft.get("start_time")
        mode = draft.get("mode")
        slots = draft.get("slots") or 1
        gender = draft.get("gender")
        escort_name = draft.get("escort_name")
        count = max(1, min(int(draft.get("escort_count") or 1), MAX_ESCORTS_PER_ORDER))

        end_time = self.escort_service.estimate_end_time(
            start_time, self._duration(draft)
        )

        # ---- 1. 点名 ----
        if escort_name:
            target = self.escort_service.get_by_name(escort_name)
            if not target:
                alternatives = self._available(start_time, end_time, mode, draft, slots, gender)
                return {
                    "status": "need_alternative",
                    "original": None,
                    "escorts": alternatives[:count],
                    "escort": alternatives[0] if alternatives else None,
                    "alternatives": alternatives,
                    "reason": f"没有叫「{escort_name}」的护航员",
                }

            # 点名的性别与客户要求不符 → 按"约不上"处理，让客户决定换谁
            if gender and target.get("gender") != gender:
                alternatives = self._available(start_time, end_time, mode, draft, slots, gender)
                return {
                    "status": "need_alternative",
                    "original": target,
                    "escorts": alternatives[:count],
                    "escort": alternatives[0] if alternatives else None,
                    "alternatives": alternatives,
                    "reason": f"{target['name']}是{target.get('gender')}生，和你要的{gender}生不符",
                }

            ok, reason = self.escort_service.check_availability(
                target["id"], start_time, end_time, slots
            )
            if not ok:
                alternatives = self._available(
                    start_time, end_time, mode, draft, slots, gender, exclude=[target["id"]]
                )
                return {
                    "status": "need_alternative",
                    "original": target,
                    "escorts": alternatives[:count],
                    "escort": alternatives[0] if alternatives else None,
                    "alternatives": alternatives,
                    "reason": reason or f"{target['name']}该时段约不上",
                }

            escorts = [target]
            if count > 1:
                mates = self._available(
                    start_time, end_time, mode, draft, slots,
                    gender or target.get("gender"), exclude=[target["id"]],
                )
                if not mates:
                    return {
                        "status": "not_found",
                        "escorts": escorts,
                        "escort": target,
                        "alternatives": [],
                        "reason": f"{target['name']}有空，但凑不到第二位护航员",
                        "original": None,
                    }
                escorts.append(mates[0])

            return {
                "status": "found",
                "escorts": escorts,
                "escort": escorts[0],
                "alternatives": [],
                "reason": "",
                "original": None,
            }

        # ---- 2 & 3 & 4. 性别 + 技能过滤 + 偏好排序 ----
        candidates = self._available(start_time, end_time, mode, draft, slots, gender)

        if len(candidates) < count:
            return {
                "status": "not_found",
                "escorts": candidates[:count],
                "escort": candidates[0] if candidates else None,
                "alternatives": candidates,
                "reason": (
                    f"该时段能接的人不够（要 {count} 位，只有 {len(candidates)} 位）"
                    if candidates
                    else "该时段没有可接单的护航员"
                ),
                "original": None,
            }

        preference = (draft.get("remark") or "").strip()
        if preference:
            candidates = self.rank_by_preference(candidates, preference)

        return {
            "status": "found",
            "escorts": candidates[:count],
            "escort": candidates[0],
            "alternatives": candidates[count:count + 2],
            "reason": "",
            "original": None,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _duration(draft: Dict[str, Any]) -> int:
        """本单需要占用的档期时长（分钟）。

        统一按保底收益估算，不再有「几局 × 每局时长」这条路径——
        全面战场转人工报价，时长由客服确认。
        """
        from services.price_table import estimate_duration_minutes

        package = draft.get("package") or ""
        if package == PackageType.RANK_UP.value:
            # 人工报价单先按最小可排时长占位，客服确认后再调
            return 60
        return estimate_duration_minutes(draft.get("target_w") or 1000, package)

    def _available(
        self,
        start_time,
        end_time,
        mode: Optional[str],
        draft: Dict[str, Any],
        slots: int,
        gender: Optional[str] = None,
        exclude: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        escorts = self.escort_service.get_available_escorts(
            start_time,
            end_time,
            mode=mode,
            map_name=draft.get("map_name"),
            slots=slots,
            exclude_ids=exclude,
            gender=gender,
        )
        # 上号需求：只留接受上号的
        if draft.get("wants_account_share"):
            escorts = [e for e in escorts if e.get("accepts_account_share")]
        return escorts

    # ------------------------------------------------------------------
    @staticmethod
    def rank_by_preference(
        candidates: List[Dict[str, Any]], preference: str
    ) -> List[Dict[str, Any]]:
        """按客户的口语化偏好对候选护航员做语义排序。"""
        if not candidates or not preference:
            return candidates

        corpus = [EscortFinder._profile_text(e) for e in candidates]
        try:
            order = find_best_match_indices(preference, corpus)
        except Exception as exc:  # 向量不可用时保持原顺序
            logger.warning("偏好排序降级为原顺序: %s", exc)
            return candidates

        ranked, seen = [], set()
        for idx in order:
            if 0 <= idx < len(candidates) and idx not in seen:
                ranked.append(candidates[idx])
                seen.add(idx)
        ranked.extend(c for i, c in enumerate(candidates) if i not in seen)
        return ranked

    @staticmethod
    def _profile_text(escort: Dict[str, Any]) -> str:
        return " ".join(
            filter(
                None,
                [
                    escort.get("name"),
                    escort.get("gender") or "",
                    " ".join(escort.get("modes") or []),
                    " ".join(escort.get("maps") or []),
                    escort.get("play_style") or "",
                    escort.get("rank_tier") or "",
                    escort.get("bio") or "",
                ],
            )
        )

    # ------------------------------------------------------------------
    @staticmethod
    def describe(escort: Dict[str, Any]) -> str:
        """一行式护航员简介，用于话术。"""
        modes = "、".join(escort.get("modes") or [])
        maps = "、".join((escort.get("maps") or [])[:2])
        style = escort.get("play_style") or ""
        gender = escort.get("gender") or ""
        return (
            f"{escort['name']}（{gender}｜{escort.get('tier')}｜{escort.get('rank_tier')}｜"
            f"{modes}" + (f"｜{maps}" if maps else "") + (f"｜{style}" if style else "") + "）"
        )

    @staticmethod
    def next_slot_hint(escort_service: EscortService, mode: Optional[str]) -> str:
        """没有可接单时给出下次可约时间。"""
        now = time_config.now()
        for offset_hours in range(1, 6):
            probe = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=offset_hours)
            if not time_config.is_business_time(probe):
                continue
            end = escort_service.estimate_end_time(probe, 120)
            if escort_service.get_available_escorts(probe, end, mode=mode):
                return time_config.format_datetime(probe)
        return "明天中午"
