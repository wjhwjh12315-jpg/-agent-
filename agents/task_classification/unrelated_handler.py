"""非业务请求处理器。

区分三类，别一律当成"帮不上忙"
------------------------------
之前不管客户说什么，只要分类器判成 other，就回「这个我帮不上忙哈」。客户打一句
「你好」得到的是一句拒绝——很不礼貌，也不像客服。

现在按意图分开回：

    寒暄问候 / 询问身份 / 道谢 / 告别    → 正常回应，顺带说清能做什么
    真正的跑题（天气、股票、别的游戏）    → 礼貌拒绝并拉回业务

另外修了一个状态死胡同：处理完这类消息后状态停在 OTHER，
下一句用户输入会走进 route_by_state 的 else 分支直接报「会话状态已重置」。
现在处理完一律回到 CLASSIFY，下一句正常分类。
"""

import re
from typing import AsyncGenerator, List, Optional

from .state_manager import StateManager

# 真正的跑题：拒绝并拉回业务
_OFFTOPIC_TEMPLATES: List[str] = [
    "这个话题我确实帮不上忙。我这边负责护航：套餐、价格、约局、改约都能问我。要看看现在有哪些护航员在岗吗？",
    "抱歉，这个超出我的范围了。我是护航工作室的客服，想约局或者问套餐随时说。",
    "我这边只管护航的业务哈。你是想了解套餐，还是直接约一局？",
]

_GREETING_REPLIES: List[str] = [
    "你好，这里是护航工作室的客服。约护航、问套餐价格、改约退单，直接说就行。",
    "在的。要约局就说模式和时间，比如「今晚九点，烽火地带，三局」；想先了解套餐也可以直接问。",
    "你好。烽火地带带飞、全面战场冲段、任务代做都能安排，套餐和价格随时问。",
]

_IDENTITY_REPLIES: List[str] = [
    "我是这家护航工作室的客服助手：能查套餐和价格、按你的需求挑护航员、报价下单、改约退单。\n"
    "你直接说需求就行，比如「明晚八点，烽火地带，三局」。",
]

_THANKS_REPLIES: List[str] = [
    "不客气。开局前 15 分钟我会提醒你，时间有变动随时说。",
    "应该的，还需要别的随时找我。",
]

_FAREWELL_REPLIES: List[str] = [
    "行，那先这样。开局前记得看下消息，我到时候提醒你。",
    "好的，随时找我。",
]

_GREETING_PATTERNS = (
    "你好", "您好", "在吗", "在不在", "有人吗", "hello", "hi", "嗨", "哈喽",
    "早上好", "上午好", "中午好", "下午好", "晚上好", "早",
)
_IDENTITY_PATTERNS = ("你是谁", "你能做什么", "你能干嘛", "你会什么", "怎么用", "介绍一下", "有什么功能")
_THANKS_PATTERNS = ("谢谢", "多谢", "感谢", "辛苦了", "thx", "thanks")
_FAREWELL_PATTERNS = ("再见", "拜拜", "晚安", "下次聊", "先这样", "下线")

# 命中了这些词说明客户其实在聊业务，别被寒暄分支吃掉
_BUSINESS_HINTS = ("约", "多少钱", "价格", "套餐", "改", "退", "几局", "开局", "护航员", "打")

# 太长的消息多半不是单纯打招呼
_MAX_GREETING_LEN = 12


class UnrelatedHandler:
    """兜底话术，兼带把客户引回主流程。"""

    def __init__(self, state_manager: StateManager, service_name: str = "三角洲行动护航"):
        self.state_manager = state_manager
        self.service_name = service_name
        self._offtopic = list(_OFFTOPIC_TEMPLATES)
        self._indexes = {"offtopic": 0, "greeting": 0, "identity": 0, "thanks": 0, "farewell": 0}

    # ------------------------------------------------------------------
    # 意图识别
    # ------------------------------------------------------------------
    @staticmethod
    def detect_kind(text: str) -> Optional[str]:
        """返回 greeting / identity / thanks / farewell / offtopic（None 表示不像寒暄）。"""
        raw = (text or "").strip()
        if not raw:
            return None
        lowered = raw.lower()

        if any(p in lowered for p in _IDENTITY_PATTERNS):
            return "identity"
        if any(p in lowered for p in _THANKS_PATTERNS):
            return "thanks"
        if any(p in lowered for p in _FAREWELL_PATTERNS):
            return "farewell"

        # 打招呼：短、且不夹带业务诉求
        has_business = any(hint in raw for hint in _BUSINESS_HINTS)
        if not has_business and len(raw) <= _MAX_GREETING_LEN:
            if any(p in lowered for p in _GREETING_PATTERNS):
                return "greeting"
        return None

    def _reply_for(self, kind: str) -> str:
        bank = {
            "greeting": _GREETING_REPLIES,
            "identity": _IDENTITY_REPLIES,
            "thanks": _THANKS_REPLIES,
            "farewell": _FAREWELL_REPLIES,
        }.get(kind, self._offtopic)

        index = self._indexes.get(kind, 0)
        reply = bank[index % len(bank)]
        self._indexes[kind] = index + 1
        return reply

    def quick_reply(self, text: str) -> Optional[str]:
        """寒暄即时答复；不是寒暄返回 None。

        为什么需要它：ReAct 主管不认寒暄——客户说「hi」，规划器会拿它去试约局工具，
        工具回答"不归我管"，再换一个工具……直到步数上限，把一串内部思考暴露给客户。
        在进规划之前先拦一道，既快（0 次模型调用）又不会绕圈。
        """
        kind = self.detect_kind(text)
        if not kind:
            return None
        return self._reply_for(kind)

    def _thought_for(self, kind: str) -> str:
        if kind == "greeting":
            return "客户在打招呼，正常回应，并把能办的事说清楚。"
        if kind == "identity":
            return "客户在问我是谁、能做什么，直接介绍能力范围。"
        if kind == "thanks":
            return "客户在道谢，简短回应即可，不用再推销。"
        if kind == "farewell":
            return "客户要结束对话了，礼貌收尾。"
        return "这句和护航业务无关，我不编答案，把话题拉回来。"

    # ------------------------------------------------------------------
    async def handle_unrelated_sync(self, user_input: str) -> str:
        kind = self.detect_kind(user_input)
        # 处理完回到"待分类"，否则下一句会卡在 OTHER 状态报错
        self.state_manager.reset_to_classify()
        if kind:
            return self._reply_for(kind)
        return self._next_offtopic()

    async def handle_unrelated_async(self, user_input: str) -> AsyncGenerator[str, None]:
        kind = self.detect_kind(user_input)
        self.state_manager.reset_to_classify()

        yield f"[THOUGHT][调度台]{self._thought_for(kind or 'offtopic')}"
        reply = self._reply_for(kind) if kind else self._next_offtopic()
        yield f"[REPLY][调度台]{reply}"

    # ------------------------------------------------------------------
    def _next_offtopic(self) -> str:
        index = self._indexes["offtopic"]
        reply = self._offtopic[index % len(self._offtopic)]
        self._indexes["offtopic"] = index + 1
        return reply

    def add_custom_reply(self, reply: str) -> None:
        if reply and reply not in self._offtopic:
            self._offtopic.append(reply)

    def get_available_replies(self) -> List[str]:
        return list(self._offtopic)

    def reset_reply_rotation(self) -> None:
        for key in self._indexes:
            self._indexes[key] = 0
