"""用户输入解析器：把自然语言抽成结构化约局参数。

健壮性要点：
1. 剥 markdown 代码块、截取首个 `{...}` 段、容忍尾逗号
2. 字段级归一化（模式/套餐/地图/性别/单双护/端 都能吃口语说法）
3. 解析失败返回 `_parse_failed=True`，由上层选择追问而不是假装听懂
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Generator, Optional

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import PromptTemplate

from config.constants import GameMode, PackageType
from config.time_config import time_config

UNKNOWN = "未知"

# 同义词归一
_MODE_ALIASES = {
    "烽火": GameMode.HAZARD.value,
    "烽火地带": GameMode.HAZARD.value,
    "撤离": GameMode.HAZARD.value,
    "塔科夫": GameMode.HAZARD.value,
    "战场": GameMode.WARFARE.value,
    "全面战场": GameMode.WARFARE.value,
    "大战场": GameMode.WARFARE.value,
    "排位": GameMode.WARFARE.value,
}

_PACKAGE_ALIASES = {
    "新客": PackageType.NEW_CUSTOMER.value,
    "特惠": PackageType.NEW_CUSTOMER.value,
    "累计": PackageType.NEW_CUSTOMER.value,
    "保底累计": PackageType.NEW_CUSTOMER.value,
    "单局": PackageType.SINGLE_BET.value,
    "赌约": PackageType.SINGLE_BET.value,
    "不出一直打": PackageType.SINGLE_BET.value,
    "清图": PackageType.CLEAR_MAP.value,
    "监狱": PackageType.PRISON.value,
    "赌红": PackageType.RED_GAMBLE.value,
    "包出": PackageType.RED_GAMBLE.value,
    "连撤": PackageType.STREAK.value,
    "曼德尔": PackageType.STREAK.value,
    "排位": PackageType.RANK_UP.value,
    "冲段": PackageType.RANK_UP.value,
    "上分": PackageType.RANK_UP.value,
}

_PROMPT = """你是《三角洲行动》护航工作室的约局信息抽取器。请从客户这句话里抽出下单参数。

当前北京时间：{now}
当前已知信息：{history}

客户输入：{user_input}

输出要求：**只输出一个 JSON 对象**，不要 markdown 代码块、不要解释文字。

字段说明：
{{
  "intent": "order | consult | aftersale | confirm | cancel | unknown",
  "mode": "烽火地带 或 全面战场 或 未知",
  "package": "新客特惠累计单 | 单局赌约单 | 清图单 | 监狱单 | 特色赌红单 | 连撤赌约单 | 排位冲段 | 未知",
  "platform": "手游 或 PC，客户端类型；没提写 未知",
  "target_w": "保底收益目标，单位万哈夫币，只填数字：'1000W'/'一千万'→1000，'2000万'→2000，'1亿'→10000；没提写 未知",
  "map_name": "地图名，没提就写未知",
  "rounds": "局数，整数；说'三局'也要转成 3；没提写 未知",
  "start_time": "YYYY-MM-DD HH:MM 格式；'今晚九点'→今天21:00，'明天下午三点'→明天15:00；没提写 未知",
  "escort_name": "客户点名的护航员，没提写 未知",
  "gender": "客户指定的护航员性别：男 / 女 / 未知（说'要女的''找个男打手'才填）",
  "escort_count": "单护填 1，双护填 2：说'单护/一个/一个人带'填 1；说'双护/两个/两个打手/带俩'填 2；没提写 未知",
  "slots": "本单几个人一起打，整数，没提写 1",
  "needs_guarantee": "true 或 false，客户提到保底收益/不出货怎么办则 true",
  "wants_account_share": "true 或 false，客户提到代打/上号/帮我打则 true",
  "risk_ack": "true 或 false，客户明确表示知道并接受封号风险则 true",
  "customer_age": "客户自称的年龄，整数；没提写 未知",
  "confirmation": "如果客户在回应'要不要换一位护航员'这类问题，填 yes 或 no；否则写 未知",
  "accept_recommendation": "true 或 false。客户表示没有指定护航员、让你推荐、说'随便/都行/你看着办'则 true",
  "remark": "其他值得记下的要求（如'话少一点''要会讲点位'），没有写空字符串",
  "unrelated": "true 或 false，与约局完全无关则为 true"
}}

判断要点：
1. 客户说"约""帮我安排""什么时候能打"→ intent=order
2. 客户只是问价格/规则/怎么打 → intent=consult
3. 客户要求改时间、退钱、说护航员没来 → intent=aftersale
4. 只回复"行/可以/好的"这类 → intent=confirm，confirmation=yes
5. 只回复"不用了/换一个/不要"→ intent=confirm，confirmation=no
6. 时间必须换算成绝对时间，用上面给的当前时间做基准
7. 拿不准的字段一律写"未知"，不要编造

【最重要】只从"客户输入"里抽取字段。"当前已知信息"仅用于理解指代，
例如客户说"就那个时间""还是刚才那家"，可以参照历史补全；
但如果客户这一句本身没有提到某个字段，该字段必须写"未知"，
**绝不能把历史里的值原样复制到输出**——否则客户回一句"可以"，
系统会照着上一轮的内容再建一单。
"""


class InputParser:
    """约局参数抽取器。"""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["history", "user_input", "now"],
            template=_PROMPT,
        )

    # ------------------------------------------------------------------
    def build_history_text(self, chat_history: InMemoryChatMessageHistory, limit: int = 8) -> str:
        messages = chat_history.messages[-limit:] if chat_history.messages else []
        lines = []
        for msg in messages:
            prefix = "客户" if msg.type == "human" else "客服"
            lines.append(f"{prefix}：{msg.content}")
        return "\n".join(lines) if lines else "（无）"

    def parse_stream(
        self, user_input: str, chat_history: InMemoryChatMessageHistory
    ) -> Generator[str, None, str]:
        """流式抽取（内部 JSON 不直接展示给用户）。"""
        chat_history.add_message(HumanMessage(content=user_input))
        history_text = self.build_history_text(chat_history)

        response_stream = (self.prompt | self.llm).stream(
            {
                "history": history_text,
                "user_input": user_input,
                "now": time_config.current_datetime_str(),
            }
        )

        buffer = ""
        for chunk in response_stream:
            token = getattr(chunk, "content", "") or ""
            buffer += token
            yield token

        chat_history.add_message(AIMessage(content=buffer))
        return buffer

    # ------------------------------------------------------------------
    # 解析与归一化
    # ------------------------------------------------------------------
    def parse_data(self, raw: str) -> Dict[str, Any]:
        """把模型输出解析成规范化字典。"""
        payload = self._extract_json(raw)
        if payload is None:
            return {"_parse_failed": True, "intent": "unknown", "unrelated": False}

        data = self._normalize(payload)
        data["_parse_failed"] = False
        return data

    @staticmethod
    def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        text = raw.strip()
        # 剥代码块
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        # 截首个 { 到末个 }
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        candidate = text[start : end + 1]
        try:
            payload = json.loads(candidate)
            return payload if isinstance(payload, dict) else None
        except json.JSONDecodeError:
            # 常见瑕疵：尾逗号
            candidate = re.sub(r",\s*}", "}", candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                return None

    def _normalize(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        data: Dict[str, Any] = {}

        data["intent"] = self._norm_intent(payload.get("intent"))
        data["mode"] = self._norm_mode(payload.get("mode"))
        data["package"] = self._norm_package(payload.get("package"))
        data["map_name"] = self._norm_text(payload.get("map_name"))
        data["platform"] = self._norm_platform(payload.get("platform"))
        data["target_w"] = self._norm_target_w(payload.get("target_w"))
        data["rounds"] = self._norm_int(payload.get("rounds"))
        data["start_time"] = self._norm_time(payload.get("start_time"))
        data["start_time_raw"] = self._norm_text(payload.get("start_time"))
        data["escort_name"] = self._norm_text(payload.get("escort_name"))
        data["gender"] = self._norm_gender(payload.get("gender"))
        data["escort_count"] = self._norm_escort_count(payload.get("escort_count"))
        data["slots"] = self._norm_int(payload.get("slots")) or 1
        data["needs_guarantee"] = self._norm_bool(payload.get("needs_guarantee"))
        data["wants_account_share"] = self._norm_bool(payload.get("wants_account_share"))
        data["risk_ack"] = self._norm_bool(payload.get("risk_ack"))
        data["customer_age"] = self._norm_int(payload.get("customer_age"))
        data["confirmation"] = self._norm_confirmation(payload.get("confirmation"))
        data["accept_recommendation"] = self._norm_bool(payload.get("accept_recommendation"))
        data["remark"] = str(payload.get("remark") or "").strip()
        data["unrelated"] = self._norm_bool(payload.get("unrelated"))
        return data

    # ------------------------------------------------------------------
    @staticmethod
    def _norm_text(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text in {UNKNOWN, "无", "null", "None", "-"}:
            return None
        return text

    @staticmethod
    def _norm_int(value: Any) -> Optional[int]:
        if value is None:
            return None
        text = str(value)
        match = re.search(r"-?\d+", text)
        if not match:
            # 中文数字兜底
            cn = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
                  "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            for ch, num in cn.items():
                if ch in text:
                    return num
            return None
        try:
            return int(match.group())
        except ValueError:
            return None

    @staticmethod
    def _norm_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "yes", "1", "是", "要", "需要"}

    @staticmethod
    def _norm_platform(value: Any) -> Optional[str]:
        text = InputParser._norm_text(value)
        if not text:
            return None
        lowered = text.lower()
        if "pc" in lowered or "电脑" in text or "端游" in text or "steam" in lowered:
            return "PC"
        if "手游" in text or "手机" in text or "移动" in text:
            return "手游"
        return None

    @staticmethod
    def _norm_target_w(value: Any) -> Optional[float]:
        """把 '1000W' / '1000万' / '1亿' / 1000 统一成「万哈夫币」数值。"""
        text = InputParser._norm_text(value)
        if not text:
            return None

        number = re.search(r"\d+(?:\.\d+)?", text)
        if not number:
            return None
        amount = float(number.group())

        if "亿" in text:
            return round(amount * 10000, 2)
        # 'W' / 'w' / '万' 都是「万」
        return round(amount, 2)

    @staticmethod
    def _norm_gender(value: Any) -> Optional[str]:
        text = InputParser._norm_text(value)
        if not text:
            return None
        lowered = text.lower()
        if any(k in lowered for k in ("女", "female", "girl")):
            return "女"
        if any(k in lowered for k in ("男", "male", "boy")):
            return "男"
        return None

    @staticmethod
    def _norm_escort_count(value: Any) -> Optional[int]:
        text = str(value or "").strip()
        if not text:
            return None
        if "双" in text or "两" in text or "二" in text:
            return 2
        if "单" in text or "一" in text:
            return 1
        number = InputParser._norm_int(text)
        if number in (1, 2):
            return number
        return None

    @staticmethod
    def _norm_confirmation(value: Any) -> str:
        text = str(value or "").strip().lower()
        if not text:
            return UNKNOWN
        # 否定要先判："不行"里也含"行"
        if any(k in text for k in ("不要", "不用", "不行", "不换", "no", "no", "不")):
            return "no"
        if any(k in text for k in ("yes", "是", "好", "可以", "行", "确定", "同意", "ok")):
            return "yes"
        return UNKNOWN

    @staticmethod
    def _norm_intent(value: Any) -> str:
        text = str(value or "").strip().lower()
        # 模型有时会输出分类器那一套的词（query），统一收敛到 intent 词表
        aliases = {"query": "consult", "咨询": "consult", "下单": "order", "售后": "aftersale"}
        text = aliases.get(text, text)
        allowed = {"order", "consult", "aftersale", "confirm", "cancel", "unknown"}
        return text if text in allowed else "unknown"

    @staticmethod
    def _norm_mode(value: Any) -> Optional[str]:
        text = InputParser._norm_text(value)
        if not text:
            return None
        for alias, canonical in _MODE_ALIASES.items():
            if alias in text:
                return canonical
        return None

    @staticmethod
    def _norm_package(value: Any) -> Optional[str]:
        text = InputParser._norm_text(value)
        if not text:
            return None
        for alias, canonical in _PACKAGE_ALIASES.items():
            if alias in text:
                return canonical
        return None

    @staticmethod
    def _norm_time(value: Any) -> Optional[Any]:
        text = InputParser._norm_text(value)
        if not text:
            return None
        dt = time_config.parse_datetime(text)
        if dt:
            return dt
        # 允许 "YYYY-MM-DDTHH:MM"
        dt = time_config.parse_datetime(text, "%Y-%m-%dT%H:%M")
        if dt:
            return dt
        dt = time_config.parse_datetime(text, "%Y/%m/%d %H:%M")
        return dt
