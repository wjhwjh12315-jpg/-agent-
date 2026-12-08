"""约局 Agent。

职责边界：只做"听懂需求 → 攒信息 → 交给 Service 落单 → 说话"。
计价、合规、档期判断全部在 Service 层，Agent 不碰。
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, AsyncGenerator, Dict, Optional

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory

from config.constants import SharedState, StateEnum, TaskType
from config.model_provider import create_chat_model
from config.settings import settings
from services.order_service import OrderService

from .handoff import stream_from_callback
from .order import EscortFinder, InputParser, MessageBuilder, OrderProcessor
from .order.order_processor import new_draft

load_dotenv()
logger = logging.getLogger(__name__)


class OrderAgent:
    """约局机器人。"""

    # 内部字段名 → 展示用中文，避免把 start_time 这种字段名甩给客户看
    _FIELD_LABELS = {
        "mode": "模式",
        "start_time": "开局时间",
        "escort_count": "单护还是双护",
        "package": "套餐",
        "tier_option": "具体档位",
        "platform": "手游还是 PC",
        "target_w": "保底收益",
        "rounds": "局数",
        "escort_preference": "护航员偏好",
        "map_name": "地图",
    }

    def __init__(
        self,
        session_id: Optional[str] = None,
        unrelated_callback=None,
        customer_id: Optional[str] = None,
        db=None,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.customer_id = customer_id or settings.default_customer_id
        self.unrelated_callback = unrelated_callback
        self.state: Optional[SharedState] = None

        self.llm = create_chat_model(temperature=0, max_tokens=400)
        self.order_service = OrderService(db=db)
        self.escort_finder = EscortFinder(self.order_service.escort_service)
        self.message_builder = MessageBuilder()
        self.order_processor = OrderProcessor(
            self.escort_finder, self.message_builder, self.order_service
        )
        self.input_parser = InputParser(self.llm)

        self.chat_history = InMemoryChatMessageHistory()
        self.draft: Dict[str, Any] = new_draft()
        # 最近一单成功创建的订单，用于回应"可以/好的"这类寒暄
        self.last_order: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # 只有这些字段代表"客户真的说了点什么"；slots=1、ask_counts={} 之类是默认值
    _DRAFT_EVIDENCE_FIELDS = (
        "mode", "package", "map_name", "rounds", "target_w", "platform",
        "tier_choice", "start_time", "escort_name", "gender", "escort_count",
        "remark", "customer_age",
    )

    def has_active_draft(self) -> bool:
        """是否正处于约局流程中（用来做粘性路由，别让 ReAct 把多轮打断）。"""
        if not self.draft:
            return False
        if self.draft.get("awaiting_order_confirmation"):
            return True
        for key in self._DRAFT_EVIDENCE_FIELDS:
            if self.draft.get(key) not in (None, "", [], {}):
                return True
        return bool(self.draft.get("prefer_any_escort"))

    def set_shared_state(self, shared_state) -> None:
        self.state = shared_state

    def reset(self) -> None:
        """清空草稿（保留少量对话上下文，避免客户要重复描述偏好）。"""
        self.draft = new_draft()
        messages = self.chat_history.messages
        if len(messages) > 6:
            keep = messages[-4:]
            self.chat_history.clear()
            for msg in keep:
                self.chat_history.add_message(msg)

    def _back_to_classify(self) -> None:
        if self.state:
            self.state.value = StateEnum.CLASSIFY

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    async def run_stream(
        self, user_input: Optional[str] = None, category: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        if user_input is None:
            user_input = input("客户：")

        # 1. 解析
        raw = ""
        for token in self.input_parser.parse_stream(user_input, self.chat_history):
            raw += token
        data = self.input_parser.parse_data(raw)

        if data.get("_parse_failed"):
            yield f"[REPLY][约局机器人]{self.message_builder.parse_failed()}"
            return

        # 2. 完全无关 → 交回调度台
        if data.get("unrelated") and not self.draft.get("awaiting_order_confirmation"):
            if self.unrelated_callback:
                self._back_to_classify()
                yield "[THOUGHT][约局机器人]这句话不属于约局范围，交回调度台。"
                async for token in stream_from_callback(
                    self.unrelated_callback, user_input
                ):
                    yield token
                return

        # 2.5 多档套餐：客户这句话可能是在选档（"浮力设备""第二个"）
        tier_changed = self.order_processor.apply_option_choice(self.draft, user_input)
        if tier_changed and self.draft.get("awaiting_order_confirmation"):
            # 在前一版摘要上改档位 → 作废旧摘要，重新算价
            self.draft["awaiting_order_confirmation"] = False
            self.draft["preview"] = None

        # 3. 待确认（摘要已给出，等客户点头）
        if self.draft.get("awaiting_order_confirmation"):
            async for token in self._handle_confirmation_turn(data, user_input):
                yield token

            if self.draft.get("_handled"):
                self.draft.pop("_handled", None)
                return

        # 4. 售后
        if category == TaskType.AFTERSALE.value or data.get("intent") == "aftersale":
            result = self.order_processor.handle_aftersale(
                user_input, self.customer_id, new_start=data.get("start_time")
            )
            yield "[THOUGHT][约局机器人]客户问的是订单相关问题，先查最近一单。"
            yield f"[REPLY][约局机器人]{result['message']}"
            return

        # 5. 咨询意图混进约局 → 交回调度台重新分类
        if data.get("intent") == "consult":
            if self.unrelated_callback:
                self._back_to_classify()
                async for token in stream_from_callback(
                    self.unrelated_callback, user_input
                ):
                    yield token
                return
            yield f"[REPLY][约局机器人]{self.message_builder.greeting()}"
            return

        # 5.5 空草稿 + 只是应答（"可以/好的/谢谢"）→ 别当成新订单的开头
        if not self._has_any_draft_field() and self._is_bare_ack(data):
            yield "[THOUGHT][约局机器人]客户只是应答，不需要重新收集约局信息。"
            yield f"[REPLY][约局机器人]{self.message_builder.acknowledge(self.last_order)}"
            return

        # 6. 累积草稿 → 追问 / 出摘要
        self.order_processor.update_from_data(self.draft, data)
        for token in self._yield_progress():
            yield token

    # ------------------------------------------------------------------
    async def _handle_confirmation_turn(self, data: Dict[str, Any], user_input: str):
        """处理"待确认摘要"这一轮的客户回应。"""
        decision = data.get("confirmation")
        has_new = self._has_new_fields(data)

        # 客户在问问题 → 摘要挂起，先把问题交给调度台回答
        if self._is_consult_intent(data):
            self.draft["awaiting_order_confirmation"] = False
            self.draft["preview"] = None
            if self.unrelated_callback:
                self._back_to_classify()
                yield "[THOUGHT][约局机器人]客户在问问题，先把问题交出去，摘要稍后再确认。"
                async for token in stream_from_callback(
                    self.unrelated_callback, user_input
                ):
                    yield token
            else:
                yield f"[REPLY][约局机器人]{self.message_builder.greeting()}"
            self.draft["_handled"] = True
            return

        if decision == "yes":
            result = self.order_processor.commit(
                self.draft, self.customer_id, self.session_id
            )
            yield "[THOUGHT][约局机器人]客户确认了，建单并锁定档期。"
            yield f"[REPLY][约局机器人]{result['message']}"
            if result.get("status") in {"created", "duplicate"}:
                self.last_order = result.get("order")
                self.reset()
            self.draft["_handled"] = True
            return

        if decision == "no":
            self.draft["awaiting_order_confirmation"] = False
            self.draft["preview"] = None
            self.draft["_handled"] = True
            yield "[THOUGHT][约局机器人]客户要调整，先撤掉摘要。"
            yield (
                "[REPLY][约局机器人]好的，要改哪一项？"
                "模式、时间、局数、套餐、护航员都能调，直接说就行。"
            )
            return

        if has_new:
            # 客户没直接说"改"，但给了新条件 → 按新条件重新出摘要
            self.draft["awaiting_order_confirmation"] = False
            self.draft["preview"] = None
            return

        self.draft["_handled"] = True
        yield (
            "[REPLY][约局机器人]这单还等你确认：没问题回「可以」，"
            "要调整就说改哪一项。"
        )

    # ------------------------------------------------------------------
    def _yield_progress(self):
        """把所有缺的信息一次性问全；齐了出摘要等确认（**此时不建单**）。"""
        slots = self.order_processor.next_questions(self.draft)
        if slots:
            labels = "、".join(self._FIELD_LABELS.get(s, s) for s in slots)
            yield f"[THOUGHT][约局机器人]还缺「{labels}」，一次问清楚。"
            yield f"[REPLY][约局机器人]{self.message_builder.slot_questions(slots, self.draft)}"
            return

        yield "[THOUGHT][约局机器人]信息齐了，匹配护航员并核算报价，出摘要给客户确认。"
        result = self.order_processor.build_preview(self.draft, self.customer_id)
        yield f"[REPLY][约局机器人]{result['message']}"

    # ------------------------------------------------------------------
    def _has_new_fields(self, data: Dict[str, Any]) -> bool:
        return any(
            data.get(key)
            for key in (
                "mode", "start_time", "rounds", "package", "escort_name",
                "map_name", "gender", "escort_count", "platform", "target_w",
            )
        )

    @staticmethod
    def _is_consult_intent(data: Dict[str, Any]) -> bool:
        return data.get("intent") == "consult"

    # ------------------------------------------------------------------
    def _has_any_draft_field(self) -> bool:
        return any(
            self.draft.get(key)
            for key in ("mode", "start_time", "rounds", "escort_name", "map_name", "package")
        )

    def _is_bare_ack(self, data: Dict[str, Any]) -> bool:
        """判断是不是"可以/好的/谢谢"这类纯应答，而不是新的约局需求。"""
        if data.get("intent") not in {"confirm", "unknown", None}:
            return False
        for key in ("mode", "start_time", "rounds", "escort_name", "map_name"):
            if data.get(key):
                return False
        return True

    def _describe_draft(self) -> str:
        parts = []
        if self.draft.get("mode"):
            parts.append(self.draft["mode"])
        if self.draft.get("package"):
            parts.append(self.draft["package"])
        if self.draft.get("map_name"):
            parts.append(self.draft["map_name"])
        if self.draft.get("rounds"):
            parts.append(f"{self.draft['rounds']}局")
        if self.draft.get("start_time"):
            from config.time_config import time_config

            parts.append(time_config.format_datetime(self.draft["start_time"]))
        if self.draft.get("escort_name"):
            parts.append(f"点名{self.draft['escort_name']}")
        return "、".join(parts)

    # ------------------------------------------------------------------
    # 测试与调试入口
    # ------------------------------------------------------------------
    def preview_quote(self) -> Optional[Dict[str, Any]]:
        """只算价不下单，便于前端"试算"。"""
        if not self.draft.get("mode"):
            return None
        quote = self.order_service.quote_service.quote(
            mode=self.draft["mode"],
            package=self.draft.get("package"),
            rounds=self.draft.get("rounds") or 3,
            slots=self.draft.get("slots") or 1,
        )
        return quote.to_snapshot()
