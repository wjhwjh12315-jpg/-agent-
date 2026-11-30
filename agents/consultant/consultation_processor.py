"""咨询流程处理器。"""

from __future__ import annotations

import logging
from typing import AsyncGenerator, Optional

from services.customer_behavior_service import CustomerBehaviorService

from ..handoff import stream_from_callback
from .consultation_classifier import ConsultationClassifier
from .knowledge_retriever import KnowledgeRetriever
from .response_generator import ResponseGenerator

logger = logging.getLogger(__name__)


class ConsultationProcessor:
    """检索 → 生成 的编排。"""

    def __init__(
        self,
        knowledge_retriever: KnowledgeRetriever,
        consultation_classifier: ConsultationClassifier,
        response_generator: ResponseGenerator,
        behavior_service: Optional[CustomerBehaviorService] = None,
    ):
        self.knowledge_retriever = knowledge_retriever
        self.consultation_classifier = consultation_classifier
        self.response_generator = response_generator
        self.behavior_service = behavior_service

    async def process_consultation(self, user_input: str) -> str:
        docs = await self.knowledge_retriever.search_knowledge(user_input, top_k=3)
        return await self.response_generator.generate_response(user_input, docs)

    async def process_consultation_stream(
        self, user_input: str, session_id: str = "", customer_id: str = "default_customer"
    ) -> AsyncGenerator[str, None]:
        docs = await self.knowledge_retriever.search_knowledge(user_input, top_k=3)

        yield f"[THOUGHT][咨询机器人]检索到 {len(docs)} 条相关知识" + (
            f"（{docs[0].get('category')}）" if docs else "，这次没命中，按通用话术回答"
        )

        async for token in self.response_generator.generate_response_stream(user_input, docs):
            yield token

        self._record(user_input, docs, session_id, customer_id)

    def _record(self, question, docs, session_id, customer_id) -> None:
        if not self.behavior_service:
            return
        try:
            self.behavior_service.record_consultation(
                customer_id=customer_id,
                question=question,
                knowledge_docs=docs,
                session_id=session_id,
            )
        except Exception as exc:
            logger.warning("记录咨询行为失败: %s", exc)

    async def handle_unrelated_request(self, user_input: str, unrelated_callback, shared_state):
        if shared_state:
            from config.constants import StateEnum

            shared_state.value = StateEnum.CLASSIFY

        yield "[THOUGHT][咨询机器人]这不是咨询类问题，交回调度台。"
        if unrelated_callback:
            async for token in stream_from_callback(unrelated_callback, user_input):
                yield token
        else:
            yield f"[REPLY][咨询机器人]{self.response_generator.create_unrelated_message()}"
