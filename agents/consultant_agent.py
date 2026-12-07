"""咨询 Agent（RAG）。"""

from __future__ import annotations

import logging
import uuid
from typing import AsyncGenerator, Optional

from config.constants import CONSULT_MAX_TOKENS
from config.model_provider import create_chat_model
from config.settings import settings
from services.customer_behavior_service import CustomerBehaviorService
from services.knowledge_service import get_knowledge_service

from .consultant import (
    ConsultationClassifier,
    ConsultationProcessor,
    KnowledgeRetriever,
    PromptBuilder,
    ResponseGenerator,
)

logger = logging.getLogger(__name__)


class ConsultantAgent:
    """套餐与规则咨询机器人。"""

    def __init__(
        self,
        session_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        db=None,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.customer_id = customer_id or settings.default_customer_id
        self.shared_state = None
        self.unrelated_callback = None
        self._ready = False

        # 上限按「思维链 + 正文」给足：推理模型的思维链也计入 max_tokens
        self.llm = create_chat_model(temperature=0.3, max_tokens=CONSULT_MAX_TOKENS)
        # 仅在主模型返回空内容时兜底（不设 max_tokens）
        self.fallback_llm = create_chat_model(temperature=0.3)
        self.knowledge_service = get_knowledge_service()
        self.knowledge_retriever = KnowledgeRetriever(self.knowledge_service)

        prompt_builder = PromptBuilder()
        self.consultation_classifier = ConsultationClassifier(self.llm, prompt_builder)
        self.response_generator = ResponseGenerator(
            self.llm, prompt_builder, fallback_llm=self.fallback_llm
        )
        self.behavior_service = CustomerBehaviorService(db=db)

        self.consultation_processor = ConsultationProcessor(
            self.knowledge_retriever,
            self.consultation_classifier,
            self.response_generator,
            behavior_service=self.behavior_service,
        )

    # ------------------------------------------------------------------
    async def __aenter__(self):
        if not self._ready:
            await self.knowledge_retriever.initialize()
            self._ready = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def set_shared_state(self, shared_state) -> None:
        self.shared_state = shared_state

    def set_unrelated_callback(self, callback) -> None:
        self.unrelated_callback = callback

    # ------------------------------------------------------------------
    async def consult(self, user_input: str) -> str:
        await self.knowledge_retriever.initialize()
        return await self.consultation_processor.process_consultation(user_input)

    async def consult_stream(self, user_input: str) -> AsyncGenerator[str, None]:
        is_consultation = await self.consultation_classifier.is_consultation_related(user_input)

        if not is_consultation:
            async for token in self.consultation_processor.handle_unrelated_request(
                user_input, self.unrelated_callback, self.shared_state
            ):
                yield token
            return

        async for token in self.consultation_processor.process_consultation_stream(
            user_input,
            session_id=self.session_id,
            customer_id=self.customer_id,
        ):
            yield token

        if self.shared_state:
            from config.constants import StateEnum

            self.shared_state.value = StateEnum.CLASSIFY
