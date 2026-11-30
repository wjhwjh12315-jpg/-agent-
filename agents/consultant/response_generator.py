"""回答生成器。

流式走真 `astream`：首字立即可见，而不是先拿完整结果再逐字符吐出来。
"""

from __future__ import annotations

import logging
from typing import Any, AsyncGenerator, Dict, List

from langchain_core.language_models.chat_models import BaseChatModel

from services.guard_service import ComplianceGuard

from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

_UNRELATED_HINT = "这个问题跟护航业务关系不大，我可能帮不上。套餐、价格、约局、改约这块随时问我。"


class ResponseGenerator:
    """生成咨询回答。"""

    def __init__(
        self,
        llm: BaseChatModel,
        prompt_builder: PromptBuilder | None = None,
        guard: ComplianceGuard | None = None,
    ):
        self.llm = llm
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.guard = guard or ComplianceGuard()

    async def generate_response(self, user_input: str, knowledge_docs: List[Dict[str, Any]]) -> str:
        try:
            prompt = self.prompt_builder.build_consultation_prompt(user_input, knowledge_docs)
            response = await self.llm.ainvoke([{"role": "user", "content": prompt}])
            return self._finish(getattr(response, "content", "") or "")
        except Exception as exc:
            logger.error("生成回答失败: %s", exc)
            return "抱歉，我这边出了点问题，稍等一下再问我一次？"

    async def generate_response_stream(
        self, user_input: str, knowledge_docs: List[Dict[str, Any]]
    ) -> AsyncGenerator[str, None]:
        prompt = self.prompt_builder.build_consultation_prompt(user_input, knowledge_docs)
        yield "[REPLY][咨询机器人]"

        buffer: List[str] = []
        try:
            async for chunk in self.llm.astream([{"role": "user", "content": prompt}]):
                token = getattr(chunk, "content", "") or ""
                if not token:
                    continue
                buffer.append(token)
                yield token
        except Exception as exc:
            logger.error("流式生成失败: %s", exc)
            yield "抱歉，我这边出了点问题，稍等一下再问我一次？"
            return

        text = "".join(buffer)
        # 事后再查一遍合规：流式吐出去的内容收不回来，只能补一句更正
        if not self.guard.check_message(text).passed:
            logger.warning("回答命中绝对化用语: %s", text[:80])
            yield "\n（补充一句：具体收益要看实际对局，我们不做绝对承诺。）"

        if not text.strip():
            yield "这个问题我暂时没查到确定的答案，建议直接问人工客服，别耽误你时间。"

    def _finish(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "这个问题我暂时没查到确定的答案，建议直接问人工客服。"
        if not self.guard.check_message(text).passed:
            text = self.guard.sanitize(text)
        return text

    @staticmethod
    def create_unrelated_message() -> str:
        return _UNRELATED_HINT
