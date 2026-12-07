"""回答生成器。

流式走真 `astream`：首字立即可见，而不是先拿完整结果再逐字符吐出来。

关于 `fallback_llm`
------------------
推理模型（qwen3.x / o1 系）的**思维链也计入 `max_tokens`**。上限给小了会出现
"接口 200、token 用满、`content` 为空"——模型想完了但没额度说话。

这不是模型故障，是参数语义问题。所以这里做了两层处理：
1. 上限按"思维链 + 正文"给足（`constants.CONSULT_MAX_TOKENS`）；
2. 万一还是空，用**不设上限**的实例重试一次，别让客户看到"没查到"。
"""

from __future__ import annotations

import logging
from typing import Any, AsyncGenerator, Dict, List

from langchain_core.language_models.chat_models import BaseChatModel

from services.guard_service import ComplianceGuard

from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

_UNRELATED_HINT = "这个问题跟护航业务关系不大，我可能帮不上。套餐、价格、约局、改约这块随时问我。"

_EMPTY_ANSWER = "这个问题我暂时没查到确定的答案，建议直接问人工客服。"


class ResponseGenerator:
    """生成咨询回答。"""

    _EMPTY_HINT = (
        "主模型返回空内容（常见原因：max_tokens 被推理模型的思维链吃光）。"
        "已改用不设上限的实例重试一次。"
    )

    def __init__(
        self,
        llm: BaseChatModel,
        prompt_builder: PromptBuilder | None = None,
        guard: ComplianceGuard | None = None,
        fallback_llm: BaseChatModel | None = None,
    ):
        self.llm = llm
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.guard = guard or ComplianceGuard()
        # 只在"主模型返回空内容"时使用；不设 max_tokens
        self.fallback_llm = fallback_llm

    # ------------------------------------------------------------------
    async def generate_response(self, user_input: str, knowledge_docs: List[Dict[str, Any]]) -> str:
        try:
            # system = 角色与硬约束；human = 知识库 + 问题（见 PromptBuilder 的说明）
            messages = self.prompt_builder.build_consultation_messages(user_input, knowledge_docs)
            response = await self.llm.ainvoke(messages)
            raw = (getattr(response, "content", "") or "").strip()

            if not raw and self.fallback_llm is not None:
                logger.warning(self._EMPTY_HINT)
                response = await self.fallback_llm.ainvoke(messages)
                raw = (getattr(response, "content", "") or "").strip()

            return self._finish(raw)
        except Exception as exc:
            logger.error("生成回答失败: %s", exc)
            return "抱歉，我这边出了点问题，稍等一下再问我一次？"

    async def generate_response_stream(
        self, user_input: str, knowledge_docs: List[Dict[str, Any]]
    ) -> AsyncGenerator[str, None]:
        messages = self.prompt_builder.build_consultation_messages(user_input, knowledge_docs)
        yield "[REPLY][咨询机器人]"

        buffer: List[str] = []
        try:
            async for chunk in self.llm.astream(messages):
                token = getattr(chunk, "content", "") or ""
                if not token:
                    continue
                buffer.append(token)
                yield token

            # 一个字都没吐出来 → 换不设上限的实例再试一次
            if not buffer and self.fallback_llm is not None:
                logger.warning(self._EMPTY_HINT)
                async for chunk in self.fallback_llm.astream(messages):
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

    # ------------------------------------------------------------------
    def _finish(self, text: str) -> str:
        text = text.strip()
        if not text:
            return _EMPTY_ANSWER
        if not self.guard.check_message(text).passed:
            text = self.guard.sanitize(text)
        return text

    @staticmethod
    def create_unrelated_message() -> str:
        return _UNRELATED_HINT
