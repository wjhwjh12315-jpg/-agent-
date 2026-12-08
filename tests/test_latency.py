"""延迟相关回归：工具终结规划、思考链开关。"""

import pytest
from langchain_core.messages import AIMessage

from agents.react import ReActRouter
from agents.react.tools import ToolResult, ToolSpec


class CountingModel:
    """记录调用次数的假模型。"""

    def __init__(self, *responses: str):
        self.responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        content = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        return AIMessage(content=content, usage_metadata={"input_tokens": 6, "output_tokens": 4, "total_tokens": 10})


def _registry(handler):
    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            risk="read",
            handler=handler,
        )
    }


@pytest.mark.asyncio
async def test_terminal_tool_short_circuits_planning():
    """工具已经产出给客户的话时，不该再调一次模型复述（省 ~3 秒）。"""

    async def handler(args):
        return ToolResult(text="[REPLY]双护 68 元", terminal=True)

    llm = CountingModel('Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "双护"}')
    router = ReActRouter(llm=llm, registry=_registry(handler))

    result = await router.plan("双护多少钱")

    assert result.stopped == "terminal"
    assert "68" in result.answer
    assert llm.calls == 1          # 关键：只有规划那一次，没有复述


@pytest.mark.asyncio
async def test_non_terminal_tool_continues():
    """非终结工具仍按原逻辑继续下一步。"""

    async def handler(args):
        return ToolResult(text="命中 2 条知识", data={}, terminal=False)

    llm = CountingModel(
        'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "双护"}',
        "Thought: 够了\nFinal Answer: 双护 68 元",
    )
    router = ReActRouter(llm=llm, registry=_registry(handler))

    result = await router.plan("双护多少钱")

    assert result.stopped == "final"
    assert llm.calls == 2


def test_thinking_disabled_by_default(monkeypatch):
    """默认必须关掉思考链：开着一句回答要 20~60 秒。"""
    from config import model_provider

    monkeypatch.delenv("LLM_ENABLE_THINKING", raising=False)
    monkeypatch.setattr(model_provider, "is_llm_configured", lambda: True)

    assert model_provider.thinking_enabled() is False
    assert model_provider._thinking_extra_body("qwen") == {"enable_thinking": False}
    # 非 qwen 协议不能带这个参数，否则 OpenAI/Azure 会报错
    assert model_provider._thinking_extra_body("openai") == {}


def test_thinking_can_be_enabled(monkeypatch):
    from config import model_provider

    monkeypatch.setenv("LLM_ENABLE_THINKING", "true")
    assert model_provider.thinking_enabled() is True
    assert model_provider._thinking_extra_body("qwen") == {}
