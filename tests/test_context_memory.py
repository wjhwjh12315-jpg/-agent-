"""跨 Agent 上下文：切换 Agent 时不能忘掉客户已经说过的信息。

线上问题：客户说「9点，烽火，1000w，什么价格」→ 咨询机器人报价；
客户接着说「pc，双护」→ 约局机器人又重问「模式、时间、保底」。

根因：ReActRouter.plan(user_input) 只拿当前一句，历史根本没进提示词。
"""

import pytest
from langchain_core.messages import AIMessage

from agents.react import ReActRouter
from agents.react.prompts import build_user_prompt, format_history
from agents.react.tools import ToolResult, ToolSpec


class _Turn:
    def __init__(self, content: str):
        self.content = content


class _CapturingModel:
    """记录收到的提示词，并直接给 Final Answer。"""

    def __init__(self):
        self.prompts = []

    async def ainvoke(self, messages, **kwargs):
        self.prompts.append(messages[-1].content)
        return AIMessage(
            content="Thought: 答\nFinal Answer: 好的",
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        )


def _registry():
    async def handler(args):
        return ToolResult(text="[REPLY]ok")

    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            risk="read",
            handler=handler,
        )
    }


# ---------------------------------------------------------------------------
# 历史拼接
# ---------------------------------------------------------------------------
def test_format_history_keeps_order_and_strips_markers():
    block = format_history(
        [
            _Turn("你好"),
            _Turn("[REPLY][咨询机器人]68 元"),
            _Turn("[THOUGHT][咨询机器人]检索到 3 条"),
        ]
    )
    assert "最近几轮对话" in block
    assert "68 元" in block
    assert "[REPLY]" not in block and "[THOUGHT]" not in block
    assert block.index("你好") < block.index("68 元")


def test_format_history_limits_turns():
    turns = [_Turn(f"消息{index}") for index in range(20)]
    block = format_history(turns, max_turns=6)
    assert "消息19" in block
    assert "消息0" not in block


def test_format_history_handles_empty():
    assert format_history(None) == ""
    assert format_history([]) == ""
    assert format_history([_Turn("   ")]) == ""


def test_build_user_prompt_includes_history():
    prompt = build_user_prompt("pc，双护", [], "", "- 9点，烽火，1000w\n\n")
    assert "9点，烽火" in prompt
    assert "pc，双护" in prompt
    assert prompt.index("9点") < prompt.index("pc，双护")


# ---------------------------------------------------------------------------
# 规划器真的用上了历史
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_plan_passes_history_into_prompt():
    model = _CapturingModel()
    router = ReActRouter(llm=model, registry=_registry())

    await router.plan(
        "pc，双护",
        history=[_Turn("9点，烽火，1000w，你们店是什么价格"), _Turn("[REPLY]68 元起")],
    )

    prompt = model.prompts[0]
    assert "最近几轮对话" in prompt
    assert "9点，烽火，1000w" in prompt
    assert "pc，双护" in prompt


@pytest.mark.asyncio
async def test_plan_without_history_still_works():
    model = _CapturingModel()
    router = ReActRouter(llm=model, registry=_registry())

    result = await router.plan("双护多少钱")

    assert result.stopped == "final"
    assert "最近几轮对话" not in model.prompts[0]


# ---------------------------------------------------------------------------
# 会话入口把 history 递给规划器
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_chat_handler_passes_session_history(monkeypatch):
    from api import chat_handler

    captured = {}

    class _Supervisor:
        async def stream(self, message, history=None):
            captured["history"] = history
            yield "[REPLY]好的"

    class _Session:
        session_id = "s"
        order_agent = None
        supervisor = _Supervisor()
        history = [_Turn("9点，烽火，1000w")]

        def touch(self):
            pass

    monkeypatch.setattr(
        "config.model_provider.is_llm_configured", lambda: True, raising=False
    )
    monkeypatch.setattr(
        chat_handler.session_manager, "get_or_create", lambda sid=None: _Session()
    )

    chunks = [c async for c in chat_handler.ProcessUserInput_stream("pc，双护", "s")]

    assert captured["history"] and captured["history"][0].content.startswith("9点")
    assert "好的" in "".join(chunks)
