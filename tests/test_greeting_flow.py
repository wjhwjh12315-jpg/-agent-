"""寒暄/兜底：不能绕圈、不能把内部思考抛给客户。

线上真实问题：客户说「hi」，ReAct 规划器拿它去试约局工具，工具回答"不归我管"，
再换一个工具……直到步数上限，最后把 5 段 [THOUGHT] 和一句"我这边绕了两圈"
一起抛给客户。
"""

import pytest

from api import chat_handler


class _FakeOrderAgent:
    def __init__(self, active: bool = False):
        self.active = active
        self.calls = 0

    def has_active_draft(self) -> bool:
        return self.active

    async def run_stream(self, message, category=None):
        self.calls += 1
        yield "[REPLY][约局机器人]继续填槽位"


class _FakeSession:
    def __init__(self, order_agent=None):
        self.session_id = "s-test"
        self.order_agent = order_agent
        self.supervisor = None
        self.task_agent = None

    def touch(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 识别层
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["你好", "hi", "Hello", "在吗", "谢谢", "再见", "你是谁"])
def test_smalltalk_is_intercepted(text):
    assert chat_handler._quick_smalltalk_reply(text)


@pytest.mark.parametrize(
    "text",
    ["双护怎么算钱", "hi 我想约个双护", "今晚九点烽火地带三局", "改约怎么收费"],
)
def test_business_message_is_not_intercepted(text):
    assert chat_handler._quick_smalltalk_reply(text) is None


def test_too_long_message_is_not_intercepted():
    long_text = "你好" + "我" * 40
    assert chat_handler._quick_smalltalk_reply(long_text) is None


# ---------------------------------------------------------------------------
# 入口层：寒暄不进规划
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_greeting_returns_single_reply_without_thinking(monkeypatch):
    monkeypatch.setattr(chat_handler, "is_llm_configured", lambda: True, raising=False)
    monkeypatch.setattr(
        chat_handler.session_manager, "get_or_create", lambda sid=None: _FakeSession()
    )

    monkeypatch.setattr(
        "config.model_provider.is_llm_configured", lambda: True, raising=False
    )

    chunks = [c async for c in chat_handler.ProcessUserInput_stream("hi", "s-test")]

    assert len(chunks) == 1
    assert chunks[0].startswith("[REPLY]")
    assert "[THOUGHT]" not in chunks[0]


@pytest.mark.asyncio
async def test_greeting_does_not_touch_supervisor(monkeypatch):
    """寒暄必须在进规划之前返回，不能调 supervisor。"""

    class _ExplodingSupervisor:
        async def stream(self, message):
            raise AssertionError("寒暄不该进入 ReAct 规划")
            yield ""  # pragma: no cover

    session = _FakeSession()
    session.supervisor = _ExplodingSupervisor()

    monkeypatch.setattr(
        "config.model_provider.is_llm_configured", lambda: True, raising=False
    )
    monkeypatch.setattr(
        chat_handler.session_manager, "get_or_create", lambda sid=None: session
    )

    chunks = [c async for c in chat_handler.ProcessUserInput_stream("hello", "s-test")]
    assert len(chunks) == 1


@pytest.mark.asyncio
async def test_active_draft_wins_over_smalltalk(monkeypatch):
    """正在填槽位时说"谢谢"，不能打断流程。"""
    agent = _FakeOrderAgent(active=True)
    monkeypatch.setattr(
        "config.model_provider.is_llm_configured", lambda: True, raising=False
    )
    monkeypatch.setattr(
        chat_handler.session_manager, "get_or_create", lambda sid=None: _FakeSession(agent)
    )

    chunks = [c async for c in chat_handler.ProcessUserInput_stream("谢谢", "s-test")]

    assert agent.calls == 1
    assert "继续填槽位" in "".join(chunks)
