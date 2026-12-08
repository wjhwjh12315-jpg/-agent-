"""非业务请求处理器测试。

重点：寒暄不能被当成"跑题"拒掉；处理完之后状态要能继续正常分类。
"""

import pytest

from agents.task_classification.state_manager import StateManager
from agents.task_classification.unrelated_handler import UnrelatedHandler
from config.constants import SharedState, StateEnum


async def _collect(agen) -> str:
    chunks = []
    async for token in agen:
        chunks.append(token)
    return "".join(chunks)


@pytest.fixture()
def handler():
    return UnrelatedHandler(StateManager(SharedState()))


# ---------------------------------------------------------------------------
# 意图识别
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    ["你好", "您好", "在吗", "hello", "hi", "晚上好", "嗨", "在不在"],
)
def test_greeting_detected(handler, text):
    assert handler.detect_kind(text) == "greeting"


@pytest.mark.parametrize(
    "text,kind",
    [
        ("你是谁", "identity"),
        ("你能做什么", "identity"),
        ("谢谢", "thanks"),
        ("辛苦了", "thanks"),
        ("再见", "farewell"),
        ("拜拜", "farewell"),
    ],
)
def test_other_smalltalk_kinds(handler, text, kind):
    assert handler.detect_kind(text) == kind


@pytest.mark.parametrize(
    "text",
    ["今天天气怎么样", "股票怎么样", "别的游戏好玩吗", "帮我写首诗"],
)
def test_offtopic_not_treated_as_smalltalk(handler, text):
    assert handler.detect_kind(text) is None


@pytest.mark.parametrize(
    "text",
    ["你好，我想约护航", "你好 保底多少钱", "在吗，改一下时间"],
)
def test_greeting_with_business_is_not_smalltalk(handler, text):
    """打招呼里夹带业务诉求时，不能被寒暄分支吃掉。"""
    assert handler.detect_kind(text) is None


# ---------------------------------------------------------------------------
# 回复内容
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_greeting_gets_friendly_reply(handler):
    out = await _collect(handler.handle_unrelated_async("你好"))

    assert "帮不上忙" not in out          # 关键：不再是一句拒绝
    assert "超出我的范围" not in out
    assert ("你好" in out) or ("在的" in out)
    assert "约" in out                     # 顺带告诉客户能干什么


@pytest.mark.asyncio
async def test_identity_explains_capability(handler):
    out = await _collect(handler.handle_unrelated_async("你能做什么"))
    assert "套餐" in out
    assert "护航员" in out


@pytest.mark.asyncio
async def test_offtopic_still_declined_politely(handler):
    out = await _collect(handler.handle_unrelated_async("今天天气怎么样"))
    assert ("帮不上" in out) or ("超出我的范围" in out) or ("只管护航" in out)


@pytest.mark.asyncio
async def test_replies_rotate(handler):
    first = await _collect(handler.handle_unrelated_async("你好"))
    second = await _collect(handler.handle_unrelated_async("你好"))
    assert first != second


# ---------------------------------------------------------------------------
# 状态：处理完必须能继续分类
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_state_resets_after_smalltalk(handler):
    await _collect(handler.handle_unrelated_async("你好"))
    assert handler.state_manager.get_current_state() == StateEnum.CLASSIFY


@pytest.mark.asyncio
async def test_state_resets_after_offtopic(handler):
    await _collect(handler.handle_unrelated_async("今天天气怎么样"))
    assert handler.state_manager.get_current_state() == StateEnum.CLASSIFY


# ---------------------------------------------------------------------------
# 端到端：打招呼之后接着问业务，不能报错
# ---------------------------------------------------------------------------
class _StubConsultant:
    def __init__(self):
        self.shared_state = None
        self.callback = None

    def set_shared_state(self, state):
        self.shared_state = state

    def set_unrelated_callback(self, callback):
        self.callback = callback

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def consult_stream(self, text):
        yield "[REPLY][咨询机器人]保底撤离 42 元一局，支持补局。"


@pytest.mark.asyncio
async def test_greeting_then_business_question(monkeypatch, fake_llm):
    from agents.task_classification_agent import TaskClassificationAgent

    monkeypatch.setattr(
        "agents.task_classification_agent.create_chat_model",
        lambda temperature=0, max_tokens=None, **_: fake_llm("other", "query"),
    )
    agent = TaskClassificationAgent(order_agent=None, consultant_agent=_StubConsultant())

    first = await _collect(agent.classify_task_stream("你好"))
    assert "帮不上忙" not in first
    assert "你好" in first or "在的" in first

    second = await _collect(agent.classify_task_stream("保底多少钱"))
    assert "[ERROR]" not in second
    assert "状态已重置" not in second
    assert "42 元" in second
