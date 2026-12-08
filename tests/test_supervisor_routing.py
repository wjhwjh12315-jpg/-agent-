"""主管 Agent 路由测试：ReAct 规划、粘性路由、分类器回退。

不打真实模型：用桩会话与桩 Agent，只验证"谁被调用"。
"""

from types import SimpleNamespace

import pytest

from api import chat_handler


class StubStream:
    """可被 async for 的固定输出。"""

    def __init__(self, *chunks: str):
        self.chunks = chunks
        self.called = 0

    async def _gen(self):
        self.called += 1
        for chunk in self.chunks:
            yield chunk

    def __call__(self, *args, **kwargs):
        return self._gen()


class StubOrderAgent:
    def __init__(self, active: bool, *chunks: str):
        self._active = active
        self.run_stream = StubStream(*chunks)

    def has_active_draft(self) -> bool:
        return self._active


class StubSupervisor:
    def __init__(self, *chunks: str):
        self.stream = StubStream(*chunks)


class StubTaskAgent:
    def __init__(self, *chunks: str):
        self.classify_task_stream = StubStream(*chunks)


@pytest.fixture()
def wire(monkeypatch):
    """把 session_manager.get_or_create 换成桩，返回 (session, patch 函数)。"""

    def _wire(session):
        monkeypatch.setattr(
            chat_handler.session_manager, "get_or_create", lambda sid=None: session
        )
        monkeypatch.setattr(
            "config.model_provider.is_llm_configured", lambda: True, raising=False
        )
        return session

    return _wire


async def _collect(user_input="你好", session_id="s1"):
    chunks = []
    async for token in chat_handler.ProcessUserInput_stream(user_input, session_id):
        chunks.append(token)
    return "".join(chunks)


@pytest.mark.asyncio
async def test_react_supervisor_handles_request(wire):
    supervisor = StubSupervisor("[REPLY][调度台]规划结果")
    session = SimpleNamespace(
        touch=lambda: None,
        order_agent=StubOrderAgent(False),
        supervisor=supervisor,
        task_agent=StubTaskAgent("[REPLY]分类器不该被调用"),
    )
    wire(session)

    text = await _collect("双护多少钱")

    assert "规划结果" in text
    assert supervisor.stream.called == 1
    assert session.task_agent.classify_task_stream.called == 0


@pytest.mark.asyncio
async def test_active_draft_bypasses_planner(wire):
    """约局进行中：直接续约局，别让 ReAct 把多轮打断。"""
    supervisor = StubSupervisor("[REPLY]不该走规划")
    order = StubOrderAgent(True, "[REPLY][约局机器人]还差套餐")
    session = SimpleNamespace(
        touch=lambda: None,
        order_agent=order,
        supervisor=supervisor,
        task_agent=StubTaskAgent(),
    )
    wire(session)

    text = await _collect("三局，新客特惠")

    assert "还差套餐" in text
    assert order.run_stream.called == 1
    assert supervisor.stream.called == 0


@pytest.mark.asyncio
async def test_classifier_mode_still_works(wire):
    session = SimpleNamespace(
        touch=lambda: None,
        order_agent=None,
        supervisor=None,
        task_agent=StubTaskAgent("[REPLY][调度台]分类器结果"),
    )
    wire(session)

    # 用业务消息：寒暄会在入口被快路拦截，测不到"回落到分类器"这件事
    text = await _collect("今晚九点烽火地带三局")

    assert "分类器结果" in text


@pytest.mark.asyncio
async def test_old_stub_session_without_supervisor_fields(wire):
    """兼容只带 task_agent 的老假会话（不被 AttributeError 打断）。"""
    session = SimpleNamespace(
        touch=lambda: None, task_agent=StubTaskAgent("[REPLY]旧路径")
    )
    wire(session)

    assert "旧路径" in await _collect("今晚九点烽火地带三局")


def test_has_active_draft_detection(seeded_db):
    from agents.order_agent import OrderAgent

    agent = OrderAgent(db=seeded_db)
    assert agent.has_active_draft() is False

    agent.draft["mode"] = "烽火地带"
    assert agent.has_active_draft() is True

    agent.draft = {"ask_counts": {}, "awaiting_order_confirmation": False}
    assert agent.has_active_draft() is False

    agent.draft["awaiting_order_confirmation"] = True
    assert agent.has_active_draft() is True
