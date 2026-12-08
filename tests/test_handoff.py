"""Agent 交接测试。

回归用例：咨询机器人判定"不是咨询"会把请求交回调度台，
而调度台注册的回调是**异步生成器**，早期实现直接 `await` 它，
线上表现为「咨询处理失败: object async_generator can't be used in 'await' expression」。
"""

import pytest

from agents.handoff import stream_from_callback
from agents.task_classification_agent import TaskClassificationAgent


async def _collect(agen) -> str:
    chunks = []
    async for token in agen:
        chunks.append(token)
    return "".join(chunks)


# ---------------------------------------------------------------------------
# stream_from_callback：三种回调形态都要能接
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_callback_returning_coroutine():
    async def cb(text):
        return f"[REPLY][X]收到 {text}"

    out = await _collect(stream_from_callback(cb, "你好"))
    assert "收到 你好" in out


@pytest.mark.asyncio
async def test_callback_returning_async_generator():
    async def cb(text):
        yield "[THOUGHT][X]思考"
        yield f"[REPLY][X]收到 {text}"

    out = await _collect(stream_from_callback(cb, "你好"))
    assert "思考" in out
    assert "收到 你好" in out


@pytest.mark.asyncio
async def test_callback_returning_plain_string():
    def cb(text):
        return f"[REPLY][X]同步 {text}"

    out = await _collect(stream_from_callback(cb, "hi"))
    assert "同步 hi" in out


@pytest.mark.asyncio
async def test_callback_returning_none_yields_nothing():
    def cb(text):
        return None

    out = await _collect(stream_from_callback(cb, "hi"))
    assert out == ""


@pytest.mark.asyncio
async def test_callback_raising_is_reported():
    async def cb(text):
        raise RuntimeError("boom")

    out = await _collect(stream_from_callback(cb, "hi"))
    assert "[ERROR]" in out
    assert "boom" in out


# ---------------------------------------------------------------------------
# 交接防环
# ---------------------------------------------------------------------------
class StubConsultant:
    """永远判定自己不该处理，把请求交回调度台。"""

    def __init__(self):
        self.shared_state = None
        self.callback = None
        self.calls = 0

    def set_shared_state(self, state):
        self.shared_state = state

    def set_unrelated_callback(self, callback):
        self.callback = callback

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def consult_stream(self, text):
        self.calls += 1
        async for token in self.callback(text):
            yield token


@pytest.mark.asyncio
async def test_handoff_does_not_crash(monkeypatch, fake_llm):
    monkeypatch.setattr(
        "agents.task_classification_agent.create_chat_model",
        lambda temperature=0, max_tokens=None, **_: fake_llm("ok"),
    )
    consultant = StubConsultant()
    agent = TaskClassificationAgent(order_agent=None, consultant_agent=consultant)

    async def always_query(task):
        return "query"

    agent.task_classifier.classify_task = always_query

    out = await _collect(agent.classify_task_stream("烽火"))
    assert "async_generator" not in out
    assert "处理失败" not in out
    assert out.strip()


@pytest.mark.asyncio
async def test_handoff_loop_is_bounded(monkeypatch, fake_llm):
    """双方互相踢皮球时，必须有兜底话术并且停下来。"""
    monkeypatch.setattr(
        "agents.task_classification_agent.create_chat_model",
        lambda temperature=0, max_tokens=None, **_: fake_llm("ok"),
    )
    consultant = StubConsultant()
    agent = TaskClassificationAgent(order_agent=None, consultant_agent=consultant)

    async def always_query(task):
        return "query"

    agent.task_classifier.classify_task = always_query

    out = await _collect(agent.classify_task_stream("烽火"))

    assert "绕了两圈" in out
    assert consultant.calls <= TaskClassificationAgent.MAX_HANDOFFS + 1


@pytest.mark.asyncio
async def test_handoff_budget_resets_each_turn(monkeypatch, fake_llm):
    monkeypatch.setattr(
        "agents.task_classification_agent.create_chat_model",
        lambda temperature=0, max_tokens=None, **_: fake_llm("ok"),
    )
    consultant = StubConsultant()
    agent = TaskClassificationAgent(order_agent=None, consultant_agent=consultant)

    async def always_query(task):
        return "query"

    agent.task_classifier.classify_task = always_query

    await _collect(agent.classify_task_stream("烽火"))
    assert agent._handoff_depth == 0      # 兜底后归零

    # 新的一轮不应被上一轮影响
    await _collect(agent.classify_task_stream("烽火"))
    assert agent._handoff_depth == 0


# ---------------------------------------------------------------------------
# 线上事故复现：客户只说"烽火"，咨询机器人放手后应落到约局 Agent
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_punt_from_consultant_lands_on_order_agent(seeded_db, monkeypatch, fake_llm):
    import json

    from agents.order_agent import OrderAgent

    payload = json.dumps(
        {
            "intent": "order",
            "mode": "烽火地带",
            "package": "新手带飞",
            "map_name": "未知",
            "rounds": 3,
            "start_time": "未知",
            "escort_name": "未知",
            "slots": 1,
                "needs_guarantee": False,
            "wants_account_share": False,
            "risk_ack": False,
            "customer_age": "未知",
            "confirmation": "未知",
            "remark": "",
            "unrelated": False,
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(
        "agents.order_agent.create_chat_model", lambda temperature=0, max_tokens=None, **_: fake_llm(payload)
    )
    order_agent = OrderAgent(db=seeded_db)

    monkeypatch.setattr(
        "agents.task_classification_agent.create_chat_model",
        lambda temperature=0, max_tokens=None, **_: fake_llm("query"),
    )
    consultant = StubConsultant()
    agent = TaskClassificationAgent(order_agent=order_agent, consultant_agent=consultant)

    async def always_query(task):
        return "query"

    agent.task_classifier.classify_task = always_query

    out = await _collect(agent.classify_task_stream("烽火"))

    assert "async_generator" not in out
    assert "处理失败" not in out
    # 缺时间 → 约局 Agent 追问开局时间
    assert "想几点开打" in out


@pytest.mark.asyncio
async def test_consultant_fast_path_does_not_claim_mode_names():
    """只报模式名的短句不该被当成咨询，否则会被踢回调度台。"""
    from agents.consultant.consultation_classifier import ConsultationClassifier

    classifier = ConsultationClassifier(llm=None)
    assert await classifier.is_consultation_related("烽火") is False
    assert await classifier.is_consultation_related("全面战场") is False
    # 真问题仍然是咨询
    assert await classifier.is_consultation_related("烽火地带多少钱一局") is True
