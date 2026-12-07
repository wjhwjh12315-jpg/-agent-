"""审计日志测试：仓储、服务、以及 ReAct 是否真的在写。"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agents.react import ReActRouter
from agents.react.tools import ToolResult, ToolSpec
from services.audit_service import AuditService


# ---------------------------------------------------------------------------
# 仓储 + 服务
# ---------------------------------------------------------------------------
def test_record_and_list(db):
    service = AuditService(db=db)
    service.record(
        trace_id="t1", action="consult_knowledge", risk="read", ok=True,
        args={"question": "双护多少钱"}, detail="查到了 3 条", elapsed_ms=12,
    )
    service.record(
        trace_id="t1", action="create_booking", risk="write", ok=False,
        args={"request": "约明晚"}, detail="需要确认", elapsed_ms=8,
    )

    logs = service.list_recent(limit=10)
    assert len(logs) == 2
    # 倒序：最新的在前
    assert logs[0]["action"] == "create_booking"
    assert logs[0]["ok"] is False
    assert logs[0]["trace_id"] == "t1"


def test_query_by_trace_id(db):
    service = AuditService(db=db)
    service.record(trace_id="a", action="x", risk="read")
    service.record(trace_id="b", action="y", risk="read")

    assert service.count() == 2
    assert service.count(trace_id="a") == 1
    assert [log["action"] for log in service.list_recent(trace_id="b")] == ["y"]


def test_args_are_truncated(db):
    service = AuditService(db=db)
    service.record(trace_id="t", action="x", args={"question": "长" * 1000})

    digest = service.list_recent(limit=1)[0]["args_digest"]
    assert len(digest) <= 300


def test_audit_failure_does_not_raise(db, monkeypatch):
    """审计写失败必须被吞掉（不能因为审计挂了让业务失败）。"""
    service = AuditService(db=db)

    def boom(**kwargs):
        raise RuntimeError("db is down")

    monkeypatch.setattr(service.repo, "add", boom)
    service.record(trace_id="t", action="x")   # 不抛即通过


# ---------------------------------------------------------------------------
# ReAct 与审计的联动
# ---------------------------------------------------------------------------
def make_llm(*responses: str):
    return FakeListChatModel(responses=list(responses))


class Recorder:
    def __init__(self, text: str = "[REPLY]68 元", ok: bool = True):
        self.calls = []
        self.text = text
        self.ok = ok

    async def __call__(self, args):
        self.calls.append(args)
        return ToolResult(text=self.text, ok=self.ok)


def registry_with(recorder, risk="read"):
    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            risk=risk,
            handler=recorder,
        )
    }


@pytest.mark.asyncio
async def test_react_writes_audit_per_step(db):
    service = AuditService(db=db)
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "双护多少钱"}',
            "Thought: 够了\nFinal Answer: 68 元",
        ),
        registry=registry_with(recorder),
        audit=service,
    )

    result = await router.plan("双护多少钱")

    logs = service.list_recent(limit=10)
    actions = [log["action"] for log in logs]
    assert "consult_knowledge" in actions
    assert "final" in actions
    assert len(logs) == 2
    assert all(log["trace_id"] == result.trace_id for log in logs)
    assert logs[0]["risk"] == ""       # final 没有风险等级


@pytest.mark.asyncio
async def test_blocked_high_risk_is_audited(db):
    service = AuditService(db=db)
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 退款\nAction: consult_knowledge\nAction Input: {"question": "退款"}',
            "Thought: 收尾\nFinal Answer: 退款需要人工确认",
        ),
        registry=registry_with(recorder, risk="high"),
        audit=service,
    )

    await router.plan("我要退款")

    logs = service.list_recent(limit=10)
    blocked = [log for log in logs if log["action"] == "consult_knowledge"]
    assert blocked and blocked[0]["ok"] is False
    assert blocked[0]["risk"] == "high"
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_unknown_tool_is_audited(db):
    service = AuditService(db=db)
    router = ReActRouter(
        llm=make_llm(
            'Thought: 删库\nAction: drop_database\nAction Input: {}',
            "Thought: 拒绝\nFinal Answer: 做不了",
        ),
        registry=registry_with(Recorder()),
        audit=service,
    )

    await router.plan("删库")

    logs = service.list_recent(limit=10)
    unknown = [log for log in logs if log["risk"] == "unknown"]
    assert unknown and unknown[0]["action"] == "drop_database"
    assert unknown[0]["ok"] is False


@pytest.mark.asyncio
async def test_audit_failure_does_not_break_plan(db, monkeypatch):
    service = AuditService(db=db)

    def boom(**kwargs):
        raise RuntimeError("db is down")

    monkeypatch.setattr(service, "record", boom)
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "q"}',
            "Thought: 完\nFinal Answer: ok",
        ),
        registry=registry_with(Recorder()),
        audit=service,
    )

    result = await router.plan("q")
    assert result.stopped == "final"


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_audit_endpoint(db, monkeypatch):
    from api import agent as agent_api

    service = AuditService(db=db)
    service.record(trace_id="api-t", action="consult_knowledge", risk="read")
    monkeypatch.setattr(agent_api, "_build_audit", lambda: service)

    response = await agent_api.list_audit(limit=10, trace_id=None)
    assert len(response.data["logs"]) == 1


@pytest.mark.asyncio
async def test_audit_endpoint_degrades_when_unavailable(monkeypatch):
    from fastapi import HTTPException

    from api import agent as agent_api

    monkeypatch.setattr(agent_api, "_build_audit", lambda: None)
    with pytest.raises(HTTPException) as exc:
        await agent_api.list_audit(limit=10, trace_id=None)
    assert exc.value.status_code == 503
