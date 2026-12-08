"""Agent 运行指标：按 trace 聚合成功率 / P50 / P95 / token / 最大步数。

对应简历第 5 条里「任务成功率、P95、Token 成本、最大步数」四项——
之前完全没有数据，现在从 audit_logs 的真实记录聚合而来。
"""

import pytest
from langchain_core.messages import AIMessage

from agents.react import ReActRouter
from agents.react.tools import ToolResult, ToolSpec
from services.audit_service import AuditService


# ---------------------------------------------------------------------------
# 聚合逻辑
# ---------------------------------------------------------------------------
def test_empty_metrics_are_zero(db):
    payload = AuditService(db=db).metrics()

    assert payload["trace_count"] == 0
    assert payload["success_rate"] == 0.0
    assert payload["latency_ms"] == {"p50": 0, "p95": 0, "max": 0}
    assert payload["tokens"] == {"total": 0, "avg_per_trace": 0.0}
    assert payload["max_steps"] == 0
    assert payload["note"]


def test_success_rate_and_latency(db):
    service = AuditService(db=db)
    # trace A：两步都成功，以 final 收尾 → 成功
    service.record(trace_id="A", action="consult_knowledge", risk="read", ok=True, elapsed_ms=100, tokens=50)
    service.record(trace_id="A", action="final", ok=True, elapsed_ms=50, tokens=10)
    # trace B：有失败步骤 → 失败
    service.record(trace_id="B", action="create_booking", risk="write", ok=False, elapsed_ms=300, tokens=80)
    service.record(trace_id="B", action="final", ok=True, elapsed_ms=100, tokens=20)

    payload = service.metrics()

    assert payload["trace_count"] == 2
    assert payload["success_count"] == 1
    assert payload["success_rate"] == 0.5
    assert payload["max_steps"] == 2
    # 端到端耗时：A=150，B=400
    assert payload["latency_ms"]["max"] == 400
    assert payload["latency_ms"]["p50"] in (150, 400)
    assert payload["tokens"]["total"] == 160
    assert payload["tokens"]["avg_per_trace"] == 80.0


def test_trace_without_final_is_not_success(db):
    service = AuditService(db=db)
    service.record(trace_id="C", action="consult_knowledge", risk="read", ok=True, elapsed_ms=10)
    payload = service.metrics()

    assert payload["trace_count"] == 1
    assert payload["success_rate"] == 0.0      # 没有 final 收尾


def test_percentile_bounds():
    from services.audit_service import AuditService as S

    assert S._percentile([], 95) == 0
    assert S._percentile([10], 95) == 10
    assert S._percentile([10, 20, 30, 40], 50) in (20, 30)
    assert S._percentile([10, 20, 30, 40], 95) == 40


# ---------------------------------------------------------------------------
# ReAct 是否真的记 token
# ---------------------------------------------------------------------------
class UsageModel:
    """返回带 usage_metadata 的假模型。"""

    def __init__(self, *responses: str, tokens: int = 15):
        self.responses = list(responses)
        self.tokens = tokens
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        content = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": self.tokens,
            },
        )


def _registry(recorder):
    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            risk="read",
            handler=recorder,
        )
    }


@pytest.mark.asyncio
async def test_react_records_tokens(db):
    async def handler(args):
        return ToolResult(text="[REPLY]68 元")

    service = AuditService(db=db)
    router = ReActRouter(
        llm=UsageModel(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "双护"}',
            "Thought: 完\nFinal Answer: 68 元",
            tokens=15,
        ),
        registry=_registry(handler),
        audit=service,
    )

    result = await router.plan("双护多少钱")

    assert result.stopped == "final"
    assert result.tokens == 30            # 两步 × 15
    assert result.trace[0].tokens == 15
    assert result.to_dict()["tokens"] == 30

    logs = service.list_recent(limit=10)
    assert sum(log["tokens"] for log in logs) == 30


# ---------------------------------------------------------------------------
# 接口
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_metrics_endpoint(db, monkeypatch):
    from api import agent as agent_api

    service = AuditService(db=db)
    service.record(trace_id="T", action="final", ok=True, elapsed_ms=120, tokens=40)
    monkeypatch.setattr(agent_api, "_build_audit", lambda: service)

    response = await agent_api.metrics(limit=100)

    assert response.data["trace_count"] == 1
    assert response.data["tokens"]["total"] == 40
    assert "成功率" in response.message


@pytest.mark.asyncio
async def test_metrics_endpoint_unavailable(monkeypatch):
    from fastapi import HTTPException

    from api import agent as agent_api

    monkeypatch.setattr(agent_api, "_build_audit", lambda: None)
    with pytest.raises(HTTPException) as exc:
        await agent_api.metrics(limit=100)
    assert exc.value.status_code == 503
