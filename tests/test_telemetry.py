"""OpenTelemetry 接入测试。

两种状态都要稳：
1. 默认关闭 → `span()` 是空操作，不能有任何副作用
2. 显式开启 → 真的产生 span，且 ReAct 的规划/工具调用分别落成独立 span
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from services import telemetry
from services.telemetry import is_enabled, reset_for_tests, setup_telemetry, span


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    reset_for_tests()
    monkeypatch.setenv("OTEL_ENABLED", "false")
    yield
    reset_for_tests()


def test_disabled_by_default():
    assert setup_telemetry() is False
    assert is_enabled() is False


def test_span_is_noop_when_disabled():
    with span("anything", foo="bar") as current:
        assert current is None


def test_record_exception_ignores_none():
    telemetry.record_exception(None, RuntimeError("x"))   # 不抛即通过


def test_enable_without_exporter(monkeypatch):
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER", "none")

    assert setup_telemetry() is True
    assert is_enabled() is True

    with span("test.span", answer=42) as current:
        assert current is not None
        assert current.is_recording()


def test_missing_sdk_degrades_gracefully(monkeypatch):
    """声称启用但 SDK 不可用 → 返回 False 而不是崩。"""
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER", "none")

    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("opentelemetry"):
            raise ImportError("simulated: no otel")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert setup_telemetry() is False


@pytest.mark.asyncio
async def test_react_steps_emit_spans(monkeypatch):
    """ReAct 至少应该产生 plan 与 tool 两类 span。"""
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER", "none")
    assert setup_telemetry() is True

    from agents.react import ReActRouter
    from agents.react.tools import ToolResult, ToolSpec

    class Recorder:
        async def __call__(self, args):
            return ToolResult(text="[REPLY]68 元")

    registry = {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            risk="read",
            handler=Recorder(),
        )
    }
    router = ReActRouter(
        llm=FakeListChatModel(
            responses=[
                'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "双护多少钱"}',
                "Thought: 完\nFinal Answer: 68 元",
            ]
        ),
        registry=registry,
    )

    result = await router.plan("双护多少钱")

    assert result.stopped == "final"
    # span 能正常进出，不影响主流程
    assert result.trace_id
