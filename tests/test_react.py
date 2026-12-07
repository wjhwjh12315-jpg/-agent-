"""ReAct 调度台测试：解析容错、白名单、风险拦截、步数上限、轨迹。

全部离线：假模型 + 手工构造的工具注册表，不碰数据库、不碰真实 API。
"""

import json

import pytest

from agents.react import PlanResult, ReActRouter, parse_step
from agents.react.tools import ToolResult, ToolSpec, find_tool, tool_catalog_text
from config.constants import REACT_MAX_STEPS, REACT_OBSERVATION_MAX_CHARS


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def test_parse_standard_action():
    text = (
        "Thought: 客户问价格，先查知识库\n"
        "Action: consult_knowledge\n"
        'Action Input: {"question": "双护多少钱"}'
    )
    step = parse_step(text)

    assert step.thought == "客户问价格，先查知识库"
    assert step.action == "consult_knowledge"
    assert step.action_input == {"question": "双护多少钱"}
    assert not step.is_final


def test_parse_final_answer():
    step = parse_step("Thought: 够了\nFinal Answer: 1000W 双护 68 元。")
    assert step.is_final
    assert step.final == "1000W 双护 68 元。"
    assert step.action is None


def test_parse_chinese_colon():
    step = parse_step(
        "Thought：先查规则\nAction：consult_knowledge\nAction Input：{\"question\": \"改约规则\"}"
    )
    assert step.action == "consult_knowledge"
    assert step.action_input == {"question": "改约规则"}


def test_parse_json_in_code_fence():
    step = parse_step(
        "Thought: 查一下\nAction: consult_knowledge\n"
        'Action Input: ```json\n{"question": "上号有风险吗"}\n```'
    )
    assert step.action_input == {"question": "上号有风险吗"}


def test_parse_broken_json_falls_back_to_raw():
    """JSON 解析失败不能炸，退化成 {"input": 原文}，让工具自己报参数错。"""
    step = parse_step(
        "Thought: 查\nAction: consult_knowledge\nAction Input: question=双护多少钱"
    )
    assert step.action_input == {"input": "question=双护多少钱"}


def test_parse_fullwidth_comma_json():
    step = parse_step(
        'Thought: 查\nAction: consult_knowledge\nAction Input: {"question"："双护多少钱"}'
    )
    assert step.action_input == {"question": "双护多少钱"}


def test_parse_empty_input():
    step = parse_step("")
    assert step.action is None and step.final is None


# ---------------------------------------------------------------------------
# 测试脚手架：假模型 + 假工具
# ---------------------------------------------------------------------------
def make_llm(*responses: str):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(responses=list(responses))


class Recorder:
    """记录工具被调用了几次、带了什么参数。"""

    def __init__(self, text: str = "[REPLY][工具]查到了：双护 68 元", ok: bool = True):
        self.calls = []
        self.text = text
        self.ok = ok

    async def __call__(self, args):
        self.calls.append(args)
        if not self.ok:
            raise RuntimeError("工具炸了")
        return ToolResult(text=self.text, data={"echo": args})


def single_tool_registry(recorder: Recorder, risk: str = "read"):
    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库",
            parameters={
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
            risk=risk,
            handler=recorder,
        )
    }


# ---------------------------------------------------------------------------
# 循环
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_final_answer_without_tool():
    recorder = Recorder()
    router = ReActRouter(llm=make_llm("Thought: 直接答\nFinal Answer: 你好，有什么可以帮你？"),
                         registry=single_tool_registry(recorder))

    result = await router.plan("你好")

    assert result.stopped == "final"
    assert "有什么可以帮你" in result.answer
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_one_tool_then_final():
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查价格\nAction: consult_knowledge\nAction Input: {"question": "双护多少钱"}',
            "Thought: 拿到结果了\nFinal Answer: 68 元。",
        ),
        registry=single_tool_registry(recorder),
    )

    result = await router.plan("双护多少钱")

    assert recorder.calls == [{"question": "双护多少钱"}]
    assert result.stopped == "final"
    assert len(result.outputs) == 1
    # 优先用工具产出（带 [REPLY] 标记），而不是模型的 Final Answer
    assert "[REPLY]" in result.answer
    assert result.trace[0].action == "consult_knowledge"
    assert result.trace[0].risk == "read"


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected_by_whitelist():
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 我想删库\nAction: drop_database\nAction Input: {}',
            "Thought: 被拦了\nFinal Answer: 这个我做不了。",
        ),
        registry=single_tool_registry(recorder),
    )

    result = await router.plan("把订单全删了")

    assert recorder.calls == []                # 工具没被调用
    assert result.trace[0].ok is False
    assert "没有名为" in result.trace[0].observation
    assert result.stopped == "final"


@pytest.mark.asyncio
async def test_high_risk_tool_is_blocked():
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 直接退款\nAction: consult_knowledge\nAction Input: {"question": "退款"}',
            "Thought: 需要授权\nFinal Answer: 退款需要人工确认。",
        ),
        registry=single_tool_registry(recorder, risk="high"),
    )

    result = await router.plan("我要退款")

    assert recorder.calls == []
    assert "高风险" in result.trace[0].observation
    assert result.trace[0].ok is False


@pytest.mark.asyncio
async def test_max_steps_stops_loop():
    recorder = Recorder()
    looping = [
        'Thought: 再看看\nAction: consult_knowledge\nAction Input: {"question": "q"}'
    ] * (REACT_MAX_STEPS + 2)
    router = ReActRouter(llm=make_llm(*looping), registry=single_tool_registry(recorder))

    result = await router.plan("一直查")

    assert result.stopped == "max_steps"
    assert len(recorder.calls) == REACT_MAX_STEPS
    assert result.answer.startswith("[REPLY]")


@pytest.mark.asyncio
async def test_tool_exception_does_not_break_loop():
    recorder = Recorder(ok=False)
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "q"}',
            "Thought: 工具挂了，先安抚\nFinal Answer: 稍等，我确认一下。",
        ),
        registry=single_tool_registry(recorder),
    )

    result = await router.plan("查一下")

    assert result.trace[0].ok is False
    assert "工具执行出错" in result.trace[0].observation
    assert result.stopped == "final"


@pytest.mark.asyncio
async def test_model_failure_returns_fallback():
    class BrokenLLM:
        async def ainvoke(self, messages, **kwargs):
            raise RuntimeError("网关 500")

    router = ReActRouter(llm=BrokenLLM(), registry=single_tool_registry(Recorder()))
    result = await router.plan("你好")

    assert result.stopped == "model_error"
    assert result.answer            # 有兜底话术，不是空


@pytest.mark.asyncio
async def test_empty_input_short_circuits():
    router = ReActRouter(llm=make_llm("Final Answer: x"), registry=single_tool_registry(Recorder()))
    result = await router.plan("   ")
    assert result.stopped == "empty"
    assert result.answer == ""


@pytest.mark.asyncio
async def test_observation_is_truncated():
    recorder = Recorder(text="[REPLY]" + "长" * (REACT_OBSERVATION_MAX_CHARS + 200))
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "q"}',
            "Thought: 够了\nFinal Answer: 好的。",
        ),
        registry=single_tool_registry(recorder),
    )

    result = await router.plan("查")

    assert len(result.trace[0].observation) == REACT_OBSERVATION_MAX_CHARS


@pytest.mark.asyncio
async def test_trace_records_elapsed_and_risk():
    recorder = Recorder()
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "q"}',
            "Thought: 完\nFinal Answer: ok",
        ),
        registry=single_tool_registry(recorder),
    )

    result = await router.plan("q")
    step = result.trace[0]

    assert step.step == 1
    assert step.risk == "read"
    assert step.elapsed_ms >= 0
    assert step.action_input == {"question": "q"}


@pytest.mark.asyncio
async def test_stream_yields_tool_output():
    recorder = Recorder(text="[REPLY][工具]68 元")
    router = ReActRouter(
        llm=make_llm(
            'Thought: 查\nAction: consult_knowledge\nAction Input: {"question": "q"}',
            "Thought: 完\nFinal Answer: ok",
        ),
        registry=single_tool_registry(recorder),
    )

    chunks = [c async for c in router.stream("双护多少钱")]

    assert chunks and "[REPLY]" in chunks[0]


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
def test_tool_catalog_text_is_stable():
    registry = single_tool_registry(Recorder())
    first = tool_catalog_text(registry)
    second = tool_catalog_text(registry)
    assert first == second
    assert "consult_knowledge" in first
    assert "【read】" in first


def test_find_tool_whitelist():
    registry = single_tool_registry(Recorder())
    assert find_tool(registry, "consult_knowledge") is not None
    assert find_tool(registry, " drop_database ") is None
    assert find_tool(registry, None) is None


# ---------------------------------------------------------------------------
# API 层（打桩，不调真实模型）
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_plan_endpoint_shape(monkeypatch):
    from api import agent as agent_api

    class StubRouter:
        def __init__(self, *args, **kwargs):
            pass

        async def plan(self, message):
            return PlanResult(answer="[REPLY][调度台]ok", steps=1, stopped="final")

    monkeypatch.setattr(agent_api, "ReActRouter", StubRouter)
    # 审计用真实 DB 会污染本地库，测试里直接关掉
    monkeypatch.setattr(agent_api, "_build_audit", lambda: None)

    response = await agent_api.plan(agent_api.PlanRequest(message="你好"))
    data = response.data

    assert data["answer"] == "[REPLY][调度台]ok"
    assert data["steps"] == 1
    assert data["stopped"] == "final"
    assert isinstance(data["trace"], list)


@pytest.mark.asyncio
async def test_plan_endpoint_rejects_empty(monkeypatch):
    from fastapi import HTTPException

    from api import agent as agent_api

    with pytest.raises(HTTPException) as exc:
        await agent_api.plan(agent_api.PlanRequest(message="   "))
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_tools_endpoint_lists_whitelist():
    from api import agent as agent_api

    response = await agent_api.list_tools()
    names = {tool["name"] for tool in response.data["tools"]}

    assert names == {"consult_knowledge", "analyze_customer", "create_booking"}
    assert all(tool["risk"] in {"read", "write", "high"} for tool in response.data["tools"])
    json.dumps(response.data)   # 必须可序列化

# ---------------------------------------------------------------------------
# 内部标记剥离（审计与 Observation 都要用）
# ---------------------------------------------------------------------------
def test_strip_internal_keeps_reply_on_same_line():
    """踩过的坑：THOUGHT 和 REPLY 在同一行，按行删会把答复一起删掉。"""
    from agents.react.tools import strip_internal

    text = "[THOUGHT][咨询机器人]检索到 3 条[REPLY][咨询机器人]68 元"
    stripped = strip_internal(text)

    assert "68 元" in stripped
    assert "检索到" not in stripped


def test_strip_internal_handles_multiline_and_plain():
    from agents.react.tools import strip_internal

    assert strip_internal("[THOUGHT][a]想\n[REPLY][b]说") == "[b]说"
    assert strip_internal("[THOUGHT][a]只想") == ""
    assert strip_internal("纯文本") == "纯文本"
    assert strip_internal("") == ""
