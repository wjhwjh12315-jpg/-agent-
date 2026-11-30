"""后台回答任务测试。

核心断言：**提交任务后，即使调用方立刻不再等待，生成也会跑完并留下结果。**
这正是"问一句就切到别的页面"的场景。
"""

import asyncio

import pytest

from api import chat_handler


class _FakeSession:
    def __init__(self, session_id: str = "s-test"):
        self.session_id = session_id
        self.touches = 0

    def touch(self) -> None:
        self.touches += 1


@pytest.fixture()
def patched(monkeypatch):
    session = _FakeSession()
    monkeypatch.setattr(chat_handler.session_manager, "get_or_create", lambda sid=None: session)

    async def fake_stream(message, session_id=None):
        yield "[THOUGHT][调度台]收到问题，开始处理。"
        await asyncio.sleep(0.01)
        yield "[THOUGHT][约局机器人]正在匹配护航员。"
        await asyncio.sleep(0.01)
        yield "[REPLY][约局机器人]订单已创建：DE-TEST。"

    monkeypatch.setattr(chat_handler, "ProcessUserInput_stream", fake_stream)
    return session


@pytest.mark.asyncio
async def test_job_completes_without_polling(patched):
    job = chat_handler.start_job("今晚九点，烽火地带，三局")

    assert job.job_id
    assert patched.touches == 1          # 提交时刷新过会话活跃时间

    # 关键：这里不轮询、不等待返回值，只让出事件循环 —— 模拟客户切走了页面
    await asyncio.sleep(0.1)

    finished = chat_handler.get_job(job.job_id)
    assert finished is not None
    assert finished.status == "done"
    assert "订单已创建：DE-TEST" in finished.text


@pytest.mark.asyncio
async def test_job_text_accumulates_progressively(patched):
    job = chat_handler.start_job("你好")

    await asyncio.sleep(0.002)
    early = job.text                      # 可能只拿到第一段
    await asyncio.sleep(0.1)
    late = job.text

    assert len(late) >= len(early)
    assert "THOUGHT" in late


@pytest.mark.asyncio
async def test_job_snapshot_shape(patched):
    job = chat_handler.start_job("你好")
    await asyncio.sleep(0.1)

    snap = job.snapshot()
    assert set(snap) == {"job_id", "session_id", "status", "text", "error"}
    assert snap["session_id"] == "s-test"


@pytest.mark.asyncio
async def test_job_error_is_captured(monkeypatch):
    monkeypatch.setattr(chat_handler.session_manager, "get_or_create", lambda sid=None: _FakeSession())

    async def boom(message, session_id=None):
        yield "[THOUGHT][调度台]开始"
        raise RuntimeError("模型挂了")

    monkeypatch.setattr(chat_handler, "ProcessUserInput_stream", boom)

    job = chat_handler.start_job("你好")
    await asyncio.sleep(0.05)

    assert job.status == "error"
    assert "模型挂了" in job.error


def test_unknown_job_returns_none():
    assert chat_handler.get_job("does-not-exist") is None


def test_registry_eviction_respects_capacity(monkeypatch):
    registry = chat_handler.ChatJobRegistry(ttl=999, max_jobs=2)

    def make(job_id):
        job = chat_handler.ChatJob(job_id=job_id, session_id="s")
        registry.add(job)
        return job

    make("a")
    make("b")
    make("c")            # 触发淘汰最旧的

    assert registry.get("a") is None
    assert registry.get("c") is not None
