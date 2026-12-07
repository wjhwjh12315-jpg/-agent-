"""分层记忆测试：写入、三因子召回、滚动摘要、接口形状。"""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from services.memory_service import (
    RECENCY_HALF_LIFE_DAYS,
    SUMMARY_TRIGGER_RATIO,
    MemoryService,
)


@pytest.fixture()
def service(db):
    return MemoryService(db=db)


# ---------------------------------------------------------------------------
# 写入与召回
# ---------------------------------------------------------------------------
def test_remember_and_recall(service):
    service.remember("客户偏好女护航员，之前点过小满", importance=5)
    service.remember("客户说预算一般不超过 200 元", importance=3)

    items = service.recall("要个女护航员")

    assert items
    assert "女护航员" in items[0]["content"]
    assert items[0]["score"] > items[-1]["score"]


def test_recall_returns_three_factors(service):
    service.remember("客户不接受上号代打", importance=5)
    item = service.recall("上号")[0]

    assert set(item["factors"]) == {"semantic", "recency", "importance"}
    assert 0 <= item["score"] <= 1


def test_recall_respects_top_k(service):
    for index in range(8):
        service.remember(f"记忆条目 {index}", importance=3)
    assert len(service.recall("记忆", top_k=3)) == 3


def test_importance_breaks_ties(service):
    """语义完全相同时，重要度高的排前面。"""
    service.remember("客户要求安静打法", importance=5)
    service.remember("客户要求安静打法", importance=1)

    items = service.recall("安静打法")
    assert items[0]["importance"] == 5


def test_empty_memory_returns_empty(service):
    assert service.recall("随便") == []
    assert service.build_prompt_block("随便") == ""


def test_remember_rejects_blank(service):
    with pytest.raises(ValueError):
        service.remember("   ")


# ---------------------------------------------------------------------------
# 时效衰减
# ---------------------------------------------------------------------------
def test_recency_half_life():
    now = datetime(2026, 12, 7, 12, 0, 0)
    old = (now - timedelta(days=RECENCY_HALF_LIFE_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    fresh = now.strftime("%Y-%m-%d %H:%M:%S")

    assert MemoryService._recency_score(fresh, now) == pytest.approx(1.0, abs=1e-6)
    assert MemoryService._recency_score(old, now) == pytest.approx(0.5, abs=0.01)


def test_recency_handles_bad_timestamp():
    now = datetime(2026, 12, 7)
    assert MemoryService._recency_score(None, now) == 0.0
    assert MemoryService._recency_score("不是时间", now) == 0.0


# ---------------------------------------------------------------------------
# 提示词片段
# ---------------------------------------------------------------------------
def test_prompt_block_format(service):
    service.remember("客户点名要小满", kind="preference", importance=5)
    block = service.build_prompt_block("小满")

    assert "【长期记忆】" in block
    assert "客户点名要小满" in block
    assert "以当前为准" in block      # 明确告诉模型记忆可能过时


# ---------------------------------------------------------------------------
# 滚动摘要
# ---------------------------------------------------------------------------
def _turns(count: int):
    return [SimpleNamespace(content=f"第 {i} 轮：客户问价格") for i in range(count)]


def test_no_summary_below_threshold(service):
    trigger = int(20 * SUMMARY_TRIGGER_RATIO)
    assert service.maybe_summarize(_turns(trigger - 1)) is None


def test_summary_triggers_at_sixty_percent(service):
    trigger = int(20 * SUMMARY_TRIGGER_RATIO)
    result = service.maybe_summarize(_turns(trigger))

    assert result is not None
    assert result["compressed"] >= 1
    assert "此前聊过：" in result["summary"]

    # 摘要落成一条记忆，便于后续召回
    items = service.repo.list_by_customer("default_customer")
    assert any(item["kind"] == "summary" for item in items)


def test_summary_is_truncated(service):
    result = service.maybe_summarize(_turns(40))
    assert result is not None
    assert len(result["summary"]) <= 400


def test_empty_history_is_safe(service):
    assert service.maybe_summarize([]) is None


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def test_stats_shape(service):
    service.remember("一条事实")
    service.remember("一条摘要", kind="summary", importance=4)

    stats = service.stats()
    assert stats["total"] == 2
    assert stats["by_kind"]["summary"] == 1
    assert stats["weights"] == {"semantic": 0.6, "recency": 0.3, "importance": 0.1}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_api_remember_list_recall(monkeypatch, db):
    from api import memory as memory_api

    service = MemoryService(db=db)
    monkeypatch.setattr(memory_api, "_service", lambda: service)

    created = await memory_api.remember(
        memory_api.RememberRequest(content="客户喜欢双护", importance=5)
    )
    assert created.data["id"]

    listing = await memory_api.list_memory(customer_id=None, limit=10)
    assert listing.data["stats"]["total"] == 1

    recalled = await memory_api.recall(memory_api.RecallRequest(query="双护"))
    assert recalled.data["items"]


@pytest.mark.asyncio
async def test_api_rejects_blank(monkeypatch, db):
    from fastapi import HTTPException

    from api import memory as memory_api

    monkeypatch.setattr(memory_api, "_service", lambda: MemoryService(db=db))
    with pytest.raises(HTTPException) as exc:
        await memory_api.remember(memory_api.RememberRequest(content="  "))
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_api_delete_missing(monkeypatch, db):
    from fastapi import HTTPException

    from api import memory as memory_api

    monkeypatch.setattr(memory_api, "_service", lambda: MemoryService(db=db))
    with pytest.raises(HTTPException) as exc:
        await memory_api.forget(99999)
    assert exc.value.status_code == 404
