"""知识库测试：种子数据、混合检索、增删改触发索引重建。

这些测试强制关闭 embedding（monkeypatch），所以走的是「只有稀疏检索」的分支——
这正好也是线上没有 Embedding 凭据时的真实路径。
"""

import pytest

from services.knowledge_service import KnowledgeService


@pytest.fixture()
def service(db, monkeypatch):
    # 无论本机是否配了 Key，都走无向量分支
    monkeypatch.setattr("services.knowledge_service.is_embedding_configured", lambda: False)
    return KnowledgeService(db=db)


@pytest.mark.asyncio
async def test_seed_defaults(service):
    ready = await service.initialize()
    assert ready is False            # 没有 embedding，索引不可用
    assert service.initialized is True
    assert service.count() >= 20     # 套餐/规则/攻略/风险/营业 五类种子
    assert "套餐与价格" in service.get_all_categories()


@pytest.mark.asyncio
async def test_sparse_only_search(service):
    """没有向量时，BM25 单独也能命中。"""
    await service.initialize()
    results = await service.search("保底撤离多少钱一局")
    assert results
    assert all("sparse" in r["match"] for r in results)
    assert any(r["category"] == "套餐与价格" for r in results)
    # 检索轨迹要能说清「每一路排第几」
    assert results[0]["retrieval"]["sparse_rank"] is not None
    assert results[0]["retrieval"]["dense_rank"] is None


@pytest.mark.asyncio
async def test_keyword_search_hits_risk_topic(service):
    await service.initialize()
    results = await service.search("上号代打会不会封号")
    assert results
    assert any("风险" in r["category"] or "封号" in r["content"] for r in results)


@pytest.mark.asyncio
async def test_search_miss_returns_empty(service):
    await service.initialize()
    assert await service.search("量子力学波函数") == []


@pytest.mark.asyncio
async def test_add_document(service):
    await service.initialize()
    before = service.count()

    result = await service.add_document(
        content="周末档期比较紧张，建议提前一天预约。",
        category="服务规则",
        keywords=["周末", "预约", "排队"],
    )
    assert result["id"]
    assert service.count() == before + 1
    assert service._index_dirty is True


@pytest.mark.asyncio
async def test_update_document(service):
    await service.initialize()
    doc_id = service.get_all_documents()[0]["id"]

    ok = await service.update_document(doc_id, content="改过的内容", category="服务规则")
    assert ok
    assert service.get_document(doc_id)["content"] == "改过的内容"
    assert service._index_dirty is True


@pytest.mark.asyncio
async def test_soft_delete_hides_document(service):
    await service.initialize()
    before = service.count()
    doc_id = service.get_all_documents()[0]["id"]

    assert await service.delete_document(doc_id, soft_delete=True)
    assert service.count() == before - 1
    # 物理记录还在，只是 is_active=0
    assert service.get_document(doc_id)["is_active"] is False


@pytest.mark.asyncio
async def test_update_missing_document_returns_false(service):
    await service.initialize()
    assert await service.update_document(999999, content="x") is False
