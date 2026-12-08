"""测试夹具。

原则：**全部离线**。用 `FakeListChatModel` 提供确定性回答，
数据库用 tmp_path 下的独立 SQLite，互不污染。
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from db.db_router import DatabaseRouter
from services.escort_service import EscortService


@pytest.fixture(autouse=True)
def _disable_rerank(monkeypatch):
    """测试默认关掉 CrossEncoder 重排。

    原因有两层：
    1. 装了 sentence-transformers 后，`RAG_RERANK=auto` 会让每次检索都加载并运行
       1.1GB 模型，测试从 40s 涨到 148s；
    2. 更糟的是**模型没缓存时它会去下载**——断网环境直接卡死十几分钟（实测踩过）。

    所以这里把「加载模型」这一步直接打成抛异常：`build_reranker` 本身就有降级，
    于是 auto → 不重排、cross → 词法重排，行为确定且零网络。
    需要验证重排逻辑的用例，自己构造 reranker 实例。
    """
    from services.retrieval import rerank as rerank_module
    from services.retrieval.config import reset_retrieval_config

    def _no_model(self, *args, **kwargs):
        raise RuntimeError("tests: CrossEncoder disabled (offline)")

    monkeypatch.setenv("RAG_RERANK", "off")
    monkeypatch.setattr(rerank_module.CrossEncoderReranker, "_load", _no_model, raising=False)
    reset_retrieval_config()
    yield
    reset_retrieval_config()


@pytest.fixture(autouse=True)
def _offline_models(monkeypatch):
    """测试**必须离线**：即使本机 .env 配了 Key，也不许真的调模型接口。

    为什么需要显式隔离：本地有 .env 时 `is_embedding_configured()` 为真，
    知识库初始化会为每条知识真发一次 embedding 请求。断网或 Key 失效时
    这些请求会走超时重试，整套测试从 2 分钟变成 10 分钟以上（曾实测卡死）。

    做法：把「是否配置」统一置假（各模块在导入时就绑定了函数名，所以要逐个 patch），
    并把 `embed_input` 打成抛 EmbeddingUnavailable —— 上层本来就有降级路径。
    需要真实模型的用例自己在用例里 monkeypatch 覆盖（后应用的 patch 生效）。
    """
    from services.text_embedding import EmbeddingUnavailable

    def _unavailable(*args, **kwargs):
        raise EmbeddingUnavailable("tests run offline")

    monkeypatch.setattr("config.model_provider.is_llm_configured", lambda: False, raising=False)
    monkeypatch.setattr("config.model_provider.is_embedding_configured", lambda: False, raising=False)
    monkeypatch.setattr("services.text_embedding.is_embedding_configured", lambda: False, raising=False)
    monkeypatch.setattr("services.text_embedding.embed_input", _unavailable, raising=False)
    # 注意：下面两个模块在**导入时**就绑定了 embed_input 这个名字，
    # 只 patch services.text_embedding 影响不到它们（踩过一次，测试仍然走网络变慢）。
    monkeypatch.setattr("services.knowledge_service.embed_input", _unavailable, raising=False)
    monkeypatch.setattr("services.escort_similarity.embed_input", _unavailable, raising=False)
    monkeypatch.setattr("services.knowledge_service.is_embedding_configured", lambda: False, raising=False)
    monkeypatch.setattr("agents.customer_behavior_agent.is_llm_configured", lambda: False, raising=False)
    monkeypatch.setattr("services.recommendation_service.is_llm_configured", lambda: False, raising=False)
    monkeypatch.setattr("api.chat_handler.is_llm_configured", lambda: False, raising=False)


@pytest.fixture()
def db(tmp_path):
    """独立的临时数据库。"""
    path = f"sqlite:///{tmp_path / 'test.db'}"
    router = DatabaseRouter(path)
    try:
        yield router
    finally:
        router.close()


@pytest.fixture()
def seeded_db(db):
    """已灌入 8 位种子护航员的数据库。"""
    EscortService(db).ensure_seed_data()
    return db


@pytest.fixture()
def escort_service(seeded_db):
    return EscortService(seeded_db)


@pytest.fixture()
def fake_llm():
    """返回构造 FakeListChatModel 的工厂。"""

    def _make(*responses: str):
        return FakeListChatModel(responses=list(responses) or ["ok"])

    return _make


@pytest.fixture()
def frozen_now(monkeypatch):
    """把"现在"冻结到指定时刻（默认明天 20:00，营业时段内）。

    涉及"现在/立刻开打"的用例必须冻结时间，否则会随真实时钟漂移
    （比如凌晨跑测试就落到营业时段外）。
    """
    from datetime import timedelta

    from config.time_config import TimeConfig, time_config as _tc

    def _freeze(hour: int = 20, minute: int = 0, day_offset: int = 1):
        base = (_tc.today() + timedelta(days=day_offset)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        monkeypatch.setattr(TimeConfig, "now", classmethod(lambda cls: base))
        return base

    return _freeze
