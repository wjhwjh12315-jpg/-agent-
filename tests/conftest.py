"""测试夹具。

原则：**全部离线**。用 `FakeListChatModel` 提供确定性回答，
数据库用 tmp_path 下的独立 SQLite，互不污染。
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from db.db_router import DatabaseRouter
from services.escort_service import EscortService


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
