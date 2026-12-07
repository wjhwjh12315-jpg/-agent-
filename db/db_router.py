"""数据库路由器：统一的数据访问入口。

Service 层只依赖这一层，不直接接触 Session 或模型。
默认返回**进程内单例**：每处都新建 engine 会在并发下把 SQLite 锁满。
需要隔离时（测试、多库）显式传 db_path。
"""

from __future__ import annotations

import threading
from typing import Optional

from db.repositories import (
    AuditRepository,
    CustomerRepository,
    DreamRepository,
    EscortRepository,
    KnowledgeRepository,
    MemoryRepository,
    OrderRepository,
)

from .base import SessionManager


class DatabaseRouter:
    """数据库路由器。"""

    def __init__(self, db_path: str | None = None):
        self.session_manager = SessionManager(db_path)
        self._escorts = EscortRepository(self.session_manager)
        self._orders = OrderRepository(self.session_manager)
        self._knowledge = KnowledgeRepository(self.session_manager)
        self._customers = CustomerRepository(self.session_manager)
        self._audit = AuditRepository(self.session_manager)
        self._memory = MemoryRepository(self.session_manager)
        self._dream = DreamRepository(self.session_manager)

    @property
    def escorts(self) -> EscortRepository:
        return self._escorts

    @property
    def orders(self) -> OrderRepository:
        return self._orders

    @property
    def knowledge(self) -> KnowledgeRepository:
        return self._knowledge

    @property
    def customers(self) -> CustomerRepository:
        return self._customers

    @property
    def audit(self) -> AuditRepository:
        return self._audit

    @property
    def memory(self) -> MemoryRepository:
        return self._memory

    @property
    def dream(self) -> DreamRepository:
        return self._dream

    def close(self) -> None:
        self.session_manager.close()


_default_router: Optional[DatabaseRouter] = None
_router_lock = threading.Lock()


def get_database_router() -> DatabaseRouter:
    """进程内共享的默认路由器。"""
    global _default_router
    if _default_router is None:
        with _router_lock:
            if _default_router is None:
                _default_router = DatabaseRouter()
    return _default_router


def reset_database_router() -> None:
    """测试用：丢弃单例并关闭连接。"""
    global _default_router
    with _router_lock:
        if _default_router is not None:
            _default_router.close()
        _default_router = None


def resolve_db(db: Optional[DatabaseRouter] = None, db_path: Optional[str] = None) -> DatabaseRouter:
    """Service 层统一的连接解析：显式传入优先，其次路径，最后单例。"""
    if db is not None:
        return db
    if db_path:
        return DatabaseRouter(db_path)
    return get_database_router()
