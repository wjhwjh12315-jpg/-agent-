"""数据库模块。

包含：数据模型、Repository（数据访问对象）、数据库路由器、会话管理。
"""

from .db_router import DatabaseRouter, get_database_router, reset_database_router
from .models import (
    Base,
    CustomerBehavior,
    CustomerPreference,
    CustomerRecommendation,
    Escort,
    EscortAvailability,
    KnowledgeDocument,
    Order,
)
from .repositories import (
    CustomerRepository,
    EscortRepository,
    KnowledgeRepository,
    OrderRepository,
)
from .base import SessionManager

__all__ = [
    "DatabaseRouter",
    "get_database_router",
    "reset_database_router",
    "SessionManager",
    "EscortRepository",
    "OrderRepository",
    "KnowledgeRepository",
    "CustomerRepository",
    "Base",
    "Escort",
    "EscortAvailability",
    "Order",
    "KnowledgeDocument",
    "CustomerBehavior",
    "CustomerPreference",
    "CustomerRecommendation",
]
