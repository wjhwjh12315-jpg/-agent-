"""API 路由注册。"""

from .agent import router as agent_router
from .chat_jobs import router as chat_jobs_router
from .consultation import router as consultation_router
from .customer_behavior import router as customer_behavior_router
from .customer_behavior import router_legacy as customer_behavior_legacy_router
from .dream import router as dream_router
from .escort import router as escort_router
from .knowledge import router as knowledge_router
from .memory import router as memory_router
from .order import router as order_router
from .task import router as task_router

# 注意：order 路由里有 `/{order_id}` 这类动态段，必须排在静态路径之后注册。
api_routers = [
    task_router,
    agent_router,
    consultation_router,
    chat_jobs_router,
    knowledge_router,
    memory_router,
    dream_router,
    escort_router,
    order_router,
    customer_behavior_router,
    customer_behavior_legacy_router,
]

__all__ = ["api_routers"]
