"""Web 页面路由。

* 页面：约局台、护航员、档期、订单、知识库、客户画像
* 聊天：/chat/stream 流式、/chat/reset 重置会话
* 会话与聊天记录由前端持久化到 localStorage，切页面不丢
"""

import logging

from fastapi import APIRouter, Cookie, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from api.chat_handler import ProcessUserInput_stream, session_manager
from config.time_config import time_config
from services.customer_behavior_service import CustomerBehaviorService
from services.escort_service import EscortService
from services.knowledge_service import get_knowledge_service
from services.order_service import OrderService

logger = logging.getLogger(__name__)
templates = Jinja2Templates(directory="web/templates")
router = APIRouter(tags=["Web 页面"])


class ChatPayload(BaseModel):
    message: str
    session_id: str | None = None


class ResetPayload(BaseModel):
    """重置会话只需要 session_id，不该强制带 message。"""

    session_id: str | None = None


def _page(request: Request, name: str, **context):
    return templates.TemplateResponse(request, name, context)


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@router.get("/", response_class=HTMLResponse, summary="首页（聊天 + 约局）")
async def index(request: Request):
    return _page(request, "index.html")


@router.get("/knowledge", response_class=HTMLResponse, summary="知识库管理")
async def knowledge_page(request: Request):
    try:
        service = get_knowledge_service()
        if not service.initialized:
            await service.initialize()
        return _page(
            request,
            "knowledge_management.html",
            documents=service.get_all_documents(),
            categories=service.get_all_categories(),
            embedding_ready=service.embedding_ready,
        )
    except Exception as exc:
        logger.error("知识库页面渲染失败: %s", exc)
        return _page(request, "knowledge_management.html", documents=[], categories=[], error=str(exc))


@router.get("/escorts", response_class=HTMLResponse, summary="护航员管理")
async def escorts_page(request: Request):
    try:
        return _page(request, "escort.html", escorts=EscortService().get_all())
    except Exception as exc:
        logger.error("护航员页面渲染失败: %s", exc)
        return _page(request, "escort.html", escorts=[], error=str(exc))


@router.get("/schedule", response_class=HTMLResponse, summary="护航员档期")
async def schedule_page(request: Request):
    try:
        return _page(
            request,
            "escort_schedule.html",
            board=EscortService().today_board(),
            current_date=time_config.current_date_str(),
        )
    except Exception as exc:
        logger.error("档期页面渲染失败: %s", exc)
        return _page(request, "escort_schedule.html", board=[], error=str(exc))


@router.get("/orders", response_class=HTMLResponse, summary="订单看板")
async def orders_page(request: Request):
    try:
        service = OrderService()
        return _page(
            request,
            "order_board.html",
            orders=service.list_orders(limit=50),
            summary=service.board_summary(),
        )
    except Exception as exc:
        logger.error("订单页面渲染失败: %s", exc)
        return _page(request, "order_board.html", orders=[], summary={}, error=str(exc))


@router.get("/customer", response_class=HTMLResponse, summary="客户画像")
async def customer_page(request: Request):
    try:
        service = CustomerBehaviorService()
        return _page(
            request,
            "customer_behavior.html",
            profile=service.analyze("default_customer"),
            behaviors=service.get_behaviors("default_customer")[:20],
        )
    except Exception as exc:
        logger.error("客户画像页面渲染失败: %s", exc)
        return _page(request, "customer_behavior.html", profile={}, behaviors=[], error=str(exc))


# ---------------------------------------------------------------------------
# 聊天
# ---------------------------------------------------------------------------
@router.post("/chat/stream", summary="流式聊天")
async def chat_stream(payload: ChatPayload, dse_session: str | None = Cookie(default=None)):
    """SSE 之前的简单方案：纯文本流，前端按 [THOUGHT]/[REPLY] 标签分段渲染。"""
    session_id = payload.session_id or dse_session

    async def token_generator():
        async for token in ProcessUserInput_stream(payload.message, session_id):
            yield token

    return StreamingResponse(token_generator(), media_type="text/plain; charset=utf-8")


@router.post("/chat", summary="非流式聊天（兼容）")
async def chat(payload: ChatPayload):
    async def token_generator():
        async for token in ProcessUserInput_stream(payload.message, payload.session_id):
            yield token

    return StreamingResponse(token_generator(), media_type="text/plain; charset=utf-8")


@router.post("/chat/reset", summary="重置会话")
async def reset_chat(payload: ResetPayload):
    from api.chat_handler import reset_session

    ok = reset_session(payload.session_id or "")
    return {"ok": ok, "message": "会话已重置" if ok else "会话不存在", **session_manager.stats()}
