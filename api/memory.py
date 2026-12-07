"""长期记忆接口：写入 / 召回 / 列表。

分层记忆的"长期"层走这里；短期（会话窗口）与滚动摘要在 chat_handler 里完成。
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from api.core.response_models import DataResponse
from config.settings import settings
from services.memory_service import DEFAULT_TOP_K, MemoryService

router = APIRouter(prefix="/api/memory", tags=["长期记忆"])


class RememberRequest(BaseModel):
    content: str
    kind: str = "fact"          # fact / preference / event
    importance: int = 3
    customer_id: Optional[str] = None
    session_id: str = ""


class RecallRequest(BaseModel):
    query: str
    top_k: int = DEFAULT_TOP_K
    customer_id: Optional[str] = None


def _service() -> MemoryService:
    return MemoryService()


def _customer(customer_id: Optional[str]) -> str:
    return customer_id or settings.default_customer_id


@router.get("", response_model=DataResponse, summary="记忆列表与统计")
async def list_memory(
    customer_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
):
    service = _service()
    customer = _customer(customer_id)
    items = service.repo.list_by_customer(customer, limit=limit)
    return DataResponse(
        message=f"共 {len(items)} 条",
        data={
            "customer_id": customer,
            "items": items,
            "stats": service.stats(customer),
        },
    )


@router.post("", response_model=DataResponse, summary="写入一条记忆")
async def remember(req: RememberRequest):
    content = (req.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="content 不能为空")

    try:
        item_id = _service().remember(
            content=content,
            customer_id=_customer(req.customer_id),
            kind=req.kind,
            importance=req.importance,
            session_id=req.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DataResponse(message="已记住", data={"id": item_id, "content": content})


@router.post("/recall", response_model=DataResponse, summary="按三因子召回")
async def recall(req: RecallRequest):
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    items = _service().recall(query, _customer(req.customer_id), top_k=req.top_k)
    return DataResponse(
        message=f"召回 {len(items)} 条",
        data={"query": query, "items": items},
    )


@router.delete("/{item_id}", response_model=DataResponse, summary="删除一条记忆")
async def forget(item_id: int):
    if not _service().repo.delete(item_id):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return DataResponse(message="已删除", data={"id": item_id})
