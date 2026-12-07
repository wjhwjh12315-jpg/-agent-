"""AutoDream 接口：状态 / 触发 / 运行历史。"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from api.core.response_models import DataResponse
from config.settings import settings
from services.dream_service import DreamService

router = APIRouter(prefix="/api/dream", tags=["AutoDream"])


class RunRequest(BaseModel):
    customer_id: Optional[str] = None
    force: bool = False


def _service() -> DreamService:
    return DreamService()


def _customer(customer_id: Optional[str]) -> str:
    return customer_id or settings.default_customer_id


@router.get("/status", response_model=DataResponse, summary="沉淀条件状态")
async def status(customer_id: Optional[str] = None):
    customer = _customer(customer_id)
    service = _service()
    can_run, reason = service.should_run(customer)
    return DataResponse(
        message="可以沉淀" if can_run else reason,
        data={"can_run": can_run, "reason": reason, "state": service.state(customer)},
    )


@router.post("/run", response_model=DataResponse, summary="执行一次增量回放")
async def run(req: RunRequest):
    service = _service()
    result = service.run(_customer(req.customer_id), force=req.force)

    if result["status"] == "failed":
        raise HTTPException(status_code=500, detail=result.get("error") or "沉淀失败")

    return DataResponse(message=result["status"], data=result)


@router.get("/runs", response_model=DataResponse, summary="运行历史")
async def runs(
    customer_id: Optional[str] = None,
    limit: int = Query(20, ge=1, le=100),
):
    customer = _customer(customer_id)
    items = _service().history(customer, limit=limit)
    return DataResponse(
        message=f"共 {len(items)} 条",
        data={"customer_id": customer, "runs": items},
    )
