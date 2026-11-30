"""订单 API：报价、下单、状态流转、改约、售后。"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from config.constants import ORDER_STATUS_LABELS, OrderStatus
from config.time_config import time_config
from services.order_service import OrderRequest, OrderService
from services.quote_service import QuoteService

from .core.response_models import (
    CompensateRequest,
    DataResponse,
    OrderCreateRequest,
    OrderActionRequest,
    QuoteRequest,
    RescheduleRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/orders", tags=["约局订单"])


def _service() -> OrderService:
    return OrderService()


# ---------------------------------------------------------------------------
# 报价
# ---------------------------------------------------------------------------
@router.post("/quote", response_model=DataResponse, summary="试算报价")
async def quote(req: QuoteRequest):
    """只算价不落单，用于前端"试算"与客服报价。"""
    try:
        service = QuoteService()
        result = service.quote(
            package=req.package,
            target_w=req.target_w,
            platform=req.platform,
            escort_count=req.escort_count,
            slots=req.slots,
            mode=req.mode,
            rounds=req.rounds,
        )
        return DataResponse(
            message="报价完成",
            data={"snapshot": result.to_snapshot(), "explain": result.explain()},
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"报价失败: {exc}")


# ---------------------------------------------------------------------------
# 下单
# ---------------------------------------------------------------------------
@router.post("", response_model=DataResponse, summary="创建订单")
async def create_order(req: OrderCreateRequest):
    start_time = time_config.parse_datetime(req.start_time)
    if start_time is None:
        raise HTTPException(
            status_code=400, detail="开局时间格式不对，应为 YYYY-MM-DD HH:MM"
        )

    request = OrderRequest(
        customer_id=req.customer_id,
        mode=req.mode,
        package=req.package,
        map_name=req.map_name,
        rounds=req.rounds,
        target_w=req.target_w,
        platform=req.platform,
        start_time=start_time,
        escort_id=req.escort_id,
        escort_ids=req.escort_ids or [],
        escort_name=req.escort_name,
        slots=req.slots,
        remark=req.remark,
        session_id=req.session_id,
        customer_age=req.customer_age,
        wants_account_share=req.wants_account_share,
        risk_ack=req.risk_ack,
    )

    result = _service().create_order(request)
    if not result.ok:
        return DataResponse(
            message=result.message,
            data={
                "ok": False,
                "guard": result.guard,
                "alternatives": [
                    {"id": e["id"], "name": e["name"], "tier": e.get("tier")}
                    for e in result.alternatives
                ],
            },
        )

    return DataResponse(
        message=result.message,
        data={"ok": True, "order": _serialize(result.order), "quote": result.quote},
    )


# ---------------------------------------------------------------------------
# 查询
# ---------------------------------------------------------------------------
@router.get("/summary", response_model=DataResponse, summary="订单看板统计")
async def summary():
    return DataResponse(message="ok", data=_service().board_summary())


@router.get("", response_model=DataResponse, summary="订单列表")
async def list_orders(
    status: Optional[str] = Query(None),
    customer_id: Optional[str] = Query(None),
    escort_id: Optional[int] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    if status and status not in {s.value for s in OrderStatus}:
        raise HTTPException(status_code=400, detail=f"未知订单状态: {status}")
    rows = _service().list_orders(status, customer_id, escort_id, limit)
    return DataResponse(
        message=f"共 {len(rows)} 条",
        data={"orders": [_serialize(r) for r in rows], "status_labels": ORDER_STATUS_LABELS},
    )


@router.get("/{order_id}", response_model=DataResponse, summary="订单详情")
async def get_order(order_id: int):
    order = _service().get_order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="订单不存在")
    return DataResponse(message="ok", data=_serialize(order))


# ---------------------------------------------------------------------------
# 状态流转
# ---------------------------------------------------------------------------
@router.post("/{order_id}/dispatch", response_model=DataResponse, summary="确认定金并派单")
async def dispatch(order_id: int):
    return _wrap(_service().dispatch(order_id))


@router.post("/{order_id}/start", response_model=DataResponse, summary="标记开局")
async def start(order_id: int):
    return _wrap(_service().start(order_id))


@router.post("/{order_id}/complete", response_model=DataResponse, summary="标记完成")
async def complete(order_id: int):
    return _wrap(_service().complete(order_id))


@router.post("/{order_id}/cancel", response_model=DataResponse, summary="取消订单")
async def cancel(order_id: int, body: OrderActionRequest | None = None):
    return _wrap(_service().cancel(order_id, (body.reason if body else "")))


@router.post("/{order_id}/aftersale", response_model=DataResponse, summary="转售后")
async def aftersale(order_id: int):
    return _wrap(_service().mark_aftersale(order_id))


@router.post("/aftersale/resolve", response_model=DataResponse, summary="售后结案")
async def resolve_aftersale(req: CompensateRequest):
    return _wrap(_service().resolve_aftersale(req.order_id, req.compensate_rounds))


# ---------------------------------------------------------------------------
# 改约
# ---------------------------------------------------------------------------
@router.post("/reschedule", response_model=DataResponse, summary="改约")
async def reschedule(req: RescheduleRequest):
    new_start = time_config.parse_datetime(req.new_start)
    if new_start is None:
        raise HTTPException(status_code=400, detail="新时间格式不对，应为 YYYY-MM-DD HH:MM")
    return _wrap(_service().reschedule(req.order_id, new_start))


# ---------------------------------------------------------------------------
def _wrap(result: dict) -> DataResponse:
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("message", "操作失败"))
    return DataResponse(message=result.get("message", "ok"), data=_serialize(result.get("order")))


def _serialize(order: Optional[dict]) -> Optional[dict]:
    """把 datetime 转成可 JSON 化的字符串。"""
    if not order:
        return None
    data = dict(order)
    for key in ("start_time", "end_time", "created_at", "updated_at"):
        if data.get(key) is not None:
            data[key] = time_config.format_datetime(data[key], "%Y-%m-%d %H:%M")
    return data
