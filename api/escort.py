"""护航员与档期 API。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from config.time_config import time_config
from services.escort_service import EscortService

from .core.response_models import DataResponse

router = APIRouter(prefix="/api/escorts", tags=["护航员"])


def _service() -> EscortService:
    return EscortService()


@router.get("", response_model=DataResponse, summary="护航员列表")
async def list_escorts():
    escorts = _service().get_all()
    return DataResponse(message=f"共 {len(escorts)} 位", data={"escorts": escorts})


@router.get("/available", response_model=DataResponse, summary="查询某时段可接单的护航员")
async def available_escorts(
    start: Optional[str] = Query(None, description="开始时间 YYYY-MM-DD HH:MM，缺省为现在"),
    end: Optional[str] = Query(None, description="结束时间，缺省按 3 局估算"),
    mode: Optional[str] = Query(None),
    map_name: Optional[str] = Query(None),
    slots: int = Query(1, ge=1, le=10),
):
    service = _service()

    start_dt = time_config.parse_datetime(start) if start else time_config.now().replace(
        second=0, microsecond=0
    )
    if start_dt is None:
        raise HTTPException(status_code=400, detail="start 格式不对，应为 YYYY-MM-DD HH:MM")

    # 不传 end 时按一个典型时长（120 分钟）估算，够查"这个点谁在"
    end_dt = time_config.parse_datetime(end) if end else service.estimate_end_time(
        start_dt, 120
    )
    if end_dt is None:
        raise HTTPException(status_code=400, detail="end 格式不对，应为 YYYY-MM-DD HH:MM")

    escorts = service.get_available_escorts(
        start_dt, end_dt, mode=mode, map_name=map_name, slots=slots
    )
    return DataResponse(
        message=f"该时段 {len(escorts)} 位可接单",
        data={
            "start": time_config.format_datetime(start_dt),
            "end": time_config.format_datetime(end_dt),
            "escorts": escorts,
        },
    )


@router.get("/board/today", response_model=DataResponse, summary="今日档期看板")
async def today_board():
    return DataResponse(
        message=time_config.current_date_str(),
        data={"board": _service().today_board()},
    )


@router.get("/{escort_id}", response_model=DataResponse, summary="护航员详情")
async def get_escort(escort_id: int):
    escort = _service().get_by_id(escort_id)
    if not escort:
        raise HTTPException(status_code=404, detail="护航员不存在")
    return DataResponse(message="ok", data=escort)


@router.get("/{escort_id}/schedule", response_model=DataResponse, summary="护航员今日档期")
async def get_schedule(escort_id: int):
    service = _service()
    if not service.get_by_id(escort_id):
        raise HTTPException(status_code=404, detail="护航员不存在")
    rows = service.repo.get_availabilities_by_date(escort_id, time_config.today())
    data = [
        {
            "start": time_config.format_datetime(r["start_time"], "%H:%M"),
            "end": time_config.format_datetime(r["end_time"], "%H:%M"),
            "slots": r["slots"],
            "status": r["status"],
            "order_id": r["order_id"],
        }
        for r in rows
    ]
    return DataResponse(message=f"共 {len(data)} 段占用", data={"schedule": data})
