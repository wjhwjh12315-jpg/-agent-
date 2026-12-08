"""主管 Agent（ReAct 规划）接口。

对外三个口径：
* `POST /api/agent/plan`  —— 规划一次，返回答案 + 轨迹 + trace_id
* `GET  /api/agent/tools` —— 工具白名单（含风险等级与参数 schema）
* `GET  /api/agent/audit` —— 审计日志（按 trace_id 可复盘某一次规划）

为什么审计单独暴露一个查询接口：出问题时第一句话是"那一步到底调了什么"，
没有可查的入口，审计就只是一张没人看的表。
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from agents.react import ReActRouter
from agents.react.tools import build_default_registry, tool_catalog_text
from api.core.response_models import DataResponse
from config.constants import REACT_MAX_STEPS
from services.audit_service import AuditService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["主管 Agent"])


class PlanRequest(BaseModel):
    message: str
    max_steps: Optional[int] = None


def _build_audit() -> Optional[AuditService]:
    """构造审计服务。失败就降级为"不审计"，不能让规划请求挂掉。"""
    try:
        return AuditService()
    except Exception as exc:
        logger.warning("审计服务不可用（本次不记录）：%s", exc)
        return None


@router.post("/plan", response_model=DataResponse, summary="ReAct 规划一次任务")
async def plan(req: PlanRequest):
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")

    try:
        supervisor = ReActRouter(max_steps=req.max_steps or REACT_MAX_STEPS, audit=_build_audit())
        result = await supervisor.plan(message)
    except Exception as exc:
        logger.exception("ReAct 规划失败")
        raise HTTPException(status_code=500, detail=f"规划失败：{exc}") from exc

    return DataResponse(
        message=f"完成，共 {result.steps} 步（{result.stopped}）",
        data=result.to_dict(),
    )


@router.get("/tools", response_model=DataResponse, summary="工具白名单")
async def list_tools():
    registry = build_default_registry()
    return DataResponse(
        message=f"共 {len(registry)} 个工具",
        data={
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "risk": spec.risk,
                    "parameters": spec.parameters,
                }
                for spec in registry.values()
            ],
            "catalog": tool_catalog_text(registry),
        },
    )


@router.get("/audit", response_model=DataResponse, summary="工具调用审计日志")
async def list_audit(
    limit: int = Query(50, ge=1, le=500),
    trace_id: Optional[str] = Query(None, description="按一次规划的 trace_id 过滤"),
):
    service = _build_audit()
    if service is None:
        raise HTTPException(status_code=503, detail="审计服务不可用")

    logs = service.list_recent(limit=limit, trace_id=trace_id)
    return DataResponse(
        message=f"共 {len(logs)} 条" + (f"（trace_id={trace_id}）" if trace_id else ""),
        data={"logs": logs, "trace_id": trace_id},
    )


@router.get("/metrics", response_model=DataResponse, summary="Agent 运行指标")
async def metrics(limit: int = Query(2000, ge=1, le=10000)):
    """按 trace 聚合成功率 / P50 / P95 / token / 最大步数。

    数据来自 `audit_logs` 的真实记录，不是估算；没有跑过规划就返回 0。
    """
    service = _build_audit()
    if service is None:
        raise HTTPException(status_code=503, detail="审计服务不可用")

    payload = service.metrics(limit=limit)
    return DataResponse(
        message=(
            f"{payload['trace_count']} 次规划，成功率 {payload['success_rate']:.0%}，"
            f"P95 {payload['latency_ms']['p95']}ms"
        ),
        data=payload,
    )
