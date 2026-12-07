"""主管 Agent（ReAct 规划）。

对外只暴露两个口径：
* `/api/agent/plan`  —— 一次规划，返回答案 + 完整轨迹（便于审计与评测）
* `/api/agent/tools` —— 工具清单（白名单，供前端/运维查看，也防止"黑盒工具"）

为什么单独一个路由文件：它属于"编排层"能力，和下单、知识库这些业务接口不是一回事。
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agents.react import ReActRouter
from agents.react.tools import build_default_registry, tool_catalog_text
from api.core.response_models import DataResponse
from config.constants import REACT_MAX_STEPS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["主管 Agent"])


class PlanRequest(BaseModel):
    message: str
    max_steps: Optional[int] = None


@router.post("/plan", response_model=DataResponse, summary="ReAct 规划一次任务")
async def plan(req: PlanRequest):
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")

    try:
        supervisor = ReActRouter(max_steps=req.max_steps or REACT_MAX_STEPS)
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
