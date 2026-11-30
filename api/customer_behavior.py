"""客户画像与召回 API。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from agents.customer_behavior_agent import CustomerBehaviorAgent
from config.settings import settings

from .core.response_models import DataResponse, RecallRequest

router = APIRouter(prefix="/api/customer", tags=["客户画像"])

# 兼容旧前端路径
router_legacy = APIRouter(prefix="/api/customer_behavior", tags=["客户画像"])


@router.get("/profile", response_model=DataResponse, summary="客户画像")
async def get_profile(customer_id: Optional[str] = Query(None)):
    cid = customer_id or settings.default_customer_id
    try:
        agent = CustomerBehaviorAgent(customer_id=cid)
        return DataResponse(
            message="ok",
            data={
                "customer_id": cid,
                "profile": agent.get_profile(),
                "preferences": agent.get_preferences(),
                "statistics": agent.get_statistics(),
                "behaviors": agent.get_behaviors(limit=10),
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取画像失败: {exc}")


@router.get("/recall/candidates", response_model=DataResponse, summary="召回候选（不调用 LLM）")
async def recall_candidates(customer_id: Optional[str] = Query(None)):
    cid = customer_id or settings.default_customer_id
    agent = CustomerBehaviorAgent(customer_id=cid)
    candidates = agent.build_recall_candidates()
    return DataResponse(message=f"共 {len(candidates)} 条", data={"candidates": candidates})


@router.post("/recall", response_model=DataResponse, summary="生成召回消息")
async def generate_recall(req: RecallRequest):
    agent = CustomerBehaviorAgent(customer_id=req.customer_id)
    result = await agent.generate_recall()
    return DataResponse(message=("已生成" if result["has_message"] else result["reason"]), data=result)


@router.post("/recall/{recommendation_id}/sent", response_model=DataResponse, summary="标记已发送")
async def mark_sent(recommendation_id: int):
    agent = CustomerBehaviorAgent()
    ok = agent.mark_sent(recommendation_id)
    if not ok:
        raise HTTPException(status_code=404, detail="推荐记录不存在")
    return DataResponse(message="已标记")


# 兼容旧路径
@router_legacy.get("/dashboard_data", response_model=DataResponse)
async def legacy_dashboard(customer_id: Optional[str] = Query(None)):
    return await get_profile(customer_id)
