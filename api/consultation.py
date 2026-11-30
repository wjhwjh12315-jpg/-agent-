"""咨询 API。"""

from fastapi import APIRouter, HTTPException

from agents.consultant_agent import ConsultantAgent

from .core.response_models import ConsultationRequest, DataResponse

router = APIRouter(prefix="/api/consultation", tags=["咨询"])


@router.post("/ask", response_model=DataResponse, summary="提交咨询问题（非流式）")
async def ask(req: ConsultationRequest):
    """走 RAG：检索知识库后由模型回答（非流式）。"""
    try:
        agent = ConsultantAgent(customer_id=req.customer_id)
        answer = await agent.consult(req.question)
        return DataResponse(
            message="ok",
            data={"question": req.question, "answer": answer},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"咨询处理失败: {exc}")
