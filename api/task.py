"""任务分类 API。"""

from fastapi import APIRouter, HTTPException

from agents.task_classification.task_classifier import TaskClassifier
from config.model_provider import create_chat_model

from .core.response_models import ClassifyRequest, DataResponse

router = APIRouter(prefix="/api/task", tags=["任务分类"])


@router.post("/classify", response_model=DataResponse, summary="判断一句话属于哪类任务")
async def classify(req: ClassifyRequest):
    """纯分类，不触发下游 Agent。"""
    try:
        classifier = TaskClassifier(create_chat_model(temperature=0))
        category = await classifier.classify_task(req.text)
        return DataResponse(
            message="ok",
            data={
                "text": req.text,
                "category": category,
                "description": classifier.get_category_description(category),
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"分类失败: {exc}")
