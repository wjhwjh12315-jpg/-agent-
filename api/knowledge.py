"""知识库管理 API。"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from services.knowledge_service import get_knowledge_service

from .core.response_models import DataResponse, KnowledgeItem, KnowledgeSearchRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/knowledge", tags=["知识库"])


def _service():
    return get_knowledge_service()


@router.get("", response_model=DataResponse, summary="知识条目列表")
async def list_documents(include_inactive: bool = Query(False)):
    service = _service()
    if not service.initialized:
        await service.initialize()

    documents = service.get_all_documents(include_inactive)
    return DataResponse(
        message=f"共 {len(documents)} 条",
        data={
            "documents": documents,
            "categories": service.get_all_categories(),
            "count_by_category": service.count_by_category(),
            "embedding_ready": service.embedding_ready,
            "retrieval": service.retrieval_status(),
        },
    )


@router.post("/search", response_model=DataResponse, summary="检索知识库")
async def search(req: KnowledgeSearchRequest):
    service = _service()
    if not service.initialized:
        await service.initialize()
    results = await service.search(req.query, top_k=req.top_k, category=req.category)
    return DataResponse(message=f"命中 {len(results)} 条", data={"results": results})


@router.get("/{doc_id}", response_model=DataResponse, summary="知识详情")
async def get_document(doc_id: int):
    service = _service()
    doc = service.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    return DataResponse(message="ok", data=doc)


@router.post("", response_model=DataResponse, summary="新增知识")
async def add_document(item: KnowledgeItem):
    try:
        service = _service()
        if not service.initialized:
            await service.initialize()
        result = await service.add_document(
            content=item.content, category=item.category, keywords=item.keywords
        )
        warning = "" if result["embedded"] else "（未配置 embedding，本条暂时只能关键词命中）"
        return DataResponse(
            message=f"新增成功{warning}",
            data=result,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"新增失败: {exc}")


@router.put("/{doc_id}", response_model=DataResponse, summary="更新知识")
async def update_document(doc_id: int, item: KnowledgeItem):
    service = _service()
    ok = await service.update_document(
        doc_id, content=item.content, category=item.category, keywords=item.keywords
    )
    if not ok:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    return DataResponse(message="更新成功", data={"id": doc_id})


@router.delete("/{doc_id}", response_model=DataResponse, summary="删除知识（软删）")
async def delete_document(doc_id: int, soft: bool = Query(True)):
    service = _service()
    ok = await service.delete_document(doc_id, soft_delete=soft)
    if not ok:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    return DataResponse(message="删除成功", data={"id": doc_id})
