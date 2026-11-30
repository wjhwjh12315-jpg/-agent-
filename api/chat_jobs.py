"""对话后台任务 API。

为什么需要独立接口
-----------------
`/chat/stream` 把生成过程绑在 HTTP 响应上：客户切页面（整页重载）时浏览器取消请求，
服务端协程随之取消，回答生成到一半就没了，连"该不该建单"都可能中断。

这里把两件事拆开：

    POST /api/chat/ask          提交问题 → 立刻拿到 job_id（生成在后台跑）
    GET  /api/chat/jobs/{id}    轮询结果 → 文本随生成逐步变长，status 变 done 即结束

好处：
* 客户可以随便切页面，回来接着取结果
* 关掉标签页也不影响服务端把订单建完
* 前端仍是"逐段出现"的体验，只是多了个可恢复的句柄
"""

import logging

from fastapi import APIRouter, HTTPException

from api.chat_handler import get_job, job_registry, session_manager, start_job

from .core.response_models import ChatRequest, DataResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["对话"])


@router.post("/ask", response_model=DataResponse, summary="提交问题（后台生成）")
async def ask(req: ChatRequest):
    if not (req.message or "").strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    job = start_job(req.message, req.session_id)
    logger.info("后台任务 %s 已启动（session=%s）", job.job_id, job.session_id)

    return DataResponse(
        message="已受理",
        data={"job_id": job.job_id, "session_id": job.session_id},
    )


@router.get("/jobs/{job_id}", response_model=DataResponse, summary="查询回答进度")
async def job_status(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail="任务不存在或已过期（保留 15 分钟）"
        )
    return DataResponse(message=job.status, data=job.snapshot())


@router.get("/jobs", response_model=DataResponse, summary="任务统计")
async def job_stats():
    stats = dict(job_registry.stats())
    stats.update(session_manager.stats())
    return DataResponse(message="ok", data=stats)
