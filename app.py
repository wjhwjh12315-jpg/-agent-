"""FastAPI 应用入口。

启动时按「护航员 → 知识库 → 召回调度」顺序初始化，任何一步失败都只降级、
不阻断启动；同时提供 /healthz 便于探活。
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api import api_routers
from api.core.exceptions import (
    BusinessException,
    api_exception_handler,
    general_exception_handler,
)
from config.model_provider import is_embedding_configured, is_llm_configured
from config.settings import settings
from services.escort_service import EscortService
from services.knowledge_service import get_knowledge_service
from services.recommendation_service import RecommendationService
from services.telemetry import setup_telemetry
from web import router as web_router

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def initialize_system() -> dict:
    """启动初始化。任何一步失败都只降级，不阻断启动。"""
    status = {"escorts": 0, "knowledge_index": False, "scheduler": False}

    # 1. 护航员种子数据
    try:
        status["escorts"] = EscortService().ensure_seed_data()
        logger.info("护航员就绪（新增 %s 位）", status["escorts"])
    except Exception as exc:
        logger.error("护航员初始化失败: %s", exc)

    # 2. 知识库
    try:
        knowledge = get_knowledge_service()
        status["knowledge_index"] = await knowledge.initialize()
        if status["knowledge_index"]:
            logger.info("知识库 %s 条，向量索引就绪", knowledge.count())
        else:
            logger.warning(
                "知识库 %s 条，向量索引不可用（检索将退化为关键词匹配）", knowledge.count()
            )
    except Exception as exc:
        logger.error("知识库初始化失败: %s", exc)

    # 3. 定时召回（没有 LLM 也能用模板文案）
    try:
        status["scheduler"] = RecommendationService().start_scheduler()
    except Exception as exc:
        logger.warning("召回调度器启动失败: %s", exc)

    # 4. 预热重排模型：冷加载 10~15 秒，放后台线程，别让第一个客户等
    try:
        import threading

        def _warm() -> None:
            try:
                name = knowledge.warm_reranker()
                logger.info("重排器预热完成：%s", name)
            except Exception as exc:  # pragma: no cover - 预热失败只降级
                logger.warning("重排器预热失败（检索将跳过重排）：%s", exc)

        threading.Thread(target=_warm, name="warm-reranker", daemon=True).start()
    except Exception as exc:
        logger.warning("重排器预热线程启动失败: %s", exc)

    if not is_llm_configured():
        logger.warning(
            "未检测到 LLM 配置：咨询与约局解析将不可用，请在 .env 中填写 LLM_API_KEY"
        )
    if not is_embedding_configured():
        logger.warning("未检测到 Embedding 配置：知识检索退化为关键词匹配")

    return status


def create_app() -> FastAPI:
    # 可观测性：未设置 OTEL_ENABLED 时是空操作
    setup_telemetry()

    app = FastAPI(
        title="Delta Escort AI Agent",
        description=(
            "面向《三角洲行动》护航工作室的智能约局与咨询系统："
            "任务分类、RAG 套餐咨询、护航员匹配、可解释报价、订单状态机、客户画像与召回"
        ),
        version=settings.version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 生产环境请收紧
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_exception_handler(BusinessException, api_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)

    for router in api_routers:
        app.include_router(router)
    app.include_router(web_router)

    app.mount("/static", StaticFiles(directory="web/static"), name="static")

    @app.on_event("startup")
    async def _startup():
        app.state.init_status = await initialize_system()

    @app.get("/healthz", tags=["运维"], summary="健康检查")
    async def healthz():
        knowledge = get_knowledge_service()
        return {
            "status": "ok",
            "version": settings.version,
            "llm_configured": is_llm_configured(),
            "embedding_configured": is_embedding_configured(),
            "knowledge_documents": knowledge.count(),
            "embedding_index_ready": knowledge.embedding_ready,
            # 检索链路：稠密 / 稀疏 / 重排 各自是否就绪
            "retrieval": knowledge.retrieval_status(),
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
