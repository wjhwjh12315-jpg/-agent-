"""API 异常处理。"""

import logging

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class BusinessException(HTTPException):
    """业务异常：可直接展示给调用方。"""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(status_code=status_code, detail=message)


async def api_exception_handler(request: Request, exc: BusinessException):
    logger.warning("业务异常 [%s] %s", request.url.path, exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


async def general_exception_handler(request: Request, exc: Exception):
    import traceback

    logger.error(
        "未处理异常 [%s] %s\n%s", request.url.path, exc, traceback.format_exc()
    )
    return JSONResponse(status_code=500, content={"error": "服务器内部错误"})
