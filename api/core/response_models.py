"""API 请求 / 响应模型。"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from config.time_config import time_config


def _now() -> datetime:
    return time_config.now()


class BaseResponse(BaseModel):
    """基础响应。

    注意：`timestamp` 必须用 default_factory。写成 `= time_config.now()`
    会在类定义时求值一次，之后所有响应都返回同一个导入时间。
    """

    message: str = "ok"
    timestamp: datetime = Field(default_factory=_now)


class DataResponse(BaseResponse):
    data: Any = None


# ---------------------------------------------------------------------------
# 聊天 / 分类
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    text: str
    category: str
    description: str


# ---------------------------------------------------------------------------
# 订单
# ---------------------------------------------------------------------------
class QuoteRequest(BaseModel):
    """按保底收益报价（全面战场则用 rounds）。"""

    package: str = "新客特惠累计单"
    target_w: Optional[float] = None  # 保底收益目标；固定档套餐可不传
    platform: str = "手游"           # 手游 / PC
    escort_count: int = 1           # 1=单护 2=双护
    rounds: int = 3                 # 仅排位冲段使用
    mode: Optional[str] = None
    slots: int = 1


class OrderCreateRequest(BaseModel):
    customer_id: str = "default_customer"
    mode: str
    package: Optional[str] = None
    map_name: Optional[str] = None
    rounds: int = 3
    target_w: Optional[float] = None
    platform: str = "手游"
    start_time: str  # "YYYY-MM-DD HH:MM"
    escort_id: Optional[int] = None
    escort_ids: Optional[List[int]] = None
    escort_name: Optional[str] = None
    slots: int = 1
    remark: str = ""
    session_id: str = ""

    # 合规
    customer_age: Optional[int] = None
    wants_account_share: bool = False
    risk_ack: bool = False


class RescheduleRequest(BaseModel):
    order_id: int
    new_start: str


class OrderActionRequest(BaseModel):
    reason: str = ""


class CompensateRequest(BaseModel):
    order_id: int
    compensate_rounds: int = 1


# ---------------------------------------------------------------------------
# 知识库
# ---------------------------------------------------------------------------
class KnowledgeItem(BaseModel):
    content: str
    category: str = "套餐与价格"
    keywords: List[str] = Field(default_factory=list)


class KnowledgeSearchRequest(BaseModel):
    query: str
    top_k: int = 3
    category: Optional[str] = None


# ---------------------------------------------------------------------------
# 咨询
# ---------------------------------------------------------------------------
class ConsultationRequest(BaseModel):
    question: str
    customer_id: str = "default_customer"


# ---------------------------------------------------------------------------
# 客户行为
# ---------------------------------------------------------------------------
class RecallRequest(BaseModel):
    customer_id: str = "default_customer"


class RecallResponse(BaseModel):
    customer_id: str
    has_message: bool
    type: Optional[str] = None
    message: str = ""


class ProfileResponse(BaseModel):
    customer_id: str
    profile: Dict[str, Any] = Field(default_factory=dict)
    preferences: Dict[str, Any] = Field(default_factory=dict)
    statistics: Dict[str, Any] = Field(default_factory=dict)
