"""SQLAlchemy 数据模型。

设计要点
--------
1. 一个订单可以有 1~2 位护航员（单护 / 双护），`escort_ids` 存全部，
   `escort_names` 冗余存名字，保证历史订单可读。
2. 护航员是一车多座的：同一时段允许重叠，只要「已占席位 + 本单席位」
   不超过 `concurrent_limit`。可用性是**时段 × 席位**双维，不是简单的不重叠。
3. 烽火地带按保底收益（`target_w`）计价；全面战场不支持自助报价（人工给方案）。
4. 时间统一用北京时间 naive 值落库，读出来再还原成带时区。
"""

from datetime import datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, relationship

from config.time_config import time_config

Base = declarative_base()


def _now() -> datetime:
    """落库时间：北京时间 naive（保证写入与读出完全一致）。"""
    return time_config.now_naive()


# ---------------------------------------------------------------------------
# 供给：护航员
# ---------------------------------------------------------------------------
class Escort(Base):
    """护航员（打手 / 带飞手 / 陪练师）"""

    __tablename__ = "escorts"

    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True, nullable=False)          # 对外称呼 / 代号
    nickname = Column(String, nullable=True)                    # 常用昵称
    gender = Column(String, nullable=True, default="男")         # 男 / 女，客户可指定
    modes = Column(JSON, nullable=True)                         # ["烽火地带", "全面战场"]
    maps = Column(JSON, nullable=True)                          # 擅长地图
    rank_tier = Column(String, nullable=True)                   # 段位，如"传奇"
    play_style = Column(String, nullable=True)                  # 稳健 / 刚枪 / 指挥
    tier = Column(String, nullable=False, default="普通")        # 普通 / 精英 / 明星
    accepts_account_share = Column(Integer, default=0)          # 是否接受上号代打
    concurrent_limit = Column(Integer, default=2)               # 一车最多带几个老板
    rating = Column(Float, default=5.0)                         # 口碑评分
    status = Column(String, nullable=False, default="online")   # online/busy/offline
    bio = Column(Text, nullable=True)                           # 简介（用于语义匹配）
    created_at = Column(DateTime, default=_now)

    availabilities = relationship(
        "EscortAvailability",
        back_populates="escort",
        cascade="all, delete-orphan",
    )
    orders = relationship("Order", back_populates="escort")


# ---------------------------------------------------------------------------
# 供给：档期占用
# ---------------------------------------------------------------------------
class EscortAvailability(Base):
    """护航员档期占用行。

    一个订单在它覆盖的时间段内占若干席位（`slots`）。
    是否可接单 = 该时段所有重叠行席位之和 + 本单席位 <= escort.concurrent_limit。
    """

    __tablename__ = "escort_availabilities"

    id = Column(Integer, primary_key=True)
    escort_id = Column(Integer, ForeignKey("escorts.id"), nullable=False, index=True)
    start_time = Column(DateTime, nullable=False, index=True)
    end_time = Column(DateTime, nullable=False, index=True)
    status = Column(String, nullable=False, default="busy")  # busy / hold
    slots = Column(Integer, nullable=False, default=1)
    # 一个订单可能占多行：双护时两位护航员各占一段档期
    order_id = Column(Integer, ForeignKey("orders.id"), nullable=True, index=True)
    created_at = Column(DateTime, default=_now)

    escort = relationship("Escort", back_populates="availabilities")


# ---------------------------------------------------------------------------
# 交易：约局订单
# ---------------------------------------------------------------------------
class Order(Base):
    """约局订单"""

    __tablename__ = "orders"

    id = Column(Integer, primary_key=True)
    order_no = Column(String, unique=True, nullable=False, index=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    escort_id = Column(Integer, ForeignKey("escorts.id"), nullable=True)   # 主护（第一位）

    # 单护 / 双护：一个订单可以有 1 或 2 位护航员。
    # escort_ids 存全部护航员 id；escort_names 冗余存名字，保证历史订单可读
    # （改名不该改写旧单），也避免每次都回查。
    escort_ids = Column(JSON, nullable=True)
    escort_names = Column(String, nullable=True)
    escort_count = Column(Integer, nullable=False, default=1)

    mode = Column(String, nullable=False)                 # 烽火地带 / 全面战场
    package = Column(String, nullable=True)               # 套餐类型
    map_name = Column(String, nullable=True)
    rounds = Column(Integer, default=0)                   # 已废弃：不再按局计价，保留列以兼容老数据
    target_w = Column(Float, default=1000.0)              # 保底收益目标（万哈夫币）
    platform = Column(String, default="手游")              # 手游 / PC
    slots = Column(Integer, default=1)                    # 本单占几个席位
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=False)

    quote_snapshot = Column(JSON, nullable=True)          # 可回放的报价明细
    total_amount = Column(Float, default=0.0)
    deposit_status = Column(String, default="unpaid")     # unpaid/paid/refunded
    status = Column(String, nullable=False, default="pending", index=True)

    remark = Column(Text, nullable=True)
    session_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)

    escort = relationship("Escort", back_populates="orders")


# ---------------------------------------------------------------------------
# 知识库
# ---------------------------------------------------------------------------
class KnowledgeDocument(Base):
    """知识条目：套餐 / 规则 / 攻略 / 风险告知"""

    __tablename__ = "knowledge_documents"

    id = Column(Integer, primary_key=True)
    content = Column(Text, nullable=False)
    category = Column(String, nullable=False, index=True)
    keywords = Column(JSON, nullable=True)
    embedding = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)
    is_active = Column(Integer, default=1)


# ---------------------------------------------------------------------------
# 客户侧：行为 / 偏好 / 召回
# ---------------------------------------------------------------------------
class CustomerBehavior(Base):
    __tablename__ = "customer_behaviors"

    id = Column(Integer, primary_key=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    action_type = Column(String, nullable=False)  # order / consultation / cancel / aftersale
    action_data = Column(JSON, nullable=True)
    escort_id = Column(Integer, ForeignKey("escorts.id"), nullable=True)
    session_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=_now, index=True)

    escort = relationship("Escort")


class CustomerPreference(Base):
    __tablename__ = "customer_preferences"

    id = Column(Integer, primary_key=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    preference_type = Column(String, nullable=False)   # escort/mode/map/time_period/budget/play_style
    preference_value = Column(String, nullable=False)
    confidence_score = Column(Integer, default=1)
    last_updated = Column(DateTime, default=_now, onupdate=_now)

    __table_args__ = (
        UniqueConstraint(
            "customer_id", "preference_type", "preference_value",
            name="uq_customer_preference",
        ),
    )


class CustomerRecommendation(Base):
    __tablename__ = "customer_recommendations"

    id = Column(Integer, primary_key=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    recommendation_type = Column(String, nullable=False)  # escort_online / season_reminder
    content = Column(Text, nullable=False)
    escort_id = Column(Integer, ForeignKey("escorts.id"), nullable=True)
    is_sent = Column(Integer, default=0)
    created_at = Column(DateTime, default=_now)
    sent_at = Column(DateTime, nullable=True)

    escort = relationship("Escort")


class AuditLog(Base):
    """工具调用审计。

    为什么要单独一张表而不是只打日志
    --------------------------------
    1. 审计要能**按 trace 复盘**：一次规划里每一步调了什么工具、参数是什么、
       结果如何，日志文件里散落很难串起来；
    2. 日志可以丢，审计不能丢——它是"越权/误调用"发生后的追责依据；
    3. 后续做 Agent 轨迹评测时，这张表就是现成的样本来源。

    只存摘要：`args_digest` / `detail` 都截断，避免把整段客户对话塞进库。
    """

    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True)
    trace_id = Column(String, nullable=False, index=True)
    ts = Column(DateTime, default=_now, index=True)
    actor = Column(String, default="supervisor")      # supervisor / api / scheduler
    action = Column(String, nullable=False, index=True)  # 工具名，或 blocked:xxx / final
    risk = Column(String, default="")                 # read / write / high / unknown
    ok = Column(Integer, default=1)
    args_digest = Column(String, default="")          # 参数摘要（截断）
    detail = Column(String, default="")               # Observation 摘要（截断）
    elapsed_ms = Column(Integer, default=0)
    tokens = Column(Integer, default=0)          # 本次调用消耗的 token（含思维链）


class MemoryItem(Base):
    """长期记忆条目（跨会话）。

    分层记忆里的"长期"这一层：短期是会话内的最近 N 轮，长期落这张表。
    召回分 = 语义相似度 × 0.6 + 时效 × 0.3 + 重要度 × 0.1，见 services/memory_service.py。
    """

    __tablename__ = "memory_items"

    id = Column(Integer, primary_key=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    session_id = Column(String, default="", index=True)
    kind = Column(String, default="fact")       # fact / preference / event / summary
    content = Column(Text, nullable=False)
    importance = Column(Integer, default=3)     # 1~5，越高越不该被遗忘
    embedding = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_now, index=True)
    last_used_at = Column(DateTime, nullable=True)


class DreamRun(Base):
    """AutoDream 运行记录：任务锁 + 检查点。

    幂等的关键：`checkpoint_id` 记录"回放到哪条行为"，
    下次只处理 id 更大的行为，重复跑不会重复写偏好。
    """

    __tablename__ = "dream_runs"

    id = Column(Integer, primary_key=True)
    customer_id = Column(String, nullable=False, default="default_customer", index=True)
    status = Column(String, default="running", index=True)   # running/succeeded/failed
    checkpoint_id = Column(Integer, default=0)
    processed = Column(Integer, default=0)
    applied = Column(Integer, default=0)
    skipped = Column(Integer, default=0)
    conflicts = Column(Integer, default=0)
    started_at = Column(DateTime, default=_now, index=True)
    finished_at = Column(DateTime, nullable=True)
    error = Column(Text, nullable=True)
