"""聊天会话管理与后台任务。

* 会话按 session_id 隔离（TTL + 容量上限）
* 提问走后台任务：POST /api/chat/ask 立刻返回 job_id，生成在服务端继续
* 仍保留一条流式入口给 /chat/stream 使用
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, AsyncGenerator, Dict, Optional

from agents.consultant_agent import ConsultantAgent
from agents.order_agent import OrderAgent
from agents.task_classification_agent import TaskClassificationAgent
from config.settings import settings

if TYPE_CHECKING:  # 只用于类型标注，避免运行时循环导入
    from agents.react.router import ReActRouter

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 3600
MAX_SESSIONS = 500

# 后台任务保留时长：客户切页面/关标签后回来还能取到结果
JOB_TTL_SECONDS = 900
MAX_JOBS = 300


@dataclass
class ChatSession:
    """一个独立会话持有的 Agent 组。"""

    session_id: str
    task_agent: TaskClassificationAgent
    order_agent: Optional[OrderAgent] = None
    consultant_agent: Optional[ConsultantAgent] = None
    supervisor: Optional["ReActRouter"] = None
    memory: Optional[object] = None
    history: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    turns: int = 0

    def touch(self) -> None:
        self.last_used = time.time()
        self.turns += 1


class ChatSessionManager:
    """会话池。"""

    def __init__(self, ttl: int = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS):
        self._sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()
        self.ttl = ttl
        self.max_sessions = max_sessions

    # ------------------------------------------------------------------
    def _build(self, session_id: str) -> ChatSession:
        order_agent = OrderAgent(session_id=session_id)
        consultant_agent = ConsultantAgent(session_id=session_id)
        task_agent = TaskClassificationAgent(order_agent, consultant_agent)
        from services.memory_service import MemoryService

        memory = MemoryService()
        # 主管 Agent：把三个子 Agent 包成工具，按 ReAct 规划调用
        supervisor = None
        if settings.supervisor_mode == "react":
            from agents.react import ReActRouter
            from agents.react.tools import build_default_registry
            from services.audit_service import AuditService

            registry = build_default_registry(
                consultant=consultant_agent, order_agent=order_agent
            )
            supervisor = ReActRouter(
                registry=registry, audit=AuditService(), memory=memory
            )

        return ChatSession(
            session_id=session_id,
            task_agent=task_agent,
            order_agent=order_agent,
            consultant_agent=consultant_agent,
            supervisor=supervisor,
            memory=memory,
        )

    def get_or_create(self, session_id: Optional[str] = None) -> ChatSession:
        session_id = session_id or str(uuid.uuid4())
        with self._lock:
            self._evict_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                if len(self._sessions) >= self.max_sessions:
                    self._evict_oldest_locked()
                session = self._build(session_id)
                self._sessions[session_id] = session
                logger.info("新建会话 %s（当前 %s 个）", session_id, len(self._sessions))
            return session

    def reset(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        return True

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"active_sessions": len(self._sessions), "ttl": self.ttl}

    # ------------------------------------------------------------------
    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [
            sid for sid, s in self._sessions.items() if now - s.last_used > self.ttl
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def _evict_oldest_locked(self) -> None:
        if not self._sessions:
            return
        oldest = min(self._sessions.items(), key=lambda kv: kv[1].last_used)
        self._sessions.pop(oldest[0], None)


session_manager = ChatSessionManager()


# ---------------------------------------------------------------------------
# 后台回答任务
# ---------------------------------------------------------------------------
@dataclass
class ChatJob:
    """一次"提问 → 回答"的后台任务。

    存在的意义：原先回答直接绑在 HTTP 请求的 StreamingResponse 上，
    客户一切页面（= 整页重载），浏览器取消请求，服务端协程被取消，
    生成过程连同"要不要建单"一起中断。改成后台任务后，
    生成与请求解耦，客户回来还能取到完整结果。
    """

    job_id: str
    session_id: str
    status: str = "running"  # running / done / error
    text: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    _task: Optional[asyncio.Task] = None

    def snapshot(self) -> Dict[str, str]:
        return {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "status": self.status,
            "text": self.text,
            "error": self.error,
        }


class ChatJobRegistry:
    """后台任务登记表（进程内，带 TTL 与容量上限）。"""

    def __init__(self, ttl: int = JOB_TTL_SECONDS, max_jobs: int = MAX_JOBS):
        self._jobs: Dict[str, ChatJob] = {}
        self._lock = threading.Lock()
        self.ttl = ttl
        self.max_jobs = max_jobs

    def add(self, job: ChatJob) -> None:
        with self._lock:
            self._evict_locked()
            if len(self._jobs) >= self.max_jobs:
                oldest = min(self._jobs.items(), key=lambda kv: kv[1].created_at)
                self._jobs.pop(oldest[0], None)
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Optional[ChatJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"jobs": len(self._jobs), "ttl": self.ttl}

    def _evict_locked(self) -> None:
        now = time.time()
        expired = [
            jid
            for jid, job in self._jobs.items()
            if now - job.updated_at > self.ttl
        ]
        for jid in expired:
            self._jobs.pop(jid, None)


job_registry = ChatJobRegistry()
# 持有 task 引用，避免被 GC 回收导致任务无声消失
_background_tasks: set = set()


async def _run_job(job: ChatJob, message: str) -> None:
    try:
        async for token in ProcessUserInput_stream(message, job.session_id):
            job.text += token
            job.updated_at = time.time()
        job.status = "done"
    except asyncio.CancelledError:  # pragma: no cover - 进程退出
        job.status = "error"
        job.error = "任务被取消"
        raise
    except Exception as exc:
        logger.exception("后台回答任务失败")
        job.status = "error"
        job.error = str(exc)
    finally:
        job.updated_at = time.time()
        _maybe_rollup(job, message)


def _maybe_rollup(job: ChatJob, message: str) -> None:
    """把这一轮记进会话历史；窗口占用到 60% 就压成一条摘要记忆。

    放在 finally 里：无论成功失败都更新历史，避免窗口永远不推进。
    任何异常都吞掉——记忆整理不能影响对话。
    """
    try:
        session = session_manager.get_or_create(job.session_id)
    except Exception:
        return

    history = getattr(session, "history", None)
    memory = getattr(session, "memory", None)
    if history is None or memory is None:
        return

    class _Turn:
        __slots__ = ("content",)

        def __init__(self, content: str) -> None:
            self.content = content

    try:
        history.append(_Turn(message))
        history.append(_Turn((job.text or "")[-400:]))
        while len(history) > 200:          # 硬上限，防止长会话吃内存
            history.pop(0)
        memory.maybe_summarize(history, session_id=session.session_id)
    except Exception as exc:
        logger.warning("滚动摘要失败（已忽略）：%s", exc)


def start_job(message: str, session_id: Optional[str] = None) -> ChatJob:
    """提交一次提问，立刻返回任务句柄，生成在后台继续。"""
    session = session_manager.get_or_create(session_id)
    session.touch()

    job = ChatJob(job_id=uuid.uuid4().hex, session_id=session.session_id)
    job_registry.add(job)

    task = asyncio.create_task(_run_job(job, message))
    job._task = task
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return job


def get_job(job_id: str) -> Optional[ChatJob]:
    return job_registry.get(job_id)


# ---------------------------------------------------------------------------
# 流式入口（保留：给 /chat/stream 与冒烟脚本用）
# ---------------------------------------------------------------------------
_SMALLTALK_HANDLER = None


def _quick_smalltalk_reply(text: str) -> Optional[str]:
    """寒暄（你好 / hi / 谢谢 / 再见）即时答复；不消耗模型调用。

    寒暄识别逻辑复用 `UnrelatedHandler.detect_kind`，避免两处维护关键词。
    这里只借它的纯函数能力，不碰状态机——真正走分类器时状态由子 Agent 自己管。
    """
    global _SMALLTALK_HANDLER

    raw = (text or "").strip()
    if not raw or len(raw) > 20:
        return None

    try:
        if _SMALLTALK_HANDLER is None:
            from agents.task_classification.state_manager import StateManager
            from agents.task_classification.unrelated_handler import UnrelatedHandler

            _SMALLTALK_HANDLER = UnrelatedHandler(StateManager())
        return _SMALLTALK_HANDLER.quick_reply(raw)
    except Exception as exc:  # 兜底：识别失败就走正常流程
        logger.debug("寒暄识别失败（忽略）：%s", exc)
        return None


async def ProcessUserInput_stream(
    user_input: str, session_id: Optional[str] = None
) -> AsyncGenerator[str, None]:
    """流式处理一次用户输入。"""
    from config.model_provider import is_llm_configured

    if not is_llm_configured():
        yield (
            "[REPLY][调度台]抱歉，当前服务未配置大模型（.env 中的 LLM_API_KEY），"
            "我暂时无法进行对话。套餐和订单数据已经就绪，"
            "可以先在「护航员 / 档期 / 订单 / 知识库」页面查看。"
        )
        return

    session = session_manager.get_or_create(session_id)
    session.touch()
    try:
        # 粘性路由：已经在约局流程里就直接继续，别让规划打断多轮槽位
        order_agent = getattr(session, "order_agent", None)
        supervisor = getattr(session, "supervisor", None)
        if order_agent is not None and order_agent.has_active_draft():
            async for token in order_agent.run_stream(user_input, category="order"):
                yield token
            return

        # 寒暄即时答复：不建规划、不调模型。
        # 否则「hi」会被规划器拿去试约局工具，工具回"不归我管"再换工具，
        # 直到步数上限——把一串内部思考暴露给客户（真实踩过的线上问题）。
        smalltalk = _quick_smalltalk_reply(user_input)
        if smalltalk:
            yield f"[REPLY][调度台]{smalltalk}"
            return

        if supervisor is not None:
            # getattr 兜底：兼容只带 supervisor 的简化会话对象
            async for token in supervisor.stream(
                user_input, history=getattr(session, "history", None)
            ):
                yield token
            return

        async for token in session.task_agent.classify_task_stream(user_input):
            yield token
    except Exception as exc:
        logger.exception("处理用户输入失败")
        yield f"[ERROR]服务异常，请稍后再试（{exc}）"


async def process_message(user_input: str, session_id: Optional[str] = None) -> str:
    """非流式版本（返回完整文本）。"""
    chunks = []
    async for token in ProcessUserInput_stream(user_input, session_id):
        chunks.append(token)
    return "".join(chunks)


def reset_session(session_id: str) -> bool:
    return session_manager.reset(session_id)


def get_session(session_id: Optional[str]) -> ChatSession:
    return session_manager.get_or_create(session_id)
