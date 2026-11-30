"""任务分类 Agent（调度台）。"""

import logging
from typing import AsyncGenerator, Optional

from dotenv import load_dotenv

from config.constants import SharedState, StateEnum
from config.model_provider import create_chat_model

from .task_classification import (
    AgentRouter,
    ClassificationProcessor,
    StateManager,
    TaskClassifier,
    UnrelatedHandler,
)

load_dotenv()
logger = logging.getLogger(__name__)


class TaskClassificationAgent:
    """系统主调度器：分类 → 路由 → 兜底。

    交接防环：子 Agent 判定"不归我管"会把请求交回调度台重新分类。
    如果分类结果又把请求分回同一个子 Agent，就会互相踢皮球形成死循环。
    因此对"同一轮对话内的连续交接"设上限，超限直接给一句人话兜底。
    """

    MAX_HANDOFFS = 2

    def __init__(self, order_agent=None, consultant_agent=None):
        self.order_agent = order_agent
        self.consultant_agent = consultant_agent

        self.llm = create_chat_model(temperature=0)

        self.state_manager = StateManager(SharedState())
        self.task_classifier = TaskClassifier(self.llm)
        self.agent_router = AgentRouter(order_agent, consultant_agent, self.state_manager)
        self.unrelated_handler = UnrelatedHandler(self.state_manager)
        self.classification_processor = ClassificationProcessor(
            self.task_classifier,
            self.state_manager,
            self.agent_router,
            self.unrelated_handler,
        )
        self._handoff_depth = 0
        self._setup_callbacks()
        self.state = self.state_manager.state

    # ------------------------------------------------------------------
    def _setup_callbacks(self) -> None:
        """把"这单不归我管"的回调接上，避免子 Agent 自己造话术。"""
        if self.order_agent and hasattr(self.order_agent, "unrelated_callback"):
            self.order_agent.unrelated_callback = self.handle_unrelated
        if self.consultant_agent and hasattr(self.consultant_agent, "set_unrelated_callback"):
            self.consultant_agent.set_unrelated_callback(self.handle_unrelated_async)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    async def classify_task_stream(self, task: str) -> AsyncGenerator[str, None]:
        # 新的一轮用户输入，交接计数归零
        self._handoff_depth = 0
        async for token in self.classification_processor.process_task_stream(task):
            yield token

    async def classify_task(self, task: str) -> str:
        self._handoff_depth = 0
        return await self.classification_processor.process_task_sync(task)

    # ------------------------------------------------------------------
    def _consume_handoff_budget(self) -> Optional[str]:
        """消耗一次交接额度；用尽时返回兜底话术。"""
        if self._handoff_depth >= self.MAX_HANDOFFS:
            self._handoff_depth = 0
            self.state_manager.reset_to_classify()
            return (
                "我这边绕了两圈还没确定该谁来处理，能换个说法吗？"
                "比如直接说「今晚九点，烽火地带，三局」或者「保底多少钱一局」。"
            )
        self._handoff_depth += 1
        return None

    async def handle_unrelated(self, user_input: str) -> str:
        """子 Agent 判定"无关"时回调到这里，重新走分类。"""
        exhausted = self._consume_handoff_budget()
        if exhausted:
            return exhausted
        self.state_manager.reset_to_classify()
        return await self.classification_processor.process_task_sync(user_input)

    async def handle_unrelated_async(self, user_input: str) -> AsyncGenerator[str, None]:
        """咨询机器人放手时走这里。

        这里带一个**Agent 间提示**：既然咨询机器人都判定"不是咨询"了，
        再让分类器从零判断一次，很可能又分回咨询、来回踢皮球。
        所以直接给约局 Agent 一次优先处理机会（约局 Agent 自己也能处理售后）。
        """
        exhausted = self._consume_handoff_budget()
        if exhausted:
            yield f"[REPLY][调度台]{exhausted}"
            return

        self.state_manager.reset_to_classify()

        if self.agent_router.order_agent:
            async for token in self.agent_router.route_to_order(user_input):
                yield token
            return

        async for token in self.classification_processor.process_task_stream(user_input):
            yield token

    # ------------------------------------------------------------------
    def get_classification_info(self) -> dict:
        return self.classification_processor.get_current_state_info()

    def reset_conversation(self) -> None:
        self.classification_processor.reset_conversation()
        if self.order_agent and hasattr(self.order_agent, "reset"):
            self.order_agent.reset()

    def set_business_context(self, service_name: str = "三角洲行动护航") -> None:
        self.unrelated_handler.service_name = service_name

    @property
    def current_category(self) -> Optional[str]:
        return self.classification_processor.last_category or None

    def sync_state(self) -> None:
        """把共享状态同步给子 Agent（会话隔离时按需调用）。"""
        state = self.state_manager.state
        for agent in (self.order_agent, self.consultant_agent):
            if agent and hasattr(agent, "set_shared_state"):
                agent.set_shared_state(state)
