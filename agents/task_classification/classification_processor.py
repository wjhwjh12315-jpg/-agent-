"""分类流程处理器：一次用户输入的完整处理编排。"""

from typing import AsyncGenerator, Dict

from config.constants import ROUTABLE_TO_ORDER_AGENT, TaskType

from .agent_router import AgentRouter
from .state_manager import StateManager
from .task_classifier import TaskClassifier
from .unrelated_handler import UnrelatedHandler


class ClassificationProcessor:
    """把"分类 → 路由 → 兜底"串成一条流。"""

    def __init__(
        self,
        task_classifier: TaskClassifier,
        state_manager: StateManager,
        agent_router: AgentRouter,
        unrelated_handler: UnrelatedHandler,
    ):
        self.task_classifier = task_classifier
        self.state_manager = state_manager
        self.agent_router = agent_router
        self.unrelated_handler = unrelated_handler
        self.last_category: str = ""

    async def process_task_stream(self, task: str) -> AsyncGenerator[str, None]:
        try:
            if self.state_manager.should_classify():
                category = await self.task_classifier.classify_task(task)
                self.last_category = category

                if category in ROUTABLE_TO_ORDER_AGENT and self.agent_router.order_agent:
                    async for token in self.agent_router.route_to_order(task, category):
                        yield token
                elif category == TaskType.CONSULT.value and self.agent_router.consultant_agent:
                    async for token in self.agent_router.route_to_consultation(task):
                        yield token
                elif category == TaskType.OTHER.value:
                    async for token in self.unrelated_handler.handle_unrelated_async(task):
                        yield token
                else:
                    async for token in self.agent_router.handle_unsupported_task(category):
                        yield token
            else:
                async for token in self.agent_router.route_by_state(task):
                    yield token
        except Exception as exc:
            yield f"[ERROR]处理任务时发生错误: {exc}"
            self.state_manager.force_reset()

    async def process_task_sync(self, task: str) -> str:
        buffer = []
        async for token in self.process_task_stream(task):
            buffer.append(token)
        return "".join(buffer)

    def get_current_state_info(self) -> Dict:
        return {
            "current_state": self.state_manager.get_current_state().value,
            "state_description": self.state_manager.get_state_description(),
            "available_services": self.agent_router.get_available_services(),
            "can_classify": self.state_manager.should_classify(),
            "last_category": self.last_category,
        }

    def reset_conversation(self) -> None:
        self.state_manager.force_reset()
        self.unrelated_handler.reset_reply_rotation()
