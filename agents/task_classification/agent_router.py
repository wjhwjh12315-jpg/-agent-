"""路由器：按分类结果把请求交给对应 Agent。"""

from typing import Any, AsyncGenerator

from config.constants import ROUTABLE_TO_ORDER_AGENT, TaskType

from .state_manager import StateManager


class AgentRouter:
    """根据任务类型路由到 OrderAgent / ConsultantAgent。"""

    def __init__(self, order_agent: Any, consultant_agent: Any, state_manager: StateManager):
        self.order_agent = order_agent
        self.consultant_agent = consultant_agent
        self.state_manager = state_manager
        self._setup_agent_states()

    def _setup_agent_states(self) -> None:
        if self.order_agent and hasattr(self.order_agent, "set_shared_state"):
            self.order_agent.set_shared_state(self.state_manager.state)
        if self.consultant_agent and hasattr(self.consultant_agent, "set_shared_state"):
            self.consultant_agent.set_shared_state(self.state_manager.state)

    # ------------------------------------------------------------------
    async def route_to_order(self, task: str, category: str = TaskType.ORDER.value) -> AsyncGenerator[str, None]:
        if not self.order_agent:
            yield "[ERROR]约局服务暂时不可用"
            return

        self.state_manager.transition_to_order()
        label = "售后" if category == TaskType.AFTERSALE.value else "约局"
        yield f"[THOUGHT][调度台]这是一个{label}任务，转给约局机器人处理。"

        try:
            async for token in self.order_agent.run_stream(
                user_input=task, category=category
            ):
                yield token
        except Exception as exc:
            yield f"[ERROR]约局处理失败: {exc}"
            self.state_manager.reset_to_classify()

    async def route_to_consultation(self, task: str) -> AsyncGenerator[str, None]:
        if not self.consultant_agent:
            yield "[ERROR]咨询服务暂时不可用"
            return

        self.state_manager.transition_to_consultation()
        yield "[THOUGHT][调度台]这是一个套餐/规则咨询，转给咨询机器人检索知识库。"

        try:
            async with self.consultant_agent as agent:
                async for token in agent.consult_stream(task):
                    yield token
        except Exception as exc:
            yield f"[ERROR]咨询处理失败: {exc}"
            self.state_manager.reset_to_classify()

    async def handle_unsupported_task(self, category: str) -> AsyncGenerator[str, None]:
        reply = "这个我帮不上忙哈。我只负责护航业务：套餐、价格、约局、改约都能问我。"
        yield "[THOUGHT][调度台]无法归类的请求，走兜底话术。"
        yield f"[REPLY][调度台]{reply}"
        self.state_manager.reset_to_classify()

    async def route_by_state(self, task: str) -> AsyncGenerator[str, None]:
        """在已有会话状态中继续处理；状态不可用时回到分类，而不是报错。"""
        if self.state_manager.is_in_order_flow():
            async for token in self.order_agent.run_stream(user_input=task):
                yield token
        elif self.state_manager.is_in_consultation_flow():
            async with self.consultant_agent as agent:
                async for token in agent.consult_stream(task):
                    yield token
        else:
            # 上一轮是寒暄/兜底（状态已被重置），这一句应当重新分类，
            # 而不是甩一句"会话状态已重置"给客户
            self.state_manager.reset_to_classify()
            async for token in self.classification_processor.process_task_stream(task):
                yield token

    # ------------------------------------------------------------------
    def get_available_services(self) -> list:
        services = []
        if self.order_agent:
            services.append("约局下单")
        if self.consultant_agent:
            services.append("套餐与规则咨询")
        return services

    def route_for(self, category: str) -> str:
        """返回该类别会被路由到哪个 Agent 名字（供调试/日志）。"""
        if category in ROUTABLE_TO_ORDER_AGENT:
            return "OrderAgent"
        if category == TaskType.CONSULT.value:
            return "ConsultantAgent"
        return "Fallback"
