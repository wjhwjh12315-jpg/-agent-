"""状态管理器：会话状态流转。"""

from typing import Optional

from config.constants import SharedState, StateEnum


class StateManager:
    """管理会话在 classify / order / consult 之间的流转。"""

    # 允许的迁移
    ALLOWED = {
        StateEnum.CLASSIFY: {StateEnum.ORDER, StateEnum.CONSULT, StateEnum.OTHER},
        StateEnum.ORDER: {StateEnum.CLASSIFY},
        StateEnum.CONSULT: {StateEnum.CLASSIFY},
        StateEnum.OTHER: {StateEnum.CLASSIFY},
    }

    def __init__(self, shared_state: Optional[SharedState] = None):
        self.state = shared_state or SharedState()

    def get_current_state(self) -> StateEnum:
        return self.state.value or StateEnum.CLASSIFY

    def set_state(self, new_state: StateEnum) -> None:
        self.state.value = new_state

    def reset_to_classify(self) -> None:
        self.set_state(StateEnum.CLASSIFY)

    def should_classify(self) -> bool:
        return self.get_current_state() == StateEnum.CLASSIFY

    def is_in_order_flow(self) -> bool:
        return self.get_current_state() == StateEnum.ORDER

    def is_in_consultation_flow(self) -> bool:
        return self.get_current_state() == StateEnum.CONSULT

    def transition_to_order(self) -> None:
        self.set_state(StateEnum.ORDER)

    def transition_to_consultation(self) -> None:
        self.set_state(StateEnum.CONSULT)

    def transition_to_other(self) -> None:
        self.set_state(StateEnum.OTHER)

    def can_transition_to(self, target: StateEnum) -> bool:
        return target in self.ALLOWED.get(self.get_current_state(), set())

    def force_reset(self) -> None:
        self.reset_to_classify()

    def get_state_description(self) -> str:
        return {
            StateEnum.CLASSIFY: "任务分类状态 - 等待识别意图",
            StateEnum.ORDER: "约局流程状态 - 正在收集或确认订单",
            StateEnum.CONSULT: "咨询流程状态 - 正在处理套餐与规则问答",
            StateEnum.OTHER: "兜底状态 - 已拒绝无关请求",
        }.get(self.get_current_state(), "未知状态")
