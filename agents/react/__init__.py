"""ReAct 调度台：把咨询 / 约局 / 画像三个 Agent 封装成工具，由主管 Agent 规划调用。

与「分类器路由」的分工
---------------------
`TaskClassificationAgent` 是**单步路由**：判一次类别，交给对应 Agent，完。
它便宜、确定，但只能处理"一句话一个意图"。

`ReActRouter` 是**多步规划**：想一步 → 调一个工具 → 看结果 → 再想。
适合"先查这个客户什么偏好，再按偏好给他约一单"这类需要组合的任务。

两者不是替代关系：简单请求用分类器，多步任务用 ReAct。
见 `agents/supervisor.py` 的入口选择逻辑。
"""

from .parser import ParsedStep, parse_step
from .router import PlanResult, ReActRouter, StepTrace
from .tools import ToolResult, ToolSpec, build_default_registry, tool_catalog_text

__all__ = [
    "ParsedStep",
    "parse_step",
    "PlanResult",
    "ReActRouter",
    "StepTrace",
    "ToolResult",
    "ToolSpec",
    "build_default_registry",
    "tool_catalog_text",
]
