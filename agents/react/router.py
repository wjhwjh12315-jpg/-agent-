"""ReAct 循环：想一步 → 调一个工具 → 看结果 → 再想。

安全边界（对应简历里的"权限与安全"）
----------------------------------
1. **工具白名单**：`registry` 之外的名字一律拒绝，模型编不出来。
2. **风险分级**：`read` / `write` 可执行（write 工具内部自带确认流程），
   `high` 直接拒绝，要求人工或二次授权。
3. **步数上限**：防止模型在工具之间来回打转，超限用最后一个结果兜底。
4. **轨迹留痕**：每一步的 thought / action / 参数 / Observation 摘要都记进
   `StepTrace`，供审计日志与"Agent 轨迹评测"使用。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from config.constants import REACT_MAX_STEPS, REACT_MAX_TOKENS, REACT_OBSERVATION_MAX_CHARS
from services.telemetry import record_exception, span

from .parser import parse_step
from .prompts import build_system_prompt, build_user_prompt, format_history
from .tools import ToolSpec, build_default_registry, find_tool, strip_internal, tool_catalog_text

logger = logging.getLogger(__name__)

# 风险等级为 high 的工具在 ReAct 下不允许直接执行
_BLOCKED_RISK = {"high"}

_NO_RESULT = "这个问题我需要人工确认一下，稍等我让客服同学联系你。"


@dataclass
class StepTrace:
    """一步的完整轨迹，用于审计与评测。"""

    step: int
    thought: str = ""
    action: Optional[str] = None
    action_input: Dict[str, Any] = field(default_factory=dict)
    risk: str = ""
    observation: str = ""
    ok: bool = True
    elapsed_ms: int = 0
    tokens: int = 0          # 本次模型调用的 token（推理模型含思维链）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlanResult:
    """一次规划的最终结果。"""

    answer: str
    trace: List[StepTrace] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    steps: int = 0
    stopped: str = "final"   # final / max_steps / model_error / empty
    trace_id: str = ""
    tokens: int = 0          # 整次规划的规划层 token 合计

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "steps": self.steps,
            "stopped": self.stopped,
            "trace_id": self.trace_id,
            "tokens": self.tokens,
            "trace": [step.to_dict() for step in self.trace],
        }


class ReActRouter:
    """基于 ReAct 的主管 Agent。"""

    def __init__(
        self,
        llm=None,
        registry: Optional[Dict[str, ToolSpec]] = None,
        max_steps: int = REACT_MAX_STEPS,
        db=None,
        audit=None,
        memory=None,
    ):
        if llm is None:
            from config.model_provider import create_chat_model

            llm = create_chat_model(temperature=0, max_tokens=REACT_MAX_TOKENS)
        self.llm = llm
        self.registry = registry if registry is not None else build_default_registry(db=db)
        self.max_steps = max(1, int(max_steps))
        self.catalog = tool_catalog_text(self.registry)
        # 审计服务（可选）：记录每一次工具调用与拦截，便于复盘越权/误调用
        self.audit = audit
        # 长期记忆（可选）：召回结果会拼进规划提示词
        self.memory = memory
        self.last_trace_id = ""

    # ------------------------------------------------------------------
    async def plan(self, user_input: str, history=None) -> PlanResult:
        """跑完整循环，返回答案 + 轨迹（不流式，便于测试与审计）。"""
        user_input = (user_input or "").strip()
        if not user_input:
            return PlanResult(answer="", stopped="empty")

        trace_id = uuid.uuid4().hex[:12]
        self.last_trace_id = trace_id
        system = build_system_prompt(self.catalog, self.max_steps)

        memory_block = ""
        if self.memory is not None:
            try:
                memory_block = self.memory.build_prompt_block(user_input)
            except Exception as exc:
                logger.warning("长期记忆召回失败（已忽略）：%s", exc)

        # 最近对话：跨 Agent 切换时必须带上，否则换个 Agent 就"忘了刚说过的"
        history_block = format_history(history)

        scratchpad: List[str] = []
        outputs: List[str] = []
        trace: List[StepTrace] = []
        total_tokens = 0
        last_final: Optional[str] = None

        for step in range(1, self.max_steps + 1):
            messages = [
                SystemMessage(content=system),
                HumanMessage(
                    content=build_user_prompt(
                        user_input, scratchpad, memory_block, history_block
                    )
                ),
            ]
            started = time.monotonic()
            try:
                with span("react.plan", step=step, trace_id=trace_id):
                    response = await self.llm.ainvoke(messages)
            except Exception as exc:  # 模型不可用 → 有话说，不中断服务
                logger.error("ReAct 规划调用模型失败：%s", exc)
                answer = outputs[-1] if outputs else _NO_RESULT
                return PlanResult(answer=answer, trace=trace, outputs=outputs,
                                  steps=step - 1, stopped="model_error", trace_id=trace_id,
                                  tokens=total_tokens)

            parsed = parse_step(getattr(response, "content", "") or "")
            elapsed = int((time.monotonic() - started) * 1000)

            # 规划层的 token 用量（langchain 统一放在 usage_metadata 里）
            usage = getattr(response, "usage_metadata", None) or {}
            step_tokens = int(usage.get("total_tokens") or 0)
            total_tokens += step_tokens

            # 1. 模型决定收尾
            if parsed.is_final:
                last_final = parsed.final or ""
                trace.append(
                    StepTrace(step=step, thought=parsed.thought, action=None,
                              observation="（收尾）", elapsed_ms=elapsed,
                              tokens=step_tokens)
                )
                self._record(trace_id, "final", "", True, {}, last_final, elapsed, tokens=step_tokens)
                break

            # 2. 白名单校验
            spec = find_tool(self.registry, parsed.action)
            if spec is None:
                observation = (
                    f"没有名为「{parsed.action}」的工具。"
                    f"可用的工具有：{', '.join(sorted(self.registry))}"
                )
                scratchpad.append(
                    f"Thought: {parsed.thought}\nAction: {parsed.action}\nObservation: {observation}"
                )
                trace.append(
                    StepTrace(step=step, thought=parsed.thought, action=parsed.action,
                              action_input=parsed.action_input, risk="unknown",
                              observation=observation, ok=False, elapsed_ms=elapsed)
                )
                logger.warning("ReAct 拒绝未知工具：%s", parsed.action)
                self._record(
                    trace_id, str(parsed.action or "unknown"), "unknown", False,
                    parsed.action_input, observation, elapsed,
                )
                continue

            # 3. 风险拦截
            if spec.risk in _BLOCKED_RISK:
                observation = (
                    f"工具「{spec.name}」属于高风险操作，需要人工二次授权，本轮不执行。"
                )
                scratchpad.append(
                    f"Thought: {parsed.thought}\nAction: {spec.name}\nObservation: {observation}"
                )
                trace.append(
                    StepTrace(step=step, thought=parsed.thought, action=spec.name,
                              action_input=parsed.action_input, risk=spec.risk,
                              observation=observation, ok=False, elapsed_ms=elapsed)
                )
                logger.warning("ReAct 拦截高风险工具：%s", spec.name)
                self._record(
                    trace_id, spec.name, spec.risk, False,
                    parsed.action_input, observation, elapsed,
                )
                continue

            # 4. 执行工具
            exec_started = time.monotonic()
            try:
                with span("react.tool", tool=spec.name, risk=spec.risk, trace_id=trace_id):
                    result = await spec.handler(parsed.action_input)
            except Exception as exc:
                logger.error("ReAct 工具 %s 执行失败：%s", spec.name, exc)
                result = None
                observation = f"工具执行出错：{exc}"
                ok = False
            else:
                ok = result.ok
                observation = strip_internal(result.text) if result else ""
            exec_elapsed = int((time.monotonic() - exec_started) * 1000)
            elapsed += exec_elapsed

            if result is not None and result.text:
                outputs.append(result.text)
            digest = (observation or "")[:REACT_OBSERVATION_MAX_CHARS]

            scratchpad.append(
                f"Thought: {parsed.thought}\nAction: {spec.name}\n"
                f"Action Input: {json.dumps(parsed.action_input, ensure_ascii=False)}\n"
                f"Observation: {digest}"
            )
            trace.append(
                StepTrace(step=step, thought=parsed.thought, action=spec.name,
                          action_input=parsed.action_input, risk=spec.risk,
                          observation=digest, ok=ok, elapsed_ms=elapsed,
                          tokens=step_tokens)
            )
            logger.info(
                "ReAct step=%s action=%s risk=%s ok=%s %sms",
                step, spec.name, spec.risk, ok, exec_elapsed,
            )
            self._record(
                trace_id, spec.name, spec.risk, ok,
                parsed.action_input, observation, elapsed, tokens=step_tokens,
            )

            # 工具已经产出「给客户看的话」→ 直接收尾，不再多调一次模型复述。
            if getattr(result, "terminal", False) and ok:
                answer_text = strip_internal(result.text) or result.text
                trace.append(
                    StepTrace(step=step, thought=parsed.thought, action=spec.name,
                              action_input=parsed.action_input, risk=spec.risk,
                              observation=digest, ok=True, elapsed_ms=elapsed,
                              tokens=step_tokens)
                )
                return PlanResult(
                    answer=answer_text, trace=trace, outputs=outputs,
                    steps=step, stopped="terminal", trace_id=trace_id,
                    tokens=total_tokens,
                )

        else:
            # 走完 max_steps 仍没收尾
            answer = outputs[-1] if outputs else _NO_RESULT
            return PlanResult(answer=answer, trace=trace, outputs=outputs,
                              steps=self.max_steps, stopped="max_steps", trace_id=trace_id,
                              tokens=total_tokens)

        # 正常收尾：优先用工具产出（它带 [REPLY] 标记），否则用 Final Answer
        answer = outputs[-1] if outputs else (last_final or _NO_RESULT)
        return PlanResult(answer=answer, trace=trace, outputs=outputs,
                          steps=len(trace), stopped="final", trace_id=trace_id,
                          tokens=total_tokens)

    # ------------------------------------------------------------------
    def _record(
        self,
        trace_id: str,
        action: str,
        risk: str,
        ok: bool,
        args,
        detail: str,
        elapsed_ms: int,
        tokens: int = 0,
    ) -> None:
        """写审计。任何异常都吞掉——审计不能影响客户体验。"""
        if self.audit is None:
            return
        try:
            self.audit.record(
                trace_id=trace_id,
                action=action,
                risk=risk,
                ok=ok,
                args=args if isinstance(args, dict) else {},
                detail=detail,
                elapsed_ms=elapsed_ms,
                tokens=tokens,
            )
        except Exception as exc:
            logger.warning("审计写入失败（已忽略）：%s", exc)

    async def stream(self, user_input: str, history=None) -> AsyncGenerator[str, None]:
        """流式入口：把每一步的工具产出逐段吐给前端。

        说明：工具内部是流式的，但 ReAct 需要拿到**完整 Observation** 才能决策，
        所以这里先跑完 plan 再回放。真正的逐字流式留给单 Agent 路径。
        """
        result = await self.plan(user_input, history=history)
        if result.outputs:
            for text in result.outputs:
                yield text
        elif result.answer:
            yield f"[REPLY][调度台]{result.answer}"
