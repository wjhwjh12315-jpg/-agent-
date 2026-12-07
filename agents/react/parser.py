"""ReAct 输出解析。

为什么要单独一个模块、还要这么宽容
--------------------------------
模型输出 ReAct 格式时经常"不太老实"：
* 用中文冒号（`Action：consult_knowledge`）
* 把 `Action Input` 和 `Action` 写在同一行
* JSON 外面裹 ```json 代码块
* 多写一句总结再给 Final Answer

所以这里不做"严格模式"解析——**先能用，再严格**：
每一段用正则宽松匹配，JSON 失败就退化成 `{"input": 原文}`，
让工具自己报参数错误，而不是整轮崩掉。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# 中英文冒号都接受；后面允许没有空格
_THOUGHT = re.compile(r"Thought\s*[:：]\s*(.*?)(?=\n\s*(?:Action|Final Answer)\s*[:：]|\Z)", re.S)
_ACTION = re.compile(r"Action\s*[:：]\s*`?([A-Za-z_][A-Za-z0-9_]*)`?")
_ACTION_INPUT = re.compile(r"Action\s*Input\s*[:：]\s*(.*?)(?=\n\s*(?:Thought|Action|Final Answer)\s*[:：]|\Z)", re.S)
_FINAL = re.compile(r"Final\s*Answer\s*[:：]\s*(.*)\Z", re.S)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


@dataclass
class ParsedStep:
    """一步解析结果。`final` 有值表示模型认为可以收尾了。"""

    thought: str = ""
    action: Optional[str] = None
    action_input: Dict[str, Any] = field(default_factory=dict)
    final: Optional[str] = None
    raw: str = ""

    @property
    def is_final(self) -> bool:
        return bool(self.final)

    @property
    def has_action(self) -> bool:
        return bool(self.action)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "final": self.final,
        }


def _clean(text: str) -> str:
    return (text or "").strip().strip("`").strip()


def _load_json(blob: str) -> Optional[Dict[str, Any]]:
    """尽力把 Action Input 解析成 dict。"""
    if not blob:
        return None

    candidate = _clean(blob)

    # 去掉 ```json ... ``` 包裹
    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = _clean(fenced.group(1))

    # 截取第一个 { 到最后一个 }
    if "{" in candidate and "}" in candidate:
        candidate = candidate[candidate.index("{") : candidate.rindex("}") + 1]

    for attempt in (candidate, candidate.replace("，", ",").replace("：", ":")):
        try:
            value = json.loads(attempt)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
        return {"input": value}

    return None


def parse_step(text: str) -> ParsedStep:
    """把模型这一轮的输出解析成 `ParsedStep`。"""
    raw = text or ""
    parsed = ParsedStep(raw=raw)

    thought = _THOUGHT.search(raw)
    if thought:
        parsed.thought = _clean(thought.group(1))

    final = _FINAL.search(raw)
    if final:
        parsed.final = _clean(final.group(1))

    action = _ACTION.search(raw)
    if action:
        parsed.action = _clean(action.group(1))

    action_input = _ACTION_INPUT.search(raw)
    if action_input:
        blob = action_input.group(1)
        loaded = _load_json(blob)
        parsed.action_input = loaded if loaded is not None else {"input": _clean(blob)}

    return parsed
