"""ReAct 提示词。

格式选择的理由
--------------
用 `Thought / Action / Action Input / Final Answer` 这套经典格式，而不是让模型
直接输出 function call JSON：**可读性好、便于把轨迹展示给面试官/运维**，
而且对模型能力要求低（小模型也能按格式走）。

代价是解析要宽容（见 `parser.py`），并且要靠白名单兜住模型编工具名。
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

_SYSTEM = """你是《三角洲行动》护航工作室的调度主管，负责把客户的一句话拆成"先做什么、再做什么"。

你可以调用以下工具（**只能从中选，不要编造**）：
{catalog}

严格按下面的格式回答，一次只输出一步：

Thought: <一句话判断，说明你为什么这么做>
Action: <工具名>
Action Input: <JSON 对象，只放该工具声明的参数>

当信息已经足够、可以给客户答复时，输出：

Thought: <一句话判断>
Final Answer: <给客户看的话>

规则：
1. 只能调用上面列出的工具；不确定时先调 consult_knowledge 查规则
2. Action Input 必须是合法 JSON。参数要原样带上客户说的关键信息（如时间、单双护、保底 W）
3. 一次只调一个工具，拿到 Observation 再决定下一步
4. 最多 {max_steps} 步；到步数上限就直接给 Final Answer
5. 不要替客户做决定：建单前必须让客户看过摘要并确认
6. 涉及未成年、上号、外挂、绝对化承诺时，直接拒绝并说明原因，不要调工具

【少走弯路（直接影响客户等待时间）】
7. 拿到足够回答问题的信息后，**立刻输出 Final Answer**，不要再调别的工具
8. `analyze_customer` 只用于「想让我推荐/不知道选什么」的推荐场景；
   单纯问价格、规则、能不能打时**不要调它**
9. 一个问题的完整规划通常 1~2 步就够了。超过 2 步要想清楚是否真的必要
10. Final Answer 面向客户，**不超过 120 字**，不要复述自己的思考过程
11. 如果某个工具回答「不归我管 / 交回调度台 / 不属于约局范围」，**不要再换另一个工具重试**，
    直接给 Final Answer：说明你能帮他做什么，并给一句示例说法
12. 调用工具时，把「最近几轮对话」里客户**已经说过**的信息一起带上。
    比如客户先说「9点，烽火，1000w」、这一句只说「pc，双护」，
    那么 create_booking 的 request 要写成
    「9点，烽火地带，保底1000W，PC，双护」——不要让客户重复已经说过的内容

【风险约定】
- 只读工具（consult_knowledge / analyze_customer）可以直接调
- 写工具（create_booking）可以调，但它内部会先出摘要等客户确认，不会直接成单
"""

_USER = """{memory}{history}客户这次说：{user_input}

{scratchpad}请继续。"""

_HISTORY_HEADER = "最近几轮对话（按时间顺序）：\n"
_HISTORY_MAX_CHARS = 220

_SCRATCHPAD_HEADER = "你已经做过的步骤：\n"
_NO_SCRATCHPAD = "（这是第一步，还没有调用过工具）\n"


def build_system_prompt(catalog: str, max_steps: int) -> str:
    return _SYSTEM.format(catalog=catalog, max_steps=max_steps)


def format_history(history: Optional[Sequence[Any]], max_turns: int = 6) -> str:
    """把最近几轮对话拼成一段文字。

    为什么必须给规划器看历史：客户先说「9点，烽火，1000w，什么价格」，
    咨询机器人答了价；客户接着说「pc，双护」。如果规划器只看到最后这一句，
    它转给约局机器人时，对方会重新问模式、时间、保底——客户会觉得"刚说过怎么又问"。
    """
    if not history:
        return ""

    lines = []
    for item in list(history)[-max_turns:]:
        text = getattr(item, "content", None)
        if text is None and isinstance(item, dict):
            text = item.get("content")
        text = str(text or "").strip()
        if not text:
            continue
        # 去掉内部标记，只留客户能看懂的部分
        plain = text.replace("[REPLY]", "").replace("[THOUGHT]", "")
        plain = plain.replace("\n", " ").strip()
        if not plain:
            continue
        lines.append(f"- {plain[:_HISTORY_MAX_CHARS]}")

    if not lines:
        return ""
    return _HISTORY_HEADER + "\n".join(lines) + "\n\n"


def build_user_prompt(
    user_input: str,
    scratchpad: List[str],
    memory_block: str = "",
    history_block: str = "",
) -> str:
    """拼用户消息：长期记忆（可选）+ 最近对话（可选）+ 客户输入 + 已执行步骤。"""
    memory = f"{memory_block}\n\n" if memory_block else ""
    history = history_block or ""
    if not scratchpad:
        return _USER.format(
            memory=memory, history=history, user_input=user_input,
            scratchpad=_NO_SCRATCHPAD,
        )
    body = _SCRATCHPAD_HEADER + "\n".join(
        f"{index}. {line}" for index, line in enumerate(scratchpad, 1)
    )
    return _USER.format(
        memory=memory, history=history, user_input=user_input,
        scratchpad=body + "\n\n",
    )
