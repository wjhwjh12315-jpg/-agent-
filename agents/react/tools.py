"""ReAct 工具注册表。

设计要点
--------
1. **工具是白名单**：`TOOL_REGISTRY` 之外的 action 一律拒绝，
   模型编一个 `delete_order` 也调不动——这是"降低越权"的第一层。
2. **每个工具声明风险等级**：
   * `read`  —— 只读，可直接执行（查知识、查画像）
   * `write` —— 会改数据（建单），ReAct 下**不直接执行**，要求先走确认流程
   * `high`  —— 预留：需要二次授权
3. **工具只做转发**：真正的业务逻辑仍在 Service 层，工具不实现任何规则。
   这样"换编排"（ReAct ↔ 分类器）不会影响业务正确性。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from config.settings import settings

RiskLevel = str  # read / write / high

# 工具输出里的分段标记：`[THOUGHT][机器人名]...` / `[REPLY][机器人名]...`
_MARKER = re.compile(r"\[(THOUGHT|REPLY|ERROR)\]")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    risk: RiskLevel
    handler: Callable[[Dict[str, Any]], Awaitable["ToolResult"]]

    def to_prompt_line(self) -> str:
        """给提示词用的一行说明（工具名 + 用途 + 参数）。"""
        params = self.parameters.get("properties") or {}
        required = set(self.parameters.get("required") or [])
        if params:
            parts = [
                f"{key}({'必填' if key in required else '可选'},{meta.get('type', 'any')})"
                for key, meta in params.items()
            ]
            param_text = "、".join(parts)
        else:
            param_text = "无"
        return f"- {self.name}【{self.risk}】{self.description}｜参数：{param_text}"


@dataclass
class ToolResult:
    """工具执行结果。

    * `text`  —— 给客户看的内容（保留 `[REPLY]` 这类前端标记）
    * `data`  —— 结构化结果，供轨迹日志与后续步骤使用
    * `ok`    —— 是否成功（失败时 text 里是可读原因）
    """

    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    # 该工具的输出本身就是要给客户的话（带 [REPLY]），
    # 规划器不需要再"复述"一遍——直接终结规划，省一次模型调用（约 3 秒）。
    terminal: bool = False


def strip_internal(text: str) -> str:
    """只保留 `[REPLY]` / `[ERROR]` 段，丢掉 `[THOUGHT]` 段。

    注意不能按"行"剥：工具输出常常是
    `[THOUGHT][咨询机器人]检索到 3 条[REPLY][咨询机器人]68 元`
    ——**同一行里既有思考也有答复**，按行整体删会把答复一起删掉（踩过）。

    所以按标记分段：遇到 THOUGHT 段丢弃，遇到 REPLY/ERROR 段保留。
    """
    if not text:
        return ""

    segments: List[str] = []
    current: Optional[str] = None
    cursor = 0

    for match in _MARKER.finditer(text):
        if current in ("REPLY", "ERROR"):
            segments.append(text[cursor : match.start()])
        current = match.group(1)
        cursor = match.end()

    if current in ("REPLY", "ERROR"):
        segments.append(text[cursor:])

    # 没有任何标记：原样返回（例如画像工具输出的纯文本）
    if current is None:
        return text.strip()

    return "".join(segments).strip()


# ---------------------------------------------------------------------------
# 工具实现（只做转发，不含业务规则）
# ---------------------------------------------------------------------------
async def _collect(stream) -> str:
    chunks: List[str] = []
    async for token in stream:
        chunks.append(token)
    return "".join(chunks)


def build_default_registry(
    consultant=None,
    order_agent=None,
    behavior_agent=None,
    db=None,
) -> Dict[str, ToolSpec]:
    """构建默认工具集。

    依赖可注入，便于测试时传假 Agent（不需要真模型、不需要数据库）。
    """
    state: Dict[str, Any] = {
        "consultant": consultant,
        "order_agent": order_agent,
        "behavior_agent": behavior_agent,
    }

    def _consultant():
        if state["consultant"] is None:
            from agents.consultant_agent import ConsultantAgent

            state["consultant"] = ConsultantAgent(db=db)
        return state["consultant"]

    def _order():
        if state["order_agent"] is None:
            from agents.order_agent import OrderAgent

            state["order_agent"] = OrderAgent(
                customer_id=settings.default_customer_id, db=db
            )
        return state["order_agent"]

    def _behavior():
        if state["behavior_agent"] is None:
            from agents.customer_behavior_agent import CustomerBehaviorAgent

            state["behavior_agent"] = CustomerBehaviorAgent(
                db=db, customer_id=settings.default_customer_id
            )
        return state["behavior_agent"]

    # ------------------------------------------------------------------
    async def consult_knowledge(args: Dict[str, Any]) -> ToolResult:
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolResult(text="缺少参数 question", ok=False)
        raw = await _collect(_consultant().consult_stream(question))
        return ToolResult(text=raw, data={"question": question}, terminal=True)

    async def create_booking(args: Dict[str, Any]) -> ToolResult:
        request = str(args.get("request") or "").strip()
        if not request:
            return ToolResult(text="缺少参数 request", ok=False)
        raw = await _collect(_order().run_stream(request, category="order"))
        return ToolResult(text=raw, data={"request": request}, terminal=bool(request))

    async def analyze_customer(args: Dict[str, Any]) -> ToolResult:
        customer_id = str(args.get("customer_id") or "").strip() or None
        agent = _behavior()
        # get_profile 返回 {customer_id, has_history, total_orders, favorite_*, ...}
        # get_preferences 返回 {"raw": {type: value}, "readable": {中文标签: value}}
        profile = agent.get_profile(customer_id) or {}
        preferences = agent.get_preferences(customer_id) or {}
        readable = preferences.get("readable") or {}

        lines: List[str] = []
        if profile.get("has_history"):
            lines.append(
                f"客户 {profile.get('customer_id')}：累计 {profile.get('total_orders', 0)} 单，"
                f"咨询 {profile.get('consultations', 0)} 次"
            )
            for key, label in (
                ("favorite_escort", "常点护航员"),
                ("favorite_mode", "偏好模式"),
                ("favorite_map", "偏好地图"),
                ("favorite_hour", "常约时段"),
            ):
                value = profile.get(key)
                if value:
                    lines.append(f"{label}：{value}")
        else:
            lines.append(f"客户 {profile.get('customer_id')} 是新客户，暂无历史")

        if readable:
            lines.append("偏好：" + "、".join(f"{key}={value}" for key, value in readable.items()))
        else:
            lines.append("偏好：暂无")

        if profile.get("should_recall"):
            lines.append("建议：该客户可以考虑召回")

        return ToolResult(
            text="\n".join(lines),
            data={"profile": profile, "preferences": preferences},
        )

    return {
        "consult_knowledge": ToolSpec(
            name="consult_knowledge",
            description="查知识库回答套餐、价格、规则、攻略类问题（只读）",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "客户的原问题"}
                },
                "required": ["question"],
            },
            risk="read",
            handler=consult_knowledge,
        ),
        "analyze_customer": ToolSpec(
            name="analyze_customer",
            description="查客户画像与偏好，用于个性化推荐（只读）",
            parameters={
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "客户 id，可省略"}
                },
                "required": [],
            },
            risk="read",
            handler=analyze_customer,
        ),
        "create_booking": ToolSpec(
            name="create_booking",
            description="推进约局流程：抽参、追问、出摘要或建单（会改数据）",
            parameters={
                "type": "object",
                "properties": {
                    "request": {"type": "string", "description": "客户这次说的原话"}
                },
                "required": ["request"],
            },
            risk="write",
            handler=create_booking,
        ),
    }


def tool_catalog_text(registry: Dict[str, ToolSpec]) -> str:
    """渲染成提示词里的工具清单（按名字排序，保证提示词稳定、可缓存）。"""
    return "\n".join(registry[name].to_prompt_line() for name in sorted(registry))


def find_tool(registry: Dict[str, ToolSpec], name: Optional[str]) -> Optional[ToolSpec]:
    """白名单查找：名字必须精确匹配。"""
    if not name:
        return None
    return registry.get(name.strip())
