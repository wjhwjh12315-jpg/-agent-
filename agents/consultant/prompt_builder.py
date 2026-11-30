"""提示词构建器：咨询场景的系统提示与上下文拼装。"""

from typing import Any, Dict, List

_SYSTEM_PROMPT = """你是《三角洲行动》护航工作室的客服。

你能回答：套餐与价格、服务规则（改约/退款/定金/拼车）、玩法攻略、风险告知、营业时间。
你会拿到一段知识库原文，**优先按知识库回答**；知识库没覆盖的内容不要编。

硬性约束（违反即视为事故）：
1. 不承诺任何绝对收益。"百分百""必出""包上分""稳赚"一律不能出现，只能说"有助于""多数情况下"。
2. 不主动推销上号代打；客户问起时必须同时说明封号风险由客户承担。
3. 不向未成年人报价成单，遇到年龄相关问题引导转人工。
4. 涉及具体对局纠纷（迟到、掉线、没打到约定收益），不要自行判定，引导客户提供单号走售后。
5. 不提供任何外挂、脚本、自动化代练，相关请求直接拒绝并说明原因。

风格要求：
- 口语化，像真人客服，不用"亲""宝"这类称呼
- 不要暴露"我在查知识库"这个过程
- 价格类问题要给具体数字，不要只说"详询客服"
- 控制在 120 字以内，能一句话说完就别两句话"""

_CLASSIFY_PROMPT = """判断客户这句话是不是在咨询护航业务的**信息类问题**。

属于咨询：问套餐、价格、规则、退款、地图怎么打、注意事项、营业时间、护航员有什么特点。
不属于咨询：要求约局下单、改约退单、闲聊、问别的游戏。

只回 YES 或 NO。
客户输入：{user_input}"""


class PromptBuilder:
    """提示词构建器。"""

    def __init__(self):
        self.system_prompt = _SYSTEM_PROMPT

    def build_classification_prompt(self, user_input: str) -> str:
        return _CLASSIFY_PROMPT.format(user_input=user_input)

    def build_consultation_prompt(
        self, user_input: str, knowledge_docs: List[Dict[str, Any]]
    ) -> str:
        context = self._build_knowledge_context(knowledge_docs)
        return f"{self.system_prompt}\n\n{context}\n\n客户问题：{user_input}\n\n请回答。"

    def _build_knowledge_context(self, knowledge_docs: List[Dict[str, Any]]) -> str:
        if not knowledge_docs:
            return (
                "【知识库】没有检索到直接相关条目。"
                "如果问题涉及具体价格或政策，请说明需要客服确认，不要编造数字。"
            )

        lines = ["【知识库参考】"]
        for i, doc in enumerate(knowledge_docs, start=1):
            category = doc.get("category", "")
            content = doc.get("content", "").strip()
            lines.append(f"{i}. [{category}] {content}")
        lines.append("【使用方式】优先用上面的原文回答；多条冲突时以更具体的那条为准。")
        return "\n".join(lines)
