"""咨询意图判断。"""

from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from .prompt_builder import PromptBuilder

# 明显的下单/售后信号：命中就不必再问模型
_ORDER_SIGNALS = (
    "约", "下单", "帮我安排", "预定", "能打吗", "改约", "退款", "退钱",
    # 只报玩法/模式名的，多半是在说"我想打这个"，属于约局而不是咨询
    "烽火", "全面战场", "带飞", "上号", "排位",
)
_CONSULT_SIGNALS = ("多少钱", "价格", "怎么算", "规则", "能不能退", "几点", "怎么样", "攻略")


class ConsultationClassifier:
    """判断是否为信息咨询类问题。"""

    def __init__(self, llm: BaseChatModel, prompt_builder: Optional[PromptBuilder] = None):
        self.llm = llm
        self.prompt_builder = prompt_builder or PromptBuilder()

    async def is_consultation_related(self, user_input: str) -> bool:
        text = (user_input or "").strip()
        if not text:
            return False

        # 快路径：省一次模型调用
        if any(sig in text for sig in _ORDER_SIGNALS) and not any(
            sig in text for sig in _CONSULT_SIGNALS
        ):
            return False
        if any(sig in text for sig in _CONSULT_SIGNALS):
            return True

        try:
            prompt = self.prompt_builder.build_classification_prompt(text)
            response = await self.llm.ainvoke([{"role": "user", "content": prompt}])
            answer = (getattr(response, "content", "") or "").strip().upper()
            return answer.startswith("YES")
        except Exception:
            # 判断失败按"是咨询"处理：多答一句总比把客户拒了强
            return True
