"""任务分类器：判断用户这句话属于哪类任务。

只保留真的有分支的四类：order / query / aftersale / other。
"""

from typing import Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from config.constants import TaskType

_CLASSIFY_TEMPLATE = """你是《三角洲行动》护航工作室的客服调度助手，需要判断客户这句话属于哪一类任务。

可选类别（只能输出其中一个英文单词）：
- order（约局下单：想约护航员带打、问能不能约、要下单）
- query（咨询：问套餐、价格、规则、退款政策、地图玩法、怎么打）
- aftersale（售后：改约、退单、退款、补局、投诉、说护航员迟到或掉线）
- other（与护航业务无关：闲聊、问天气、问别的游戏、测试消息）

判断要点：
1. 客户说"我想约""帮我安排""今晚能打吗""下单" → order
2. 客户说"多少钱""保底怎么算""能退吗""哪张图好" → query
3. 客户说"改到明天""不打了退钱""护航员没来" → aftersale
4. 拿不准时优先 query，不要轻易判 other——误伤客户比误判类型代价高

示例：
"我想今晚九点点个保底撤离" → order
"保底撤离多少钱一局" → query
"能改到明天晚上吗" → aftersale
"今天天气怎么样" → other

任务内容：{task}

只输出类别英文名。"""


class TaskClassifier:
    """基于 LLM 的任务分类器（单次调用，输出一个词）。"""

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.prompt = PromptTemplate(input_variables=["task"], template=_CLASSIFY_TEMPLATE)

    async def classify_task(self, task: str) -> str:
        """返回 order / query / aftersale / other。"""
        try:
            message = await (self.prompt | self.llm).ainvoke({"task": task})
            category = (getattr(message, "content", "") or "").strip().lower()
            # 模型可能啰嗦地带标点或整句，做一次宽松提取
            for token in TaskType.values():
                if token in category:
                    return token
            return TaskType.OTHER.value
        except Exception:
            # 分类失败时倾向"咨询"，避免把正常提问错拒
            return TaskType.CONSULT.value

    async def classify_with_reason(self, task: str) -> Tuple[str, str]:
        category = await self.classify_task(task)
        return category, self.get_category_description(category)

    @staticmethod
    def get_category_description(category: str) -> str:
        return {
            TaskType.ORDER.value: "约局下单",
            TaskType.CONSULT.value: "套餐与规则咨询",
            TaskType.AFTERSALE.value: "改约 / 退款等售后",
            TaskType.OTHER.value: "与业务无关",
        }.get(category, "未知任务类型")
