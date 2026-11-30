"""任务分类器测试（使用确定性假模型，不联网）。"""

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.task_classification.task_classifier import TaskClassifier


class BoomChatModel(BaseChatModel):
    """一调用就抛错的假模型，用来验证兜底分支。"""

    @property
    def _llm_type(self) -> str:
        return "boom"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError("network down")


@pytest.mark.asyncio
async def test_classify_each_category(fake_llm):
    classifier = TaskClassifier(fake_llm("order", "query", "aftersale", "other"))

    assert await classifier.classify_task("我想约今晚九点") == "order"
    assert await classifier.classify_task("保底多少钱") == "query"
    assert await classifier.classify_task("能改到明天吗") == "aftersale"
    assert await classifier.classify_task("今天天气怎么样") == "other"


@pytest.mark.asyncio
async def test_verbose_output_still_matched(fake_llm):
    classifier = TaskClassifier(fake_llm("这个应该属于 query 类"))
    assert await classifier.classify_task("几局起约") == "query"


@pytest.mark.asyncio
async def test_garbage_falls_back_to_other(fake_llm):
    classifier = TaskClassifier(fake_llm("banana"))
    assert await classifier.classify_task("嗯") == "other"


@pytest.mark.asyncio
async def test_model_error_falls_back_to_consult():
    """模型挂了不能把客户拒掉，兜底按"咨询"处理。"""
    classifier = TaskClassifier(BoomChatModel())
    assert await classifier.classify_task("保底撤离多少钱") == "query"


def test_category_description():
    assert TaskClassifier.get_category_description("order") == "约局下单"
    assert "咨询" in TaskClassifier.get_category_description("query")
