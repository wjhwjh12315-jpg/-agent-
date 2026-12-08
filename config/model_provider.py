"""模型提供商工厂。

支持 Azure OpenAI 与 OpenAI 兼容服务（Qwen / DeepSeek / Zhipu / OpenAI）。
模型实例做进程内缓存：embedding 场景下重复新建 client 会反复重建连接池。
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings,
    ChatOpenAI,
    OpenAIEmbeddings,
)
from pydantic import SecretStr

load_dotenv()


from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

CHAT_PROVIDERS = {"openai", "qwen", "deepseek", "zhipu", "openai-compatible"}
EMBEDDING_PROVIDERS = {"openai", "qwen", "zhipu", "openai-compatible"}



class UnconfiguredChatModel(BaseChatModel):
    """未配置凭据时的占位模型。

    为什么需要它：Agent 的构造函数会 create_chat_model()，
    没有 Key 时直接抛 Azure/OpenAI 凭据错误 → /api/chat/ask 500，
    与"没有模型也能起服务"的降级承诺冲突。

    这个占位模型让构造永远成功，真正调用时返回一句明确提示。
    """

    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "unconfigured"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = (
            "[REPLY][调度台]当前服务未配置大模型（.env 中的 LLM_API_KEY），"
            "我暂时无法进行对话。套餐和订单数据已经就绪，"
            "可以先在「护航员 / 档期 / 订单 / 知识库」页面查看。"
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default



# 推理模型（qwen3 系列）默认会先"想"一大段再回答：一句 70 字的话能烧 1300 token、
# 单次调用 20~60 秒。客服场景要的是"快而准"，不是"想得深"。
# 用 DashScope 兼容模式的 enable_thinking 开关把它关掉，实测 60s -> 1.4~2s。
_THINKING_PROVIDERS = {"qwen", "openai-compatible"}


def thinking_enabled() -> bool:
    """是否保留模型思考链（默认关闭）。

    环境变量 `LLM_ENABLE_THINKING=true` 时才开——调试复杂推理问题可以临时打开。
    """
    raw = (_env("LLM_ENABLE_THINKING", "false") or "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _thinking_extra_body(provider: str) -> dict:
    """只在支持该参数的 provider 上传 enable_thinking，避免 OpenAI/Azure 报错。"""
    if provider not in _THINKING_PROVIDERS or thinking_enabled():
        return {}
    return {"enable_thinking": False}


def get_model_provider() -> str:
    """返回配置的 chat provider，缺省 azure。"""
    return (_env("MODEL_PROVIDER", "azure") or "azure").strip().lower()


@lru_cache(maxsize=32)
def _build_chat_model(
    provider: str,
    temperature: float,
    max_tokens: Optional[int] = None,
    thinking: bool = False,
):
    # max_tokens 只在显式指定时传，避免把 None 塞给不同 provider 的校验逻辑
    limit = {"max_tokens": max_tokens} if max_tokens else {}

    if provider == "azure":
        return AzureChatOpenAI(
            azure_deployment=_env("AZURE_OPENAI_DEPLOYMENT"),
            api_version=_env("AZURE_OPENAI_VERSION"),
            temperature=temperature,
            azure_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
            api_key=SecretStr(_env("AZURE_OPENAI_API_KEY", "") or ""),
            **limit,
        )
    if provider in CHAT_PROVIDERS:
        extra = _thinking_extra_body(provider) if not thinking else {}
        return ChatOpenAI(
            model=_env("LLM_MODEL", "qwen-plus") or "qwen-plus",
            api_key=SecretStr(_env("LLM_API_KEY", "") or ""),
            base_url=_env("LLM_BASE_URL"),
            temperature=temperature,
            **({"extra_body": extra} if extra else {}),
            **limit,
        )
    raise ValueError(
        f"Unsupported MODEL_PROVIDER={provider!r}. "
        "Use azure, qwen, deepseek, zhipu, openai, or openai-compatible."
    )


@lru_cache(maxsize=4)
def _build_embedding_model(provider: str):
    if provider == "azure":
        return AzureOpenAIEmbeddings(
            azure_deployment=_env("AZURE_OPENAI_DEPLOYMENT_EMBEDDING"),
            api_key=SecretStr(_env("AZURE_OPENAI_API_KEY", "") or ""),
            api_version=_env("AZURE_OPENAI_EMBEDDING_VERSION", "2023-05-15"),
            azure_endpoint=_env("AZURE_OPENAI_ENDPOINT_EMBEDDING"),
        )
    if provider in EMBEDDING_PROVIDERS:
        return OpenAIEmbeddings(
            model=_env("EMBEDDING_MODEL", "text-embedding-v3") or "text-embedding-v3",
            api_key=SecretStr(_env("EMBEDDING_API_KEY") or _env("LLM_API_KEY", "") or ""),
            base_url=_env("EMBEDDING_BASE_URL") or _env("LLM_BASE_URL"),
            # DashScope 等 OpenAI 兼容服务只接受原始文本，关闭 token-id 批处理
            check_embedding_ctx_length=False,
        )
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={provider!r}. "
        "Use azure, qwen, zhipu, openai, or openai-compatible."
    )


def create_chat_model(temperature: float = 0, max_tokens: Optional[int] = None):
    """创建/复用 chat 模型。

    `max_tokens` 是**硬上限**（provider 层截断），和"请在 120 字以内"这种
    提示词约束不是一个量级：

    * 提示词里的字数要求是"请求"，模型可以不听；
    * `max_tokens` 是"截断"，超了会被服务端直接切断。

    所以面向客户的回答要设这个值——既控成本，也避免模型啰嗦一大段
    （流式输出时尤其明显：客户会看着它一行行往外冒）。
    """
    if not is_llm_configured():
        # 没配凭据就别去构造 SDK 客户端：直接给一个"会说话"的占位模型，
        # 保证 Agent 能构造、接口能返回可读提示，而不是 500。
        return UnconfiguredChatModel(temperature=temperature)
    return _build_chat_model(
        get_model_provider(), temperature, max_tokens, thinking_enabled()
    )


def create_embedding_model():
    """创建/复用 embedding 模型。"""
    provider = (_env("EMBEDDING_PROVIDER") or get_model_provider()).strip().lower()
    return _build_embedding_model(provider)


def clear_model_cache() -> None:
    """清空模型缓存（测试与热切换配置时使用）。"""
    _build_chat_model.cache_clear()
    _build_embedding_model.cache_clear()


def is_llm_configured() -> bool:
    """是否配置了可用的 chat 模型凭据。"""
    provider = get_model_provider()
    if provider == "azure":
        return bool(_env("AZURE_OPENAI_API_KEY") and _env("AZURE_OPENAI_ENDPOINT"))
    return bool(_env("LLM_API_KEY"))


def is_embedding_configured() -> bool:
    """是否配置了可用的 embedding 凭据。"""
    provider = (_env("EMBEDDING_PROVIDER") or get_model_provider()).strip().lower()
    if provider == "azure":
        return bool(_env("AZURE_OPENAI_API_KEY") and _env("AZURE_OPENAI_ENDPOINT_EMBEDDING"))
    return bool(_env("EMBEDDING_API_KEY") or _env("LLM_API_KEY"))
