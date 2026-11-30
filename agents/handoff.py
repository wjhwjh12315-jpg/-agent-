"""Agent 之间的交接工具。

背景：某个 Agent 判定"这不归我管"时，会回调调度台重新分类。回调可能有两种形态：

* `async def` 返回字符串（协程）
* `async def ... yield` 返回流（异步生成器）

直接 `await callback(...)` 会在第二种情况下炸：
`object async_generator can't be used in 'await' expression`。
这里统一处理，调用方不用关心回调是哪种形态。
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, AsyncGenerator, Callable

logger = logging.getLogger(__name__)


async def stream_from_callback(
    callback: Callable[[str], Any], user_input: str
) -> AsyncGenerator[str, None]:
    """调用交接回调并把结果统一成流。

    支持回调返回：协程 / 异步生成器 / 普通字符串 / None。
    """
    try:
        result = callback(user_input)
    except Exception as exc:  # 回调本身同步抛错
        logger.error("交接回调失败: %s", exc)
        yield f"[ERROR]处理请求时出错: {exc}"
        return

    if inspect.isawaitable(result):
        try:
            result = await result
        except Exception as exc:
            logger.error("交接回调执行失败: %s", exc)
            yield f"[ERROR]处理请求时出错: {exc}"
            return

    if hasattr(result, "__aiter__"):
        async for token in result:
            yield token
        return

    if result:
        yield str(result)
