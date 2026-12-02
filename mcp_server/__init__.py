"""MCP 服务端：把赛季、版本、维护、系统状态与报价能力暴露给外部 AI 客户端。

实现说明见 `protocol.py`（为什么不用官方 SDK）。
"""

from .protocol import McpServer

__all__ = ["McpServer", "build_server"]


def build_server() -> McpServer:
    from .resources import RESOURCES
    from .tools import TOOLS

    return McpServer(tools=TOOLS, resources=RESOURCES)
