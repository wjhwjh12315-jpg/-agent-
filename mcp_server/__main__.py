"""MCP 服务端入口。

用法：
    python -m mcp_server            # stdio 服务，供 MCP 客户端启动
    python -m mcp_server --selftest # 本地自检：跑一遍握手、列工具、调几个工具
"""

from __future__ import annotations

from .protocol import McpServer
from .resources import RESOURCES
from .tools import TOOLS


def build_server() -> McpServer:
    return McpServer(tools=TOOLS, resources=RESOURCES)


def selftest() -> None:
    """不依赖任何客户端，自己把协议跑一遍，打印结果。"""
    import json

    server = build_server()
    steps = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_season_status", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "quote_escort_order",
                "arguments": {
                    "package": "新客特惠累计单",
                    "target_w": 1000,
                    "platform": "手游",
                    "escort_count": 2,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "delta://season/current"},
        },
    ]

    for message in steps:
        response = server.handle(message)
        if response is None:
            print(f"← （通知，无回包）{message['method']}")
            continue

        result = response.get("result", {})
        if "tools" in result:
            names = [tool["name"] for tool in result["tools"]]
            print(f"← tools/list: {len(names)} 个工具 -> {', '.join(names)}")
        elif "content" in result:
            text = result["content"][0]["text"]
            print(f"← {message['params']['name']}: {text.splitlines()[0]}")
        elif "contents" in result:
            print(f"← resources/read: {len(result['contents'][0]['text'])} 字节")
        else:
            info = result.get("serverInfo", {})
            print(f"← initialize: {info.get('name')} v{info.get('version')} "
                  f"协议 {result.get('protocolVersion')}")

    print("\n自检通过")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
    else:
        build_server().serve_stdio()
