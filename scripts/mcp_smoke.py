"""MCP 服务端的端到端冒烟：真的起一个子进程，走 stdio 握手。

用标准库做 MCP 客户端，模拟 Claude Desktop / Cursor 的行为：
    1. 发 initialize
    2. 发 notifications/initialized
    3. tools/list
    4. 调几个工具
    5. 关 stdin，确认进程正常退出

退出码 0 表示全部通过。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run() -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
            except Exception:
                pass

    process = subprocess.Popen(
        [sys.executable, "-m", "mcp_server"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )

    def send(payload: dict) -> None:
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()

    def receive() -> dict:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("服务端没有返回内容（进程可能已退出）")
        return json.loads(line)

    failures = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"OK   {name}")
        else:
            failures.append(f"{name} {detail}".strip())
            print(f"FAIL {name} {detail}")

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
            }
        )
        init = receive()
        result = init.get("result", {})
        check("initialize 返回 serverInfo", result.get("serverInfo", {}).get("name") == "delta-escort-mcp")
        check("initialize 协商协议版本", bool(result.get("protocolVersion")))
        check("声明 tools 能力", "tools" in result.get("capabilities", {}))

        send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = receive().get("result", {}).get("tools", [])
        names = {tool["name"] for tool in tools}
        check("tools/list 返回 8 个工具", len(tools) == 8, f"实际 {len(tools)}")
        check("包含赛季工具", "get_season_status" in names)
        check("包含维护工具", "get_maintenance_schedule" in names)

        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_season_status", "arguments": {}},
            }
        )
        season = receive().get("result", {})
        text = (season.get("content") or [{}])[0].get("text", "")
        check("get_season_status 有文本结果", "赛季" in text)
        check("get_season_status 有结构化结果", bool(season.get("structuredContent")))

        send(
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
            }
        )
        quote = receive().get("result", {})
        total = (quote.get("structuredContent") or {}).get("snapshot", {}).get("total")
        check("报价工具算出 68 元", total == 68, f"实际 {total}")

        send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "resources/list",
            }
        )
        resources = receive().get("result", {}).get("resources", [])
        check("resources/list 非空", len(resources) >= 1)

        # 故意调用不存在的工具，确认是协议错误而不是崩溃
        send(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            }
        )
        error = receive()
        check("未知工具返回 JSON-RPC error", "error" in error)

    finally:
        try:
            process.stdin.close()
        except Exception:
            pass
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            code = -1
        stderr = process.stderr.read()

    check("进程正常退出", code == 0, f"退出码 {code}")
    check("日志走 stderr 而不是 stdout", "已启动" in stderr)

    print()
    if failures:
        print(f"失败 {len(failures)} 项：")
        for item in failures:
            print("  -", item)
        return 1
    print("MCP 冒烟全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
