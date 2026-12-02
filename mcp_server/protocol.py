"""MCP（Model Context Protocol）服务端。

为什么不用官方 SDK
------------------
官方 `mcp` 包把 starlette 钉在 >=0.49，而本项目用的 FastAPI 0.115 要求
starlette <0.47，装进来会把整个 Web 服务搞挂（实测 `Router.__init__()
got an unexpected keyword argument 'on_startup'`）。

MCP 的 stdio 传输本身就是**一行一个 JSON-RPC 2.0 消息**，协议面很小，
所以这里直接用标准库实现：零新增依赖、版本不会打架、CI 里跑得也快。

协议要点（对齐 MCP 2025-06-18）：
* `initialize` → 返回 protocolVersion / capabilities / serverInfo
* 收到 `notifications/initialized` 不回包
* `tools/list` / `tools/call` / `resources/list` / `resources/read` / `ping`
* 协议层错误走 JSON-RPC error；工具自身的失败走 result 里的 `isError`
* **stdout 只允许输出协议消息**，日志一律走 stderr
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, List, Optional

SERVER_NAME = "delta-escort-mcp"
SERVER_VERSION = "1.0.0"

# 支持协商的协议版本，第一个是最新
SUPPORTED_PROTOCOLS = ("2025-06-18", "2024-11-05")
DEFAULT_PROTOCOL = SUPPORTED_PROTOCOLS[0]

# JSON-RPC 错误码
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


def log(message: str) -> None:
    """日志只写 stderr，绝不污染 stdout 的协议流。"""
    sys.stderr.write(f"[{SERVER_NAME}] {message}\n")
    sys.stderr.flush()


class ToolError(Exception):
    """工具执行失败：转成 result.isError，而不是协议错误。"""


class McpServer:
    def __init__(
        self,
        tools: Dict[str, Dict[str, Any]],
        resources: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.tools = tools
        self.resources = resources or {}
        self.initialized = False
        self.client_protocol: Optional[str] = None

    # ------------------------------------------------------------------
    # 协议处理（纯函数，便于单测）
    # ------------------------------------------------------------------
    def handle(self, request: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(request, dict):
            return self._error(None, INVALID_REQUEST, "请求必须是 JSON 对象")

        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}

        # 通知（没有 id）不需要回包
        is_notification = "id" not in request

        if not isinstance(method, str):
            return None if is_notification else self._error(
                request_id, INVALID_REQUEST, "缺少 method"
            )

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method in ("notifications/initialized", "notifications/cancelled"):
                self.initialized = True
                return None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._tool_specs()}
            elif method == "tools/call":
                result = self._call_tool(params)
            elif method == "resources/list":
                result = {"resources": self._resource_specs()}
            elif method == "resources/read":
                result = self._read_resource(params)
            else:
                if is_notification:
                    return None
                return self._error(request_id, METHOD_NOT_FOUND, f"未知方法：{method}")
        except ToolError as exc:
            return None if is_notification else self._error(
                request_id, INTERNAL_ERROR, str(exc)
            )
        except Exception as exc:  # 兜底，避免进程直接崩
            log(f"处理 {method} 时异常：{exc!r}")
            return None if is_notification else self._error(
                request_id, INTERNAL_ERROR, f"内部错误：{exc}"
            )

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    # ------------------------------------------------------------------
    def _initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        requested = params.get("protocolVersion")
        protocol = requested if requested in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
        self.client_protocol = protocol
        self.initialized = True
        log(f"initialize 完成，协议版本 {protocol}")

        return {
            "protocolVersion": protocol,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "三角洲行动护航工作室的运维与报价助手。"
                "可以查赛季进度、版本更新、维护计划、系统状态，"
                "也能按保底收益算价、查某个时段谁有空。"
            ),
        }

    def _tool_specs(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "description": spec["description"],
                "inputSchema": spec.get("inputSchema", {"type": "object", "properties": {}}),
            }
            for name, spec in self.tools.items()
        ]

    def _call_tool(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}

        spec = self.tools.get(name)
        if spec is None:
            raise ToolError(f"没有这个工具：{name}")

        if not isinstance(arguments, dict):
            raise ToolError("arguments 必须是对象")

        try:
            payload = spec["handler"](**arguments)
        except TypeError as exc:
            raise ToolError(f"参数不对：{exc}") from exc
        except ToolError:
            raise
        except Exception as exc:
            log(f"工具 {name} 执行失败：{exc!r}")
            return {
                "content": [{"type": "text", "text": f"工具执行失败：{exc}"}],
                "isError": True,
            }

        if isinstance(payload, tuple):
            text, structured = payload
        else:
            text, structured = payload, None

        result: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
        if structured is not None:
            result["structuredContent"] = structured
        return result

    def _resource_specs(self) -> List[Dict[str, Any]]:
        return [
            {
                "uri": uri,
                "name": spec["name"],
                "description": spec.get("description", ""),
                "mimeType": spec.get("mimeType", "application/json"),
            }
            for uri, spec in self.resources.items()
        ]

    def _read_resource(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri")
        spec = self.resources.get(uri)
        if spec is None:
            raise ToolError(f"没有这个资源：{uri}")
        text = spec["reader"]()
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": spec.get("mimeType", "application/json"),
                    "text": text,
                }
            ]
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    # ------------------------------------------------------------------
    # stdio 主循环
    # ------------------------------------------------------------------
    def serve_stdio(self) -> None:
        _force_utf8()
        log("已启动，等待客户端连接（stdio）")
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                self._write(self._error(None, PARSE_ERROR, f"JSON 解析失败：{exc}"))
                continue

            response = self.handle(request)
            if response is not None:
                self._write(response)
        log("stdin 关闭，退出")

    @staticmethod
    def _write(payload: Dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _force_utf8() -> None:
    """Windows 控制台默认 GBK，中文协议消息会乱码或抛 UnicodeEncodeError。"""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
