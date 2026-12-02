"""MCP 协议层测试：不启动子进程，直接驱动 McpServer.handle()。"""

import json

import pytest

from mcp_server import build_server
from mcp_server.protocol import (
    DEFAULT_PROTOCOL,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    McpServer,
)


@pytest.fixture()
def server():
    return build_server()


def _call(server, payload):
    return server.handle(payload)


def _request(id_, method, params=None):
    message = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        message["params"] = params
    return message


# ---------------------------------------------------------------------------
# 握手
# ---------------------------------------------------------------------------
def test_initialize_echoes_supported_protocol(server):
    response = _call(
        server,
        _request(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}}),
    )
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"]["name"] == "delta-escort-mcp"
    assert "tools" in result["capabilities"]


def test_initialize_falls_back_to_default_protocol(server):
    response = _call(server, _request(1, "initialize", {"protocolVersion": "1999-01-01"}))
    assert response["result"]["protocolVersion"] == DEFAULT_PROTOCOL


def test_initialized_notification_has_no_response(server):
    assert _call(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_ping(server):
    response = _call(server, _request(9, "ping"))
    assert response["result"] == {}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def test_tools_list_has_all_tools_with_schema(server):
    response = _call(server, _request(2, "tools/list"))
    tools = response["result"]["tools"]
    names = {tool["name"] for tool in tools}

    assert names == {
        "get_season_status",
        "list_seasons",
        "get_season_changes",
        "get_version_info",
        "get_maintenance_schedule",
        "get_system_status",
        "quote_escort_order",
        "check_escort_availability",
    }
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"


def test_tools_call_returns_text_and_structured(server):
    response = _call(
        server,
        _request(3, "tools/call", {"name": "get_season_status", "arguments": {}}),
    )
    result = response["result"]
    assert result["content"][0]["type"] == "text"
    assert "赛季" in result["content"][0]["text"]
    assert result["structuredContent"]["season"]["code"]


def test_quote_tool_reuses_pricing(server):
    response = _call(
        server,
        _request(
            4,
            "tools/call",
            {
                "name": "quote_escort_order",
                "arguments": {
                    "package": "新客特惠累计单",
                    "target_w": 1000,
                    "platform": "手游",
                    "escort_count": 2,
                },
            },
        ),
    )
    snapshot = response["result"]["structuredContent"]["snapshot"]
    assert snapshot["total"] == 68
    assert snapshot["escort_count"] == 2


def test_quote_tool_asks_for_target_w_when_fixed_package_missing_it(server):
    """累计单必须给保底，否则要说清楚缺什么，而不是瞎算。"""
    response = _call(
        server,
        _request(
            5,
            "tools/call",
            {"name": "quote_escort_order", "arguments": {"package": "新客特惠累计单"}},
        ),
    )
    payload = response["result"]["structuredContent"]
    assert payload["ok"] is False
    assert payload["reason"] == "missing_target_w"


def test_fixed_package_needs_no_target_w(server):
    response = _call(
        server,
        _request(
            6,
            "tools/call",
            {
                "name": "quote_escort_order",
                "arguments": {"package": "单局赌约单", "escort_count": 2},
            },
        ),
    )
    snapshot = response["result"]["structuredContent"]["snapshot"]
    assert snapshot["total"] == 199


def test_unknown_tool_is_protocol_error(server):
    response = _call(
        server, _request(7, "tools/call", {"name": "no_such_tool", "arguments": {}})
    )
    assert "error" in response
    assert "没有这个工具" in response["error"]["message"]


def test_bad_arguments_return_is_error_not_crash(server):
    response = _call(
        server,
        _request(8, "tools/call", {"name": "get_maintenance_schedule", "arguments": {"days": "很多"}}),
    )
    result = response["result"]
    assert result.get("isError") is True


# ---------------------------------------------------------------------------
# 资源
# ---------------------------------------------------------------------------
def test_resources_list_and_read(server):
    listing = _call(server, _request(10, "resources/list"))
    uris = [item["uri"] for item in listing["result"]["resources"]]
    assert "delta://season/current" in uris

    read = _call(server, _request(11, "resources/read", {"uri": "delta://season/current"}))
    content = read["result"]["contents"][0]
    assert content["mimeType"] == "application/json"
    assert json.loads(content["text"])["season"]["code"]


def test_unknown_resource_is_protocol_error(server):
    response = _call(server, _request(12, "resources/read", {"uri": "delta://nope"}))
    assert "error" in response


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------
def test_unknown_method(server):
    response = _call(server, _request(13, "no/such/method"))
    assert response["error"]["code"] == METHOD_NOT_FOUND


def test_malformed_request(server):
    response = _call(server, ["not", "an", "object"])
    assert response["error"]["code"] == -32600


def test_unknown_notification_is_silently_ignored(server):
    assert _call(server, {"jsonrpc": "2.0", "method": "no/such/notification"}) is None


def test_parse_error_constant_matches_spec():
    assert PARSE_ERROR == -32700


def test_handle_tolerates_missing_params(server):
    response = _call(server, {"jsonrpc": "2.0", "id": 14, "method": "tools/list"})
    assert "tools" in response["result"]
