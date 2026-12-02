# MCP 服务端

把这个项目的能力通过 **Model Context Protocol** 暴露给外部 AI 客户端
（Claude Code / Claude Desktop / Cursor 等），让它们能直接回答
「下个赛季什么时候开」「今晚系统能下单吗」「1000W 双护多少钱」。

## 1. 为什么不是官方 SDK

官方 `mcp` 包要求 `starlette >= 0.49`，而本项目用的 FastAPI 0.115 要求
`starlette < 0.47`。装进来会直接搞挂 Web 服务：

```
TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'
```

MCP 的 stdio 传输本身就是「一行一个 JSON-RPC 2.0 消息」，协议面很小，
所以这里用标准库实现：**零新增依赖**，不会跟现有依赖打架。

实现见 `mcp_server/protocol.py`，对齐 MCP `2025-06-18`（也兼容 `2024-11-05` 协商）。

## 2. 接入客户端

先确认 `.venv` 已装好依赖（`scripts/setup.ps1`），然后生成配置：

```powershell
(Get-Content .mcp.json.example -Raw) -replace '__PROJECT_DIR__', (Get-Location).Path.Replace('\','/') | Set-Content .mcp.json -Encoding UTF8
```

### Claude Code

项目根目录有 `.mcp.json` 就会被自动识别，启动时询问是否信任，选 yes 即可。

### Cursor

把同样内容放到 `.cursor/mcp.json`（项目级）或 `~/.cursor/mcp.json`（全局）。

### Claude Desktop

编辑配置文件（Windows：`%APPDATA%\Claude\claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "delta-escort": {
      "command": "C:/smart-appointment/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_server"]
    }
  }
}
```

改完重启客户端。**Windows 路径用正斜杠**，反斜杠在 JSON 里要转义。

## 3. 工具一览

| 工具 | 作用 | 典型问法 |
|---|---|---|
| `get_season_status` | 当前赛季、剩余天数、进度、下赛季 | 「这个赛季还剩多久」 |
| `list_seasons` | 赛季列表（可含已结束的） | 「都有哪些赛季」 |
| `get_season_changes` | 某赛季更新要点 | 「S6 改了什么」 |
| `get_version_info` | 游戏版本号与更新内容 | 「现在什么版本」 |
| `get_maintenance_schedule` | 是否在维护、未来维护窗口 | 「这周有维护吗」 |
| `get_system_status` | 接单时段、数据量、依赖是否就绪 | 「现在系统正常吗」 |
| `quote_escort_order` | 按保底收益试算价格 | 「1000W 双护多少钱」 |
| `check_escort_availability` | 某时段谁有空 | 「明晚八点有人接吗」 |

资源（只读快照）：

- `delta://season/current`
- `delta://version/current`
- `delta://maintenance/upcoming`

## 4. 实际对话示例

```
你：下个赛季什么时候开始？现在还剩多久？
AI：（调 get_season_status）
    当前是 第 5 赛季（S5），2026-09-17 至 2026-12-16。
    已经进行到赛季末期，还剩 14 天（共 91 天，进度 83%）。
    下个赛季 第 6 赛季 将于 2026-12-17 开启，还有 15 天。

你：今晚能做单吗？
AI：（调 get_maintenance_schedule + get_system_status）
    明天 02:00 起有 3 小时维护，期间下单与改约暂停，原因是数据库结构迁移。
    现在营业中，模型与检索都已就绪。

你：1000W 双护什么价？
AI：（调 quote_escort_order）
    报价明细（手游 · 2 位护航员 · 保底 1000W）：
      价目表档位：新客特惠 累计收益 1000W–1888W（手游·双护）：+68.00
      合计：68.00 元
```

## 5. 改赛季数据

**只改 `config/game_calendar.json`，不用动代码**：

```json
{
  "seasons": [
    {
      "code": "S6",
      "name": "第 6 赛季",
      "start": "2026-12-17",
      "end": "2027-03-17",
      "changes": ["新增地图「潮汐监狱」", "..."]
    }
  ],
  "maintenance_windows": [
    {
      "id": "mw-20261217",
      "start": "2026-12-17 01:00",
      "end": "2026-12-17 06:00",
      "scope": "全站",
      "impact": "只读",
      "reason": "赛季切换"
    }
  ]
}
```

改完不用重启服务端——客户端每次调用工具都会重新读文件。

> 仓库里带的是**示例数据**，赛季名、日期、维护计划请按官方公告与自己的运维安排替换。

## 6. 自检

```powershell
# 协议自检（进程内，秒级）
python -m mcp_server --selftest

# 端到端自检（真起子进程，走 stdio，模拟客户端）
python scripts/mcp_smoke.py
```

CI 里两个都会跑。
