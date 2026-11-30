# 启动 Delta Escort AI Agent
# 用法： powershell -ExecutionPolicy Bypass -File .\run.ps1 [-Port 8000]

param(
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    Write-Host "[X] 未找到 .venv，请先运行：" -ForegroundColor Red
    Write-Host "    powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1" -ForegroundColor Yellow
    exit 1
}

# 控制台编码：项目日志里带 emoji，GBK 控制台会直接抛 UnicodeEncodeError
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

if (-not (Test-Path "data")) {
    New-Item -ItemType Directory -Force -Path "data" | Out-Null
}

Write-Host "==> 启动 http://127.0.0.1:$Port   （Ctrl+C 停止）" -ForegroundColor Cyan
Write-Host "    接口文档: http://127.0.0.1:$Port/docs" -ForegroundColor DarkGray
Write-Host "    健康检查: http://127.0.0.1:$Port/healthz" -ForegroundColor DarkGray
if (-not (Test-Path ".env")) {
    Write-Host "    [提醒] 没有 .env，将以降级模式启动（无 LLM / 无向量检索）" -ForegroundColor Yellow
}

& $Python -m uvicorn app:app --host 127.0.0.1 --port $Port
