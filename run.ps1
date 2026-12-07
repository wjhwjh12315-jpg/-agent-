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

# 重排模型缓存：默认会落在 C:\Users\<你>\.cache\huggingface（1GB+）。
# 这里把 HF_HOME 指到项目外的 D 盘目录，避免占系统盘；目录不存在就跳过（没装重排器也不影响启动）。
if (-not $env:HF_HOME -and (Test-Path 'D:\hf-cache')) {
    $env:HF_HOME = 'D:\hf-cache'
    Write-Host "    HF_HOME=$env:HF_HOME（重排模型缓存）" -ForegroundColor DarkGray
}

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
