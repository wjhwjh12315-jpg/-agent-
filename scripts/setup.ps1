# 一键环境配置：创建 .venv、安装依赖、生成 .env
# 用法： powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

Write-Host "==> 项目目录：$Root" -ForegroundColor Cyan

# 1. 虚拟环境
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $VenvPy)) {
    Write-Host "==> 创建虚拟环境 .venv" -ForegroundColor Cyan
    $base = Get-Command python -ErrorAction SilentlyContinue
    if (-not $base) {
        Write-Host "[X] 未找到 python，请先安装 Python 3.11+" -ForegroundColor Red
        exit 1
    }
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "[X] 创建虚拟环境失败" -ForegroundColor Red; exit 1 }
} else {
    Write-Host "==> 复用已有 .venv" -ForegroundColor DarkGray
}

# 2. 安装依赖
Write-Host "==> 安装依赖" -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip --quiet
& $VenvPy -m pip install -r requirements-dev.txt --quiet
if ($LASTEXITCODE -ne 0) { Write-Host "[X] 依赖安装失败" -ForegroundColor Red; exit 1 }

# 3. 环境变量
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "==> 已生成 .env，请填入 LLM_API_KEY / EMBEDDING_API_KEY" -ForegroundColor Yellow
} else {
    Write-Host "==> .env 已存在，跳过" -ForegroundColor DarkGray
}

# 4. 数据目录
if (-not (Test-Path "data")) {
    New-Item -ItemType Directory -Force -Path "data" | Out-Null
}

Write-Host ""
Write-Host "配置完成。启动服务： powershell -ExecutionPolicy Bypass -File .\run.ps1" -ForegroundColor Green
Write-Host "自检： & .\.venv\Scripts\python.exe -m pytest" -ForegroundColor DarkGray
