# 冒烟测试：启动服务 → 打一圈核心接口 → 关掉服务
# 用法： powershell -ExecutionPolicy Bypass -File .\scripts\smoke_test.ps1 [-Port 8011]

param(
    [int]$Port = 8011
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    $Python = 'python'
}

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$Base = "http://127.0.0.1:$Port"
$proc = $null
$results = @()

function Check($name, $block) {
    try {
        $value = & $block
        $script:results += [pscustomobject]@{ Name = $name; OK = $true; Detail = "$value" }
    } catch {
        $script:results += [pscustomobject]@{ Name = $name; OK = $false; Detail = "$($_.Exception.Message)" }
    }
}

try {
    Write-Host "==> 启动服务 $Base" -ForegroundColor Cyan
    $log = Join-Path $env:TEMP "delta_smoke_$Port.log"
    $proc = Start-Process -FilePath $Python `
        -ArgumentList '-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', $Port `
        -WorkingDirectory $Root -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"

    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $null = Invoke-RestMethod -Uri "$Base/healthz" -TimeoutSec 2
            $ready = $true
            break
        } catch { }
    }
    if (-not $ready) {
        Write-Host "服务未能在 20 秒内就绪，日志：" -ForegroundColor Red
        Get-Content "$log.err" -Tail 40 -ErrorAction SilentlyContinue
        exit 1
    }

    Check 'healthz' {
        $h = Invoke-RestMethod -Uri "$Base/healthz"
        "status=$($h.status) 知识=$($h.knowledge_documents) llm=$($h.llm_configured) embed=$($h.embedding_configured)"
    }

    Check '护航员列表' {
        $r = Invoke-RestMethod -Uri "$Base/api/escorts"
        $r.data.escorts.Count
    }

    Check '今日档期看板' {
        $r = Invoke-RestMethod -Uri "$Base/api/escorts/board/today"
        $r.data.board.Count
    }

    Check '可接单查询' {
        $mode = [uri]::EscapeDataString('烽火地带')
        $start = [uri]::EscapeDataString(((Get-Date).AddDays(1).ToString('yyyy-MM-dd') + ' 20:00'))
        $r = Invoke-RestMethod -Uri "$Base/api/escorts/available?mode=$mode&slots=1&start=$start"
        $n = $r.data.escorts.Count
        # 营业时段内必须有人可接；为 0 说明筛选或档期逻辑坏了
        if ($n -le 0) { throw "明天 20:00 烽火地带无人可接，档期筛选可能异常" }
        "可接 $n 位"
    }

    Check '报价试算' {
        $body = @{ mode = '烽火地带'; package = '保底撤离'; rounds = 5; escort_tier = '精英'; urgent = $true } | ConvertTo-Json
        $r = Invoke-RestMethod -Uri "$Base/api/orders/quote" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
        "total=$($r.data.snapshot.total)"
    }

    Check '知识库列表' {
        $r = Invoke-RestMethod -Uri "$Base/api/knowledge"
        $r.data.documents.Count
    }

    Check '知识库检索' {
        $body = @{ query = '保底撤离多少钱'; top_k = 3 } | ConvertTo-Json
        $r = Invoke-RestMethod -Uri "$Base/api/knowledge/search" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
        "命中=$($r.data.results.Count) 首条=$($r.data.results[0].category)"
    }

    Check '下单（明天 20:00）' {
        $start = (Get-Date).AddDays(1).ToString('yyyy-MM-dd') + ' 20:00'
        $body = @{
            mode = '烽火地带'; package = '新手带飞'; rounds = 3
            start_time = $start; escort_name = '小满'
        } | ConvertTo-Json
        $r = Invoke-RestMethod -Uri "$Base/api/orders" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
        "单号=$($r.data.order.order_no) 金额=$($r.data.order.total_amount)"
    }

    Check '订单列表' {
        $r = Invoke-RestMethod -Uri "$Base/api/orders"
        $r.data.orders.Count
    }

    Check '首页 HTML' {
        $r = Invoke-WebRequest -Uri "$Base/" -UseBasicParsing
        "HTTP $($r.StatusCode) 长度=$($r.Content.Length)"
    }

    Check '聊天降级提示' {
        $body = @{ message = '你好'; session_id = 'smoke' } | ConvertTo-Json
        $r = Invoke-WebRequest -Uri "$Base/chat/stream" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -UseBasicParsing
        $r.Content.Substring(0, [Math]::Min(40, $r.Content.Length))
    }

    Check '后台任务：提交后不轮询，稍后仍能取回结果' {
        $body = @{ message = '保底撤离多少钱一局'; session_id = 'job-smoke' } | ConvertTo-Json
        $ask = Invoke-RestMethod -Uri "$Base/api/chat/ask" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
        $jobId = $ask.data.job_id
        if (-not $jobId) { throw '没有拿到 job_id' }

        # 模拟客户切走页面：这里不主动推进，只等后台自己跑完。
        # 真实模型一轮要十几秒（分类 + 检索 + 生成），给 40 秒预算。
        $st = $null
        for ($i = 0; $i -lt 40; $i++) {
            Start-Sleep -Seconds 1
            $st = Invoke-RestMethod -Uri "$Base/api/chat/jobs/$jobId"
            if ($st.data.status -ne 'running') { break }
        }

        $len = ('' + $st.data.text).Length
        if ($st.data.status -eq 'running') { throw '40 秒后仍在 running' }
        if ($len -le 0) { throw '任务结束但没有任何文本' }
        "status=$($st.data.status) 文本长度=$len 耗时约$($i)秒"
    }

    Check '未知任务返回 404' {
        $code = 0
        try { $null = Invoke-RestMethod -Uri "$Base/api/chat/jobs/not-a-real-job" }
        catch { $code = [int]$_.Exception.Response.StatusCode }
        if ($code -ne 404) { throw "期望 404，实际 $code" }
        '404'
    }
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force
    }
}

"" 
$results | Format-Table -AutoSize
$failed = @($results | Where-Object { -not $_.OK }).Count
if ($failed -gt 0) {
    Write-Host "$failed 项失败" -ForegroundColor Red
    exit 1
}
Write-Host "全部通过（$($results.Count) 项）" -ForegroundColor Green
