# 关闭小贾：先卸力，再结束服务。
$ErrorActionPreference = "Continue"
Write-Host "关闭时手臂会立刻没力气，请先用手托住它。" -ForegroundColor Yellow
Read-Host "托好了按回车"

try {
    Invoke-RestMethod -TimeoutSec 3 -Method Post http://127.0.0.1:8000/api/estop | Out-Null
} catch {
}

$Lines = netstat -ano -p tcp
foreach ($Port in @(8768, 8000)) {
    $Match = $Lines | Select-String ":$Port\s+.*LISTENING\s+(\d+)" | Select-Object -First 1
    if ($Match) {
        $OwnerId = [int]$Match.Matches[0].Groups[1].Value
        if ($OwnerId -gt 0) {
            Stop-Process -Id $OwnerId -Force -ErrorAction SilentlyContinue
        }
    }
}
Write-Host "已经关闭。" -ForegroundColor Green
