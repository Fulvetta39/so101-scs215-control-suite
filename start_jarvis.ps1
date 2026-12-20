# 启动小贾：检查电压，启动服务，打开网页。
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
function Find-Python([string]$Environment) {
    foreach ($Base in @($PSScriptRoot, (Split-Path $PSScriptRoot))) {
        $Candidate = Join-Path $Base "$Environment\Scripts\python.exe"
        if (Test-Path -LiteralPath $Candidate) { return $Candidate }
    }
    throw "找不到 $Environment，请先运行 .\setup.ps1。"
}

function Get-Json([string]$Path) {
    try { return Invoke-RestMethod -TimeoutSec 2 "http://127.0.0.1:8000$Path" } catch { return $null }
}

$Chat = "http://127.0.0.1:8000/demo"
$Game = "http://127.0.0.1:8000/tictactoe"

if (Get-Json "/api/status") {
    Write-Host "服务已经在运行，直接打开网页。" -ForegroundColor Green
    Start-Process $Chat
    Start-Process $Game
    exit 0
}

$Python = Find-Python ".venv"
Find-Python ".venv_perception" | Out-Null
if (-not (Test-Path ".env") -and -not (Test-Path "..\.env")) {
    throw "找不到 .env（里面是 DASHSCOPE_API_KEY），小贾会听不懂话。"
}

Write-Host "请扶住手臂，清空它周围的东西。" -ForegroundColor Yellow
Read-Host "准备好了按回车"

$env:PYTHONPATH = $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:JARVIS_FOLLOW_PAUSED = "1"  # 启动后先不追踪人脸，说“看着我”再开始

while ($true) {
    Write-Host "正在量电压..."
    & $Python tools\check_power.py
    if ($LASTEXITCODE -eq 0) { break }
    $Answer = Read-Host "插紧电源后按回车再量一次；输入 y 照样启动；输入 q 退出"
    if ($Answer -eq "q") { exit 1 }
    if ($Answer -eq "y") { break }
}

try {
    $Socket = New-Object Net.Sockets.TcpClient
    if (-not $Socket.ConnectAsync("dashscope.aliyuncs.com", 443).Wait(4000)) { throw "timeout" }
    Write-Host "网络正常。"
} catch {
    Write-Host "连不上语音服务，请检查网络。没有网小贾听不懂话，但井字棋页面的按钮还能用。" -ForegroundColor Yellow
}

Write-Host "正在启动服务..."
Start-Process -FilePath $Python -ArgumentList "-m", "jarvis.robot", "--config", "config.robot.toml" `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden `
    -RedirectStandardOutput "jarvis.out.log" -RedirectStandardError "jarvis.err.log"

$Status = $null
for ($Attempt = 0; $Attempt -lt 90; $Attempt += 1) {
    Start-Sleep -Seconds 1
    $Status = Get-Json "/api/status"
    if ($Status -and $Status.robot.connected) { break }
}
if (-not $Status) {
    Write-Host "服务没有启动起来。最后几行记录：" -ForegroundColor Red
    Get-Content "jarvis.err.log" -Tail 8 -Encoding UTF8
    exit 1
}
if (-not $Status.robot.connected) {
    Write-Host "服务启动了，但没连上机械臂：$($Status.robot.last_error)" -ForegroundColor Red
    exit 1
}
if ($Status.camera.error) {
    Write-Host "摄像头有问题：$($Status.camera.error)" -ForegroundColor Yellow
}
if ($Status.robot.stopped) {
    Write-Host "机械臂现在是停止状态，确认安全后在网页点“恢复”。" -ForegroundColor Yellow
}
Write-Host "启动好了，可以松手。" -ForegroundColor Green
Write-Host "聊天：$Chat"
Write-Host "井字棋：$Game"
Start-Process $Chat
Start-Process $Game
