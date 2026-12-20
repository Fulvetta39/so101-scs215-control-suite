# 只在当前窗口运行服务，用于查看记录。平时请双击 启动JARVIS.cmd。
param([string]$Config = "config.robot.toml")

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
function Find-Python([string]$Environment) {
    foreach ($Base in @($PSScriptRoot, (Split-Path $PSScriptRoot))) {
        $Candidate = Join-Path $Base "$Environment\Scripts\python.exe"
        if (Test-Path -LiteralPath $Candidate) { return $Candidate }
    }
    throw "找不到 $Environment，请先运行 .\setup.ps1。"
}

$env:PYTHONPATH = $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
& (Find-Python ".venv") -m jarvis.robot --config $Config
